"""Media engineering contracts, using generated files rather than neural inference."""

import gc
import io
import shutil
import weakref
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

from cliste.life.media import MediaError, MediaReadStats, inspect_source
from cliste.life.media import image_tensor, pil_tensor


def photo(path, seed=1):
    pixels = np.random.default_rng(seed).integers(0, 256, (73, 97, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def test_uncaptioned_folder_has_stable_order_identity_and_single_image_convention(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    photo(folder / "b.JPG", 2)
    photo(folder / "a.png", 1)
    (folder / "a.txt").write_text("This caption must never be used.")
    nested = folder / "nested"
    nested.mkdir()
    photo(nested / "ignored.png")
    source = inspect_source(folder)
    assert source.kind == "folder" and source.count == 2
    samples = list(source.iter_samples())
    assert [s.ordinal for s in samples] == [0, 1]
    assert [s.metadata["relative_name"] for s in samples] == ["a.png", "b.JPG"]
    for sample in samples:
        name = sample.metadata["relative_name"]
        assert torch.equal(sample.image, image_tensor((folder / name).read_bytes()))
        assert sample.metadata["frame_pts"] is None
        assert sample.image.shape == (3, 64, 64) and sample.image.dtype == torch.float32
    (folder / "a.txt").write_text("A changed caption must not change acquisition identity.")
    assert inspect_source(folder).fingerprint == source.fingerprint
    moved = tmp_path / "renamed"
    shutil.copytree(folder, moved)
    assert inspect_source(moved).fingerprint == source.fingerprint
    (moved / "a.png").rename(moved / "c.png")
    assert inspect_source(moved).fingerprint != source.fingerprint


def test_image_identity_covers_bytes_and_is_independent_of_location(tmp_path):
    original = photo(tmp_path / "original.png")
    copied = tmp_path / "copy.png"
    shutil.copyfile(original, copied)
    first, second = inspect_source(original), inspect_source(copied)
    assert first.kind == "image" and first.count == 1
    assert first.fingerprint == second.fingerprint
    assert torch.equal(next(first.iter_samples()).image, next(second.iter_samples()).image)
    assert list(first.iter_samples(start_ordinal=1)) == []
    photo(copied, 12)
    assert inspect_source(copied).fingerprint != first.fingerprint


def test_pil_preprocessing_matches_still_file_path_exactly():
    source = Image.fromarray(np.random.default_rng(4).integers(0, 256, (101, 55, 4), np.uint8))
    encoded = io.BytesIO()
    source.save(encoded, format="PNG")
    assert torch.equal(pil_tensor(source), image_tensor(encoded.getvalue()))


@pytest.mark.parametrize("change", ["contents", "add", "remove"])
def test_folder_changes_are_refused_before_emission(tmp_path, change):
    folder = tmp_path / "photos"
    folder.mkdir()
    original = photo(folder / "a.png")
    source = inspect_source(folder)
    if change == "contents":
        photo(original, 43)
    elif change == "add":
        photo(folder / "b.png")
    else:
        original.unlink()
    with pytest.raises(MediaError, match="changed"):
        next(source.iter_samples())


def test_real_video_selection_resume_and_timestamp_metadata(tmp_path, make_video):
    frames = np.random.default_rng(77).integers(0, 256, (11, 32, 48), np.uint8)
    path = make_video(tmp_path / "clip.mp4", frames, fps=10)
    source = inspect_source(path)
    stats = MediaReadStats()
    selected = list(source.iter_samples(start_frame=1, stop_frame=10, every=3, stats=stats))
    resumed = list(source.iter_samples(start_frame=1, stop_frame=10, every=3, start_ordinal=4))
    assert source.kind == "video" and source.count is None
    assert [s.ordinal for s in selected] == [1, 4, 7]
    assert [s.ordinal for s in resumed] == [4, 7]
    assert stats.decoded_frames == 10 and stats.emitted_samples == 3
    assert stats.max_preprocessed_in_reader == 1
    for expected, actual in zip(selected[1:], resumed, strict=True):
        assert torch.equal(expected.image, actual.image)
        assert expected.metadata == actual.metadata
    with av.open(str(path)) as container:
        for ordinal, frame in enumerate(container.decode(video=0)):
            if ordinal not in [1, 4, 7]:
                continue
            sample = selected[[1, 4, 7].index(ordinal)]
            assert torch.equal(sample.image, pil_tensor(frame.to_image()))
            assert sample.metadata["frame_pts"] == frame.pts
            assert sample.metadata["time_base_num"] == frame.time_base.numerator
            assert sample.metadata["time_base_den"] == frame.time_base.denominator
            assert frame.pts * frame.time_base == Fraction(ordinal, 10)


class FakeDecoder:
    def __init__(self, pts=(None, 17, 17, 52), *, failure=None, video=True):
        self.pts = pts
        self.failure = failure
        self.closed = False
        self.decoded = 0
        self.converted = 0
        self.stream = SimpleNamespace(codec_context=SimpleNamespace(thread_count=0))
        self.streams = SimpleNamespace(video=[self.stream] if video else [])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def decode(self, video):
        assert video == 0
        for i, pts in enumerate(self.pts):
            if self.failure == i:
                raise ValueError("injected decode failure")
            self.decoded += 1

            def to_image():
                self.converted += 1
                return Image.new("RGB", (23, 41), (32, 90, 140))

            yield SimpleNamespace(
                pts=pts, time_base=None if pts is None else Fraction(1, 1000), to_image=to_image
            )


def fake_source(tmp_path, monkeypatch, decoder):
    path = tmp_path / "clip.mkv"
    path.write_bytes(b"stand-in source bytes, replaced at the PyAV boundary")
    monkeypatch.setattr("cliste.life.media.av.open", lambda _: decoder)
    return inspect_source(path)


def test_decoder_is_lazy_preserves_missing_duplicate_pts_and_closes_on_exhaustion(
    tmp_path, monkeypatch
):
    decoder = FakeDecoder()
    source = fake_source(tmp_path, monkeypatch, decoder)
    stream = source.iter_samples()
    assert decoder.decoded == decoder.converted == 0
    first = next(stream)
    assert decoder.decoded == decoder.converted == 1
    assert first.metadata["frame_pts"] is None and first.metadata["time_base_num"] is None
    rest = list(stream)
    assert [s.metadata["frame_pts"] for s in rest] == [17, 17, 52]
    assert [s.ordinal for s in rest] == [1, 2, 3]
    assert decoder.closed and decoder.stream.codec_context.thread_count == 1


def test_resumed_decoder_scans_prefix_without_preprocessing_it(tmp_path, monkeypatch):
    decoder = FakeDecoder(pts=tuple(range(1000)))
    source = fake_source(tmp_path, monkeypatch, decoder)
    stream = source.iter_samples(start_frame=10, start_ordinal=31, every=7)
    assert next(stream).ordinal == 31
    assert decoder.decoded == 32 and decoder.converted == 1
    stream.close()
    assert decoder.closed
    assert decoder.decoded == 32  # Early close does not consume the other 968 frames.


def test_stop_callback_closes_during_skipped_prefix_without_emitting(tmp_path, monkeypatch):
    decoder = FakeDecoder(pts=tuple(range(100)))
    source = fake_source(tmp_path, monkeypatch, decoder)
    selected = list(
        source.iter_samples(start_ordinal=20, stop_requested=lambda: decoder.decoded >= 3)
    )
    assert selected == [] and decoder.decoded == 3 and decoder.converted == 0
    assert decoder.closed


@pytest.mark.parametrize(
    "decoder", [FakeDecoder(failure=2), FakeDecoder(video=False), FakeDecoder(pts=())]
)
def test_decoder_closes_on_failure_and_reports_source(tmp_path, monkeypatch, decoder):
    source = fake_source(tmp_path, monkeypatch, decoder)
    with pytest.raises(MediaError, match="clip.mkv"):
        list(source.iter_samples())
    assert decoder.closed


def test_video_changed_after_inspection_is_not_opened(tmp_path, monkeypatch):
    decoder = FakeDecoder()
    source = fake_source(tmp_path, monkeypatch, decoder)
    source.path.write_bytes(b"different bytes")
    with pytest.raises(MediaError, match="changed"):
        next(source.iter_samples())
    assert decoder.decoded == 0


@pytest.mark.parametrize("video", [False, True])
def test_suspended_reader_does_not_keep_preprocessed_pixels(tmp_path, monkeypatch, video):
    source = (
        fake_source(tmp_path, monkeypatch, FakeDecoder())
        if video
        else inspect_source(photo(tmp_path / "a.png"))
    )
    stream = source.iter_samples()
    sample = next(stream)
    pixels = weakref.ref(sample.image)
    del sample
    gc.collect()
    assert pixels() is None
    stream.close()


def test_corrupt_folder_image_identifies_the_offending_member(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    photo(folder / "a.png")
    (folder / "broken.png").write_bytes(b"not an image")
    stream = inspect_source(folder).iter_samples()
    assert next(stream).ordinal == 0
    with pytest.raises(MediaError, match="broken.png"):
        next(stream)


@pytest.mark.parametrize(
    "options",
    [
        {"every": 0},
        {"every": True},
        {"start_ordinal": -1},
        {"start_frame": 1.5},
        {"start_frame": 10, "stop_frame": 10},
    ],
)
def test_invalid_video_selection_fails_before_decode(tmp_path, monkeypatch, options):
    decoder = FakeDecoder()
    source = fake_source(tmp_path, monkeypatch, decoder)
    with pytest.raises(MediaError):
        next(source.iter_samples(**options))
    assert decoder.decoded == 0


def test_invalid_and_empty_sources_fail_clearly(tmp_path):
    with pytest.raises(MediaError, match="no such media"):
        inspect_source(tmp_path / "absent")
    with pytest.raises(MediaError, match="no supported image"):
        inspect_source(tmp_path)
    source = inspect_source(photo(tmp_path / "a.png"))
    with pytest.raises(MediaError, match="only to video"):
        next(source.iter_samples(every=2))
    corrupt = tmp_path / "b.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(MediaError, match="b.png"):
        next(inspect_source(corrupt).iter_samples())
