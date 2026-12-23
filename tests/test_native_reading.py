"""Reading consumes retained VSA and obtains its own sequence length."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from cliste.codecs.features import DensePercept
from cliste.codecs.visual_reading import (
    LineReader,
    SequenceCodebook,
    read_features,
    read_percept,
    read_vector,
)
from cliste.codecs.representation import dimension_vectors, region_count

IDENTITY = ("a" * 64, "b" * 64)


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def retained(width=112, height=64):
    count = region_count(height, width)
    raw = torch.zeros((count, 64), dtype=torch.complex64)
    raw[:, 0] = torch.arange(count) * 10
    return DensePercept(
        dimensions=dimension_vectors(height, width, 64),
        overview=torch.zeros(64, dtype=torch.complex128),
        raw=raw,
        state_sha256=IDENTITY[0],
        checkpoint_sha256=IDENTITY[1],
    )


def codec_fixture():
    calls = []

    def hidden(raw, scale):
        calls.append(raw.clone())
        grid = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
        return (grid + raw[:, 0].real[:, None, None, None] / scale).expand(-1, 256, -1, -1)

    codec = SimpleNamespace(
        ready=lambda: None,
        identity=IDENTITY,
        dim=64,
        device=torch.device("cpu"),
        model=SimpleNamespace(max_batch=4, scale=2.0, _net=SimpleNamespace(hidden=hidden)),
    )
    return codec, calls


def test_saved_vector_readout_merges_overlap_by_actual_position_without_pixels():
    codec, calls = codec_fixture()
    percept = retained(112)
    value = read_features(codec, percept)
    assert value.shape == (256, 8, 14)
    expected = torch.tensor([0, 1, 2, 3, 4, 5, 5.5, 6.5, 7, 8, 9, 10, 11, 12])
    torch.testing.assert_close(value[0, 0], expected)
    torch.testing.assert_close(value[31, 2], expected + 16)
    assert len(calls) == 1 and torch.equal(calls[0], percept.raw)
    assert value.dtype == torch.float32


def test_partial_final_grid_is_cropped_and_batches_remain_bounded():
    codec, calls = codec_fixture()
    assert read_features(codec, retained(65)).shape == (256, 8, 9)
    calls.clear()
    assert read_features(codec, retained(640)).shape == (256, 8, 80)
    assert [len(batch) for batch in calls] == [4, 4, 4, 1]


def test_observer_information_is_not_an_input_to_feature_readout():
    codec, _ = codec_fixture()
    left, right = retained(), retained()
    left.annotation = "This is the expected answer"
    right.annotation = "A completely different observer label"
    torch.testing.assert_close(read_features(codec, left), read_features(codec, right))
    right.raw[0, 0] += 1
    assert not torch.equal(read_features(codec, left), read_features(codec, right))


@pytest.mark.parametrize("height,width", [(63, 112), (65, 112), (64, 63), (64, 1025)])
def test_unsupported_geometry_is_visible(height, width):
    codec, _ = codec_fixture()
    with pytest.raises(ValueError, match="height 64"):
        read_features(codec, retained(width, height))


def test_incompatible_or_malformed_vectors_are_rejected():
    codec, _ = codec_fixture()
    wrong = retained()
    wrong.checkpoint_sha256 = "c" * 64
    with pytest.raises(ValueError, match="identity"):
        read_features(codec, wrong)
    wrong = retained()
    wrong.raw = wrong.raw[:-1]
    with pytest.raises(ValueError, match="regional count"):
        read_features(codec, wrong)
    wrong = retained()
    wrong.raw[0, 0] = complex(float("nan"), 0)
    with pytest.raises(ValueError, match="finite"):
        read_features(codec, wrong)


def test_head_is_trainable_with_ctc_and_declares_two_frames_per_column():
    torch.manual_seed(17)
    reader = LineReader("ab ", dim=64)
    inputs = torch.randn(2, 256, 8, 6)
    logits = reader(inputs)
    assert logits.shape == (2, 12, 4)
    loss = torch.nn.functional.ctc_loss(
        logits.log_softmax(-1).transpose(0, 1),
        torch.tensor([1, 1, 2, 3, 1]),
        torch.tensor([12, 12]),
        torch.tensor([3, 2]),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert reader.output.weight.grad is not None
    assert reader.output.weight.grad.abs().sum() > 0


def test_variable_width_padding_does_not_change_valid_predictions():
    torch.manual_seed(19)
    reader = LineReader("ab", dim=64).eval()
    source = torch.randn(1, 256, 8, 5)
    padded = torch.cat((source, torch.randn(1, 256, 8, 3) * 100), dim=-1)
    with torch.no_grad():
        alone = reader(source)
        together = reader(padded, widths=torch.tensor([5]))
    torch.testing.assert_close(alone, together[:, :10], atol=1e-6, rtol=1e-5)


def test_greedy_ctc_collapses_repeats_but_blank_separates_identical_characters():
    reader = LineReader("ab", dim=64)
    frames = torch.tensor([[1, 1, 0, 1, 2, 2, 0, 2], [0, 0, 0, 0, 1, 2, 1, 2]])
    logits = torch.nn.functional.one_hot(frames, 3).float() * 10
    assert reader.greedy(logits) == ["aabb", "abab"]
    assert reader.greedy(logits, widths=torch.tensor([3, 2])) == ["aab", ""]


@pytest.mark.parametrize("widths", [[0], [7], [2.5], [1, 2]])
def test_invalid_widths_are_not_silently_used_as_answer_lengths(widths):
    reader = LineReader("ab", dim=64)
    with pytest.raises(ValueError, match="widths"):
        reader(torch.zeros(1, 256, 8, 6), widths=widths)


@pytest.mark.parametrize("text", ["", "letter", "leter", "ab ba", "baba", "a" * 31])
def test_sequence_vsa_recovers_characters_order_and_end_without_target_length(text):
    book = SequenceCodebook("ab letr", dim=4096)
    bundle = book.encode(text)
    assert bundle.dtype == torch.complex64 and bundle.shape == (4096,)
    result = book.decode(bundle)
    assert result["terminated"]
    assert result["text"] == text
    assert len(result["scores"]) == len(text)


def test_sequence_vsa_restarts_from_deterministic_codebook_and_detects_missing_end():
    first = SequenceCodebook("ab", dim=1024)
    second = SequenceCodebook("ab", dim=1024)
    assert second.decode(first.encode("abba"))["text"] == "abba"
    # A zero vector contains neither characters nor EOS; never report a completed sequence.
    assert not first.decode(torch.zeros(1024, dtype=torch.complex64))["terminated"]
    with pytest.raises(ValueError, match="at most"):
        first.encode("a" * 256)
    with pytest.raises(ValueError, match="outside"):
        first.encode("c")


@pytest.mark.parametrize("dim,length", [(2048, 31), (16384, 255)])
def test_sequence_recovers_supported_capacity(dim, length):
    book = SequenceCodebook() if dim == 2048 else SequenceCodebook(dim=dim)
    assert book.dim == dim
    text = "".join(book.alphabet[(index * 7) % len(book.alphabet)] for index in range(length))
    result = book.decode(book.encode(text))
    assert result["terminated"]
    assert result["text"] == text


def test_default_visual_reader_uses_the_common_width():
    assert LineReader().dim == 2048


def test_reader_checkpoint_preserves_behavior_and_explicit_codec_namespace(tmp_path):
    torch.manual_seed(71)
    reader = LineReader("ab ", codec_identity=IDENTITY, dim=64).eval()
    features = torch.randn(1, 256, 8, 8)
    path = tmp_path / "reader.pt"
    checksum = reader.save(path, metadata={"qualified": False, "updates": 12})
    restored = LineReader.load(path, codec_identity=IDENTITY, expected_sha256=checksum)
    assert restored.metadata == {"qualified": False, "updates": 12}
    assert restored.checkpoint_sha256 == checksum
    with torch.no_grad():
        torch.testing.assert_close(reader(features), restored(features), rtol=0, atol=0)
    with pytest.raises(ValueError, match="identity"):
        LineReader.load(path, codec_identity=(IDENTITY[0], "c" * 64))
    with pytest.raises(ValueError, match="checksum"):
        LineReader.load(path, codec_identity=IDENTITY, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="identity"):
        reader.save(tmp_path / "wrong.pt", codec_identity=(IDENTITY[0], "c" * 64))


def test_checkpoint_rejects_nonfinite_or_incompatible_weights(tmp_path):
    reader = LineReader("ab", codec_identity=IDENTITY, dim=64)
    path = tmp_path / "reader.pt"
    reader.save(path)
    saved = torch.load(path, weights_only=True)
    broken = deepcopy(saved)
    broken["state"]["output.weight"][0, 0] = float("nan")
    torch.save(broken, path)
    with pytest.raises(ValueError, match="weights"):
        LineReader.load(path, codec_identity=IDENTITY)
    broken = deepcopy(saved)
    broken["architecture"] = "unregistered architecture"
    torch.save(broken, path)
    with pytest.raises(ValueError, match="format or architecture"):
        LineReader.load(path, codec_identity=IDENTITY)


def test_read_percept_returns_bundle_readback_and_reports_disagreement(monkeypatch):
    codec, _ = codec_fixture()
    reader = LineReader("ab", codec_identity=IDENTITY, dim=64).eval()
    monkeypatch.setattr(reader, "greedy", lambda logits: ["abba"])
    book = SequenceCodebook("ab", dim=64)
    monkeypatch.setattr(book, "decode", lambda bundle: {"text": "aba", "terminated": True})
    reader._codebook = book
    result = read_percept(codec, retained(), reader)
    assert result["classifier_text"] == "abba"
    assert result["text"] == "aba"
    assert not result["sequence_matches"]
    assert result["ended"]
    assert result["sequence_bytes"] == 64 * 8
    assert not result["qualified"]


def test_read_vector_retains_usable_vsa_output_and_original_appearance(monkeypatch):
    codec, _ = codec_fixture()
    reader = LineReader("ab", codec_identity=IDENTITY, dim=64).eval()
    monkeypatch.setattr(reader, "greedy", lambda logits: ["ab"])
    source = retained()
    before = source.raw.clone()
    result = read_vector(codec, source, reader)
    assert result.source is source
    assert result.sequence.shape == (64,)
    assert result.sequence.dtype == torch.complex64
    assert reader.codebook.decode(result.sequence)["text"] == "ab"
    assert result.diagnostics["text"] == "ab"
    torch.testing.assert_close(source.raw, before, rtol=0, atol=0)
