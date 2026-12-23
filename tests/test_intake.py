"""Acquisition interruption and durability contracts, using a deterministic test sensor."""

from dataclasses import replace
import signal

import pytest
import torch
from PIL import Image

from cliste.cli import _Interrupts
from cliste.life.intake import ingest
from cliste.life.lock import home_lock
from cliste.life.perceptual import PerceptualLife, image_tensor
from cliste.life.fixed_frame import fixed_frame
from test_perceptual import assert_state_equal, mind_on


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    for index in range(11):
        Image.new("RGB", (70, 80), (index * 19, 77, 113)).save(folder / f"{index:02}.png")
    mind = mind_on()
    fixed_frame(mind).vision.effective_batch_size = 4
    life = PerceptualLife(mind, tmp_path / "life")
    saves = []

    def save():
        saves.append((mind.state(), life.intake))
        life.last_snapshot = f"snapshot-{len(saves)}"
        return life.last_snapshot

    monkeypatch.setattr(life, "_save", save)
    monkeypatch.setattr("cliste.life.intake.record_saved", lambda *args, **kwargs: None)
    return life, folder, saves


def test_resume_pause_and_old_recall_match_continuous_reference(prepared):
    life, folder, saves = prepared
    receipts = []
    result = ingest(life, folder, max_batches=2, on_batch=receipts.append)
    assert result.status == "paused" and result.admitted == 8 and result.next_ordinal == 8
    assert result.metrics["max_buffered_images"] == 4
    first_cursor = life.intake
    before = fixed_frame(life.mind).raws()
    life.pause(50)
    life.recall(0)
    assert life.intake == first_cursor
    assert torch.equal(before, fixed_frame(life.mind).raws())
    result = ingest(life, folder, resume=True, on_batch=receipts.append)
    assert result.status == "complete" and result.admitted == 3 and life.mind.size == 11
    assert [n for r in receipts for n in r["ordinals"]] == list(range(11))
    assert [len(r["ordinals"]) for r in receipts] == [4, 4, 3]
    assert saves[-1][1].status == "complete"
    assert_state_equal(saves[-1][0], life.mind.state())
    duplicate = ingest(life, folder, resume=True)
    assert duplicate.admitted == 0 and life.mind.size == 11
    reference = mind_on()
    images = torch.stack([image_tensor(path.read_bytes()) for path in sorted(folder.iterdir())])
    reference.observe_batch(images[:4])
    reference.observe_batch(images[4:8])
    reference.advance(50)
    reference.recall_episode(0)
    reference.observe_batch(images[8:])
    assert_state_equal(life.mind.state(), reference.state())


@pytest.mark.parametrize("change", ["content", "membership", "batch", "device", "capacity"])
def test_refused_resume_does_not_change_state_or_publish(prepared, change):
    life, folder, saves = prepared
    ingest(life, folder, max_batches=1)
    before = life.mind.state()
    count = len(saves)
    options = {}
    if change == "content":
        Image.new("RGB", (64, 64)).save(folder / "00.png")
    elif change == "membership":
        (folder / "00.png").unlink()
    elif change == "batch":
        options["batch_size"] = 2
    elif change == "device":
        life.intake = replace(life.intake, device="cuda")
    else:
        fixed_frame(life.mind).vision.effective_batch_size = 2
    with pytest.raises(ValueError):
        ingest(life, folder, resume=True, **options)
    assert_state_equal(before, life.mind.state())
    assert len(saves) == count


def test_resume_cannot_count_an_independent_ordinary_encounter_as_source_intake(prepared):
    life, folder, saves = prepared
    ingest(life, folder, max_batches=1)
    original = life.intake
    assert original.admitted == 4
    life.mind.admit_encoded(torch.ones(life.mind.givens.dim, dtype=torch.complex64))
    cursor = replace(original, admitted=5, next_ordinal=5)
    life.intake = cursor
    before, count = life.mind.state(), len(saves)
    with pytest.raises(ValueError, match="intake progress|fixed-frame"):
        ingest(life, folder, resume=True)
    assert_state_equal(life.mind.state(), before)
    assert life.intake == cursor and len(saves) == count
    life.intake = original
    assert ingest(life, folder, resume=True).admitted == 7
    assert len(fixed_frame(life.mind).eligible_indices()) == 11 and life.mind.size == 12


def test_encoding_failure_publishes_only_complete_prefix(prepared, monkeypatch):
    life, folder, saves = prepared
    sensor = fixed_frame(life.mind).vision
    original = sensor.encode_raw
    calls = 0

    def encode(images):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected encoder failure")
        return original(images)

    monkeypatch.setattr(sensor, "encode_raw", encode)
    with pytest.raises(RuntimeError, match="injected"):
        ingest(life, folder)
    assert life.mind.size == 4
    assert saves[-1][1].next_ordinal == 4 and saves[-1][1].admitted == 4
    monkeypatch.setattr(sensor, "encode_raw", original)
    assert ingest(life, folder, resume=True).admitted == 7


def test_cursor_preparation_failure_cannot_publish_vectors_ahead_of_progress(prepared, monkeypatch):
    from cliste.life import intake as module

    life, folder, saves = prepared
    actual = module.replace

    def fail_cursor(obj, **changes):
        if "admitted" in changes:
            raise MemoryError("injected cursor allocation failure")
        return actual(obj, **changes)

    monkeypatch.setattr(module, "replace", fail_cursor)
    with pytest.raises(MemoryError, match="cursor allocation"):
        ingest(life, folder)
    assert life.mind.size == 0
    assert saves[-1][1].admitted == 0 and saves[-1][1].next_ordinal == 0
    monkeypatch.setattr(module, "replace", actual)
    assert ingest(life, folder, resume=True).admitted == 11


def test_snapshot_failure_is_not_retried_and_no_more_batches_run(prepared, monkeypatch):
    life, folder, saves = prepared
    calls = []

    def fail():
        calls.append(1)
        raise OSError("injected publication failure")

    monkeypatch.setattr(life, "_save", fail)
    with pytest.raises(OSError, match="publication"):
        ingest(life, folder, checkpoint_batches=1)
    assert life.mind.size == 4 and calls == [1] and saves == []


def test_real_signal_stops_at_complete_batch_and_restores_handler(prepared):
    life, folder, saves = prepared
    previous = signal.getsignal(signal.SIGINT)
    with _Interrupts() as stop:
        result = ingest(
            life,
            folder,
            stop_requested=lambda: stop.asked,
            on_batch=lambda _: signal.raise_signal(signal.SIGINT),
        )
    assert result.status == "paused" and result.admitted == 4
    assert saves[-1][1].next_ordinal == 4
    assert signal.getsignal(signal.SIGINT) == previous


def test_forced_stop_leaves_last_durable_prefix(prepared):
    life, folder, saves = prepared

    def force(receipt):
        if receipt["batch_index"] == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ingest(life, folder, checkpoint_batches=1, on_batch=force)
    assert life.mind.size == 8
    assert len(saves[-1][0]["memory"]["state"]["times"]) == 4
    assert saves[-1][1].next_ordinal == 4


def test_stop_during_decode_discards_partial_batch(prepared, monkeypatch):
    from cliste.life import intake as module

    life, folder, saves = prepared
    source = module.inspect_source(folder)
    actual = type(source).iter_samples
    stop = False

    def interrupted(self, **kwargs):
        nonlocal stop
        for sample in actual(self, **kwargs):
            yield sample
            stop = True

    monkeypatch.setattr(type(source), "iter_samples", interrupted)
    result = ingest(life, folder, stop_requested=lambda: stop)
    assert result.admitted == 0 and result.status == "paused"
    assert saves[-1][1].next_ordinal == 0


def test_directory_lock_excludes_writers_and_leaves_no_files(tmp_path):
    with home_lock(tmp_path):
        with pytest.raises(ValueError, match="busy"):
            with home_lock(tmp_path):
                pass
        with pytest.raises(ValueError, match="busy"):
            with home_lock(tmp_path, read_only=True):
                pass
    with home_lock(tmp_path, read_only=True), home_lock(tmp_path, read_only=True):
        pass
    assert list(tmp_path.iterdir()) == []
