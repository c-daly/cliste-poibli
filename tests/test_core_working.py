"""Working selection and retention on the ordinary continuing Mind."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal, content_digest


def life(dim: int = 64) -> Mind:
    return Mind.born(Givens(seed=83, dim=dim, time_dim=dim, grid=2, patch=2))


def basis(mind: Mind, index: int) -> torch.Tensor:
    vector = torch.zeros(mind.givens.dim, dtype=torch.complex64)
    vector[index] = 1
    return vector


def assert_selected(mind: Mind, row: int, origin: str) -> None:
    current = mind.working
    assert current is not None
    assert current.episode == row and mind.working_origin == origin
    assert byte_equal(current.content, mind.episodes.content_at(torch.tensor([row]))[0])
    assert byte_equal(current.context, mind.memory.time_at(row))


@pytest.mark.parametrize("indexed", [False, True])
def test_snapshot_captures_one_history_and_working_selection_during_intake(
    tmp_path, monkeypatch, indexed
):
    mind = life()
    mind.perceive_state(basis(mind, 1))
    if indexed:
        mind.memory.read_view()
    before = mind.working_state()
    clock = mind.context.state()["vector"]
    times = mind.memory.times
    entered, release = Event(), Event()
    original = snapshot._fsync_torch

    def pause(path, state):
        original(path, state)
        if path.name == "episodes.pt":
            entered.set()
            if not release.wait(10):
                raise RuntimeError("timed out waiting to resume snapshot write")

    monkeypatch.setattr(snapshot, "_fsync_torch", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saving = pool.submit(snapshot.save, mind, tmp_path)
        try:
            assert entered.wait(10)
            # The writer must be able to continue during disk I/O. The new
            # selection and clock must not leak into the earlier checkpoint.
            writing = pool.submit(mind.perceive_state, basis(mind, 2))
            assert writing.result(timeout=10) == 1
        finally:
            release.set()
        path = saving.result(timeout=10)
    assert_selected(mind, 1, "observed")
    restored = snapshot.load_snapshot(tmp_path, path.name)
    assert restored.size == 1
    assert_selected(restored, 0, "observed")
    assert content_digest(restored.working_state()) == content_digest(before)
    assert byte_equal(restored.memory.times, times)
    assert byte_equal(restored.context.state()["vector"], clock)


def test_observations_hold_explicit_recall_and_read_only_queries():
    mind = life(2048)
    assert mind.working is None and not mind.working_held
    with pytest.raises(ValueError, match="cannot hold"):
        mind.hold()

    first = basis(mind, 1)
    assert mind.perceive_state(first) == 0
    assert_selected(mind, 0, "observed")
    assert mind.memory._flat is mind.episodes._bank
    original = mind.working
    first.zero_()
    assert torch.count_nonzero(original.content) == 1
    mind.hold()
    mind.tick(19)
    assert mind.perceive_state(basis(mind, 2)) == 1
    assert mind.working is original and mind.working_held
    assert mind.memory._flat is mind.episodes._bank
    assert not byte_equal(original.context, mind.memory.time_at(1))

    found = mind.memory.lookup([original.content])[0]
    assert len(found) == 1 and byte_equal(found[0], mind.memory.whole_at(0))
    assert mind.working is original
    clock = mind.context.state()["vector"]
    recalled = mind.recall_episode(1)
    assert mind.working is recalled and mind.working_held
    assert_selected(mind, 1, "recalled")
    assert len(mind.memory) == 2 and byte_equal(clock, mind.context.state()["vector"])
    for invalid in (-1, True, 2):
        with pytest.raises(ValueError, match="outside retained memory"):
            mind.recall_episode(invalid)
        assert mind.working is recalled and mind.working_held
    mind.release()
    assert mind.working is recalled and not mind.working_held
    assert mind.perceive_state(basis(mind, 3)) == 2
    assert_selected(mind, 2, "observed")


@pytest.mark.parametrize("indexed", [False, True])
def test_working_checkpoint_and_continued_intake(tmp_path, indexed):
    mind = life()
    mind.perceive_state(basis(mind, 8))
    mind.tick(12)
    mind.perceive_state(basis(mind, 9))
    if indexed:
        mind.memory.read_view()
    mind.recall_episode(0)
    mind.hold()
    expected = content_digest(mind.working_state())
    times = mind.memory.times
    clock = mind.context.state()["vector"]
    path = snapshot.save(mind, tmp_path)
    loaded = snapshot.load(tmp_path)
    assert loaded.working_held and loaded.working is not mind.working
    assert content_digest(loaded.working_state()) == expected
    assert_selected(loaded, 0, "recalled")
    assert byte_equal(loaded.memory.times, times)
    assert byte_equal(loaded.context.state()["vector"], clock)
    assert (loaded.memory._flat is None) == indexed
    manifest = json.loads((path / "manifest.json").read_text())
    assert (
        manifest["working_sha256"] == hashlib.sha256((path / "working.pt").read_bytes()).hexdigest()
    )
    kept = loaded.working
    for current in (loaded, mind):
        assert current.perceive_state(basis(current, 10)) == 2
        assert current.working_held
        assert content_digest(current.working_state()) == expected
        current.release()
        assert current.perceive_state(basis(current, 11)) == 3
        assert_selected(current, 3, "observed")
    assert loaded.working is not kept
    assert content_digest(loaded.working_state()) == content_digest(mind.working_state())
    assert byte_equal(loaded.memory.wholes, mind.memory.wholes)
    assert byte_equal(loaded.memory.times, mind.memory.times)


def test_empty_working_checkpoint(tmp_path):
    mind = life()
    snapshot.save(mind, tmp_path)
    loaded = snapshot.load(tmp_path)
    assert loaded.working is None and not loaded.working_held


def test_selecting_on_existing_indexed_history_keeps_replay_bank_unexpanded():
    first = life()
    first.perceive_state(basis(first, 4))
    first.perceive_state(basis(first, 5))
    first.memory.read_view()
    # A newly attached replay starts without any derived rows.
    mind = Mind.from_memory(first.memory)
    assert len(mind.episodes._bank) == 0
    recalled = mind.recall_episode(0)
    assert len(mind.episodes._bank) == 0
    assert byte_equal(recalled.content, mind.memory.projection_at(0))
    mind.perceive_state(basis(mind, 6))
    assert len(mind.episodes._bank) == 0
    assert byte_equal(mind.working.content, mind.memory.projection_at(2))


def test_failed_admission_keeps_work_and_observation_does_not_read_projection(monkeypatch):
    mind = life()
    mind.perceive_state(basis(mind, 1))
    prior = mind.working
    clock = mind.context.state()["vector"]

    def fail(*args, **kwargs):
        raise RuntimeError("injected staging failure")

    with monkeypatch.context() as patch:
        patch.setattr(mind.memory._times, "stage", fail)
        with pytest.raises(RuntimeError, match="staging failure"):
            mind.perceive_state(basis(mind, 2))
    assert mind.working is prior and len(mind.memory) == 1
    assert byte_equal(mind.context.state()["vector"], clock)
    with monkeypatch.context() as patch:
        patch.setattr(mind.memory, "_stage_replay_outputs", fail)
        with pytest.raises(RuntimeError, match="staging failure"):
            mind.perceive_state(basis(mind, 2))
    assert mind.working is prior and len(mind.memory) == 1
    assert byte_equal(mind.context.state()["vector"], clock)
    with monkeypatch.context() as patch:
        patch.setattr(Memory, "projection_at", fail)
        patch.setattr(Memory, "time_at", fail)
        assert mind.perceive_state(basis(mind, 3)) == 1
    assert_selected(mind, 1, "observed")


def test_observing_existing_group_installs_its_actual_projection_and_restarts(tmp_path):
    mind = Mind.born(Givens(seed=1, grid=1, patch=2, dim=64, time_dim=64))
    a, b = basis(mind, 0), basis(mind, 1)
    previous = mind.memory.observe([[a, b]])
    group = mind.memory.parts(previous)[0]
    row = mind.perceive_state(group)
    assert row == 1
    assert byte_equal(mind.working.content, a + b)
    assert_selected(mind, row, "observed")
    snapshot.save(mind, tmp_path)
    restored = snapshot.load(tmp_path)
    assert_selected(restored, row, "observed")
    assert byte_equal(restored.working.content, a + b)


@pytest.mark.parametrize("damage", ["content", "context", "origin", "episode", "hold", "empty"])
def test_restore_rejects_unfounded_work_without_replacing_live_selection(damage):
    mind = life()
    mind.perceive_state(basis(mind, 1))
    mind.tick(9)
    mind.perceive_state(basis(mind, 2))
    mind.hold()
    prior = mind.working
    before = content_digest(mind.working_state())
    state = mind.working_state()
    if damage in ("content", "context", "origin"):
        state["working"][damage].zero_()
    elif damage == "episode":
        state["working"]["episode"] = 0
    elif damage == "hold":
        state["held"] = 1
    else:
        state["working"] = None
    with pytest.raises(ValueError, match="working"):
        mind.restore_working(state)
    assert mind.working is prior and mind.working_held
    assert content_digest(mind.working_state()) == before


@pytest.mark.parametrize("damage", ["missing", "checksum", "rehashed_content"])
def test_corrupt_working_snapshot_falls_back(tmp_path, damage):
    mind = life()
    mind.perceive_state(basis(mind, 1))
    first = snapshot.save(mind, tmp_path)
    mind.perceive_state(basis(mind, 2))
    latest = snapshot.save(mind, tmp_path)
    working_path = latest / "working.pt"
    if damage == "missing":
        working_path.unlink()
        loaded, name = snapshot.load_named(tmp_path)
    elif damage == "checksum":
        working_path.write_bytes(b"corrupt")
        with pytest.warns(UserWarning, match="working snapshot checksum"):
            loaded, name = snapshot.load_named(tmp_path)
    else:
        content = torch.load(working_path, weights_only=True)
        content["working"]["content"].zero_()
        torch.save(content, working_path)
        manifest_path = latest / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["working_sha256"] = hashlib.sha256(working_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        with pytest.warns(UserWarning, match="working content differs"):
            loaded, name = snapshot.load_named(tmp_path)
    assert name == first.name
    assert len(loaded.memory) == 1
    assert_selected(loaded, 0, "observed")
