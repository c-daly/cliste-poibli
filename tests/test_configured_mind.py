"""The common Mind admits configured representations through its actual Memory."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind, PreparedAdmission
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import StateStorage, VectorMember


class PerceptionProbe:
    """A narrow representation boundary with staged component state."""

    default_ticks = 2

    def __init__(self, mind):
        self.mind = mind
        self.learned = 0
        self.holds = 0
        self.reads = []
        self.copy = None

    def ready(self):
        pass

    def prepare_batch(self, sequence, *, start, held, acquire=True, source_ids=None):
        assert start == self.mind.size
        staged = self.learned + len(sequence) if acquire else self.learned
        encounters = [value.clone() for value in sequence]

        def publish():
            self.learned = staged

        return PreparedAdmission(
            encounters,
            [None] * len(encounters),
            None if held or not encounters else encounters[-1].clone(),
            publish,
        )

    def read_working(self, row):
        self.reads.append(row)
        return self.mind.memory.projection_at(row)

    def on_hold(self):
        self.holds += 1

    def export_checkpoint(self, *, history, copy):
        self.copy = copy
        return dict(history=history, learned=self.learned)


def configured():
    mind = Mind(Givens(dim=64, time_dim=64, grid=2, patch=2))
    mind.perception = PerceptionProbe(mind)
    return mind


def vector(index):
    result = torch.zeros(64, dtype=torch.complex64)
    result[index] = 1
    return result


def test_component_cannot_be_attached_to_another_mind():
    first, second = configured(), configured()
    original = second.perception
    with pytest.raises(ValueError, match="belongs to a different Mind"):
        second.perception = first.perception
    assert second.perception is original
    second.observe(vector(0))
    assert first.size == first.perception.learned == 0
    assert second.size == second.perception.learned == 1


def test_configured_mind_owns_history_work_and_clock_without_patch_banks():
    mind = configured()
    actual_memory = mind.memory
    assert type(mind) is Mind and isinstance(actual_memory, Memory)
    assert mind.replay_learning is None and actual_memory._flat is None
    with pytest.raises(ValueError, match="ordinary replay learning"):
        _ = mind.appearances
    assert mind.observe_batch([vector(0), vector(1)]) == [0, 1]
    assert mind.memory is actual_memory and mind.size == 2
    assert mind.working_origin == "observed" and mind.working.episode == 1
    assert byte_equal(mind.working.content, actual_memory.projection_at(1))
    assert byte_equal(mind.working.context, actual_memory.time_at(1))
    assert mind.perception.learned == 2 and mind.perception.reads == []
    selected = mind.recall_episode(0)
    assert mind.perception.reads == [0] and mind.working_origin == "recalled"
    assert byte_equal(selected.content, vector(0))
    mind.hold()
    assert mind.perception.holds == 1
    assert mind.observe(vector(2)) == 2 and mind.working is selected
    mind.release()
    assert mind.observe(vector(3), acquire=False) == 3
    assert mind.perception.learned == 3
    assert mind.working.episode == 3 and not mind.working_held
    assert mind.context is actual_memory.context
    owned = mind.contexts
    owned.zero_()
    assert byte_equal(mind.time_at(3), actual_memory.time_at(3))
    state = mind.state(copy=False)
    assert mind.perception.copy is False
    assert content_digest(state["history"]) == content_digest(actual_memory.state())


def test_encoded_intake_shares_memory_clock_and_exact_linked_projection(monkeypatch):
    mind = configured()

    def forbidden(*args, **kwargs):
        raise AssertionError("single encoded intake must not fork the retained indexes")

    monkeypatch.setattr(StateStorage, "fork", forbidden)
    assert mind.admit_encoded([vector(0), [vector(1), vector(2)]], ticks=3) == 0
    first = mind.memory.whole_at(0)
    assert byte_equal(mind.working.content, mind.memory.projection_at(0))
    assert mind.perception.learned == 0

    signal = torch.ones(128, dtype=torch.complex64)
    signal[-1] = 3j
    member = VectorMember(signal, "test:signal", ("encoder",))
    assert mind.admit_encoded([member, first], projection=first, ticks=2) == 1
    second = mind.memory.whole_at(1)
    actual, link = mind.memory.members(second)
    assert isinstance(actual, VectorMember)
    assert byte_equal(actual.decoded(), signal)
    assert byte_equal(link, first) and byte_equal(mind.working.content, first)
    assert not byte_equal(first, second)
    assert byte_equal(mind.working.context, mind.memory.time_at(1))
    assert mind.memory.lookup([[member]])[0].shape == (1, mind.givens.dim)
    assert byte_equal(mind.memory.lookup([[member]])[0], second[None])

    work = mind.working
    mind.hold()
    assert mind.admit_encoded(vector(4), ticks=1) == 2
    assert mind.working is work
    mind.release()
    assert mind.admit_encoded(vector(5), ticks=2, select_working=False) == 3
    assert mind.working is work
    assert mind.perception.learned == 0
    restored = Mind.from_memory(Memory.from_state(mind.memory.state()))
    restored.restore_working(mind.working_state())
    assert byte_equal(restored.working.content, first)
    assert restored.working.episode == 1 and not restored.working_held
    assert byte_equal(restored.memory.members(second)[1], first)
    assert byte_equal(restored.context.vector, mind.context.vector)


def test_failed_encoded_admission_preserves_memory_and_working(monkeypatch):
    mind = configured()
    mind.admit_encoded(vector(0))
    before = content_digest(mind.memory.state())
    work = mind.working
    with pytest.raises(ValueError, match="life-width projection"):
        mind.admit_encoded([VectorMember(torch.ones(128, dtype=torch.complex64), "test", ())])
    assert content_digest(mind.memory.state()) == before and mind.working is work

    def fail(*args, **kwargs):
        raise RuntimeError("injected replay output failure")

    monkeypatch.setattr(Memory, "_stage_replay_outputs", fail)
    with pytest.raises(RuntimeError, match="replay output failure"):
        mind.admit_encoded(vector(1), ticks=7)
    assert content_digest(mind.memory.state()) == before and mind.working is work


def test_encoded_admission_can_guard_a_prepared_occurrence_prefix():
    mind = configured()
    mind.admit_encoded(vector(0), ticks=3)
    prefix = mind.memory.read_view()
    mind.memory.observe(vector(1), ticks=2)
    work = mind.working
    before = content_digest(mind.memory.state())
    with pytest.raises(ValueError, match="retained memory changed during admission"):
        mind.admit_encoded(vector(2), expected_start=prefix.watermark)
    assert mind.working is work
    assert content_digest(mind.memory.state()) == before
    assert mind.admit_encoded(vector(2), expected_start=mind.size) == 2


def test_configured_failed_batch_preserves_work_history_and_staged_learning():
    mind = configured()
    mind.observe(vector(0))
    work = mind.working
    before = content_digest(mind.memory.state())
    learned = mind.perception.learned
    with pytest.raises(ValueError):
        mind.observe_batch([vector(1), vector(2)[:-1]])
    assert content_digest(mind.memory.state()) == before
    assert mind.perception.learned == learned and mind.working is work
    assert mind.observe_batch([]) == []
    assert mind.working is work and mind.perception.learned == learned


def test_configured_admission_rejects_competing_retained_append(monkeypatch):
    mind, reference = configured(), configured()
    for learner in (mind, reference):
        learner.observe(vector(0))
    memory, component = mind.memory, mind.perception
    work, learned = mind.working, component.learned
    original = component.prepare_batch
    with ThreadPoolExecutor(max_workers=1) as pool:

        def prepare(*args, **kwargs):
            staged = original(*args, **kwargs)
            pool.submit(memory.observe, vector(5), ticks=4).result(timeout=10)
            return staged

        monkeypatch.setattr(component, "prepare_batch", prepare)
        with pytest.raises(ValueError, match="retained memory changed during admission"):
            mind.observe_batch([vector(1), vector(2)])

    reference.memory.observe(vector(5), ticks=4)
    assert mind.memory is memory and mind.size == 2
    assert content_digest(memory.state()) == content_digest(reference.memory.state())
    assert mind.working is work and component.learned == learned

    monkeypatch.setattr(component, "prepare_batch", original)
    assert mind.observe_batch([vector(1), vector(2)]) == [2, 3]
    assert reference.observe_batch([vector(1), vector(2)]) == [2, 3]
    assert content_digest(memory.state()) == content_digest(reference.memory.state())
    assert mind.working.episode == 3
    assert byte_equal(mind.working.content, memory.projection_at(3))
    assert byte_equal(mind.working.context, memory.time_at(3))
    assert component.learned == learned + 2


def test_configured_admission_uses_latest_clock_after_competing_advance(monkeypatch):
    mind, reference = configured(), configured()
    component = mind.perception
    original = component.prepare_batch
    with ThreadPoolExecutor(max_workers=1) as pool:

        def prepare(*args, **kwargs):
            staged = original(*args, **kwargs)
            pool.submit(mind.memory.advance, 7).result(timeout=10)
            return staged

        monkeypatch.setattr(component, "prepare_batch", prepare)
        assert mind.observe(vector(3)) == 0

    reference.advance(7)
    assert reference.observe(vector(3)) == 0
    assert content_digest(mind.memory.state()) == content_digest(reference.memory.state())
    assert byte_equal(mind.working.context, mind.time_at(0))
    assert component.learned == 1


def test_configured_temporal_selection_and_replay_use_same_owner():
    mind = configured()
    assert mind.temporal_neighbor()["status"] == "missing_working"
    mind.observe_batch([vector(0), vector(1), vector(2)])
    mind.recall_episode(0)
    mind.hold()
    report = mind.replay(2, horizon_ticks=6)
    assert report["steps_completed"] == 2 and report["final_episode"] == 2
    assert mind.working_origin == "recalled" and mind.working_held
    assert byte_equal(mind.working.content, vector(2))
    assert mind.size == 3 and mind.perception.learned == 3
