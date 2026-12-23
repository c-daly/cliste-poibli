"""One replay projection, actual evidence membership and atomic occurrence admission."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from cliste.core import Memory
from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.rows import Rows
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import StateStorage, VectorMember


DIM = 64
TIME = 32


def life():
    g = Givens(dim=DIM, time_dim=TIME, seed=31, blend_scale=1.0)
    memory = Memory._with_context(Context(g))
    bank, times = memory._replay_rows(Rows(DIM), Rows(TIME))
    return memory, bank, times


def basis(index, width=DIM):
    result = torch.zeros(width, dtype=torch.complex64)
    result[index] = 1
    return result


def outputs():
    return tuple(torch.empty(width, dtype=torch.complex64) for width in (DIM, TIME))


def test_single_replay_admission_preserves_projection_clock_and_members(monkeypatch):
    memory, bank, times = life()
    control, _, _ = life()
    first = basis(0)
    for observer in (memory, control):
        observer._admit_replay(first, 3)
    assert memory._flat is bank
    assert memory._represented_view() is None and memory._flat is bank

    trace = basis(1) + 1j * basis(2)
    detail = VectorMember(basis(5, width=128), "example")
    another = VectorMember(basis(3), "different-example")
    work = outputs()

    def forbid_copy(*args, **kwargs):
        pytest.fail("single replay admission copied the history as a batch")

    monkeypatch.setattr(StateStorage, "fork", forbid_copy)
    monkeypatch.setattr(Memory, "observe_many", forbid_copy)
    memory._admit_replay(
        trace, 7, evidence=[detail, another, detail], expected_start=1, replay_out=work
    )
    control._admit_replay(trace, 7)

    assert memory._times is times
    assert byte_equal(memory.time_at(1), control.time_at(1))
    assert byte_equal(memory.context.state()["vector"], control.context.state()["vector"])
    assert byte_equal(work[0], trace) and byte_equal(work[1], memory.time_at(1))
    whole = memory.whole_at(1)
    a, b, c, d = memory.members(whole)
    assert byte_equal(a, trace)
    assert isinstance(b, VectorMember) and isinstance(c, VectorMember)
    assert isinstance(d, VectorMember) and byte_equal(b.decoded(), detail.decoded())
    assert byte_equal(c.decoded(), another.decoded()) and byte_equal(b.decoded(), d.decoded())
    view = memory._represented_view()
    assert view is not None and view.watermark == 2
    assert byte_equal(view.projection_at(1), trace)
    assert byte_equal(view.lookup([detail])[0][0], whole)

    # No replay buffer is needed when the caller holds working content.
    following = basis(6)
    memory._admit_replay(following, 0, evidence=[detail], expected_start=2)
    control._admit_replay(following, 0)
    assert byte_equal(memory.time_at(2), control.time_at(2))
    assert byte_equal(memory.projection_at(2), following)
    assert view.watermark == 2 and not view.is_current(memory)
    restored = Memory.from_state(memory.state())
    assert content_digest(restored.state()) == content_digest(memory.state())


def test_replay_evidence_keeps_exact_existing_group_and_expanded_projection():
    memory, _, _ = life()
    control, _, _ = life()
    a, b = basis(0), basis(1)
    groups = []
    for observer in (memory, control):
        earlier = observer.observe([[a, b]], ticks=5)
        group = observer.parts(earlier)[0]
        groups.append(group)
        assert byte_equal(observer.projection_at(0), a + b)
    trace = groups[0]
    assert byte_equal(trace, groups[1])
    detail = VectorMember(basis(3), "detail")
    work = outputs()
    memory._admit_replay(trace, 2, evidence=[detail], expected_start=1, replay_out=work)
    control._admit_replay(trace, 2)
    retained, actual_detail, expanded = memory.members(memory.whole_at(1))
    assert byte_equal(retained, trace)
    assert isinstance(actual_detail, VectorMember)
    assert byte_equal(actual_detail.decoded(), detail.decoded())
    assert byte_equal(expanded, a + b)
    assert byte_equal(memory.parts(retained), torch.stack([a, b]))
    assert byte_equal(memory.projection_at(1), control.projection_at(1))
    assert byte_equal(memory.context.state()["vector"], control.context.state()["vector"])
    assert byte_equal(work[0], a + b) and byte_equal(work[1], memory.time_at(1))


def test_expanded_projection_equal_to_another_group_retains_literal_value():
    memory, _, _ = life()
    earlier = memory.observe([[basis(0), basis(1)]])
    other_group = memory.parts(earlier)[0]
    # Two literal halves sum to the exact identity of an earlier structural group.
    left, right = other_group.clone(), other_group.clone()
    left[DIM // 2 :] = 0
    right[: DIM // 2] = 0
    earlier = memory.observe([[left, right]])
    trace = memory.parts(earlier)[0]
    detail = VectorMember(basis(4), "detail")
    work = outputs()
    memory._admit_replay(trace, 1, evidence=[detail], replay_out=work)

    actual, _, literal = memory.members(memory.whole_at(2))
    assert byte_equal(actual, trace)
    assert isinstance(literal, VectorMember) and byte_equal(literal.decoded(), other_group)
    assert byte_equal(memory.projection_at(2), other_group)
    assert byte_equal(work[0], other_group)
    restored = Memory.from_state(memory.state())
    assert byte_equal(restored.projection_at(2), other_group)


@pytest.mark.parametrize("failure", ["output", "late_time", "invalid_member"])
def test_failed_replay_admission_preserves_flat_history_and_next_identity(monkeypatch, failure):
    memory, bank, times = life()
    control, _, _ = life()
    trace = basis(1)
    detail = VectorMember(basis(2), "detail")
    for observer in (memory, control):
        observer._admit_replay(basis(0), 1)
    before = (bank.rows.clone(), times.rows.clone(), memory.context.state()["vector"])

    def fail(*args, **kwargs):
        raise RuntimeError("forced staging failure")

    original_stage = Rows.stage

    def fail_time(column, rows, count=None):
        if column is times:
            fail()
        return original_stage(column, rows, count)

    with monkeypatch.context() as patch:
        if failure == "output":
            patch.setattr(memory, "_stage_replay_outputs", fail)
        elif failure == "late_time":
            patch.setattr(Rows, "stage", fail_time)
        evidence = [detail, []] if failure == "invalid_member" else [detail]
        with pytest.raises((RuntimeError, ValueError), match="forced staging failure|nonempty"):
            memory._admit_replay(trace, 4, evidence=evidence, replay_out=outputs())

    assert memory._flat is bank and memory._times is times
    assert memory._represented_view() is None
    assert byte_equal(bank.rows, before[0]) and byte_equal(times.rows, before[1])
    assert byte_equal(memory.context.state()["vector"], before[2])
    for observer in (memory, control):
        observer._admit_replay(trace, 4, evidence=[detail], expected_start=1)
    assert content_digest(memory.state()) == content_digest(control.state())


def test_competing_expected_start_allows_only_one_replay_writer():
    memory, _, _ = life()
    memory._admit_replay(basis(0), 1)
    ready = Barrier(2, timeout=5)

    def writer(index):
        ready.wait()
        try:
            memory._admit_replay(
                basis(index), 3, evidence=[VectorMember(basis(index), "detail")], expected_start=1
            )
        except ValueError as error:
            assert "retained memory changed" in str(error)
            return None
        return index

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(writer, [1, 2]))

    (winner,) = (result for result in results if result is not None)
    assert len(memory) == 2 and byte_equal(memory.projection_at(1), basis(winner))
    retained, detail = memory.members(memory.whole_at(1))
    assert byte_equal(retained, basis(winner))
    assert isinstance(detail, VectorMember) and byte_equal(detail.decoded(), basis(winner))
    with pytest.raises(ValueError, match="retained memory changed"):
        memory._admit_replay(basis(3), 1, expected_start=1)
    assert len(memory) == 2
