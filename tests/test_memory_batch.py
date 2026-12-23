"""Common batch admission publishes a single coherent, exactly ordered history."""

import pytest
import torch

from cliste.core import Memory, Mind
from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.rows import Rows
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes
from cliste.core.vector_storage import StateStorage, VectorMember


DIM = 64
TIME_DIM = 32


def settings(blend_scale=1.0):
    return Givens(seed=83, dim=DIM, time_dim=TIME_DIM, grid=2, patch=2, blend_scale=blend_scale)


def basis(index, width=DIM):
    result = torch.zeros(width, dtype=torch.complex64)
    result[index] = 1
    return result


def pair(blend_scale=1.0):
    return tuple(Memory._with_context(Context(settings(blend_scale))) for _ in range(2))


def assert_history(memory, expected):
    assert content_digest(memory._association_state()) == content_digest(
        expected._association_state()
    )
    assert byte_equal(memory.wholes, expected.wholes)
    assert byte_equal(memory.times, expected.times)
    assert byte_equal(memory.context.state()["vector"], expected.context.state()["vector"])


def test_batch_projection_and_time_outputs_require_separate_storage():
    memory = Memory._with_context(Context(Givens(dim=DIM, time_dim=DIM)))
    before = content_digest(memory.state())
    shared = torch.zeros(DIM, dtype=torch.complex64)
    with pytest.raises(ValueError, match="distinct storage"):
        memory.observe_many([basis(4)], last_replay_out=(shared, shared))
    assert content_digest(memory.state()) == before
    assert not shared.any()

    content = torch.empty_like(shared)
    when = torch.empty_like(shared)
    memory.observe_many([basis(4)], last_replay_out=(content, when))
    assert byte_equal(content, memory.projection_at(0))
    assert byte_equal(when, memory.time_at(0))


@pytest.mark.parametrize("return_times", [True, False])
@pytest.mark.parametrize("replay_out", [True, False])
@pytest.mark.parametrize("blend_scale", [0.0, 1.0])
def test_singleton_batch_matches_direct_admission_without_fork(
    monkeypatch, return_times, replay_out, blend_scale
):
    memory, serial = pair(blend_scale)
    p, q = basis(1), basis(2)
    previous = serial.observe(p, ticks=3)
    assert byte_equal(memory.observe(p, ticks=3), previous)
    view = memory.read_view()
    detail = VectorMember(basis(7, width=128), "detail")
    projection = VectorMember(torch.ones(DIM, dtype=torch.complex128) + 1.00000002j, "wide")

    def forbidden(*args, **kwargs):
        raise AssertionError("single encounter must use the common admission path")

    monkeypatch.setattr(StateStorage, "fork", forbidden)
    for parts, selected, duration in (
        (q, None, 0),
        (torch.stack([p, q]), None, 2),
        ([[p, q], previous], None, 3),
        ([[detail, projection], previous, q], projection, 5),
    ):
        # The caller's expected ordinal tolerates independent clock advances.
        start = len(memory)
        memory.advance(2)
        serial.advance(2)
        before = memory.state()["digest"]
        with pytest.raises(ValueError, match="changed during admission"):
            memory.observe_many([parts], projections=[selected], expected_start=start - 1)
        assert memory.state()["digest"] == before
        expected = serial.observe(parts, projection=selected, ticks=duration)
        outputs = (
            (torch.empty(DIM, dtype=torch.complex64), torch.empty(TIME_DIM, dtype=torch.complex64))
            if replay_out
            else None
        )
        result = memory.observe_many(
            [parts],
            projections=[selected],
            ticks=[duration],
            expected_start=start,
            return_times=return_times,
            last_replay_out=outputs,
        )
        if return_times:
            wholes, times = result
            assert times.shape == (1, TIME_DIM)
            assert times.dtype == torch.complex64 and times.device.type == "cpu"
            assert byte_equal(times[0], serial.time_at(start))
            times.zero_()
        else:
            wholes = result
        assert len(wholes) == 1 and byte_equal(wholes[0], expected)
        if outputs is not None:
            assert byte_equal(outputs[0], serial.projection_at(start).to(torch.complex64))
            assert byte_equal(outputs[1], serial.time_at(start))
        assert_history(memory, serial)

    assert not view.is_current(memory) and view.watermark == 1
    assert byte_equal(view.wholes, previous[None])
    assert byte_equal(view.time_at(0), serial.time_at(0))
    assert byte_equal(view.projection_at(0), p)
    assert not len(view.lookup([detail])[0])
    assert byte_equal(memory.projection_at(len(memory) - 1), projection.decoded())


@pytest.mark.parametrize("failure", ["returned_time", "retained_time"])
@pytest.mark.parametrize("replay_out", [True, False])
def test_singleton_failed_time_stage_rolls_back_and_retains_view(monkeypatch, failure, replay_out):
    memory, serial = pair()
    # Fill both capacities so an attempted row stage must replace their buffers.
    prefix = [basis(index) for index in range(DIM)]
    for life in (memory, serial):
        life.observe_many(prefix)
    view = memory.read_view()
    dense_buffer, time_buffer = memory._storage.dense.buf, memory._times.buf
    before = memory.state()["digest"]
    detail = VectorMember(basis(7, width=128), "detail")
    projection = VectorMember(torch.ones(DIM, dtype=torch.complex128) + 1.00000002j, "wide")
    parts = [[detail, projection], basis(2)]
    expected = serial.observe(parts, projection=projection, ticks=3)
    copy = torch.Tensor.copy_
    stage = Rows.stage
    staged_times = []
    outputs = (
        (torch.zeros(DIM, dtype=torch.complex64), torch.zeros(TIME_DIM, dtype=torch.complex64))
        if replay_out
        else None
    )

    def fail_copy(destination, source, *args, **kwargs):
        if destination.shape == (1, TIME_DIM):
            staged_times.append(source.clone())
            raise RuntimeError("injected returned time stage failure")
        return copy(destination, source, *args, **kwargs)

    def fail_stage(column, rows, count=None):
        length = stage(column, rows, count)
        if column.dim == TIME_DIM:
            assert column.buf is not time_buffer
            assert memory._storage.dense.buf is not dense_buffer
            staged_times.append(rows.clone())
            raise RuntimeError("injected retained time stage failure")
        return length

    with monkeypatch.context() as patch:
        if failure == "returned_time":
            patch.setattr(torch.Tensor, "copy_", fail_copy)
        else:
            patch.setattr(Rows, "stage", fail_stage)
        with pytest.raises(RuntimeError, match="time stage failure"):
            memory.observe_many(
                [parts],
                projections=[projection],
                ticks=3,
                return_times=True,
                last_replay_out=outputs,
            )
    if outputs is not None:
        assert not outputs[0].any() and not outputs[1].any()
    assert len(staged_times) == 1
    assert byte_equal(staged_times[0][0], serial.time_at(64))
    assert memory.state()["digest"] == before
    assert view.is_current(memory) and view.watermark == 64
    assert memory.read_view() is view
    assert memory._storage.dense.buf is dense_buffer and memory._times.buf is time_buffer
    assert byte_equal(memory.times, view.times)
    assert not len(memory.lookup([detail])[0])
    actual, times = memory.observe_many(
        [parts],
        projections=[projection],
        ticks=3,
        expected_start=64,
        return_times=True,
        last_replay_out=outputs,
    )
    if outputs is not None:
        assert byte_equal(outputs[0], serial.projection_at(64).to(torch.complex64))
        assert byte_equal(outputs[1], serial.time_at(64))
    assert byte_equal(actual[0], expected)
    assert byte_equal(times[0], serial.time_at(64))
    assert_history(memory, serial)
    assert not view.is_current(memory) and byte_equal(view.times, serial.times[:64])


def test_batch_matches_serial_identity_membership_projection_time_and_snapshot(tmp_path):
    memory, serial = pair()
    p, q, r, s = (basis(i) for i in (1, 2, 3, 4))
    detail = VectorMember(basis(7, width=128), "detail")
    projection = VectorMember(torch.ones(DIM, dtype=torch.complex128) + 1.00000002j, "wide")
    previous = serial.observe(p, ticks=3)
    assert byte_equal(memory.observe(p, ticks=3), previous)
    view = memory.read_view()

    first_parts = [detail, q]
    first = serial.observe(first_parts, projection=q, ticks=2)
    second_parts = [[detail, projection], first, r]
    second = serial.observe(second_parts, projection=projection, ticks=5)
    group = serial.parts(second)[0]
    third_parts = [group, previous, s]
    third = serial.observe(third_parts, projection=projection, ticks=0)

    actual = memory.observe_many(
        [first_parts, second_parts, third_parts],
        projections=[q, projection, projection],
        ticks=[2, 5, 0],
    )
    assert isinstance(actual, list) and len(actual) == 3
    assert byte_equal(torch.stack(actual), torch.stack((first, second, third)))
    assert_history(memory, serial)
    assert not view.is_current(memory) and view.watermark == 1
    assert byte_equal(view.wholes, previous[None])
    assert byte_equal(view.time_at(0), serial.times[0])
    assert not len(view.lookup([detail])[0])

    new = memory.read_view()
    assert new.member_count(group) == 2
    assert new.member_count(second) == 3
    assert byte_equal(new.members(second, start=1, stop=2)[0], first)
    (selected,) = new.members(group, start=1)
    assert isinstance(selected, VectorMember)
    assert byte_equal(selected.decoded(), projection.decoded())
    selected.value.zero_()
    assert byte_equal(new.projection(third), projection.decoded())
    assert new.members(group, start=2, stop=2) == ()
    assert byte_equal(new.time_at(2), serial.times[2])
    new.time_at(2).zero_()
    assert byte_equal(new.time_at(2), serial.times[2])

    path = tmp_path / "combined.pt"
    memory.save(path)
    restored = Memory.load(path)
    assert_history(restored, serial)
    embedded = memory.state()
    _, total_bytes = memory.storage_bytes()
    assert total_bytes == tensor_bytes(embedded["state"])
    restored_embedded = Memory.from_state(embedded)
    assert_history(restored_embedded, serial)
    embedded["state"]["times"].zero_()
    assert_history(restored_embedded, serial)
    with pytest.raises(ValueError, match="invalid independent memory checkpoint"):
        Memory.from_state(embedded)
    following = [basis(10), basis(11)]
    expected = [serial.observe(item, ticks=4) for item in following]
    for life in (memory, restored, restored_embedded):
        assert byte_equal(torch.stack(life.observe_many(following, ticks=4)), torch.stack(expected))
        assert_history(life, serial)


@pytest.mark.parametrize("failure", ["late_projection", "late_time_stage"])
def test_failed_late_batch_rolls_back_identity_clock_storage_and_existing_view(
    monkeypatch, failure
):
    memory, serial = pair()
    for life in (memory, serial):
        life.observe(basis(1), ticks=2)
    view = memory.read_view()
    before = content_digest(memory._association_state())
    clock, times = memory.context.state()["vector"], memory.times
    # Force a staged dense capacity increase before the later failure.
    first = torch.randn(80, DIM, dtype=torch.complex64, generator=torch.Generator().manual_seed(13))
    detail = VectorMember(basis(7, width=128), "detail")
    explicit = basis(2)
    second = [detail, explicit]
    stage = Rows.stage
    time_calls = []

    def fail_time(column, rows, count=None):
        if column.dim == TIME_DIM:
            time_calls.append(len(column))
            if len(time_calls) == 2:
                raise RuntimeError("injected later time stage failure")
        return stage(column, rows, count)

    with monkeypatch.context() as patch:
        if failure == "late_time_stage":
            patch.setattr(Rows, "stage", fail_time)
            with pytest.raises(RuntimeError, match="later time"):
                memory.observe_many([first, second], ticks=[3, 7], projections=[None, explicit])
            assert time_calls == [1, 2]
        else:
            with pytest.raises(ValueError, match="projection"):
                memory.observe_many([first, second], ticks=[3, 7], projections=[None, None])
    assert len(memory) == 1 and view.is_current(memory)
    assert content_digest(memory._association_state()) == before
    assert byte_equal(memory.context.state()["vector"], clock)
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.read_view().states, view.states)
    assert not len(memory.lookup([detail])[0])
    expected = [
        serial.observe(first, ticks=3),
        serial.observe(second, ticks=7, projection=explicit),
    ]
    retried = memory.observe_many([first, second], ticks=[3, 7], projections=[None, explicit])
    assert byte_equal(torch.stack(retried), torch.stack(expected))
    assert_history(memory, serial)
    assert len(view) == 1 and not view.is_current(memory)


def test_batch_preserves_flat_replay_attachment_and_failed_batch_does_not_index_history():
    memory, serial = Mind.born(settings()), Mind.born(settings())
    a, b, c = (basis(i) for i in (1, 2, 3))
    for life in (memory, serial):
        life.perceive_state(a)
        life.tick(2)
        life.perceive_state(b)
    before = content_digest(memory.episodes.state())
    assert "bank" in memory.episodes.state()
    attached_times, context = memory.episodes._times, memory.context
    staged_detail = VectorMember(basis(5, width=128), "detail")
    # A later represented constituent requires a projection. The failed batch
    # leaves both the existing flat history and its shared replay views intact.
    with pytest.raises(ValueError, match="projection"):
        memory.memory.observe_many([[staged_detail, b]], return_times=True)
    assert content_digest(memory.episodes.state()) == before
    assert memory.memory._flat is memory.episodes._bank
    with pytest.raises(ValueError, match="projection"):
        memory.memory.observe_many([c, [staged_detail, b]])
    assert content_digest(memory.episodes.state()) == before
    assert memory.memory._flat is memory.episodes._bank
    assert memory.episodes._times is attached_times and memory.context is context
    assert byte_equal(memory.memory.time_at(0), memory.episodes.times[0])
    assert memory.memory._flat is memory.episodes._bank

    expected = [serial.memory.observe(c, ticks=1), serial.memory.observe(b, ticks=3)]
    actual = memory.memory.observe_many([c, b], ticks=[1, 3])
    assert byte_equal(torch.stack(actual), torch.stack(expected))
    assert memory.episodes._times is attached_times and memory.context is context
    assert memory.episodes.size == 4
    assert byte_equal(memory.episodes.bank, serial.episodes.bank)
    assert byte_equal(memory.episodes.times, serial.episodes.times)
    assert_history(memory.memory, serial.memory)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ticks": -1},
        {"ticks": True},
        {"ticks": [1]},
        {"ticks": [1, -1]},
        {"ticks": [1, 1.5]},
        {"projections": [None]},
    ],
)
def test_invalid_batch_counts_leave_empty_history_untouched(kwargs):
    memory, serial = pair()
    empty = memory.read_view()
    with pytest.raises(ValueError):
        memory.observe_many([basis(1), basis(2)], **kwargs)
    assert empty.is_current(memory)
    assert memory.observe_many([]) == []
    assert_history(memory, serial)
    assert byte_equal(memory.observe(basis(1)), serial.observe(basis(1)))


def test_member_ranges_are_exact_bounded_and_validate_indices(monkeypatch):
    memory = Memory(dim=DIM)
    typed = [VectorMember(basis(i, width=128), "detail") for i in range(1, 6)]
    projection = basis(8)
    whole = memory.observe([projection, *typed, typed[0]], projection=projection)
    view = memory.read_view()
    storage_type = type(view._storage)
    owned = storage_type._owned_at
    copies = []

    def count(storage, slot):
        copies.append(slot)
        return owned(storage, slot)

    monkeypatch.setattr(storage_type, "_owned_at", count)
    assert view.member_count(whole) == 7 and copies == []
    records = view.members(whole, start=2, stop=4)
    assert len(copies) == len(records) == 2
    assert byte_equal(records[0].decoded(), typed[1].decoded())
    assert byte_equal(records[1].decoded(), typed[2].decoded())
    for start, stop in ((-1, 1), (2, 1), (0, 8), (True, 1), (0, 1.5)):
        with pytest.raises(ValueError):
            view.members(whole, start=start, stop=stop)
    assert len(copies) == 2
    for row in (-1, 1, 1.5, True):
        with pytest.raises(IndexError):
            view.time_at(row)
