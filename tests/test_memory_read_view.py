"""Stable prefix reads during continuing admissions and backing-row growth."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from cliste.core import Memory, Mind
from cliste.core.givens import Givens
from cliste.core.history import MemoryView
from cliste.core.packing import quantize
from cliste.core.recall import settle
from cliste.core.rows import Rows
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import PackedVector, PredictorBank, ResidualVector, VectorMember


DIM = 2048
SMALL = 64
WAIT = 10


def basis(index, *, width=DIM, dtype=torch.complex64):
    vector = torch.zeros(width, dtype=dtype)
    vector[index] = 1
    return vector


def assert_tensors(actual, expected):
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected, strict=True):
        assert byte_equal(left, right)


def root_ids(roots):
    return {content_digest(root) for root in roots}


def residual_member():
    generator = torch.Generator().manual_seed(77)
    vectors = torch.randn(3, 128, dtype=torch.complex64, generator=generator)
    roles = torch.polar(torch.ones(3, 128), torch.rand(3, 128, generator=generator))
    bank = PredictorBank(vectors, roles, torch.tensor([0, 1, 2]))
    coordinates, scales = quantize(basis(9, width=128)[None], 4)
    packed = PackedVector(coordinates[0], scales[0], 4)
    return VectorMember(ResidualVector(packed, bank, torch.tensor([2, 2, 0])), "shared", ("codec",))


def test_replay_cache_readers_serialize_and_keep_captured_content_time_prefix(monkeypatch):
    mind = Mind.born(Givens(dim=SMALL, time_dim=SMALL, grid=2, patch=2))
    first, second, third = (basis(i, width=SMALL) for i in (1, 2, 3))
    mind.memory.observe(first)
    mind.memory.observe(second, ticks=3)
    prefix = mind.memory.read_view()
    entered, release, waiting = Event(), Event(), Event()
    traced: list[tuple[int, int]] = []
    original = MemoryView._trace_rows

    def slow_trace(view, start):
        traced.append((start, len(view)))
        if start == 0:
            entered.set()
            if not release.wait(WAIT):
                raise RuntimeError("timed out waiting to resume replay reader")
        yield from original(view, start)

    monkeypatch.setattr(MemoryView, "_trace_rows", slow_trace)

    def next_read():
        waiting.set()
        return mind.episodes._trace_rows()

    with ThreadPoolExecutor(max_workers=3) as pool:
        reader = pool.submit(mind.episodes._trace_rows)
        try:
            assert entered.wait(WAIT)
            # A slow reader keeps a captured prefix, while an independent
            # writer can admit the next occurrence and another reader queues.
            writer = pool.submit(mind.memory.observe, third)
            writer.result(timeout=WAIT)
            other = pool.submit(next_read)
            assert waiting.wait(WAIT)
        finally:
            release.set()
        old_content, old_times = reader.result(timeout=WAIT)
        new_content, new_times = other.result(timeout=WAIT)
    assert traced == [(0, 2), (2, 3)]
    assert byte_equal(old_content, torch.stack((first, second)))
    assert byte_equal(old_times, prefix.times)
    assert byte_equal(new_content, torch.stack((first, second, third)))
    assert byte_equal(new_times, mind.memory.times)
    assert byte_equal(mind.episodes.bank, new_content)
    assert len(mind.episodes._bank) == len(mind.memory) == 3


def test_temporal_settle_uses_its_captured_prefix_for_current_context_prior(monkeypatch):
    mind = Mind.born(Givens(dim=SMALL, time_dim=SMALL, grid=2, patch=2))
    first, second = (basis(i, width=SMALL) for i in (1, 2))
    mind.memory.observe(first, ticks=4)
    mind.memory.observe(second, ticks=7)
    expected = settle(mind, [first[None]], [0])
    original = mind.episodes._trace_rows

    def captured_then_admitted():
        captured = original()
        # Independently append a duplicate matching cue at the same live time.
        # The prior and the similarity matrix must still address the old rows.
        mind.memory.observe(first, ticks=0)
        return captured

    monkeypatch.setattr(mind.episodes, "_trace_rows", captured_then_admitted)
    actual = settle(mind, [first[None]], [0])
    assert len(mind.memory) == 3
    assert byte_equal(actual, expected)


def test_attached_replay_adapters_keep_independent_caches_over_shared_memory(monkeypatch):
    memory = Memory(dim=SMALL)
    first, second = Mind.from_memory(memory), Mind.from_memory(memory)
    assert first.episodes._bank is memory._flat
    assert first.episodes._bank is not second.episodes._bank
    assert first.episodes._times is second.episodes._times is memory._times
    a, b = basis(1, width=SMALL), basis(2, width=SMALL)
    memory.observe(a)
    entered, release = Event(), Event()
    original = MemoryView._trace_rows

    def slow_old_prefix(view, start):
        if len(view) == 1:
            entered.set()
            if not release.wait(WAIT):
                raise RuntimeError("timed out waiting to resume first replay adapter")
        yield from original(view, start)

    monkeypatch.setattr(MemoryView, "_trace_rows", slow_old_prefix)
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(first.episodes._trace_rows)
        try:
            assert entered.wait(WAIT)
            memory.observe(b)
            later = pool.submit(second.episodes._trace_rows)
            new_content, new_times = later.result(timeout=WAIT)
        finally:
            release.set()
        old_content, old_times = earlier.result(timeout=WAIT)
    assert first.episodes._bank is not second.episodes._bank
    assert len(first.episodes._bank) == 1 and len(second.episodes._bank) == 2
    assert byte_equal(old_content, a[None])
    assert byte_equal(old_times, new_times[:1])
    assert byte_equal(new_content, torch.stack((a, b)))
    assert byte_equal(new_times, memory.times)
    assert byte_equal(first.episodes.bank, second.episodes.bank)


def test_read_view_pins_prefix_without_copying_dense_backing_rows_and_survives_growth():
    memory = Memory(seed=19)
    a, b, c, d = (basis(i) for i in (1, 2, 3, 4))
    first = memory.observe([a, b])
    second = memory.observe([a, c], ticks=2)
    third = memory.observe([[d, b], first], ticks=0)
    group = memory.parts(third)[0]
    view = memory.read_view()
    assert view.dim == memory.dim == DIM
    assert view.watermark == len(view) == 3
    assert view.is_current(memory)
    assert view.belongs_to(memory)
    other = Memory(seed=19)
    for parts in ([a, b], [a, c], [[d, b], first]):
        other.observe(parts)
    assert len(other) == len(view) and not view.is_current(other)
    assert not view.belongs_to(other)
    assert not hasattr(view, "observe")
    assert not hasattr(view, "remember")
    assert not hasattr(view, "goal")

    old_pointer = view._storage.dense_rows.untyped_storage().data_ptr()
    assert old_pointer == memory._storage.dense.rows.untyped_storage().data_ptr()
    old_states, old_roots, old_times = view.states, view.wholes, view.times
    old_scores = view.scores(a, experiences=True)
    questions = [a[None], b[None], torch.stack((d, b))]
    expected_lookup = view.lookup(questions)
    expected_nested = list(view.nested(third[None]))
    expected_follow = view.follow([first[None]], [a[None]])
    expected_batch = view.recall_many(torch.stack((a, b))[:, None], experiences=True)
    pending_iterator = view.iter_states()
    assert root_ids(expected_lookup[0]) == root_ids([first, second])
    assert root_ids(expected_lookup[1]) == root_ids([first, third])
    assert byte_equal(expected_lookup[2], third[None])
    assert byte_equal(view.parts(group), torch.stack((d, b)))
    assert byte_equal(view.whole_at(1), second)

    # A new matching occurrence still fits the original allocation. The old
    # view must retain the old row count even though its backing buffer is shared.
    fourth = memory.observe([a, d])
    assert memory._storage.dense.rows.untyped_storage().data_ptr() == old_pointer
    assert not view.is_current(memory)
    assert view.belongs_to(memory)
    assert byte_equal(view.lookup([a])[0], expected_lookup[0])

    # Grow both state and context columns. Earlier tensors remain readable
    # through the old view even after live Rows switches backing allocations.
    for i in range(70):
        memory.observe(basis(100 + i))
    assert memory._storage.dense.rows.untyped_storage().data_ptr() != old_pointer
    assert view._storage.dense_rows.untyped_storage().data_ptr() == old_pointer
    assert view.watermark == len(view) == 3
    assert byte_equal(view.states, old_states)
    assert byte_equal(view.wholes, old_roots)
    assert byte_equal(view.times, old_times)
    assert byte_equal(view.scores(a, experiences=True), old_scores)
    assert byte_equal(view.recall(a, experiences=True), expected_lookup[0])
    assert_tensors(view.lookup(questions), expected_lookup)
    assert_tensors(list(view.nested(third[None])), expected_nested)
    assert_tensors(view.follow([first[None]], [a[None]]), expected_follow)
    assert_tensors(view.recall_many(torch.stack((a, b))[:, None], experiences=True), expected_batch)
    assert_tensors(list(pending_iterator), list(old_states))
    assert byte_equal(view.projection(first), a + b)
    with pytest.raises(IndexError):
        view.whole_at(3)
    with pytest.raises(ValueError):
        view.members(fourth)
    current = memory.read_view()
    assert current.is_current(memory) and current.watermark == 74
    assert root_ids(current.lookup([a])[0]) == root_ids([first, second, fourth])
    assert byte_equal(current.wholes[: len(view)], old_roots)
    assert byte_equal(current.times[: len(view)], old_times)


@pytest.mark.parametrize("explicit_view", [True, False])
def test_slow_view_lookup_does_not_block_writer_and_batches_keep_same_prefix(
    monkeypatch, explicit_view
):
    memory = Memory(seed=12)
    cue, wrong = basis(1), basis(2)
    old = memory.observe(cue)
    memory.observe(wrong)
    view = memory.read_view()
    entered, release = Event(), Event()
    calls = []
    storage_type = type(view._storage)
    score = storage_type.scores

    def pause(storage, *args, **kwargs):
        if storage is view._storage:
            calls.append(len(view))
            if len(calls) == 1:
                entered.set()
                if not release.wait(WAIT):
                    raise RuntimeError("timed out waiting to resume reader")
        return score(storage, *args, **kwargs)

    monkeypatch.setattr(storage_type, "scores", pause)
    # Each question has one cue. This crosses the existing 256-cue batch limit.
    questions = [cue[None]] * 257
    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = pool.submit(view.lookup if explicit_view else memory.lookup, questions)
        try:
            assert entered.wait(WAIT)
            writer = pool.submit(memory.observe, cue)
            new = writer.result(timeout=WAIT)
            assert not reader.done() and len(memory) == 3
            assert not view.is_current(memory)
        finally:
            release.set()
        answers = reader.result(timeout=WAIT)
    assert len(calls) >= 2 and calls == [2] * len(calls)
    assert len(answers) == len(questions)
    assert all(byte_equal(answer, old[None]) for answer in answers)
    assert root_ids(memory.read_view().lookup([cue])[0]) == root_ids([old, new])


def test_failed_typed_admission_does_not_publish_to_existing_or_fresh_view(monkeypatch):
    memory = Memory(dim=SMALL, seed=24)
    control = Memory(dim=SMALL, seed=24)
    a, p = basis(1, width=SMALL), basis(2, width=SMALL)
    for life in (memory, control):
        life.observe(a)
    view = memory.read_view()
    item = residual_member()
    stage = Rows.stage

    def fail(column, rows, count=None):
        if column is memory._times:
            raise RuntimeError("injected late admission failure")
        return stage(column, rows, count)

    with monkeypatch.context() as patch:
        patch.setattr(Rows, "stage", fail)
        with pytest.raises(RuntimeError, match="injected late"):
            memory.observe([item, p], projection=p, ticks=7)

    # A staged but unpublished member cannot leak into a newly captured view.
    fresh = memory.read_view()
    assert view.is_current(memory) and fresh.is_current(memory)
    assert view.watermark == fresh.watermark == 1
    assert byte_equal(view.wholes, fresh.wholes)
    assert byte_equal(view.states, fresh.states)
    assert byte_equal(view.times, fresh.times)
    assert torch.isneginf(fresh.scores(item, experiences=True)).all()
    assert not len(fresh.lookup([item])[0])
    assert "predictors" not in memory._association_state()
    expected = control.observe([item, p], projection=p, ticks=7)
    assert byte_equal(memory.observe([item, p], projection=p, ticks=7), expected)
    assert byte_equal(memory.times, control.times)
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )
    assert not len(view.lookup([item])[0])
    assert byte_equal(memory.read_view().lookup([item])[0], expected[None])


def test_empty_and_lazy_flat_read_views_preserve_actual_replay_times():
    givens = Givens(seed=31, dim=SMALL, time_dim=SMALL, grid=2, patch=2)
    mind = Mind.born(givens)
    control = Mind.born(givens)
    memory = mind.memory
    empty = memory.read_view()
    assert empty.watermark == len(empty) == 0
    assert empty.is_current(memory)
    assert empty.states.shape == empty.wholes.shape == (0, SMALL)
    assert empty.times.shape == (0, SMALL)
    assert memory._flat is mind.episodes._bank
    a, b = basis(1, width=SMALL), basis(2, width=SMALL)
    assert empty.scores(a, experiences=True).shape == (1, 0)
    assert empty.recall(a).shape == (0, SMALL)
    assert empty.lookup([a])[0].shape == (0, SMALL)
    with pytest.raises(IndexError):
        empty.whole_at(0)
    for life in (mind, control):
        life.perceive_state(a)
        life.tick(4)
        life.perceive_state(b)
    assert memory._flat is mind.episodes._bank
    bank, times = mind.episodes.bank, mind.episodes.times
    clock = mind.context.state()["vector"]
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.projection_at(0), bank[0])
    assert byte_equal(memory.projection_at(1), bank[1])
    assert memory._flat is mind.episodes._bank
    assert "bank" in mind.episodes.state() and "associations" not in mind.episodes.state()
    flat_digest = content_digest(mind.episodes.state())
    assert memory.follow([], []) == []
    with pytest.raises(ValueError, match="minimum"):
        memory.follow([], [], minimum=2)
    with pytest.raises(ValueError, match="width"):
        memory.follow([torch.ones(1, SMALL - 1, dtype=torch.complex64)], [a[None]])
    with pytest.raises((RuntimeError, ValueError)):
        memory.lookup([a], device="bogus")
    assert memory._flat is mind.episodes._bank
    assert content_digest(mind.episodes.state()) == flat_digest
    view = memory.read_view()
    assert view.watermark == 2 and view.is_current(memory)
    assert not empty.is_current(memory)
    assert empty.states.shape == (0, SMALL)
    assert not len(empty.lookup([a])[0])
    assert byte_equal(view.wholes, control.memory.wholes)
    assert byte_equal(view.times, times)
    assert byte_equal(mind.context.state()["vector"], clock)
    for i in range(2):
        assert byte_equal(view.parts(view.whole_at(i)), bank[i : i + 1])
        assert byte_equal(view.projection_at(i), bank[i])
    mind.perceive_state(a)
    control.perceive_state(a)
    assert byte_equal(memory.wholes, control.memory.wholes)
    assert byte_equal(view.times, times)
    assert view.watermark == 2 and memory.read_view().watermark == 3


def test_selected_projection_reads_only_its_occurrence_without_capturing_history(monkeypatch):
    memory = Memory(dim=SMALL)
    a, b, c = (basis(i, width=SMALL) for i in (1, 2, 3))
    memory.observe([[a, b], c])
    represented = VectorMember(basis(5, width=SMALL, dtype=torch.complex128), "detail")
    whole = memory.observe([a, represented], projection=represented)
    view = memory.read_view()
    expected = view.projection(whole)
    expected_first = view.projection(view.whole_at(0))
    memory.observe(b)

    def forbidden():
        raise AssertionError("one retained projection must not capture the entire history")

    monkeypatch.setattr(memory, "read_view", forbidden)
    assert byte_equal(memory.projection_at(0), expected_first)
    assert byte_equal(memory.projection_at(1), expected)
    memory.projection_at(1).zero_()
    assert byte_equal(view.projection_at(1), expected)
    assert byte_equal(memory.projection_at(1), expected)
    assert byte_equal(memory.projection_at(2), b)
    with pytest.raises(IndexError):
        view.projection_at(2)
    with pytest.raises(IndexError):
        memory.projection_at(-1)


def test_represented_nested_view_owns_readbacks_and_retains_predictor_prefix():
    memory = Memory(dim=SMALL, seed=63)
    residual = residual_member()
    raw = VectorMember(basis(113, width=128, dtype=torch.complex128), "exact", ("codec",))
    p, q, r = (basis(i, width=SMALL) for i in (1, 2, 3))
    first = memory.observe([[residual, raw, p], q], projection=p)
    group = memory.parts(first)[0]
    view = memory.read_view()
    old_root, old_time = view.wholes, view.times
    old_score = view.scores(residual)
    old_states = [
        content_digest(state.state() if isinstance(state, VectorMember) else state)
        for state in view.iter_states()
    ]
    a, b, c = view.members(group)
    assert content_digest(a.state()) == content_digest(residual.state())
    assert content_digest(b.state()) == content_digest(raw.state())
    assert byte_equal(c, p)
    assert byte_equal(view.projection(first), p)
    with pytest.raises(ValueError):
        _ = view.states
    with pytest.raises(ValueError):
        view.parts(group)

    # All public readback values are independent of retained storage, including
    # the shared immutable predictor's public source rows and roles.
    a.value.residual.coordinates.zero_()
    a.value.references.zero_()
    a.value.predictor.vectors.zero_()
    a.value.predictor.roles.zero_()
    b.value.zero_()
    c.zero_()
    view.wholes.zero_()
    view.times.zero_()
    view.parts(first).zero_()
    view.projection(first).zero_()
    recalled = view.recall_members(residual, minimum=0.99)
    assert len(recalled) == 1
    recalled[0].value.residual.scale.zero_()
    assert byte_equal(view.wholes, old_root)
    assert byte_equal(view.times, old_time)
    assert byte_equal(view.scores(residual), old_score)
    assert [
        content_digest(state.state() if isinstance(state, VectorMember) else state)
        for state in view.iter_states()
    ] == old_states

    new_rep = VectorMember(basis(7, width=128), "new representation")
    second = memory.observe([group, new_rep, r], projection=p, ticks=3)
    assert not view.is_current(memory)
    assert torch.isneginf(view.scores(new_rep)).all()
    assert not len(view.lookup([new_rep])[0])
    assert byte_equal(view.lookup([residual])[0], first[None])
    assert byte_equal(view.scores(residual), old_score)
    current = memory.read_view()
    assert root_ids(current.lookup([residual])[0]) == root_ids([first, second])
    assert byte_equal(current.lookup([new_rep])[0], second[None])
    assert byte_equal(current.parts(first), memory.parts(first))


def test_two_writers_serialize_identity_clock_and_membership_publication(monkeypatch):
    memory = Memory(dim=SMALL, seed=86)
    control = Memory(dim=SMALL, seed=86)
    first, second = basis(1, width=SMALL), basis(2, width=SMALL)
    first_stage, second_started, second_stage, release = Event(), Event(), Event(), Event()
    stage = Rows.stage
    stage_calls = []

    def pause(column, rows, count=None):
        if column is memory._times:
            stage_calls.append(len(column))
            if len(stage_calls) == 1:
                first_stage.set()
                if not release.wait(WAIT):
                    raise RuntimeError("timed out waiting to finish first writer")
            else:
                second_stage.set()
        return stage(column, rows, count)

    def write_second():
        second_started.set()
        return memory.observe(second, ticks=7)

    monkeypatch.setattr(Rows, "stage", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(memory.observe, first, ticks=3)
        try:
            assert first_stage.wait(WAIT)
            later = pool.submit(write_second)
            assert second_started.wait(WAIT)
            # The second writer has started, but cannot stage before the first
            # writer publishes its identity, membership, and clock row.
            assert not second_stage.wait(0.5)
        finally:
            release.set()
        result_first = earlier.result(timeout=WAIT)
        result_second = later.result(timeout=WAIT)
    expected_first = control.observe(first, ticks=3)
    expected_second = control.observe(second, ticks=7)
    assert stage_calls == [0, 1]
    assert byte_equal(result_first, expected_first)
    assert byte_equal(result_second, expected_second)
    view = memory.read_view()
    assert view.watermark == 2 and view.is_current(memory)
    assert byte_equal(view.wholes, control.wholes)
    assert byte_equal(view.times, control.times)
    assert byte_equal(memory.context.state()["vector"], control.context.state()["vector"])
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )


def test_fresh_view_and_checkpoint_wait_for_publication_while_old_view_reads(monkeypatch, tmp_path):
    memory = Memory(dim=SMALL, seed=95)
    a, b = basis(1, width=SMALL), basis(2, width=SMALL)
    first = memory.observe(a)
    old = memory.read_view()
    staged, capture_started, checkpoint_started, release = Event(), Event(), Event(), Event()
    stage = Rows.stage
    checkpoint = tmp_path / "captured.pt"

    def pause(column, rows, count=None):
        if column is memory._times:
            staged.set()
            if not release.wait(WAIT):
                raise RuntimeError("timed out waiting to publish staged admission")
        return stage(column, rows, count)

    def capture():
        capture_started.set()
        return memory.read_view()

    def save():
        checkpoint_started.set()
        memory.save(checkpoint)

    monkeypatch.setattr(Rows, "stage", pause)
    with ThreadPoolExecutor(max_workers=3) as pool:
        writer = pool.submit(memory.observe, b, ticks=7)
        try:
            assert staged.wait(WAIT)
            fresh = pool.submit(capture)
            saved = pool.submit(save)
            assert capture_started.wait(WAIT) and checkpoint_started.wait(WAIT)
            assert byte_equal(old.lookup([a])[0], first[None])
            assert not len(old.lookup([b])[0])
            assert not fresh.done() and not saved.done()
        finally:
            release.set()
        second = writer.result(timeout=WAIT)
        view = fresh.result(timeout=WAIT)
        saved.result(timeout=WAIT)
    restored = Memory.load(checkpoint)
    assert byte_equal(view.wholes, torch.stack((first, second)))
    assert byte_equal(view.wholes, restored.wholes)
    assert byte_equal(view.times, restored.times)
    assert byte_equal(view.parts(second), b[None])
    assert not old.is_current(memory)


def test_restored_membership_metadata_is_owned_independently_of_caller():
    memory = Memory(dim=SMALL, seed=12)
    a, b = basis(1, width=SMALL), basis(2, width=SMALL)
    represented = VectorMember(basis(3, width=SMALL), "independent")
    whole = memory.observe([a, represented, b], projection=a)
    state = memory._association_state()
    state["times"] = memory.times
    restored = Memory(dim=SMALL, seed=12)
    restored._restore(state)
    # The source mapping must not become a mutable alias into the live owner.
    state["links"].clear()
    state["projections"].clear()
    view = restored.read_view()
    assert byte_equal(view.projection(whole), a)
    assert byte_equal(view.lookup([represented])[0], whole[None])
    assert byte_equal(view.members(whole)[0], a)


def test_concurrent_clock_advance_serializes_with_admission(monkeypatch):
    memory = Memory(dim=SMALL, seed=82)
    control = Memory(dim=SMALL, seed=82)
    a = basis(1, width=SMALL)
    staged, advancing, release = Event(), Event(), Event()
    stage = Rows.stage

    def pause(column, rows, count=None):
        if column is memory._times:
            staged.set()
            if not release.wait(WAIT):
                raise RuntimeError("timed out waiting for admission publication")
        return stage(column, rows, count)

    def advance():
        advancing.set()
        memory.advance(5)

    monkeypatch.setattr(Rows, "stage", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(memory.observe, a, ticks=3)
        try:
            assert staged.wait(WAIT)
            later = pool.submit(advance)
            assert advancing.wait(WAIT)
            assert not later.done()
        finally:
            release.set()
        whole = writer.result(timeout=WAIT)
        later.result(timeout=WAIT)
    expected = control.observe(a, ticks=3)
    control.advance(5)
    assert byte_equal(whole, expected)
    assert byte_equal(memory.times, control.times)
    assert byte_equal(memory.context.state()["vector"], control.context.state()["vector"])
    view = memory.read_view()
    memory.advance(4)
    assert view.is_current(memory)
    assert byte_equal(view.times, memory.times)
