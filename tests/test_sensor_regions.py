"""Exact sharing preserves the position, scale and time of each sensor occurrence."""

from collections import namedtuple

import pytest
import torch

from cliste import regions
from cliste.core import Memory, snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.packing import dequantize, quantize
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import PackedVector, VectorMember


def record(values, t):
    packed, scales = quantize(values, 8)
    return dict(overview=values.sum(0), stamps=[t], layout=None, packed=packed, scales=scales)


def packed_region_slots(associations, row, part):
    """Resolve the matching actual packed payloads through the occurrence's links."""
    members = associations["links"][associations["occurrences"][row]]
    slots = [
        slot
        for slot in members
        if slot in associations["typed"]
        and associations["typed"][slot]["representation"] == regions.SENSOR_REGION_REPRESENTATION
    ]
    assert len(slots) == len(part["packed"])
    for slot, coordinates, scale in zip(slots, part["packed"], part["scales"], strict=True):
        value = associations["typed"][slot]["value"]
        assert value["bits"] == 8
        assert torch.equal(value["coordinates"], coordinates)
        assert torch.equal(value["scale"], scale)
    return slots


def test_one_index_preserves_distinct_occurrences_and_local_queries(tmp_path):
    base = torch.ones(512, dtype=torch.complex64)
    first = torch.stack([base] * 8)
    second = first * 2
    second[3] *= 1j
    episodes = [
        dict(end=10, parts=dict(imu=record(first, 9))),
        dict(end=20, parts=dict(imu=record(second, 19), audio=record(first, 18))),
    ]
    before = content_digest(episodes)
    shared = regions.snapshot(episodes)
    assert len(shared["packed_regions"]) == 2
    assert content_digest(episodes) == before
    path = tmp_path / "state.pt"
    torch.save(shared, path)
    loaded = regions.load(path, 512)
    assert content_digest(loaded) == before
    assert "audio" not in loaded[0]["parts"]
    row = loaded[1]["parts"]["imu"]
    assert torch.equal(dequantize(row["packed"], row["scales"], 8), second)
    matches = regions.search(loaded, second[3:4])
    assert matches[1][1] == [("imu", 3)]
    assert matches[1][0][0] > matches[0][0][0]
    assert "packed_regions" not in regions.snapshot(episodes, share=False)

    handles = shared["episodes"][1]["parts"]["imu"]["packed"]
    handles[3] = 0
    torch.save(shared, path)
    with pytest.raises(ValueError, match="content changed"):
        regions.load(path, 512)
    handles[3] = -1
    torch.save(shared, path)
    with pytest.raises(ValueError, match="region handles"):
        regions.load(path, 512)


def test_sparse_occurrences_keep_dense_rows_when_handles_would_cost_more(tmp_path):
    # A silent response still has an occurrence. Absence has none.
    quiet = torch.ones(2, 64, dtype=torch.complex64)
    episodes = [dict(end=1, parts={"audio": record(quiet, 1)})]
    state = regions.snapshot(episodes)
    assert "packed_regions" not in state
    path = tmp_path / "dense.pt"
    torch.save(state, path)
    assert content_digest(regions.load(path, 64)) == content_digest(episodes)
    assert "packed_regions" not in regions.snapshot([])


def test_new_sensors_share_in_the_ordinary_snapshot_and_continue_after_restart(tmp_path):
    mind = Mind.born(Givens(grid=2, patch=2, dim=128, time_dim=64))
    control = Mind.born(mind.givens)
    v = torch.ones(128, dtype=torch.complex64)
    mind.perceive_state(v)
    control.perceive_state(v)
    original = snapshot.save(mind, tmp_path)
    assert "regions" not in torch.load(original / "episodes.pt", weights_only=True)
    mind = snapshot.load(tmp_path)

    def observe(observer, name, t, values):
        overview = values.sum(0)
        part = regions.part(overview, values, stamps=[t - 1, t], layout={"shape": (4, 4)})
        observer.perceive_state(overview, observation=dict(end=t, parts={name: part}))

    first = v.repeat(16, 1)
    second = first * 3
    second[7] *= 1j
    observe(mind, "pressure", 10, first)
    control.perceive_state(first.sum(0))
    mind.perceive_state(1j * v)
    control.perceive_state(1j * v)
    observe(mind, "contact", 20, second)
    control.perceive_state(second.sum(0))
    assert mind.episodes.detailed_count == 2
    before = content_digest(mind.episodes.regions)
    saved = snapshot.save(mind, tmp_path)
    assert content_digest(mind.episodes.regions) == before
    state = torch.load(saved / "episodes.pt", weights_only=True)
    assert "regions" not in state and "bank" not in state
    associations = state["associations"]
    assert len(associations["occurrences"]) == len(state["times"]) == 4
    left = mind.episodes.regions[1]["parts"]["pressure"]
    right = mind.episodes.regions[3]["parts"]["contact"]
    assert torch.equal(left["packed"][:7], right["packed"][:7])
    assert left["scales"][0] != right["scales"][0]
    left_slots = packed_region_slots(associations, 1, left)
    right_slots = packed_region_slots(associations, 3, right)
    assert len(set(left_slots)) == 1
    assert len(set(right_slots)) == 2
    assert set(left_slots).isdisjoint(right_slots)
    # The added evidence must not change the actual replay trace or the shared clock.
    assert torch.equal(mind.episodes.bank, control.episodes.bank)
    assert torch.equal(mind.episodes.times, control.episodes.times)
    assert torch.equal(mind.context.vector, control.context.vector)
    for row in range(len(mind.memory)):
        assert torch.equal(mind.memory.projection_at(row), control.episodes.bank[row])

    restored = snapshot.load(tmp_path)
    assert content_digest(restored.episodes.regions) == before
    assert restored.episodes.detailed_count == 2
    assert restored.episodes.regions[0] is restored.episodes.regions[2] is None
    assert torch.equal(restored.episodes.bank, mind.episodes.bank)
    assert torch.equal(restored.episodes.times, mind.episodes.times)
    results = restored.episodes.search_regions(second[7:8])
    exported = regions.search(restored.episodes.regions, second[7:8])
    for (scores, sources), (expected, names) in zip(results, exported, strict=True):
        assert torch.equal(scores, expected) and sources == names
    assert results[0][1] == [None]
    assert results[3][1] == [("contact", 7)]
    assert results[3][0] > results[1][0]

    for target in (mind, restored):
        observe(target, "another new sensor", 30, first)
    saved = snapshot.save(restored, tmp_path)
    state = torch.load(saved / "episodes.pt", weights_only=True)
    third = restored.episodes.regions[4]["parts"]["another new sensor"]
    assert packed_region_slots(state["associations"], 4, third) == left_slots
    again = snapshot.load(tmp_path)
    assert content_digest(again.episodes.state()) == content_digest(mind.episodes.state())

    # Replacing the entire block with a valid earlier one must also be detected.
    (saved / "episodes.pt").write_bytes((original / "episodes.pt").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        snapshot.load_snapshot(tmp_path, saved.name)


def test_contract_allows_arbitrary_names_preserves_zero_and_keeps_near_matches_distinct(tmp_path):
    values = torch.ones(32, 128, dtype=torch.complex64)
    values[1] = 0
    values[2, 0] = 126 / 127  # one coordinate is one quantization step darker
    part = regions.part(values.sum(0), values, stamps=[3], layout=(4, 8))
    events = [dict(end=4, parts={"unknown / 17": part})]
    path = tmp_path / "regions.pt"
    stats = regions.save(events, path)
    assert stats["indexed"] and stats["unique_rows"] == 3
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        regions.save([], path)
    assert path.read_bytes() == before
    restored = regions.load(path, 128)[0]["parts"]["unknown / 17"]
    assert content_digest(restored) == content_digest(part)
    actual = regions.vectors(restored)
    assert actual[1].count_nonzero() == 0
    assert actual[2, 0].real < actual[0, 0].real


def test_no_reuse_for_unique_rows_and_invalid_occurrences_fail_closed():
    values = torch.eye(64, dtype=torch.complex64)
    part = regions.part(values.sum(0), values, stamps=[2])
    event = dict(end=3, parts={"a": part})
    assert "packed_regions" not in regions.snapshot([event])
    with pytest.raises(ValueError, match="unordered"):
        regions.snapshot([event, event])
    with pytest.raises(ValueError, match="overview"):
        regions.part(values[0, :-1], values, stamps=[2])
    with pytest.raises(ValueError, match="timestamps"):
        regions.part(values[0], values, stamps=[])
    with pytest.raises(ValueError, match="overview"):
        regions.snapshot([event], dim=32)
    part["packed"][0, 0] = -128
    with pytest.raises(ValueError, match="reserved"):
        regions.snapshot([event])


def test_bad_observation_cannot_advance_time_or_partially_write_an_episode():
    mind = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    v = torch.ones(64, dtype=torch.complex64)
    event = dict(end=1, parts={"arbitrary": record(v.repeat(2, 1), 1)})
    mind.perceive_state(v, observation=event)
    before = content_digest((mind.context.vector, mind.episodes.state()))
    with pytest.raises(ValueError, match="unordered"):
        mind.perceive_state(v, observation=event)
    with pytest.raises(ValueError, match="overview"):
        mind.perceive_state(v, observation=dict(end=2, parts={"other": record(v[None, :-1], 2)}))
    assert content_digest((mind.context.vector, mind.episodes.state())) == before


def test_source_order_cache_tracks_independent_appends_without_capturing_each_history(monkeypatch):
    mind = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    trace = torch.ones(64, dtype=torch.complex64)

    def observation(end):
        return dict(end=end, parts={"source": record(trace[None], end)})

    mind.perceive_state(trace, observation=observation(2))
    with monkeypatch.context() as patch:

        def unexpected_view():
            raise AssertionError("sequential source admission must not capture the entire prefix")

        patch.setattr(mind.memory, "read_view", unexpected_view)
        mind.perceive_state(trace)
        mind.perceive_state(trace, observation=observation(3))

    # Independent Memory writers can admit the same encoded regional format.
    external = observation(10)
    mind.memory.observe([trace, *regions.memory_members(external, 64)], projection=trace)
    before = content_digest(mind.memory.state())
    with pytest.raises(ValueError, match="unordered"):
        mind.perceive_state(trace, observation=observation(9))
    assert content_digest(mind.memory.state()) == before
    mind.perceive_state(trace, observation=observation(11))
    assert regions.last_observation_end(mind.memory) == 11
    assert mind.episodes.detailed_count == 4

    # A foreign writer can supply an invalid chronology through the generic
    # interface. Refuse to extend that claimed sensor history as a valid one.
    mind.memory.observe([trace, *regions.memory_members(observation(8), 64)], projection=trace)
    before = content_digest(mind.memory.state())
    with pytest.raises(ValueError, match="unordered"):
        mind.perceive_state(trace, observation=observation(12))
    with pytest.raises(ValueError, match="unordered"):
        mind.episodes.state()
    assert content_digest(mind.memory.state()) == before


@pytest.mark.parametrize("query", ["read", "search"])
def test_detail_free_reader_keeps_its_prefix_if_first_region_arrives(monkeypatch, query):
    mind = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    trace = torch.ones(64, dtype=torch.complex64)
    mind.perceive_state(trace)
    event = dict(end=1, parts={"source": record(trace[None], 1)})
    capture = mind.memory._represented_view

    def append_after_capture():
        view = capture()
        assert view is None
        mind.memory.observe([trace, *regions.memory_members(event, 64)], projection=trace)
        return view

    with monkeypatch.context() as patch:
        patch.setattr(mind.memory, "_represented_view", append_after_capture)
        if query == "read":
            assert mind.episodes.regions == (None,)
        else:
            (result,) = mind.episodes.search_regions(trace[None])
            assert result[1] == [None] and torch.isneginf(result[0]).all()
    assert mind.size == 2
    assert content_digest(mind.episodes.regions[1]) == content_digest(event)


def test_old_live_separate_region_block_requires_historical_reader():
    from cliste.core.episodes import Episodes

    mind = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    v = torch.ones(64, dtype=torch.complex64)
    mind.perceive_state(v)
    event = dict(end=1, parts={"old": record(v[None], 1)})
    state = mind.episodes.state()
    state["regions"] = regions.snapshot([event])
    assert content_digest(regions.restore(state["regions"], 64)) == content_digest([event])
    with pytest.raises(ValueError, match="separate sensor detail checkpoint"):
        Episodes.from_state(64, state, time_dim=64)


@pytest.mark.parametrize("damage", ["dimensions", "dtype", "too large", "truncated", "layout"])
def test_corrupt_shared_records_are_rejected(damage):
    values = torch.ones(32, 128, dtype=torch.complex64)
    state = regions.snapshot([dict(end=1, parts={"new": record(values, 1)})])
    row = state["episodes"][0]["parts"]["new"]
    if damage == "dimensions":
        state["packed_regions"] = state["packed_regions"][:, :-1]
    elif damage == "dtype":
        row["packed"] = row["packed"].int()
    elif damage == "too large":
        row["packed"][2] = len(state["packed_regions"])
    elif damage == "truncated":
        row["packed"] = row["packed"][:-1]
    else:
        row["layout"] = (8, 4)
    with pytest.raises(ValueError, match="region bank|region handles|content changed"):
        regions.restore(state, 128)


def test_failed_sensor_admission_preserves_the_next_tick_and_safe_reload(tmp_path, monkeypatch):
    g = Givens(grid=2, patch=2, dim=64, time_dim=64)
    mind, control = Mind.born(g), Mind.born(g)
    v = torch.ones(64, dtype=torch.complex64)
    for observer in (mind, control):
        observer.perceive_state(v)
    part = record(v.repeat(4, 1), 9)
    event = dict(end=10, parts={"strip": part})
    before = content_digest((mind.context.state(), mind.episodes.state()))
    layout = namedtuple("Layout", "rows cols")
    for invalid in (
        layout(2, 2),
        {"nested": [bytearray(b"x")]},
        float("nan"),
        {(torch.tensor(1),): "mutable key"},
        {1: "row", "col": 2},
        torch.eye(2).to_sparse(),
    ):
        part["layout"] = invalid
        with pytest.raises(ValueError, match="sensor metadata"):
            mind.perceive_state(v, observation=event)
        assert content_digest((mind.context.state(), mind.episodes.state())) == before
    part["layout"] = {"rows": 2, "cols": 2}

    def failed_copy(self, *args, **kwargs):
        raise RuntimeError("injected copy failure")

    with monkeypatch.context() as patch:
        patch.setattr(Memory, "_normalize_members", failed_copy)
        with pytest.raises(RuntimeError, match="copy failure"):
            mind.perceive_state(v, observation=event)
    assert content_digest((mind.context.state(), mind.episodes.state())) == before
    for observer in (mind, control):
        observer.perceive_state(v, observation=event)
    snapshot.save(mind, tmp_path)
    restored = snapshot.load(tmp_path)
    assert torch.equal(restored.episodes.times, control.episodes.times)
    assert torch.equal(restored.context.vector, control.context.vector)
    assert content_digest(restored.episodes.state()) == content_digest(control.episodes.state())


@pytest.mark.parametrize("rows", [1, 64])
def test_observation_ownership_across_admission_snapshot_and_reload(rows):
    mind = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    v = torch.ones(64, dtype=torch.complex64)
    event = dict(end=10, parts={"test": record(v.repeat(rows, 1), 9)})
    event["parts"]["test"]["layout"] = {"channels": [1, 2], "origin": torch.arange(2)}
    digest = content_digest([event])
    mind.perceive_state(v, observation=event)
    state = regions.snapshot([event])
    assert ("packed_regions" in state) == (rows == 64)

    def mutate(e):
        part = e["parts"]["test"]
        part["stamps"][0] -= 1
        part["layout"]["channels"].clear()
        part["layout"]["origin"].zero_()
        part["overview"].zero_()
        part["packed"].zero_()
        part["scales"].zero_()

    mutate(event)
    mutate(mind.episodes.regions[0])
    assert content_digest(list(mind.episodes.regions)) == digest
    restored = regions.restore(state, 64)
    mutate(state["episodes"][0])
    assert content_digest(restored) == digest
    assert mind.episodes.search_regions(v[None])[0][1] == [("test", 0)]


@pytest.mark.parametrize("reverse_sensors", [False, True])
def test_regional_life_retains_actual_members_and_replays_ordinary_content(
    tmp_path, reverse_sensors
):
    """Use fixed synthetic cues and an overview-only control at operational width."""
    from cliste.core.sleep import sleep

    dim = 2048
    givens = Givens(seed=17, grid=2, patch=2, dim=dim)
    mind, control = Mind.born(givens), Mind.born(givens)
    traces = torch.zeros(4, dim, dtype=torch.complex64)
    traces[:, :4] = torch.eye(4, dtype=torch.complex64)
    # The independent local cues are absent from the provided ordinary traces.
    cues = torch.zeros(3, dim, dtype=torch.complex64)
    cues[:, 8:11] = torch.eye(3, dtype=torch.complex64)
    x, y, unseen = cues
    zero = torch.zeros_like(x)
    parts = [
        ("strip / α", record(torch.stack((zero, x)), 10)),
        ("contact", record(torch.stack((x, y)), 11)),
    ]
    if reverse_sensors:
        parts.reverse()
    event = dict(end=12, parts=dict(parts))
    event["parts"]["contact"]["layout"] = {
        "shape": torch.Size([1, 2]),
        "position": torch.tensor([3, -2]),
    }
    # Source stamps and layout are retained evidence. They are not inputs to recall.
    events = [
        None,
        event,
        dict(end=20, parts={"silent": record(zero[None], 20)}),
        dict(end=30, parts={"moved": record(torch.stack((-x, y)), 29)}),
    ]
    expected_digest = content_digest(events)
    expected_scores = regions.search(events, cues)

    for row, (trace, detail) in enumerate(zip(traces, events, strict=True)):
        assert mind.perceive_state(trace, observation=detail) == row
        assert control.perceive_state(trace) == row
        if row == 0:
            mind.hold()
        if row == 1:
            earlier = mind.memory.read_view()
        if row == 2:
            assert mind.working_held and mind.working.episode == 0
            assert torch.equal(mind.working.content, control.episodes.bank[0])
            mind.release()
    assert not mind.working_held and mind.working.episode == 3
    assert mind.now_tick() == control.now_tick() == len(traces)
    assert torch.equal(mind.episodes.bank, control.episodes.bank)
    assert torch.equal(mind.episodes.times, control.episodes.times)
    assert torch.equal(mind.context.vector, control.context.vector)
    assert len(earlier) == 2 and not earlier.is_current(mind.memory)
    assert content_digest(regions.read_observation(earlier, 1)) == content_digest(event)

    def check_common_memory(memory):
        view = memory.read_view()
        evidence = [regions.read_observation(view, row) for row in range(len(view))]
        assert content_digest(evidence) == expected_digest
        observed = view.members(view.whole_at(1))
        locals_ = [
            member
            for member in observed
            if isinstance(member, VectorMember)
            and member.representation == regions.SENSOR_REGION_REPRESENTATION
        ]
        assert len(locals_) == 4
        expected = torch.cat([regions.vectors(part) for part in events[1]["parts"].values()])
        assert torch.equal(torch.stack([member.decoded() for member in locals_]), expected)

        # Lookup receives a separately encoded sensory cue, never source names or an answer row.
        packed, scales = quantize(x[None], 8)
        cue = VectorMember(
            PackedVector(packed[0], scales[0], 8), regions.SENSOR_REGION_REPRESENTATION
        )
        returned = view.lookup([cue])[0]
        assert [view.occurrence_index(whole) for whole in returned] == [1]
        assert torch.equal(view.projection(returned[0]), control.episodes.bank[1])
        for (scores, sources), (expected, names) in zip(
            regions.search_memory(view, cues), expected_scores, strict=True
        ):
            assert torch.equal(scores, expected) and sources == names
        assert expected_scores[1][1][0] == (("contact", 0) if reverse_sensors else ("strip / α", 1))
        for absent_or_zero in (0, 2):
            scores, sources = expected_scores[absent_or_zero]
            assert torch.isneginf(scores).all() and sources == [None] * len(cues)
        assert evidence[0] is None
        assert not regions.vectors(evidence[2]["parts"]["silent"]).any()
        assert expected_scores[3][0][2] == 0  # unseen cue does not create positive evidence

    check_common_memory(mind.memory)
    path = tmp_path / "independent-memory.pt"
    mind.memory.save(path)
    check_common_memory(Memory.load(path))
    snapshot.save(mind, tmp_path / "mind")
    restored = snapshot.load(tmp_path / "mind")
    check_common_memory(restored.memory)
    assert torch.equal(restored.episodes.bank, control.episodes.bank)
    assert torch.equal(restored.episodes.times, control.episodes.times)

    for life in (mind, restored, control):
        life.recall_episode(3)
        result = life.replay(2, direction=-1, horizon_ticks=20)
        assert result["steps_completed"] == 2 and result["final_episode"] == 1
        assert torch.equal(life.working.content, control.episodes.bank[1])

    before = content_digest(restored.memory.state())
    report = sleep(restored, budget=4, now_tick=4, mode="uniform")
    baseline = sleep(control, budget=4, now_tick=4, mode="uniform")
    assert report.replay.recent == baseline.replay.recent == list(range(4))
    assert report.replay.reading == baseline.replay.reading
    assert report.joins_added == baseline.joins_added
    assert content_digest(restored.memory.state()) == before
    check_common_memory(restored.memory)


def test_report_preserves_attention_and_batched_scores_with_ties():
    from cliste.core import associate, recall

    m = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    cues = torch.randn(5, 64, dtype=torch.complex64, generator=torch.Generator().manual_seed(12))
    with pytest.raises(associate.NothingToRecall):
        associate.rank_cues(m, cues, beta=8192, top=2)
    for cue in [cues[0], cues[0], *cues[1:]]:
        m.perceive_state(cue)
        weights, scores = associate.rank_cues(m, cues, beta=8192, top=2)
        assert weights == associate.chain_steps(m, cues[0], 1, beta=8192, top=2)[0][1]
        assert torch.equal(scores, recall.cos(cues, m.episodes.bank))


def test_repeated_layout_keeps_one_reference_but_nested_values_are_owned(tmp_path):
    v = torch.ones(64, dtype=torch.complex64)
    shape = (16, 16)
    offsets = [2]
    events = []
    for t in (10, 20):
        a, b = record(v[None], t), record(v[None], t)
        a["layout"], b["layout"] = shape, (shape, offsets)
        events.append(dict(end=t, parts={"image": a, "other": b}))
    regions.save(events, tmp_path / "record.pt")
    first, second = regions.load(tmp_path / "record.pt", 64)
    assert first["parts"]["image"]["layout"] is second["parts"]["image"]["layout"]
    first["parts"]["other"]["layout"][1].clear()
    assert second["parts"]["other"]["layout"] == (shape, [2])
    assert offsets == [2]
