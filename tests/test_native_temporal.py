"""Temporal mechanisms, deliberately separating row handles from encounter order."""

import json

import pytest
import torch

from cliste.core.context import Context
from cliste.core import temporal
from cliste.life.visual.perception import create_visual_mind, NativeSpec
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.core.temporal import select_temporal
import native_fixtures
from native_fixtures import assert_state, picture

codec = native_fixtures.codec
execution = native_fixtures.execution


def clocks(ticks, device="cpu"):
    context = Context(NativeSpec(64), device)
    bank = torch.stack([context.ahead(tick) for tick in ticks])
    return context, bank


def select(ticks, anchor, direction, **kwargs):
    context, bank = clocks(ticks)
    return select_temporal(
        bank, bank[anchor], context, direction=direction, exclude=anchor, **kwargs
    )


@pytest.mark.parametrize("direction,expected,lag", [(-1, 1, -31), (1, 3, 97)])
def test_temporal_choice_decodes_irregular_gaps_not_row_offsets(direction, expected, lag):
    result = select([7, 22, 53, 150], 2, direction, horizon_ticks=200)
    assert result["status"] == "accepted"
    assert result["episode"] == expected
    assert result["delta_ticks"] == lag
    assert result["confirmation"] > 0.999999
    assert [r["delta_ticks"] for r in result["candidates"]] == [-46, -31, 0, 97]
    assert result["search"]["comparisons_executed"] == 4 * (401 + 65)
    json.dumps(result, allow_nan=False)


def test_relative_search_does_not_require_lifetime_horizon_or_slow_content():
    context, bank = clocks([700_003, 700_011, 700_040])
    generator = torch.Generator().manual_seed(41)
    bank[:, ~context.clock] = torch.polar(
        torch.ones_like(bank[:, ~context.clock].real),
        torch.rand(bank[:, ~context.clock].shape, generator=generator) * 6,
    )
    result = select_temporal(bank, bank[1], context, direction=1, exclude=1, horizon_ticks=30)
    assert result["episode"] == 2 and result["delta_ticks"] == 29
    # Independent double-precision real/imag clock calculation.
    relative = (
        bank[2, context.clock].to(torch.complex128)
        * bank[1, context.clock].to(torch.complex128).conj()
    )
    phase = 29 * context.base[context.clock]
    expected = torch.complex(phase.cos(), phase.sin())
    score = (relative.real * expected.real + relative.imag * expected.imag).sum()
    score /= relative.norm() * expected.norm()
    assert abs(result["confirmation"] - float(score)) < 1e-6


def test_boundaries_and_horizon_are_explicit_without_inventing_neighbours():
    assert select([5, 20], 0, -1, horizon_ticks=30)["status"] == "no_match_within_horizon"
    assert select([5, 20], 1, 1, horizon_ticks=30)["status"] == "no_match_within_horizon"
    assert select([5, 20], 0, 1, horizon_ticks=14)["status"] == "no_match_within_horizon"
    assert select([5, 20], 0, 1, horizon_ticks=15)["episode"] == 1
    assert select([5, 20], 0, 1, horizon_ticks=0)["status"] == "no_match_within_horizon"


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
def test_equal_time_nearest_encounters_are_ambiguous_in_every_row_order(order):
    times = [3, 13, 13]
    anchor = order.index(0)
    result = select([times[i] for i in order], anchor, 1, horizon_ticks=20)
    assert result["status"] == "ambiguous"
    assert result["candidate"] is None and result["episode"] is None
    assert result["delta_ticks"] == 10
    assert set(result["ambiguous_candidates"]) == {order.index(1), order.index(2)}


def test_same_time_peers_are_not_strict_next_and_zero_start_can_be_ambiguous():
    assert select([3, 3], 0, 1, horizon_ticks=20)["status"] == "no_match_within_horizon"
    context, bank = clocks([3, 3])
    result = select_temporal(
        bank, bank[0], context, direction=-1, include_zero=True, horizon_ticks=20
    )
    assert result["status"] == "ambiguous" and result["delta_ticks"] == 0


def test_ambiguous_clock_lag_is_not_silently_called_no_match():
    context, bank = clocks([0, 0])
    # Deliberately erase the distinguishing basis: every displacement now aliases.
    context.base.zero_()
    result = select_temporal(bank, bank[0], context, direction=1, exclude=0, horizon_ticks=3)
    assert result["status"] == "ambiguous"
    assert result["candidate"] is None and result["episode"] is None
    assert result["ambiguous_candidates"] == [1]
    assert result["candidates"][1]["lag_ambiguous"]


def test_budget_rejects_before_allocating_any_probe_grid(monkeypatch):
    context, bank = clocks([1, 5])

    def forbidden(*args, **kwargs):
        raise AssertionError("search grid allocated despite insufficient budget")

    monkeypatch.setattr(temporal, "fit_axis_coordinates", forbidden)
    result = select_temporal(
        bank, bank[0], context, direction=1, horizon_ticks=100, max_comparisons=1
    )
    assert result["status"] == "budget_exhausted"
    assert result["search"]["comparisons_executed"] == 0
    assert result["search"]["required_comparisons"] == 2 * (201 + 65)


def test_chunking_preserves_lags_and_selection():
    context, bank = clocks([1, 11, 27, 110, 142])
    one = select_temporal(
        bank,
        bank[2],
        context,
        direction=1,
        exclude=2,
        horizon_ticks=150,
        candidate_chunk=1,
        probe_chunk=7,
    )
    many = select_temporal(
        bank,
        bank[2],
        context,
        direction=1,
        exclude=2,
        horizon_ticks=150,
        candidate_chunk=4,
        probe_chunk=128,
    )
    assert one["episode"] == many["episode"] == 3
    assert [r["delta_ticks"] for r in one["candidates"]] == [
        r["delta_ticks"] for r in many["candidates"]
    ]
    assert all(r["confirmed"] for r in one["candidates"])


@pytest.mark.parametrize(
    "arguments",
    [
        {"direction": 0},
        {"direction": True},
        {"horizon_ticks": -1},
        {"horizon_ticks": 1.5},
        {"max_comparisons": True},
        {"candidate_chunk": 0},
        {"probe_chunk": 0},
        {"exclude": 2},
        {"include_zero": 1},
    ],
)
def test_invalid_search_contract_rejected(arguments):
    context, bank = clocks([1, 3])
    with pytest.raises(ValueError):
        select_temporal(bank, bank[0], context, **({"direction": 1} | arguments))


@pytest.fixture
def life(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    for index, interval in enumerate([7, 17, 31, 97, 13]):
        if index == 3:
            mind.advance(61)
        mind.observe(picture(64, 64, seed=index + 15), ticks=interval)
    mind.recall_episode(2)
    mind.hold()
    return mind


def without_work(state):
    return {key: value for key, value in state.items() if key != "working"}


def test_native_step_changes_only_work_and_does_not_encode_or_export(life, monkeypatch):
    before = life.state()
    original_state = life.state
    history_view = life.memory.read_view()

    def forbidden(*args, **kwargs):
        raise AssertionError("temporal use must not encode, acquire or export the whole state")

    monkeypatch.setattr(life.perception.codec, "features", forbidden)
    monkeypatch.setattr(life.perception.codec, "regions", forbidden)
    monkeypatch.setattr(life.perception.bank, "admit_ordered", forbidden)
    monkeypatch.setattr(life, "state", forbidden)
    result = life.temporal_neighbor(1, horizon_ticks=300)
    assert result["episode"] == 3 and result["delta_ticks"] == 158
    assert life.working_origin == "recalled" and life.working_held
    assert_state(without_work(before), without_work(original_state()))
    assert life.memory.read_view() is history_view


def test_failed_selections_preserve_exact_working_object(life):
    before, working = life.state(), life.working
    assert life.temporal_neighbor(1, horizon_ticks=1)["status"] == "no_match_within_horizon"
    assert life.temporal_neighbor(1, max_comparisons=0)["status"] == "budget_exhausted"
    assert life.working is working
    assert_state(life.state(), before)


def test_accepted_candidate_materialization_failure_preserves_work(life, monkeypatch):
    before, working = life.state(), life.working

    def fail(*args, **kwargs):
        raise RuntimeError("readback allocation failed")

    monkeypatch.setattr(life, "_working_at", fail)
    with pytest.raises(RuntimeError, match="allocation"):
        life.temporal_neighbor(1, horizon_ticks=300)
    assert life.working is working
    assert_state(life.state(), before)


def test_now_start_includes_latest_then_replay_steps_strictly(life):
    result = life.replay(2, -1, reference="now", horizon_ticks=300)
    assert [row["episode"] for row in result["trace"]] == [4, 3]
    assert [row["delta_ticks"] for row in result["trace"]] == [0, -13]
    life.advance(51)
    result = life.temporal_neighbor(-1, reference="now", horizon_ticks=300)
    assert result["episode"] == 4 and result["delta_ticks"] == -51


def test_replay_split_save_load_uses_work_as_durable_cursor_and_then_acquires(life, codec):
    before = life.state()
    full = restore_visual_mind(codec, before)
    split = restore_visual_mind(codec, before)
    full.replay(2, 1, horizon_ticks=300)
    split.replay(1, 1, horizon_ticks=300)
    split = restore_visual_mind(codec, split.state())
    split.replay(1, 1, horizon_ticks=300)
    assert_state(full.state(), split.state())
    assert full.working.episode == 4 and full.size == 5
    assert_state(without_work(full.state()), without_work(before))
    for mind in (full, split):
        mind.observe(picture(71, 64, seed=93), ticks=43)
    assert_state(full.state(), split.state())
    assert full.size == 6 and full.working.episode == 4


def test_replay_reports_boundary_and_exact_work_budget(life):
    result = life.replay(7, 1, horizon_ticks=300)
    assert result["steps_completed"] == 2
    assert result["stop_reason"] == "no_match_within_horizon"
    assert len(result["trace"]) == 3
    assert result["comparisons_executed"] == 3 * 5 * (601 + 65)
    json.dumps(result, allow_nan=False)


def test_row_permutation_preserves_content_sequence_and_context_swap_changes_it(life, codec):
    baseline = life.state()
    records = life.perception.history.episodes
    times = life.contexts
    reference = life.temporal_neighbor(1, horizon_ticks=300)
    expected = life.working.content.state()
    order = [4, 2, 0, 3, 1]
    shuffled = restore_visual_mind(codec, baseline)
    native_fixtures.install_visual_records(
        shuffled, [records[i] for i in order], times=times[order]
    )
    shuffled.recall_episode(order.index(2))
    result = shuffled.temporal_neighbor(1, horizon_ticks=300)
    assert result["episode"] == order.index(3)
    assert result["delta_ticks"] == reference["delta_ticks"]
    assert_state(shuffled.working.content.state(), expected)
    # A counterfactual association: no content or anchor is changed.
    changed = restore_visual_mind(codec, baseline)
    swapped = times.clone()
    swapped[[3, 4]] = swapped[[4, 3]]
    native_fixtures.install_visual_records(changed, records, times=swapped)
    changed.recall_episode(2)
    result = changed.temporal_neighbor(1, horizon_ticks=300)
    assert result["episode"] == 4
    assert result["delta_ticks"] == reference["delta_ticks"]
    assert_state(
        changed.working.content.state(),
        changed.perception.history.dense_percept_at(4).state(),
    )
    assert not torch.equal(changed.working.content.raw, life.working.content.raw)


def test_empty_missing_work_and_invalid_replay_contract(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    assert mind.temporal_neighbor()["status"] == "missing_working"
    assert mind.temporal_neighbor(-1, reference="now")["status"] == "empty"
    for kwargs in (
        {"steps": 0},
        {"steps": True},
        {"steps": 1, "reference": "file_time"},
    ):
        with pytest.raises(ValueError):
            mind.replay(**kwargs)


def test_native_ambiguity_preserves_held_work(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    mind.observe(picture(64, 64, 1), ticks=7)
    mind.observe(picture(64, 64, 2), ticks=11)
    mind.observe(picture(64, 64, 3), ticks=0)
    mind.recall_episode(0)
    mind.hold()
    before, work = mind.state(), mind.working
    result = mind.temporal_neighbor(1, horizon_ticks=30)
    assert result["status"] == "ambiguous"
    assert result["ambiguous_candidates"] == [1, 2]
    assert mind.working is work
    assert_state(mind.state(), before)


def test_malformed_temporal_vectors_rejected():
    context, bank = clocks([1, 3])
    invalid = bank.clone()
    invalid[1, 0] = complex(float("nan"), 0)
    with pytest.raises(ValueError, match="finite"):
        select_temporal(invalid, bank[0], context, direction=1)
    with pytest.raises(ValueError, match="unitary"):
        select_temporal(bank, torch.zeros_like(bank[0]), context, direction=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable in this binding")
def test_temporal_cpu_cuda_agreement():
    ticks = [8, 17, 58, 211]
    outputs = []
    for device in ("cpu", "cuda"):
        context, bank = clocks(ticks, device)
        outputs.append(
            select_temporal(bank, bank[1], context, direction=1, exclude=1, horizon_ticks=250)
        )
    assert outputs[0]["episode"] == outputs[1]["episode"] == 2
    for cpu, cuda in zip(outputs[0]["candidates"], outputs[1]["candidates"]):
        assert cpu["delta_ticks"] == cuda["delta_ticks"]
        assert cpu["confirmed"] == cuda["confirmed"]
        assert abs(cpu["confirmation"] - cuda["confirmation"]) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable in this binding")
def test_full_default_search_budget_on_synthetic_cuda_clocks():
    context, bank = clocks([200 * (i + 1) for i in range(46)], "cuda")
    result = select_temporal(bank, bank[38], context, direction=1, exclude=38)
    assert result["episode"] == 39 and result["delta_ticks"] == 200
    assert result["search"]["required_comparisons"] == 46 * (40_001 + 65)
    assert all(row["confirmed"] for row in result["candidates"])
    assert [row["delta_ticks"] for row in result["candidates"]] == [
        200 * (i - 38) for i in range(46)
    ]
