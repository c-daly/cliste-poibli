"""Exact sharing preserves the position, scale and time of each sensor occurrence."""

from collections import namedtuple

import pytest
import torch

from cliste import regions
from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.tensors import content_digest
from cliste.core.packing import dequantize, quantize


def record(values, t):
    packed, scales = quantize(values, 8)
    return dict(overview=values.sum(0), stamps=[t], layout=None, packed=packed, scales=scales)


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
    v = torch.ones(128, dtype=torch.complex64)
    mind.perceive_state(v)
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
    mind.perceive_state(1j * v)
    observe(mind, "contact", 20, second)
    assert mind.episodes.detailed_count == 2
    before = content_digest(mind.episodes.regions)
    saved = snapshot.save(mind, tmp_path)
    assert content_digest(mind.episodes.regions) == before
    state = torch.load(saved / "episodes.pt", weights_only=True)
    block = state["regions"]
    assert len(block["packed_regions"]) == 2
    assert len(block["episodes"]) == len(state["bank"]) == 4
    left = block["episodes"][1]["parts"]["pressure"]
    right = block["episodes"][3]["parts"]["contact"]
    assert torch.equal(left["packed"][:7], right["packed"][:7])
    assert left["scales"][0] != right["scales"][0]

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
    assert (
        len(torch.load(saved / "episodes.pt", weights_only=True)["regions"]["packed_regions"]) == 2
    )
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
    from cliste.core import episodes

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

    def failed_copy(value):
        raise RuntimeError("injected copy failure")

    with monkeypatch.context() as patch:
        patch.setattr(episodes, "copy_state", failed_copy)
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
