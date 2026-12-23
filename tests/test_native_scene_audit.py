"""Independent scalar geometry checks for multi-field scene recall.

These fixtures test joint spatial evidence and selection invariants. They are not
natural-image capability evidence and do not calibrate the exploratory policy.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from cliste.life.visual.recall_cache import RecallCache
from cliste.life.visual.scene import _decision, _scan_episode, aggregate_alignments, select_fields


def grid(rows, columns):
    return torch.tensor(
        [[48 * y, 48 * x] for y in range(rows) for x in range(columns)], dtype=torch.int64
    )


def scalar_joint(similarities, fields, memory):
    """Search physical-coordinate dictionaries, without tensor flatten/gather logic."""
    locations = {tuple(point): index for index, point in enumerate(memory.tolist())}
    candidates = []
    for anchor in memory.tolist():
        displacement = [anchor[k] - int(fields[0, k]) for k in range(2)]
        paired = [
            locations.get(tuple(int(point[k]) + displacement[k] for k in range(2)))
            for point in fields
        ]
        if any(index is None for index in paired):
            continue
        components = [float(similarities[f, index]) for f, index in enumerate(paired)]
        if not all(math.isfinite(value) for value in components):
            continue
        candidates.append(
            dict(
                score=sum(components) / len(components),
                translation=displacement,
                regions=paired,
                components=components,
            )
        )
    if not candidates:
        return dict(
            score=None, translation=None, regions=[], components=[], valid_alignment_count=0
        )
    best = max(candidates, key=lambda item: item["score"])
    return dict(best, valid_alignment_count=len(candidates))


@pytest.mark.parametrize("first", [0, 1, 2, 3])
def test_joint_scores_match_coordinate_reference_with_negative_deltas(first):
    fields = torch.tensor([[0, 0], [0, 96], [96, 0], [96, 96]], dtype=torch.int64)
    order = [first] + [i for i in range(4) if i != first]
    fields = fields[order]
    memory = grid(5, 6)
    generator = torch.Generator().manual_seed(73)
    similarities = torch.rand((4, len(memory)), generator=generator)[order] * 2 - 1
    expected = scalar_joint(similarities, fields, memory)
    actual = aggregate_alignments(similarities, fields, memory)
    assert actual["score"] == pytest.approx(expected["score"], abs=1e-6)
    for key in ("translation", "regions", "valid_alignment_count"):
        assert actual[key] == expected[key]
    assert actual["components"] == pytest.approx(expected["components"], abs=1e-7)


def test_separately_perfect_matches_at_wrong_spacing_cannot_make_a_perfect_scene():
    fields, memory = grid(1, 3)[[0, 2]], grid(1, 5)
    scores = torch.zeros((2, len(memory)))
    scores[0, 0], scores[1, 3] = 1, 1
    actual = aggregate_alignments(scores, fields, memory)
    assert float(scores.max(1).values.mean()) == 1
    assert actual["score"] == pytest.approx(0.5)
    assert actual["translation"] == [0, 0]
    assert actual["regions"] == [0, 2]
    assert actual["components"] == [1.0, 0.0]


def test_all_fields_are_required_and_rows_cannot_wrap_at_image_edge():
    fields = torch.tensor([[0, 96], [0, 0]], dtype=torch.int64)
    memory = grid(2, 3)
    scores = torch.zeros((2, len(memory)))
    # Invalid anchor index3 minus2 would flatten to index1, but crosses rows.
    scores[0, 3], scores[1, 1] = 1, 1
    actual = aggregate_alignments(scores, fields, memory)
    assert actual["valid_alignment_count"] == 2
    assert actual["score"] == 0
    assert actual["translation"] == [0, 0]
    assert actual["regions"] == [2, 0]
    impossible = torch.tensor([[0, 0], [0, 192]], dtype=torch.int64)
    assert aggregate_alignments(scores, impossible, memory) == scalar_joint(
        scores, impossible, memory
    )


def test_top_mean_keeps_a_weak_field_instead_of_selecting_a_convenient_alignment():
    scores = torch.zeros((2, 4))
    scores[0, 0], scores[1, 2] = 0.99, 0.1
    scores[0, 1], scores[1, 3] = 0.52, 0.52
    actual = aggregate_alignments(scores, grid(1, 3)[[0, 2]], grid(1, 4))
    assert actual["regions"] == [0, 2]
    assert min(actual["components"]) < 0.25
    assert actual["score"] > 0.52


def test_empty_and_nonfinite_regions_cannot_fabricate_an_alignment():
    fields = grid(1, 3)[[0, 2]]
    empty = aggregate_alignments(torch.empty(2, 0), fields, torch.empty(0, 2, dtype=torch.int64))
    assert empty == dict(
        score=None, translation=None, regions=[], components=[], valid_alignment_count=0
    )
    scores = torch.ones((2, 3))
    scores[1, 2] = -float("inf")
    assert aggregate_alignments(scores, fields, grid(1, 3)) == empty
    for invalid in (float("inf"), float("nan")):
        scores[1, 2] = invalid
        with pytest.raises(ValueError):
            aggregate_alignments(scores, fields, grid(1, 3))


def test_duplicate_fields_cannot_amplify_the_same_evidence():
    fields = torch.tensor([[0, 0], [0, 0]], dtype=torch.int64)
    with pytest.raises(ValueError):
        aggregate_alignments(torch.ones((2, 3)), fields, grid(1, 3))


def test_new_policy_refuses_conflicting_best_candidate_and_distinct_episode_tie():
    conflicting = dict(score=0.55, translation=[0, 0], regions=[0, 2], components=[1.0, 0.1])
    weaker = dict(score=0.52, translation=[48, 0], regions=[1, 3], components=[0.52, 0.52])
    result = _decision([conflicting, weaker], [1.0, 0.52])
    assert result["candidate"] == 0 and result["episode"] is None
    assert result["status"] == "inconsistent"
    tied = _decision([weaker, dict(weaker, translation=[96, 0])], [0.52, 0.52])
    assert tied["status"] == "ambiguous" and tied["episode"] is None
    assert tied["runner_up"] == 1 and tied["margin"] == 0


def test_global_field_preference_includes_an_episode_without_a_valid_joint_alignment():
    joint = dict(score=0.8, translation=[0, 0], regions=[0, 2], components=[1.0, 0.6])
    impossible = dict(score=None, translation=None, regions=[], components=[])
    # A shorter memory cannot hold both fields, but one of its regions explains
    # field two much better. It must still veto the apparently good mean.
    assert _decision([joint, impossible], [1.0, 0.6])["status"] == "accepted"
    result = _decision([joint, impossible], [1.0, 1.0])
    assert result["status"] == "inconsistent" and result["episode"] is None
    assert result["field_regrets"] == [0.0, 0.4]


def test_sparse_malformed_grid_is_rejected_before_a_large_allocation(monkeypatch):
    original = torch.arange

    def bounded_arange(stop, *args, **kwargs):
        assert stop <= 1000, "Malformed coordinates attempted an oversized allocation"
        return original(stop, *args, **kwargs)

    monkeypatch.setattr(torch, "arange", bounded_arange)
    memory = torch.tensor([[0, 0], [480_000_000, 0]], dtype=torch.int64)
    with pytest.raises(ValueError):
        aggregate_alignments(torch.ones((1, 2)), grid(1, 1), memory)


def test_cached_scan_handles_more_than_two_chunks_and_a_short_final_chunk():
    generator = torch.Generator().manual_seed(103)
    count, dimension = 513, 64
    record = dict(
        packed=torch.randint(
            -127, 128, (count, 2 * dimension), dtype=torch.int8, generator=generator
        ),
        scales=torch.full((count,), 0.1),
    )
    query = torch.complex(
        torch.rand((3, dimension), generator=generator),
        torch.rand((3, dimension), generator=generator),
    )
    cache = RecallCache(count * (dimension * 8 + 4))
    mind = SimpleNamespace(
        device="cpu",
        perception=SimpleNamespace(codec=SimpleNamespace(dim=dimension), _recall_cache=cache),
    )
    first = _scan_episode(mind, query, query.norm(dim=1), record, "test-owned-record")
    second = _scan_episode(mind, query, query.norm(dim=1), record, "test-owned-record")
    assert torch.equal(first, second)
    assert cache.info()["payload_bytes"] == cache.cap_bytes
    assert cache.info()["misses"] == 3 and cache.info()["hits"] == 3
    coordinates = (
        record["packed"].reshape(count, dimension, 2).float() * record["scales"][:, None, None]
    )
    raw = torch.view_as_complex(coordinates.contiguous()).to(torch.complex128)
    high_precision = query.to(torch.complex128)
    expected = (high_precision @ raw.conj().T).real / (
        high_precision.norm(dim=1)[:, None] * raw.norm(dim=1)[None]
    )
    torch.testing.assert_close(first.double(), expected, atol=1e-6, rtol=0)


def test_selection_is_hidden_pixel_independent_and_physical_fields_do_not_overlap():
    generator = torch.Generator().manual_seed(81)
    pixels = torch.randint(0, 256, (3, 241, 337), generator=generator, dtype=torch.uint8)
    visibility = torch.ones_like(pixels, dtype=torch.bool)
    visibility[:, 75:150, 70:155] = False
    original = select_fields(pixels, visibility)
    altered = select_fields(pixels.masked_fill(~visibility, 255), visibility)
    assert original == altered
    assert 2 <= original["selected_field_count"] <= 4
    assert original["unselected_eligible_field_count"] == (
        original["eligible_field_count"] - original["selected_field_count"]
    )
    for index, field in enumerate(original["fields"]):
        assert field["support"] >= 16
        y, x = field["origin"]
        assert field["window"] == [max(0, y - 8), max(0, x - 8), min(241, y + 72), min(337, x + 72)]
        for other in original["fields"][:index]:
            a, b = field["window"], other["window"]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    empty = select_fields(pixels, visibility & False)
    assert empty["selected_field_count"] == empty["eligible_field_count"] == 0
