"""Pieces-only and optional arrangement alignment preserve retained state."""

import pytest
import torch

from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.recurrence_alignment import (
    associate_pieces_aligned,
    associate_recurrence_aligned,
)
from test_native_recurrence import bounded_threads, codec, equal, image, mind  # noqa: F401
from test_visual_acquisition_alignment import without_timings

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def fail_if_called(*args, **kwargs):
    raise AssertionError("pieces-only alignment must not construct or match arrangements")


def test_full_search_matches_optional_arrangement_query_without_running_arrangements(
    codec, monkeypatch
):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    # Duplicate memories exercise stable ranking ties as well as distinct content.
    value.observe_batch([pixels, pixels, image(2, height=64, width=64)])
    value.hold()
    before = value.state()
    ordinary_before = value.perception.associate_recurrence(pixels)
    full = associate_recurrence_aligned(value, pixels, limit=2, arrangements=True, diagnostics=True)
    updates = []
    with monkeypatch.context() as patch:
        patch.setattr("cliste.life.visual.recurrence.compose_arrangements", fail_if_called)
        patch.setattr(value.perception.recurrence.arrangements, "match", fail_if_called)
        native = associate_pieces_aligned(
            value, pixels, limit=2, progress=updates.append, diagnostics=True
        )
    for mode in ("matched", "search"):
        equal(full[mode]["pieces"], native[mode]["pieces"])
    assert len(native["phase_results"]) == native["query"]["phases"] == 64
    for expected, actual in zip(full["phase_results"], native["phase_results"]):
        equal(expected["pieces"], actual["pieces"])
        assert expected["sampling_offset"] == actual["sampling_offset"]
        assert len(actual["pieces"]["scores"]) == value.size
    assert [entry["completed_phases"] for entry in updates] == list(range(65))
    assert all(entry["total_phases"] == 64 for entry in updates)
    assert all(
        left["elapsed_seconds"] <= right["elapsed_seconds"]
        for left, right in zip(updates, updates[1:])
    )
    assert native["timing"]["total_seconds"] >= updates[-1]["elapsed_seconds"]
    equal(before, value.state())
    equal(ordinary_before, value.perception.associate_recurrence(pixels))
    # The result owns its evidence; editing it cannot rewrite memory or a later result.
    native["search"]["pieces"]["scores"][0]["evidence"].clear()
    equal(before, value.state())


def test_partial_non_square_query_matches_optional_arrangement_query_and_ignores_hidden_values(
    codec,
):
    value = mind(codec, min_support=1)
    pixels = image(height=73, width=97)
    value.observe_batch([pixels, image(2, height=73, width=97)])
    visible = torch.ones(pixels.shape[1:], dtype=torch.bool)
    visible[:, 65:] = False
    visible[20:25, 30:40] = False
    phases = ((0, 0), (-4, 3), (2, -3), (3, 3))
    expected = associate_recurrence_aligned(
        value, pixels, visible, phases=phases, arrangements=True, diagnostics=True, limit=None
    )
    first = associate_pieces_aligned(
        value, pixels, visible, phases=phases, diagnostics=True, limit=None
    )
    for mode in ("matched", "search"):
        equal(expected[mode]["pieces"], first[mode]["pieces"])
    changed = pixels.clone()
    changed[:, ~visible] = image(99, height=73, width=97)[:, ~visible]
    second = associate_pieces_aligned(
        value, changed, visible, phases=phases, diagnostics=True, limit=None
    )
    equal(without_timings(first), without_timings(second))


def test_support_override_does_not_change_learning_configuration(codec):
    value = mind(codec, min_support=2)
    pixels = image(height=64, width=64)
    value.observe(pixels)
    before = value.state()
    common = dict(phases=((0, 0), (1, 1)))
    original = associate_pieces_aligned(value, pixels, **common)
    permissive = associate_pieces_aligned(value, pixels, min_support=1, **common)
    assert original["query"]["min_support"] == 2
    assert permissive["query"]["min_support"] == 1
    assert original["search"]["pieces"]["status"] == "insufficient_support"
    assert permissive["search"]["pieces"]["status"] == "matched"
    assert permissive["search"]["pieces"]["scores"][0]["score"] > 0
    assert "phase_results" not in permissive
    assert value.perception.recurrence.config.min_support == 2
    equal(before, value.state())
    equal(
        without_timings(original),
        without_timings(associate_pieces_aligned(value, pixels, **common)),
    )


def test_unavailable_input_has_no_matches_or_candidate_confidence(codec, monkeypatch):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    value.observe_batch([pixels, pixels])
    monkeypatch.setattr(value.perception.bank, "match", fail_if_called)
    result = associate_pieces_aligned(
        value, pixels, torch.zeros_like(pixels), phases=((0, 0), (1, 1))
    )
    assert result["query"]["eligible_cells"] == 0
    for mode in ("matched", "search"):
        group = result[mode]["pieces"]
        assert group["status"] == "insufficient_support"
        assert [row["episode"] for row in group["scores"]] == [0, 1]
        assert all(row["score"] == 0 and not row["evidence"] for row in group["scores"])


def test_progress_failure_does_not_modify_memory(codec):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    value.observe(pixels)
    before = value.state()

    def interrupted(update):
        if update["completed_phases"] == 1:
            raise RuntimeError("caller stopped waiting")

    with pytest.raises(RuntimeError, match="caller stopped waiting"):
        associate_pieces_aligned(value, pixels, progress=interrupted)
    equal(before, value.state())


@pytest.mark.parametrize(
    "options",
    [
        {"min_support": 0},
        {"min_support": True},
        {"limit": 0},
        {"limit": True},
        {"phases": ()},
        {"phases": ((1, 1),)},
        {"phases": ((0, 0), (0, 0))},
        {"phases": ((0, 0), (4, 0))},
        {"progress": 1},
        {"diagnostics": 1},
    ],
)
def test_invalid_options_fail_before_encoding(codec, options, monkeypatch):
    value = mind(codec)
    monkeypatch.setattr(value.perception.codec, "regions", fail_if_called)
    with pytest.raises(ValueError):
        associate_pieces_aligned(value, image(), **options)


@pytest.mark.parametrize(
    "visibility",
    [torch.ones((2, 3), dtype=torch.bool), torch.full((73, 97), 2, dtype=torch.uint8)],
)
def test_invalid_visibility_is_a_value_error(codec, visibility):
    with pytest.raises(ValueError):
        associate_pieces_aligned(mind(codec), image(), visibility)


def test_disabled_recurrence_is_explicit(codec):
    with pytest.raises(ValueError, match="not enabled"):
        associate_pieces_aligned(create_visual_mind(codec), image())


def test_empty_enabled_memory_is_a_valid_unresolved_query(codec):
    result = associate_pieces_aligned(mind(codec), image(), phases=((0, 0), (1, 1)))
    assert result["query"]["candidate_episodes"] == 0
    assert result["search"]["pieces"] == dict(status="insufficient_support", scores=[])


def test_arrangement_diagnostics_use_common_history_ordinals(codec):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    value.memory.observe(ordinary)
    value.observe(pixels)
    value.memory.observe(ordinary)
    value.observe(pixels)
    result = associate_recurrence_aligned(
        value,
        pixels,
        phases=((0, 0), (1, 1)),
        diagnostics=True,
        arrangements=True,
    )
    assert result["query"]["candidate_episodes"] == 2
    for mode in ("pieces", "arrangements"):
        assert {row["episode"] for row in result["search"][mode]["scores"]} == {1, 3}
        for phase in result["phase_results"]:
            scores = phase[mode]["scores"]
            assert len(scores) == 4 and scores[0] is None and scores[2] is None
            assert scores[1] is not None and scores[3] is not None
