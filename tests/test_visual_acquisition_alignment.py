"""Geometry, evidence scoring and state preservation; not visual-utility evidence."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from cliste.codecs.visual_cues import eligible_features
from cliste.codecs.representation import extract_regions
from cliste.life.visual.sampling import PHASES, image_visibility, translated_inputs
from cliste.life.visual import recurrence_alignment as alignment
from cliste.life.visual.recurrence_alignment import (
    _common_support,
    _merge_phase,
    _phases,
    associate_recurrence_aligned,
)
from test_native_recurrence import bounded_threads, codec, equal, image, mind  # noqa: F401

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811

recurrence_alignment = partial(
    associate_recurrence_aligned, limit=None, arrangements=True, diagnostics=True
)


def without_timings(value):
    if isinstance(value, dict):
        return {
            key: without_timings(item)
            for key, item in value.items()
            if key != "timing" and not key.endswith("seconds")
        }
    if isinstance(value, list):
        return [without_timings(item) for item in value]
    return value


def test_all_phases_match_existing_80_pixel_gather_exactly():
    pixels = image(height=80, width=80)
    mask = torch.ones_like(pixels, dtype=torch.bool)
    mask[:, 17:31, 25:37] = False
    fields, masks = translated_inputs(pixels, mask)
    for index, phase in enumerate(PHASES):
        actual, visible = translated_inputs(pixels, mask, (phase,))
        assert torch.equal(actual[0], fields[index])
        assert torch.equal(visible[0], masks[index])


def test_general_size_translation_no_wrap_and_hidden_pixels_are_gray():
    pixels = image(height=13, width=21)
    mask = torch.ones(pixels.shape[1:], dtype=torch.bool)
    mask[3:6, 4:9] = False
    fields, masks = translated_inputs(pixels, mask, ((3, -4),))
    shifted, visible = fields[0], masks[0]
    assert shifted.shape == pixels.shape
    assert not visible[:, -3:, :].any()
    assert not visible[:, :, :4].any()
    assert torch.equal(
        shifted[:, :10, 4:][visible[:, :10, 4:]],
        pixels[:, 3:, :17][mask[3:, :17][None].expand(3, -1, -1)],
    )
    assert (shifted[~visible] == 128).all()


def test_common_mask_shortcut_equals_per_phase_receptive_field_intersection():
    pixels = image(height=97, width=113)
    mask = torch.ones_like(pixels, dtype=torch.bool)
    mask[:, 39:46, 51:57] = False
    origins, common = _common_support(
        pixels, image_visibility(pixels, mask), PHASES, batch=4, device="cpu"
    )
    explicit = torch.ones_like(common)
    for phase in PHASES:
        _, translated = translated_inputs(pixels, mask, (phase,))
        local, _, _ = extract_regions(translated[0].to(torch.uint8), origins)
        explicit &= eligible_features(local)
    assert torch.equal(common, explicit)
    assert common.any() and not common.all()


def test_evidence_mass_does_not_reward_one_handle_for_perfect_normalized_overlap(
    codec, monkeypatch
):
    # Supply four distinct phasors to the actual acquisition path. The untrained
    # fixture encoder otherwise collapses these pictures to a single handle.
    coordinates = torch.arange(codec.dim)
    patterns = torch.polar(
        torch.ones((4, codec.dim)),
        2 * torch.pi * torch.arange(4)[:, None] * coordinates / codec.dim,
    )
    slots = patterns[torch.arange(64) % 4]
    monkeypatch.setattr(codec, "features", lambda local: slots[None].expand(len(local), -1, -1))
    value = mind(codec, min_support=2)
    pixels = image()
    value.observe_batch([pixels, pixels])
    recurrence = value.perception.recurrence
    retained = recurrence.occurrences[0]["pieces"][:, 0].unique()
    retained = retained[retained >= 0]
    handles = retained[recurrence.support["pieces"][retained] == 2][:4]
    assert len(handles) == 4
    before = value.state()
    sparse = recurrence._rank(
        "pieces",
        handles[:1],
        torch.tensor([0.99]),
        value,
        2,
        value.size,
        evidence_denominator=8,
    )
    rich = recurrence._rank(
        "pieces",
        handles[1:],
        torch.tensor([0.8] * 3),
        value,
        2,
        value.size,
        evidence_denominator=8,
    )
    assert sparse["scores"][0]["native_overlap_score"] == pytest.approx(1)
    assert rich["scores"][0]["native_overlap_score"] == pytest.approx(1)
    assert rich["scores"][0]["score"] > 2 * sparse["scores"][0]["score"]
    assert rich["evidence_mass"] / 8 == pytest.approx(rich["scores"][0]["score"])
    assert sparse["supported_handle_ids"] == handles[:1].tolist()
    assert rich["supported_handle_ids"] == handles[1:].tolist()
    equal(before, value.state())


def test_per_episode_winners_keep_one_phase_evidence_and_stable_ties():
    best = {}
    for index, scores in enumerate(([0.3, 0.6], [0.5, 0.4], [0.5, 0.2])):
        group = dict(
            scores=[
                dict(episode=episode, score=score, evidence=[{"phase": index}])
                for episode, score in enumerate(scores)
            ],
            matched_handles=2,
            evidence_mass=2.5,
            denominator=16,
        )
        _merge_phase(best, group, index, PHASES[index])
    assert best[0]["score"] == 0.5 and best[0]["phase_index"] == 1
    assert best[0]["evidence"] == [{"phase": 1}]
    assert best[1]["score"] == 0.6 and best[1]["phase_index"] == 0
    assert best[1]["evidence"] == [{"phase": 0}]


def test_real_encoder_phase_scores_are_complete_and_state_is_preserved(codec):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    value.observe_batch([pixels, image(2, height=64, width=64)])
    value.hold()
    before = value.state()
    result = recurrence_alignment(value, pixels, limit=1)
    equal(before, value.state())
    assert result["query"]["phases"] == 64
    assert len(result["phase_results"]) == 64
    for mode in ("pieces", "arrangements"):
        assert len(result["search"][mode]["scores"]) == 1
        assert len(result["matched"][mode]["scores"]) == 1
        assert all(len(phase[mode]["scores"]) == value.size for phase in result["phase_results"])
        assert all(
            len(phase[mode]["supported_handle_ids"]) == phase[mode]["matched_handles"]
            for phase in result["phase_results"]
        )
        selected = result["search"][mode]["scores"][0]
        scores = [phase[mode]["scores"][selected["episode"]] for phase in result["phase_results"]]
        assert selected["score"] == max(scores)
        assert selected["phase_index"] == scores.index(max(scores))
    assert result["timing"]["total_seconds"] > 0


def test_hidden_pixels_cannot_change_alignment_or_scores(codec):
    value = mind(codec, min_support=1)
    pixels = image(height=73, width=97)
    value.observe(pixels)
    visible = torch.ones(pixels.shape[1:], dtype=torch.bool)
    visible[:, 65:] = False
    changed = pixels.clone()
    changed[:, ~visible] = image(99, height=73, width=97)[:, ~visible]
    phases = ((0, 0), (-4, 3), (2, -3), (3, 3))
    first = recurrence_alignment(value, pixels, visible, phases=phases)
    second = recurrence_alignment(value, changed, visible, phases=phases)
    equal(without_timings(first), without_timings(second))


def test_eligible_only_matching_preserves_unfiltered_scores_and_supported_ids(codec, monkeypatch):
    value = mind(codec, min_support=1)
    pixels = image(height=97, width=113)
    value.observe_batch([pixels, image(2, height=97, width=113)])
    visible = torch.ones(pixels.shape[1:], dtype=torch.bool)
    visible[:, 81:] = False
    visible[39:46, 51:57] = False
    phases = ((0, 0), (-4, 3), (2, -3), (3, 3))
    frozen = value.state()
    optimized = recurrence_alignment(value, pixels, visible, phases=phases)

    def unfiltered(bank, features, eligible):
        # The pre-optimization operation: match every local feature before
        # OccurrenceCollector discards unsupported cells.
        handles, values = bank.match(
            features.reshape(-1, features.shape[-1]),
            torch.arange(64, device=features.device).repeat(len(features)),
        )
        return handles.reshape(-1, 64), values[:, 0].reshape(-1, 64)

    monkeypatch.setattr(alignment, "_match_eligible", unfiltered)
    original = recurrence_alignment(value, pixels, visible, phases=phases)
    equal(without_timings(optimized), without_timings(original))
    equal(frozen, value.state())


def test_empty_eligibility_does_not_call_prototype_bank():
    def forbidden(*args, **kwargs):
        raise AssertionError("empty eligibility must not query the prototype bank")

    features = torch.ones((2, 64, 64), dtype=torch.complex64)
    handles, values = alignment._match_eligible(
        SimpleNamespace(match=forbidden), features, torch.zeros((2, 64), dtype=torch.bool)
    )
    assert (handles == -1).all() and (values == 0).all()


def test_no_visible_support_is_explicit(codec):
    value = mind(codec, min_support=1)
    pixels = image(height=64, width=64)
    value.observe(pixels)
    result = recurrence_alignment(value, pixels, torch.zeros_like(pixels), phases=((0, 0), (1, 1)))
    assert result["query"]["eligible_cells"] == result["query"]["selected_proposals"] == 0
    for method in ("matched", "search"):
        for mode in ("pieces", "arrangements"):
            assert result[method][mode]["status"] == "insufficient_support"
            assert all(row["score"] == 0 for row in result[method][mode]["scores"])


@pytest.mark.parametrize("phases", [(), ((1, 1),), ((0, 0), (0, 0)), ((0, 0), (4, 0))])
def test_invalid_phase_protocol_is_rejected(phases):
    with pytest.raises(ValueError):
        _phases(phases)
