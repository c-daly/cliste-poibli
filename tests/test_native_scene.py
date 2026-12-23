"""Connected scene recall on real native memory and explicit analytic fixtures."""

from copy import deepcopy
import json

import pytest
import torch

from native_fixtures import install_visual_records

from cliste.life.visual import scene
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.codecs.representation import extract_regions, region_origins
from cliste.core.packing import quantize
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def nonworking(mind):
    return content_digest({key: value for key, value in mind.state().items() if key != "working"})


def test_real_scene_recall_installs_original_content_and_preserves_retained_state(codec):
    pixels = picture(41, 177, 225)
    visibility = torch.ones_like(pixels, dtype=torch.bool)
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe(pixels)
    mind.recall_episode(0)
    content = content_digest(mind.working.content.state())
    before = nonworking(mind)
    mind.perception.configure_recall_cache(1024**2)
    result = mind.perception.query_scene(pixels, visibility)
    assert result["status"] == "accepted" and result["episode"] == 0
    assert result["translation"] == [0, 0]
    assert min(result["components"]) > 0.99
    assert 2 <= result["selected_field_count"] <= 4
    assert len(result["independent"]) == result["selected_field_count"]
    assert content_digest(mind.working.content.state()) == content
    assert mind.working_origin == "recalled" and nonworking(mind) == before
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    assert mind.perception.last_query_vector is None
    json.dumps(result, allow_nan=False)
    restored = restore_visual_mind(codec, mind.state())
    assert byte_equal(restored.perception.render_working(), mind.perception.render_working())


def test_joint_consistency_resolves_two_individually_ambiguous_fields(codec, monkeypatch):
    pixels = picture(39, 80, 176)
    visible = torch.ones_like(pixels, dtype=torch.bool)
    fields = scene.select_fields(pixels, visible, max_fields=2)["fields"]
    assert len(fields) == 2
    origins = region_origins(80, 176)
    places = [
        int((origins == torch.tensor(field["origin"])).all(1).nonzero()[0]) for field in fields
    ]
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([picture(seed, 80, 176) for seed in (1, 2, 3)])
    # Analytic encoder vectors isolate evidence combination; all storage, scans,
    # quantization, candidate competition and working materialization remain real.
    vectors = torch.eye(codec.dim, dtype=torch.complex64)[:3]
    records = mind.perception.history.episodes
    for episode, record in enumerate(records):
        raw = vectors[2].repeat(len(origins), 1)
        if episode in (0, 1):
            raw[places[0]] = vectors[0]
        if episode in (0, 2):
            raw[places[1]] = vectors[1]
        record["packed"], record["scales"] = quantize(raw, 8)
    install_visual_records(mind, records)
    encode = mind.perception._encode_query
    sequence = iter(vectors[:2])

    def analytic(*args):
        _, info = encode(*args)
        return next(sequence), info

    monkeypatch.setattr(mind.perception, "_encode_query", analytic)
    result = mind.perception.query_scene(pixels, visible, max_fields=2)
    assert [row["status"] for row in result["independent"]] == ["ambiguous", "ambiguous"]
    assert result["status"] == "accepted" and result["episode"] == 0
    assert result["top_score"] == 1 and result["components"] == [1, 1]
    assert result["margin"] == 0.5 and result["translation"] == [0, 0]
    assert result["regions"] == places


def test_shared_translation_rejects_wrong_spacing_and_does_not_drop_weak_field():
    fields = torch.tensor([[0, 0], [0, 96]])
    stored = torch.tensor([[0, 0], [0, 48], [0, 96], [0, 144]])
    wrong_spacing = torch.tensor([[0.9, 0.0, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0]])
    alignment = scene.aggregate_alignments(wrong_spacing, fields, stored)
    assert alignment["score"] == pytest.approx(0.45)
    assert alignment["components"] == pytest.approx([0.9, 0.0])
    # A second otherwise acceptable memory cannot conceal the contradictory
    # field in the top-mean candidate.
    alternative = dict(score=0.44, translation=[0, 0], components=[0.44, 0.44], regions=[0, 2])
    result = scene._decision([alignment, alternative], [0.9, 0.9])
    assert result["candidate"] == 0 and result["status"] == "inconsistent"
    assert result["episode"] is None


def test_hidden_pixels_do_not_change_field_selection_or_scene_answer(codec):
    pixels = picture(61, 192, 240)
    visible = torch.ones_like(pixels, dtype=torch.bool)
    visible[:, 70:120, 60:180] = False
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe(pixels)
    before = nonworking(mind)
    result = mind.perception.query_scene(pixels, visible)
    changed = mind.perception.query_scene(pixels.masked_fill(~visible, 255), visible)
    assert changed == result and nonworking(mind) == before


def test_insufficient_empty_and_no_alignment_preserve_working(codec):
    pixels = picture(41, 177, 225)
    visible = torch.ones_like(pixels, dtype=torch.bool)
    empty = create_visual_mind(codec, max_patterns=16)
    assert empty.perception.query_scene(pixels, visible)["status"] == "empty"
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe(picture(1))
    before = content_digest(mind.state())
    assert (
        mind.perception.query_scene(pixels, torch.zeros_like(visible))["status"] == "insufficient"
    )
    assert (
        mind.perception.query_scene(picture(1), torch.ones_like(picture(1)))["status"]
        == "insufficient"
    )
    assert mind.perception.query_scene(pixels, visible)["status"] == "no_alignment"
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize("bad", ["fractional", "channels", "shape", "type", "max_fields"])
def test_invalid_scene_input_does_not_change_memory(codec, bad):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels = picture(13, 128, 192)
    mask = torch.ones_like(pixels)
    settings = {}
    if bad == "fractional":
        mask[0, 0, 0] = 2
    elif bad == "channels":
        mask[0, 0, 0] = 0
    elif bad == "shape":
        mask = mask[:, :-1]
    elif bad == "type":
        pixels = pixels.float()
    else:
        settings["max_fields"] = 5
    before = content_digest(mind.state())
    with pytest.raises(ValueError):
        mind.perception.query_scene(pixels, mask, **settings)
    assert content_digest(mind.state()) == before


def test_selection_ties_use_origin_order_and_exclude_physical_overlap():
    pixels = torch.zeros((3, 80, 224), dtype=torch.uint8)
    selected = scene.select_fields(pixels, torch.ones_like(pixels), max_fields=2)
    assert [field["origin"] for field in selected["fields"]] == [[0, 0], [0, 96]]
    assert selected["unselected_eligible_field_count"] > 0
    aligned = dict(score=0.8, components=[0.8, 0.8], regions=[0, 2], translation=[0, 0])
    result = scene._decision([aligned, deepcopy(aligned)], [0.8, 0.8])
    assert result["candidate"] == 0 and result["runner_up"] == 1
    assert result["status"] == "ambiguous" and result["margin"] == 0


def test_strong_field_cannot_override_another_fields_clear_alternative():
    first = dict(score=0.8, components=[1.0, 0.6], regions=[0, 2], translation=[0, 0])
    second = dict(score=0.7, components=[0.4, 1.0], regions=[0, 2], translation=[0, 0])
    result = scene._decision([first, second], [1.0, 1.0])
    assert result["candidate"] == 0 and result["margin"] == pytest.approx(0.1)
    assert result["status"] == "inconsistent" and result["episode"] is None
    assert result["field_regrets"] == pytest.approx([0.0, 0.4])
    assert result["worst_field_regret"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="global independent"):
        scene._decision([first, second])


@pytest.mark.parametrize("mutation", ["append", "owner"])
def test_closing_fingerprint_rejects_changes_before_working_install(codec, monkeypatch, mutation):
    pixels = picture(41, 177, 225)
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe(pixels)
    before = content_digest(mind.working.content.state())
    original = scene._scan_episode

    def disturbed(*args):
        result = original(*args)
        if mutation == "append":
            mind.perception.history.append_records([mind.perception.history.record_at(0)])
        else:
            install_visual_records(mind, mind.perception.history.episodes)
        return result

    monkeypatch.setattr(scene, "_scan_episode", disturbed)
    with pytest.raises(ValueError, match="changed during scene"):
        mind.perception.query_scene(pixels, torch.ones_like(pixels))
    assert content_digest(mind.working.content.state()) == before
    assert mind.perception.last_query_vector is None


def test_native_resource_bound_rejects_before_encoding(codec, monkeypatch):
    pixels = picture(41, 177, 225)
    mind = create_visual_mind(codec, max_patterns=16)
    monkeypatch.setattr(codec.model, "max_pixels", 100)
    with pytest.raises(ValueError, match="budgets"):
        mind.perception.query_scene(pixels, torch.ones_like(pixels))
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 0


def test_independent_comparators_match_ordinary_queries_without_repeated_scans(codec):
    pixels = picture(41, 177, 225)
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([pixels, picture(42, 177, 225)])
    clone = restore_visual_mind(codec, mind.state())
    visible = torch.ones_like(pixels, dtype=torch.bool)
    result = mind.perception.query_scene(pixels, visible)
    origins = torch.tensor([field["origin"] for field in result["fields"]])
    for comparison, field, mask in zip(
        result["independent"],
        extract_regions(pixels, origins)[0],
        extract_regions(visible.byte(), origins)[0].bool(),
    ):
        expected = clone.perception.query(field, mask)
        assert comparison["scores"] == pytest.approx(expected["scores"], abs=3e-6)
        assert comparison["regions"] == expected["regions"]
        assert all(comparison[key] == expected[key] for key in ("status", "candidate", "episode"))


def test_cached_scan_spans_more_than_256_regions_without_payload_mismatch(codec):
    pixels = picture(41, 880, 880)
    mind = create_visual_mind(codec, max_patterns=2)
    mind.observe(pixels)
    assert len(mind.perception.history.episodes[0]["packed"]) > 256
    mind.perception.configure_recall_cache(1024**2)
    before = mind.perception.query_scene(pixels, torch.ones_like(pixels), max_fields=2)
    assert mind.perception.recall_cache_info()["chunks"] >= 2
    repeated = mind.perception.query_scene(pixels, torch.ones_like(pixels), max_fields=2)
    assert repeated == before and repeated["status"] == "accepted"
