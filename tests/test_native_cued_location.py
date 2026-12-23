"""Scene-locked geometry refinement before a genuine retained-vector edit."""

import json

import pytest
import torch

from native_fixtures import install_visual_records


from cliste.life.visual import cued_edit
from cliste.life.visual.cued_edit import (
    _geometry_scores,
    _geometry_tolerance,
    _rank_geometry,
    install_cued_edit,
    proposal_metadata,
    propose_cued_edit,
    refine_cued_edit,
)
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.placement import OFFSETS, central_support, compose_placements
from cliste.core.packing import quantize
from test_native_cooperative import prepared
from test_native_working_operations import (  # noqa: F401
    acquire_distinct_patterns,
    codec,
    execution,
    mind,
    picture,
    readout_for,
    rehash_working,
)

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def location_fixture(
    monkeypatch,
    mind,
    tmp_path,
    *,
    offset=(0, -1),
    region=2,
    phase=(0, 0),
    status="accepted",
    slots=(18, 45),
    duplicate=False,
    zero=False,
    no_support=False,
):
    """Synthetic accepted scene; the geometry and edits use actual retained rows."""
    generator = torch.Generator().manual_seed(891)
    angles = torch.rand((64, mind.perception.codec.dim), generator=generator) * 6.28
    features = torch.polar(torch.ones_like(angles), angles)
    codes = mind.perception.codec.model._net.codes().cpu()
    eligible = torch.ones(64, dtype=torch.bool)
    support = central_support(eligible)
    hypotheses = compose_placements(features, codes, support)
    raw = torch.randn(
        (len(mind.perception.history.episodes[0]["packed"]), mind.perception.codec.dim),
        dtype=torch.complex64,
        generator=generator,
    )
    raw[region] = hypotheses[OFFSETS.index(offset)]
    if duplicate:
        raw[0] = raw[region]
    if zero:
        raw.zero_()
    records = mind.perception.history.episodes
    record = records[0]
    record["packed"], record["scales"] = quantize(raw, 8)
    # An equally good cue occurs in another episode. Refinement must not even
    # search it: the already accepted scene is part of the operation's contract.
    other = records[1]
    other["packed"], other["scales"] = quantize(hypotheses[0:1].expand(len(other["packed"]), -1), 8)
    install_visual_records(mind, records)
    if no_support:
        eligible.zero_()
        eligible[0] = True
    phase_eligible = eligible.expand(64, -1).clone()
    placement = dict(
        candidate_episode=0, region=0, offset_slots=[0, 0], sampling_offset=list(phase)
    )
    decision = dict(
        status=status,
        candidate=0,
        episode=0 if status == "accepted" else None,
        top_score=0.8,
        margin=0.2,
        regions=[0] * mind.size,
    )
    search = dict(
        selected_stage="ordinary",
        stages_executed=["ordinary"],
        arms={"ordinary": dict(policies={"baseline": decision}, placement=placement)},
        responses=(
            {0: mind.perception.history.dense_percept(record)} if status == "accepted" else {}
        ),
        phase_zero_features=features,
        place_codes=codes,
        phase_eligible=phase_eligible,
        codec_identity=list(mind.perception.codec.identity),
    )
    calls = []

    def recall(*args, **kwargs):
        calls.append((args, kwargs))
        return search

    monkeypatch.setattr(cued_edit, "cooperative_search", recall)
    tool = readout_for(mind, tmp_path)
    pixels = picture(9)
    value = propose_cued_edit(
        mind, pixels, torch.ones_like(pixels, dtype=torch.bool), slots, readout=tool
    )
    return value, tool, calls


@pytest.mark.parametrize("offset", OFFSETS)
def test_corrects_all_signed_offsets_and_region_without_changing_scene(
    monkeypatch, mind, tmp_path, offset
):
    baseline, tool, calls = location_fixture(monkeypatch, mind, tmp_path, offset=offset)
    baseline_digest = content_digest(proposal_metadata(baseline))
    mind.hold()
    mind.perception.begin_scene_recall()
    before, last = content_digest(mind.state()), mind.perception.last_query_vector

    def forbidden(*args, **kwargs):
        pytest.fail("refinement encoded pixels or searched all memory again")

    monkeypatch.setattr(mind.perception.codec, "features", forbidden)
    monkeypatch.setattr(mind.perception, "_scan_query_matrix", forbidden)
    refined = refine_cued_edit(mind, baseline, readout=tool)
    assert len(calls) == 1
    assert refined["search"] is baseline["search"]
    assert refined["recall"] == baseline["recall"]
    assert refined["status"] == "ready" and refined["episode"] == 0 and refined["region"] == 2
    assert refined["placement"]["offset_slots"] == list(offset)
    assert refined["memory_slots"] == [
        18 + offset[0] * 8 + offset[1],
        45 + offset[0] * 8 + offset[1],
    ]
    assert refined["geometry_refinement"]["numerical_tie_count"] == 1
    assert refined["geometry_evidence"]["scores"].shape == (9, 4)
    assert content_digest(proposal_metadata(baseline)) == baseline_digest
    assert content_digest(mind.state()) == before
    assert content_digest(mind.perception.last_query_vector) == content_digest(last)
    json.dumps(proposal_metadata(refined), allow_nan=False)
    assert "geometry_evidence" not in proposal_metadata(refined)
    assert "_geometry_input_proof" not in proposal_metadata(baseline)
    original = refined["original"].raw[2:3]
    expected = tool.predict(
        original,
        torch.tensor([refined["memory_slots"]]),
        mind.perception.codec,
        mind.perception.bank.vectors[: mind.perception.bank.n],
    )[0]
    assert byte_equal(refined["arms"]["learned_continuous"]["difference"], expected)
    refined["original"].raw.zero_()
    assert content_digest(proposal_metadata(baseline)) == baseline_digest
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize(
    "settings,status,reason",
    [
        ({"duplicate": True}, "ambiguous_geometry", "numerically_tied_locations"),
        ({"zero": True}, "insufficient_geometry", "no_nonzero_signal"),
        ({"no_support": True}, "insufficient_geometry", "no_common_visible_features"),
        ({"phase": (1, 0)}, "unsupported_geometry", "nonzero_sampling_phase"),
        ({"status": "ambiguous"}, "ambiguous", None),
        (
            {"offset": (-1, 0), "slots": (0, 8)},
            "unsupported_geometry",
            "requested_position_outside_recalled_region",
        ),
    ],
)
def test_unresolved_geometry_never_edits_or_selects_a_more_convenient_runner(
    monkeypatch, mind, tmp_path, settings, status, reason
):
    baseline, tool, _ = location_fixture(monkeypatch, mind, tmp_path, **settings)
    mind.hold()
    before = content_digest(mind.state())
    refined = refine_cued_edit(mind, baseline, readout=tool)
    assert refined["status"] == status and refined["reason"] == reason
    assert refined["arms"] == {} and refined["memory_slots"] is None
    assert not install_cued_edit(mind, refined, "learned_continuous")["installed"]
    assert content_digest(mind.state()) == before
    if "slots" in settings:
        assert refined["placement"]["offset_slots"] == [-1, 0]
    if settings.get("duplicate"):
        assert refined["geometry_refinement"]["numerical_tie_count"] == 2


@pytest.mark.parametrize("damage", ["feature", "eligibility", "codes", "namespace"])
def test_original_query_geometry_evidence_is_sealed(monkeypatch, mind, tmp_path, damage):
    baseline, tool, _ = location_fixture(monkeypatch, mind, tmp_path)
    search = baseline["search"]
    if damage == "feature":
        search["phase_zero_features"][0, 0] += 1
    elif damage == "eligibility":
        search["phase_eligible"][0, 0] = False
    elif damage == "codes":
        search["place_codes"][0, 0] += 1
    else:
        search["codec_identity"][0] = "a" * 64
    with pytest.raises(ValueError, match="geometry inputs changed"):
        refine_cued_edit(mind, baseline, readout=tool)


def test_refinement_preserves_saved_old_schema_and_new_history_undo(monkeypatch, mind, tmp_path):
    baseline, tool, _ = location_fixture(monkeypatch, mind, tmp_path)
    refined = refine_cued_edit(mind, baseline, readout=tool)
    memory = content_digest(mind.memory.state())
    for value in (baseline, refined):
        install_cued_edit(mind, value, "learned_continuous")
        state = mind.state()
        operation = state["working"]["provenance"]["operation"]
        assert ("geometry_refinement" in operation) == (value is refined)
        restored = restore_visual_mind(mind.perception.codec, state)
        assert content_digest(restored.working.content.state()) == content_digest(
            value["arms"]["learned_continuous"]["content"].state()
        )
        assert torch.equal(restored.perception.render_working(), mind.perception.render_working())
        restored.perception.undo_working()
        assert content_digest(restored.working.content.state()) == content_digest(
            value["original"].state()
        )
        assert content_digest(restored.memory.state()) == memory


@pytest.mark.parametrize(
    "damage",
    ["score", "vector", "support", "ranking", "episode", "placement", "original_location"],
)
def test_rehashed_saved_refinement_rejects_corrupted_geometry(monkeypatch, mind, tmp_path, damage):
    baseline, tool, _ = location_fixture(monkeypatch, mind, tmp_path)
    refined = refine_cued_edit(mind, baseline, readout=tool)
    install_cued_edit(mind, refined, "learned_continuous")
    state = mind.state()
    work = state["working"]
    meta = work["provenance"]["operation"]["geometry_refinement"]
    evidence, description = meta["evidence"], meta["metadata"]
    if damage == "score":
        evidence["scores"][0, 0] += 0.01
    elif damage == "vector":
        evidence["hypothesis_vectors"][0, 0] += 1
    elif damage == "support":
        evidence["support"][10] = False
    elif damage == "ranking":
        description["gap"] += 0.01
    elif damage == "episode":
        description["episode"] = 1
    elif damage == "original_location":
        description["original_placement"]["region"] = 1
    else:
        description["selected_placement"]["offset_slots"] = [0, 0]
    description["evidence_sha256"] = content_digest(evidence)
    rehash_working(work)
    with pytest.raises(ValueError, match="geometry"):
        restore_visual_mind(mind.perception.codec, state)


def test_scores_match_independent_real_cosines_and_bounded_batches():
    gen = torch.Generator().manual_seed(234)
    query = torch.randn((9, 64), dtype=torch.complex64, generator=gen)
    raw = torch.randn((519, 64), dtype=torch.complex64, generator=gen)
    raw[8].zero_()
    actual = _geometry_scores(query, raw, "cpu")
    assert torch.allclose(
        actual, _geometry_scores(query, raw, "cpu", batch=17), rtol=0, atol=_geometry_tolerance(64)
    )
    q = torch.view_as_real(query.to(torch.complex128)).flatten(1)
    r = torch.view_as_real(raw.to(torch.complex128)).flatten(1)
    expected = q @ r.T / (q.norm(dim=1)[:, None] * r.norm(dim=1).clamp_min(1e-300)[None])
    expected[:, 8] = -torch.inf
    assert torch.allclose(actual, expected, rtol=0, atol=_geometry_tolerance(64))
    assert torch.isneginf(actual[:, 8]).all()
    query[0, 0] = complex(float("inf"), 0)
    with pytest.raises(ValueError, match="finite complex64"):
        _geometry_scores(query, raw, "cpu")


def test_numerical_ambiguity_is_separate_from_an_uncalibrated_small_gap():
    tolerance = _geometry_tolerance(64)
    scores = torch.zeros((9, 2), dtype=torch.float64)
    scores[0, 0] = 0.8
    scores[1, 1] = 0.8 - tolerance / 2
    assert _rank_geometry(scores, 64)["status"] == "ambiguous_geometry"
    scores[1, 1] = 0.8 - 10 * tolerance
    result = _rank_geometry(scores, 64)
    assert result["status"] == "ready" and result["gap"] < 1e-8
    scores[0, 0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _rank_geometry(scores, 64)


def test_actual_search_features_are_reused_and_hidden_pixels_remain_irrelevant(codec, tmp_path):
    value, pixels, visible = prepared(codec, "ordinary")
    acquire_distinct_patterns(value)
    tool = readout_for(value, tmp_path)
    visible[:, :8] = False
    altered = pixels.clone()
    altered[:, :8] = 255 - altered[:, :8]
    first = propose_cued_edit(value, pixels, visible, readout=tool)
    second = propose_cued_edit(value, altered, visible, readout=tool)
    assert byte_equal(
        first["search"]["phase_zero_features"], second["search"]["phase_zero_features"]
    )
    # The fixture may refuse this stricter cue; refinement must preserve that
    # actual decision, not force a useful-looking answer for the test.
    one, two = (refine_cued_edit(value, proposal, readout=tool) for proposal in (first, second))
    assert one["status"] == two["status"]
    assert content_digest(one["geometry_evidence"]) == content_digest(two["geometry_evidence"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA requires the host binding")
def test_cuda_geometry_scores_preserve_cpu_rank_with_declared_numerical_tolerance():
    gen = torch.Generator().manual_seed(913)
    vectors = torch.randn((9, 16384), dtype=torch.complex64, generator=gen)
    raw = torch.randn((17, 16384), dtype=torch.complex64, generator=gen)
    raw[7] = vectors[4]
    cpu = _geometry_scores(vectors, raw, "cpu")
    cuda = _geometry_scores(vectors, raw, "cuda")
    assert torch.allclose(cpu, cuda, rtol=0, atol=_geometry_tolerance(16384))
    assert _rank_geometry(cpu, 16384)["best_index"] == _rank_geometry(cuda, 16384)["best_index"]
