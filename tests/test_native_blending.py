"""Literal cleanup mixtures, sensory provenance and connected native query controls."""

import pytest
import torch

from cliste.life.visual.blending import (
    CandidateFeatures,
    blend_features,
    compose_cue,
    encode_cue,
    query_blended,
    search_composed_batch,
)
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.core.patterns import PatternBank, VocabularyConfig
from native_fixtures import replace_visual_record
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def bank():
    value = PatternBank(4, VocabularyConfig(max_entries=4, threshold=0.7))
    value.n = 2
    value.vectors[:2] = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1]], dtype=torch.complex64)
    value.slots[:2] = torch.tensor([0, 1])
    return value


def provenance(slot=0, observation="sensory-1", region=(0, 0)):
    return dict(
        evidence_kind="sensory",
        observation_id=observation,
        region_origin=list(region),
        feature_slot=slot,
    )


def candidates():
    original = bank()
    acquired = CandidateFeatures(original, (("a" * 64, "b" * 64), None, "base", 0))
    observed = torch.tensor([[1, 1j, 1, 1]], dtype=torch.complex64)
    acquired.admit(observed, torch.tensor([0]), [provenance()])
    return original, acquired, observed


def test_literal_amplitude_and_exact_endpoints_do_not_mutate_sources():
    original = bank()
    raw = torch.tensor([[1, 1j, 1, 1], [1, -1, 1, -1]], dtype=torch.complex64)
    handles = torch.tensor([0, -1])
    before = content_digest((raw, original.vectors[:2]))
    assert byte_equal(blend_features(raw, handles, original.vectors[:2], 0), raw)
    replaced = blend_features(raw, handles, original.vectors[:2], 1)
    assert byte_equal(replaced[0], original.vectors[0])
    assert byte_equal(replaced[1], raw[1])
    mixed = blend_features(raw, handles, original.vectors[:2], 0.5)
    assert mixed[0, 1] == 0.5 + 0.5j
    assert mixed[0, 1].abs() < 1  # No unit-phasor normalization.
    assert byte_equal(mixed[1], raw[1])
    mixed.zero_()
    assert content_digest((raw, original.vectors[:2])) == before


@pytest.mark.parametrize("alpha", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5"])
def test_invalid_coefficients_rejected(alpha):
    original = bank()
    with pytest.raises(ValueError, match="coefficient"):
        blend_features(original.vectors[:1], torch.tensor([0]), original.vectors[:2], alpha)


def test_owned_candidate_states_paired_controls_and_storage(tmp_path):
    original, acquired, observed = candidates()
    before = content_digest(original.vectors[:2])
    observed.zero_()
    raw_bank, mixed_bank = acquired.combined_bank("raw"), acquired.combined_bank("merged")
    assert raw_bank.n == mixed_bank.n == 3
    assert byte_equal(raw_bank.vectors[:2], original.vectors[:2])
    assert byte_equal(mixed_bank.vectors[:2], original.vectors[:2])
    assert raw_bank.vectors[2, 1] == 1j and mixed_bank.vectors[2, 1] == 0.5 + 0.5j
    assert raw_bank.match(raw_bank.vectors[2:3])[0].tolist() == [2]
    saved = acquired.state()
    path = tmp_path / "candidates.pt"
    torch.save(saved, path)
    restored = CandidateFeatures.from_state(
        original, saved["codec_namespace"], torch.load(path, weights_only=True)
    )
    assert content_digest(restored.state()) == content_digest(saved)
    assert byte_equal(restored.combined_bank().vectors[:3], mixed_bank.vectors[:3])
    saved["observed"].zero_()
    saved["provenance"][0]["observation_id"] = "modified"
    mixed_bank.vectors.zero_()
    assert acquired.state()["observed"][0, 1] == 1j
    assert acquired.state()["provenance"][0]["observation_id"] == "sensory-1"
    assert content_digest(original.vectors[:2]) == before
    assert acquired.storage()["tensor_bytes"] == 2 * 4 * 8 + 8
    assert acquired.storage()["shared_base_tensor_bytes"] == 2 * 4 * 8 + 2 * 8


def test_capacity_and_unique_region_identity_preserve_stable_ids():
    original = bank()
    acquired = CandidateFeatures(original, ("codec",), max_candidates=2)
    raw = original.vectors[:1].repeat(3, 1)
    records = [provenance(region=(0, 0)), provenance(region=(0, 48)), provenance(region=(48, 0))]
    assert acquired.admit(raw, torch.zeros(3, dtype=torch.int64), records) == [2, 3, -1]
    assert acquired.n == 2
    with pytest.raises(ValueError, match="already retained"):
        acquired.admit(raw[:1], torch.tensor([0]), [records[0]])
    assert acquired.admit(raw[:1], torch.tensor([0]), [records[2]]) == [-1]
    assert acquired.n == 2


@pytest.mark.parametrize(
    "bad", ["derived", "recall", "parent", "recursive", "duplicate", "nan", "missing_origin"]
)
def test_bad_candidate_admission_is_atomic_and_does_not_count_self_confirmation(bad):
    original, acquired, _ = candidates()
    before = content_digest(acquired.state())
    raw, parent, record = (
        original.vectors[:1].clone(),
        torch.tensor([0]),
        provenance(observation="new"),
    )
    if bad in ("derived", "recall"):
        record["evidence_kind"] = bad
    elif bad == "parent":
        parent[0] = 1
    elif bad == "recursive":
        parent[0] = 2
    elif bad == "duplicate":
        record = provenance()
    elif bad == "missing_origin":
        del record["region_origin"]
    else:
        raw[0, 0] = float("nan")
    with pytest.raises(ValueError):
        acquired.admit(raw, parent, [record])
    assert content_digest(acquired.state()) == before


@pytest.mark.parametrize(
    "bad",
    ["namespace", "base", "parent", "mixture", "nan", "capacity", "alpha", "provenance", "shape"],
)
def test_saved_candidate_corruption_is_rejected(bad):
    original, acquired, _ = candidates()
    state = acquired.state()
    namespace = state["codec_namespace"]
    if bad == "namespace":
        state["codec_namespace"] = ("other",)
    elif bad == "base":
        original.vectors[0, 0] = -1
    elif bad == "parent":
        state["parent_ids"][0] = 1
    elif bad == "mixture":
        state["merged"][0, 0] += 0.1
    elif bad == "nan":
        state["observed"][0, 0] = float("nan")
    elif bad == "capacity":
        state["max_candidates"] = 0
    elif bad == "alpha":
        state["alpha"] = -0.5
    elif bad == "provenance":
        state["provenance"][0]["evidence_kind"] = "recall"
    else:
        state["merged"] = state["merged"][:, :-1]
    with pytest.raises(ValueError):
        CandidateFeatures.from_state(original, namespace, state)


def test_parent_bank_mutation_is_detected():
    original, acquired, _ = candidates()
    original.vectors[0, 0] = -1
    with pytest.raises(ValueError, match="base bank changed"):
        acquired.combined_bank()


def test_parent_matching_uses_same_fixed_matrix_shape_on_admission_and_reload(monkeypatch):
    original = bank()
    acquired = CandidateFeatures(original, ("codec",))
    shapes = []
    match = original.match

    def checked(features):
        shapes.append(tuple(features.shape))
        return match(features)

    monkeypatch.setattr(original, "match", checked)
    acquired.admit(original.vectors[:1], torch.tensor([0]), [provenance()])
    acquired.admit(original.vectors[:2], torch.tensor([0, 1]), [provenance(1), provenance(2)])
    restored = CandidateFeatures.from_state(original, ("codec",), acquired.state())
    assert restored.n == 3 and shapes == [(64, 4)] * 3


def test_native_endpoint_parity_hidden_pixel_isolation_and_no_candidate_acquisition(codec):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels = picture(3)
    mind.observe(pixels)
    visible = torch.ones_like(pixels, dtype=torch.bool)
    visible[:, :16] = False
    cue = encode_cue(mind, pixels, visible)
    hidden_changed = encode_cue(mind, pixels.masked_fill(~visible, 255), visible)
    assert byte_equal(cue.features, hidden_changed.features)
    baseline = content_digest(
        (
            mind.perception.bank.vectors[: mind.perception.bank.n],
            mind.perception.history.episodes,
            cue.features,
        )
    )
    replacements = mind.perception.bank.vectors[: mind.perception.bank.n].roll(-1, 0)
    for alpha, cleanup, replacement in (
        (0, "none", None),
        (1, "acquired", None),
        (1, "acquired", replacements),
    ):
        vector, info = compose_cue(mind, cue, alpha, replacement_vectors=replacement)
        original, old_info = mind.perception._encode_query(
            pixels, visible, cleanup, None, replacement
        )
        assert byte_equal(vector, original)
        assert info["visible_features"] == old_info["visible_features"]
        assert info["cleanup_matches"] == old_info["cleanup_matches"]
        expected = mind.perception.query(pixels, visible, cleanup, replacement_vectors=replacement)
        actual = query_blended(mind, pixels, visible, alpha, replacement_vectors=replacement)
        for key in ("status", "episode", "top_score", "margin", "scores", "regions"):
            assert actual[key] == expected[key]
    assert (
        content_digest(
            (
                mind.perception.bank.vectors[: mind.perception.bank.n],
                mind.perception.history.episodes,
                cue.features,
            )
        )
        == baseline
    )
    with pytest.raises(ValueError, match="namespace"):
        compose_cue(mind, type(cue)(cue.features, cue.eligible, ("wrong",)), 0.5)
    empty = encode_cue(mind, pixels, torch.zeros_like(visible))
    assert compose_cue(mind, empty, 0.5)[0] is None
    assert query_blended(mind, pixels, torch.zeros_like(visible), 0.5)["status"] == "insufficient"
    with pytest.raises(ValueError, match="correspond"):
        compose_cue(mind, cue, 1, replacement_vectors=cue.features)
    with pytest.raises(ValueError, match="require acquired"):
        mind.perception.query(pixels, visible, "none", replacement_vectors=replacements)


def test_batched_scan_matches_individual_search_and_only_explicit_apply_changes_work(codec):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels = picture(8)
    mind.observe(pixels)
    mind.working = None
    cue = encode_cue(mind, pixels, torch.ones_like(pixels, dtype=torch.bool))
    encoded = [compose_cue(mind, cue, alpha) for alpha in (0, 0.5, 1)]
    vectors, infos = zip(*encoded)
    expected = [
        mind.perception._query_result(
            dict(mind.perception.search_vector(vector), **info), "baseline"
        )
        for vector, info in encoded
    ]
    before = content_digest(mind.state())
    mind.perception.configure_recall_cache(1024**2)
    results = search_composed_batch(mind, vectors, infos)
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    assert content_digest(mind.state()) == before
    for result, control in zip(results, expected):
        actual = result["policies"]["baseline"]
        assert actual["scores"] == pytest.approx(control["scores"], abs=4e-6)
        assert (actual["status"], actual["episode"]) == (control["status"], control["episode"])
    search_composed_batch(mind, vectors, infos, apply=True)
    assert mind.working.episode == 0
    assert byte_equal(mind.perception.last_query_vector, vectors[-1].cpu())


def test_batched_closing_integrity_check_rejects_mutation_before_commit(codec, monkeypatch):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels = picture(10)
    mind.observe(pixels)
    cue = encode_cue(mind, pixels, torch.ones_like(pixels, dtype=torch.bool))
    vector, info = compose_cue(mind, cue, 0.5)
    working = content_digest(mind.working.content.state())
    original = mind.perception._scan_query_matrix

    def mutate(*args):
        result = original(*args)
        record = mind.perception.history.record_at(0)
        record["packed"][0, 0] += 1
        replace_visual_record(mind, 0, record)
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", mutate)
    with pytest.raises(ValueError, match="retained memory changed"):
        search_composed_batch(mind, [vector], [info], apply=True)
    assert content_digest(mind.working.content.state()) == working


@pytest.mark.parametrize(
    "key", ["status", "candidate", "episode", "scores", "regions", "top_score", "margin"]
)
def test_composed_info_cannot_override_search_answers(codec, monkeypatch, key):
    mind = create_visual_mind(codec, max_patterns=16)
    before = content_digest(mind.state())

    def forbidden(*args):
        pytest.fail("invalid metadata reached search")

    monkeypatch.setattr(mind.perception._recall_cache, "fingerprint", forbidden)
    with pytest.raises(ValueError, match="no answer overrides"):
        search_composed_batch(
            mind,
            [torch.ones(codec.dim, dtype=torch.complex64)],
            [dict(visible_features=64, **{key: 0})],
            apply=True,
        )
    assert content_digest(mind.state()) == before
