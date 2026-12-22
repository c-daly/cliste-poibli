"""Teaching changes vector retrieval and stays revisable, isolated and inspectable."""

from copy import deepcopy
import json

import pytest
import torch

from cliste.native import teaching
from cliste.codecs.features import DensePercept
from cliste.core.tensors import content_digest
from cliste.codecs.representation import dimension_vectors
from cliste.native.teaching import TeachingMemory, compare_percepts, cue

IDENTITY = ("a" * 64, "b" * 64)


def vector(index, value=1):
    result = torch.zeros(64, dtype=torch.complex64)
    result[index] = value
    return result


def percept(raw, identity=IDENTITY):
    raw = raw[None] if raw.ndim == 1 else raw
    return DensePercept(
        dimensions=dimension_vectors(64, 64 + (len(raw) - 1) * 48, raw.shape[1]),
        overview=torch.zeros(raw.shape[1], dtype=torch.complex128),
        raw=raw.clone(),
        state_sha256=identity[0],
        checkpoint_sha256=identity[1],
    )


def teach(memory, source=None, target=None, **kwargs):
    return memory.teach(
        source if source is not None else percept(vector(0)),
        target if target is not None else percept(vector(1)),
        lesson_id=kwargs.pop("lesson_id", "lesson-one"),
        source_ref=kwargs.pop("source_ref", "source-card"),
        target_ref=kwargs.pop("target_ref", "target-card"),
        **kwargs,
    )


def test_unseen_related_cue_changes_rank_and_reports_untaught_control():
    memory = TeachingMemory(64, IDENTITY, score_space="raw")
    teach(memory)
    # A distinct vector was never a lesson endpoint or an admitted image ID.
    query = percept(0.9 * vector(0) + 0.1 * vector(2))
    candidates = [percept(vector(2)), percept(vector(1)), percept(vector(3))]
    baseline = torch.tensor([0.4, 0.0, 0.1])
    before = TeachingMemory(64, IDENTITY).score(query, candidates, baseline)
    result = memory.score(query, candidates, baseline)
    expected = (0.9 / (0.9**2 + 0.1**2) ** 0.5) ** 4
    assert before["ranking"] == [0, 2, 1]
    assert result["ranking"] == [1, 0, 2]
    assert result["teaching_contributions"] == pytest.approx([0, expected, 0], abs=2e-6)
    assert result["activated_lessons"][0]["activation"] == pytest.approx(expected, abs=2e-6)
    unrelated = memory.score(percept(vector(3)), candidates, baseline)
    assert unrelated["scores"] == before["scores"]
    assert unrelated["activated_lessons"] == []
    json.dumps(result, allow_nan=False)


def test_provenance_names_never_supply_scores_and_content_duplicates_receive_equal_effect():
    first = TeachingMemory(64, IDENTITY, score_space="raw")
    second = TeachingMemory(64, IDENTITY, score_space="raw")
    teach(first, source_ref="meaningful-sounding-word", target_ref="candidate-zero")
    teach(second, lesson_id="different", source_ref="unrelated", target_ref="anything")
    query = percept(vector(0))
    candidates = [percept(vector(1)), percept(vector(1)), percept(vector(2))]
    baseline = torch.zeros(3)
    a, b = first.score(query, candidates, baseline), second.score(query, candidates, baseline)
    assert a["scores"] == b["scores"] == [1, 1, 0]
    assert a["ranking"] == [0, 1, 2]


def test_revocation_restores_baseline_and_does_not_create_a_negative_relation():
    memory = TeachingMemory(64, IDENTITY)
    teach(memory)
    candidates = [percept(vector(1)), percept(vector(2))]
    baseline = torch.tensor([0.1, 0.7])
    assert memory.score(percept(vector(0)), candidates, baseline)["ranking"] == [0, 1]
    assert memory.revoke("lesson-one")["active"] is False
    assert memory.revoke("lesson-one")["active"] is False
    result = memory.score(percept(vector(0)), candidates, baseline)
    assert result["scores"] == baseline.double().tolist()
    assert result["teaching_contributions"] == [0, 0]
    assert result["activated_lessons"] == []
    assert memory.describe()["lesson_count"] == 1
    assert memory.describe()["active_lesson_count"] == 0
    with pytest.raises(ValueError, match="unknown"):
        memory.revoke("missing")


def test_round_trip_and_fork_own_tensor_storage_and_mutations():
    source, target = percept(vector(0)), percept(vector(1))
    memory = TeachingMemory(64, IDENTITY, exponent=1, gain=0.3)
    memory.teach(source, target, lesson_id="one", source_ref="a", target_ref="b")
    expected = content_digest(memory.state())
    source.raw.zero_()
    target.raw.zero_()
    snapshot = memory.state()
    fork = TeachingMemory.from_state(snapshot, dim=64, identity=IDENTITY)
    assert content_digest(fork.state()) == expected
    snapshot["lessons"][0]["source"].zero_()
    snapshot["lessons"][0]["target"].zero_()
    assert content_digest(fork.state()) == content_digest(memory.state()) == expected
    fork.revoke("one")
    teach(fork, lesson_id="two")
    assert memory.describe()["active_lesson_count"] == 1
    assert fork.describe()["lesson_count"] == 2
    assert content_digest(memory.state()) == expected
    assert memory.describe()["vector_bytes"] == 16 * 64
    description = memory.describe()
    description["lessons"][0]["active"] = False
    assert memory.describe()["lessons"][0]["active"] is True


def test_all_regions_contribute_and_intensity_scale_does_not_dominate_pooling():
    content = percept(torch.stack([100 * vector(0), vector(1), vector(2)]))
    expected = (vector(0) + vector(1) + vector(2)) / 3**0.5
    torch.testing.assert_close(cue(content), expected)
    assert cue(content).dtype == torch.complex64
    torch.testing.assert_close(cue(percept(content.raw.flip(0))), expected)
    # A finite extreme value remains valid; float32 norm accumulation would overflow.
    torch.testing.assert_close(cue(percept(vector(0, 1e38))), vector(0))


def test_zero_and_canceled_cues_are_explicit_no_signal():
    memory = TeachingMemory(64, IDENTITY)
    teach(memory)
    canceled = percept(torch.stack([vector(0), -vector(0)]))
    assert not bool(cue(canceled).any())
    for content in (canceled, percept(torch.zeros(64, dtype=torch.complex64))):
        result = memory.score(content, [percept(vector(1))], torch.tensor([0.2]))
        assert result["scores"] == result["baseline_scores"]
        assert result["activated_lessons"] == []
        with pytest.raises(ValueError, match="no-signal"):
            teach(memory, source=content, lesson_id="bad")
        with pytest.raises(ValueError, match="no-signal"):
            teach(memory, target=content, lesson_id="bad")
    assert memory.describe()["lesson_count"] == 1


def test_broad_and_selective_rules_retain_activation_magnitude_and_strength():
    query = percept(vector(0) + vector(2))
    results = []
    for exponent in (1, 4):
        memory = TeachingMemory(64, IDENTITY, exponent=exponent, gain=0.5)
        teach(memory, strength=0.2)
        results.append(memory.score(query, [percept(vector(1))], torch.zeros(1)))
    assert results[0]["scores"][0] == pytest.approx(0.1 * 0.5**0.5, abs=1e-7)
    assert results[1]["scores"][0] == pytest.approx(0.025, abs=1e-7)
    assert results[0]["scores"][0] > results[1]["scores"][0]


def test_multiple_active_targets_bundle_and_normalize_total_strength():
    memory = TeachingMemory(64, IDENTITY, score_space="raw")
    teach(memory, strength=2)
    teach(memory, target=percept(vector(2)), strength=2, lesson_id="second")
    result = memory.score(
        percept(vector(0)), [percept(vector(1)), percept(vector(2))], torch.zeros(2)
    )
    assert result["total_active_strength"] == 4
    assert result["scores"] == [0.5, 0.5]
    # A strong contrary-looking target can lower similarity to a candidate; it
    # does not turn the lesson into an explicit symbolic negation.
    teach(memory, target=percept(-vector(1)), strength=4, lesson_id="third")
    assert memory.score(percept(vector(0)), [percept(vector(1))], torch.zeros(1))["scores"] == [
        -0.25
    ]


@pytest.mark.parametrize(
    "operation", ["teach-source", "teach-target", "query", "candidate", "compare"]
)
def test_same_dimension_different_codec_is_rejected(operation):
    memory = TeachingMemory(64, IDENTITY)
    good = percept(vector(0))
    bad = percept(vector(1), identity=("c" * 64, "d" * 64))
    with pytest.raises(ValueError, match="codec identity"):
        if operation == "teach-source":
            teach(memory, source=bad)
        elif operation == "teach-target":
            teach(memory, target=bad)
        elif operation == "query":
            memory.score(bad, [good], torch.zeros(1))
        elif operation == "candidate":
            memory.score(good, [bad], torch.zeros(1))
        else:
            compare_percepts(good, bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_vector_or_baseline_rejected_without_acquisition(value):
    memory = TeachingMemory(64, IDENTITY)
    bad = percept(vector(0, value))
    with pytest.raises(ValueError, match="finite"):
        teach(memory, source=bad)
    with pytest.raises(ValueError, match="finite"):
        memory.score(percept(vector(0)), [percept(vector(1))], torch.tensor([value]))
    assert memory.describe()["lesson_count"] == 0


@pytest.mark.parametrize(
    "mutation",
    ["schema", "descriptor", "dimension", "identity", "extra", "zero", "duplicate", "active"],
)
def test_malformed_saved_state_cannot_silently_load(mutation):
    memory = TeachingMemory(64, IDENTITY)
    teach(memory)
    state = memory.state()
    if mutation == "schema":
        state["schema"] = True
    elif mutation == "descriptor":
        state["descriptor"] = "different-pooling"
    elif mutation == "dimension":
        state["dim"] = 128
    elif mutation == "identity":
        state["identity"] = ["d" * 64, "e" * 64]
    elif mutation == "extra":
        state["hidden_answer_table"] = {}
    elif mutation == "zero":
        state["lessons"][0]["source"].zero_()
    elif mutation == "duplicate":
        state["lessons"].append(deepcopy(state["lessons"][0]))
    elif mutation == "active":
        state["lessons"][0]["active"] = 1
    with pytest.raises(ValueError):
        TeachingMemory.from_state(state, dim=64, identity=IDENTITY)


def test_invalid_lesson_and_configuration_leave_state_unchanged():
    for kwargs in ({"exponent": 0}, {"gain": -1}, {"gain": float("nan")}):
        with pytest.raises(ValueError):
            TeachingMemory(64, IDENTITY, **kwargs)
    memory = TeachingMemory(64, IDENTITY)
    teach(memory)
    before = content_digest(memory.state())
    for kwargs in ({}, {"lesson_id": ""}, {"lesson_id": "two", "strength": 0}):
        with pytest.raises(ValueError):
            teach(memory, **kwargs)
    assert content_digest(memory.state()) == before


def test_empty_candidates_and_zero_gain_are_supported():
    memory = TeachingMemory(64, IDENTITY, gain=0)
    teach(memory)
    empty = memory.score(percept(vector(0)), [], torch.empty(0))
    assert empty["scores"] == empty["ranking"] == []
    result = memory.score(percept(vector(0)), [percept(vector(1))], torch.tensor([0.2]))
    assert result["scores"] == result["baseline_scores"]
    assert result["teaching_contributions"] == [1]


def test_regional_comparison_uses_real_hermitian_cosine_and_both_directions():
    left = percept(torch.stack([vector(0), vector(1, 1j), vector(2)]))
    right = percept(torch.stack([vector(0), vector(1), -vector(2), vector(3)]))
    result = compare_percepts(left, right)
    assert result["strongest_matches"][0] == dict(
        left_region=0, right_region=0, left_origin=[0, 0], right_origin=[0, 0], score=1.0
    )
    assert result["least_matched_left"][0]["left_region"] == 1
    assert result["least_matched_left"][0]["score"] == 0  # abs(complex dot) would be 1.
    assert result["left_mean_best"] == pytest.approx(1 / 3)
    assert result["right_mean_best"] == pytest.approx(1 / 4)
    assert len(result["least_matched_right"]) == 4
    json.dumps(result, allow_nan=False)


def test_zero_region_comparison_has_no_fake_match_and_negative_cosine_survives():
    zero = percept(torch.zeros(64, dtype=torch.complex64))
    result = compare_percepts(zero, percept(vector(0)))
    assert result["status"] == "no_signal"
    assert result["strongest_matches"][0]["right_region"] is None
    assert result["strongest_matches"][0]["score"] is None
    assert result["left_mean_best"] is None
    assert compare_percepts(percept(vector(0)), percept(-vector(0)))["left_mean_best"] == -1
    json.dumps(result, allow_nan=False)


def test_comparison_bounds_pair_matrices_and_matches_independent_full_calculation(monkeypatch):
    generator = torch.Generator().manual_seed(982)
    left = percept(torch.randn((137, 64), generator=generator, dtype=torch.complex64))
    right = percept(torch.randn((131, 64), generator=generator, dtype=torch.complex64))
    calls, original = [], teaching._real_cosines

    def capture(a, b):
        calls.append((len(a), len(b)))
        return original(a, b)

    monkeypatch.setattr(teaching, "_real_cosines", capture)
    result = compare_percepts(left, right, limit=5)
    a, b = left.raw.to(torch.complex128), right.raw.to(torch.complex128)
    independent = (a @ b.conj().T).real / (a.norm(dim=1)[:, None] * b.norm(dim=1)[None])
    assert len(calls) == 9
    assert all(max(shape) <= teaching.BATCH_SIZE for shape in calls)
    assert result["left_mean_best"] == pytest.approx(float(independent.max(dim=1).values.mean()))
    assert result["right_mean_best"] == pytest.approx(float(independent.max(dim=0).values.mean()))
    best, indices = independent.max(dim=1)
    expected = best.argsort(descending=True, stable=True)[:5].tolist()
    assert [item["left_region"] for item in result["strongest_matches"]] == expected
    assert [item["right_region"] for item in result["strongest_matches"]] == indices[
        expected
    ].tolist()


def test_teaching_batch_boundary_keeps_all_examples_and_candidates(monkeypatch):
    memory = TeachingMemory(64, IDENTITY, score_space="raw")
    for index in range(67):
        teach(memory, lesson_id=str(index), target=percept(vector(index % 2 + 1)))
    calls, original = [], torch.stack

    def stack(values, *args, **kwargs):
        calls.append(len(values))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(teaching.torch, "stack", stack)
    result = memory.score(
        percept(vector(0)), [percept(vector(1)) for _ in range(65)], torch.zeros(65)
    )
    assert len(result["activated_lessons"]) == 67
    assert len(result["scores"]) == 65
    assert result["scores"] == pytest.approx([34 / 67] * 65)
    assert max(calls) <= teaching.BATCH_SIZE


def test_centering_corrects_common_component_dominance_without_changing_baseline():
    source = percept(10 * vector(0) + vector(1))
    target = percept(10 * vector(0) + vector(2))
    unrelated = percept(10 * vector(0) + vector(3))
    candidates = [source, target, unrelated]
    baseline = torch.tensor([0.9, 0.7, 0.4])
    # A held-out cue retains the source-specific direction, with new content.
    query = percept(10 * vector(0) + vector(1) + 0.15 * vector(4))
    raw = TeachingMemory(64, IDENTITY, score_space="raw")
    centered = TeachingMemory(64, IDENTITY)
    for memory in (raw, centered):
        teach(memory, source=source, target=target)
    a, b = raw.score(query, candidates, baseline), centered.score(query, candidates, baseline)
    assert min(a["teaching_contributions"]) > 0.95
    assert b["teaching_contributions"][1] > 0.8
    assert b["teaching_contributions"][0] < 0
    assert b["teaching_contributions"][2] < 0
    assert b["ranking"][0] == 1
    assert a["baseline_scores"] == b["baseline_scores"] == baseline.double().tolist()
    assert a["baseline_ranking"] == b["baseline_ranking"] == [0, 1, 2]
    off_target_raw = raw.score(unrelated, candidates, baseline)
    off_target_centered = centered.score(unrelated, candidates, baseline)
    assert off_target_raw["activated_lessons"][0]["activation"] > 0.95
    assert off_target_centered["activated_lessons"] == []
    assert off_target_centered["teaching_contributions"] == [0, 0, 0]
    assert a["centering_applied"] is False and b["centering_applied"] is True
    assert b["score_space"] == "candidate_centered"


def test_centered_cancellation_and_absent_cues_cannot_fabricate_matches():
    memory = TeachingMemory(64, IDENTITY)
    source, target = percept(vector(0)), percept(vector(1))
    teach(memory, source=source, target=target)
    baseline = torch.zeros(2)
    # The source is identical to the candidate mean: no residual cue remains.
    result = memory.score(source, [source, source], baseline)
    assert result["activated_lessons"] == []
    assert result["scores"] == [0, 0]
    # A zero query remains missing even though the candidate mean is nonzero.
    zero = percept(torch.zeros(64, dtype=torch.complex64))
    result = memory.score(zero, [source, target], baseline)
    assert result["activated_lessons"] == []
    # A missing candidate is not represented as the negative mean direction.
    result = memory.score(source, [source, target, zero], torch.zeros(3))
    assert result["teaching_contributions"][2] == 0
    # A target identical to the mean cannot inject an arbitrary direction either.
    result = memory.score(source, [target, target], baseline)
    assert result["scores"] == [0, 0]


@pytest.mark.parametrize("count", [0, 1])
def test_centering_requires_two_candidates_and_reports_fallback(count):
    raw = TeachingMemory(64, IDENTITY, score_space="raw")
    centered = TeachingMemory(64, IDENTITY)
    for memory in (raw, centered):
        teach(memory)
    candidates = [percept(vector(1))] * count
    baseline = torch.zeros(count)
    a = raw.score(percept(vector(0)), candidates, baseline)
    b = centered.score(percept(vector(0)), candidates, baseline)
    assert b["centering_applied"] is False
    assert b["score_space"] == "candidate_centered"
    assert a["scores"] == b["scores"]
    assert a["activated_lessons"] == b["activated_lessons"]


def test_legacy_state_restores_raw_scoring_and_new_state_preserves_centering():
    raw = TeachingMemory(64, IDENTITY, score_space="raw")
    centered = TeachingMemory(64, IDENTITY)
    for memory in (raw, centered):
        teach(memory)
    assert raw.state()["schema"] == 1
    assert "score_space" not in raw.state()
    assert centered.state()["schema"] == 2
    assert centered.state()["score_space"] == "candidate_centered"
    for memory in (raw, centered):
        restored = TeachingMemory.from_state(memory.state(), dim=64, identity=IDENTITY)
        query, candidates = percept(vector(0)), [percept(vector(1)), percept(vector(2))]
        assert restored.score(query, candidates, torch.zeros(2)) == memory.score(
            query, candidates, torch.zeros(2)
        )
        assert content_digest(restored.state()) == content_digest(memory.state())
        assert restored.describe()["score_space"] == memory.score_space


@pytest.mark.parametrize("invalid", [None, "unknown", "raw", 1, []])
def test_schema_two_requires_explicit_valid_centered_space(invalid):
    state = TeachingMemory(64, IDENTITY).state()
    if invalid is None:
        del state["score_space"]
    else:
        state["score_space"] = invalid
    with pytest.raises(ValueError, match="unsupported teaching state"):
        TeachingMemory.from_state(state, dim=64, identity=IDENTITY)


def test_centered_score_is_batched_and_matches_independent_complex_equations(monkeypatch):
    generator = torch.Generator().manual_seed(1983)
    raw = torch.randn((70, 64), generator=generator, dtype=torch.complex64)
    raw += 20 * vector(0)
    candidates = [percept(row) for row in raw]
    query = percept(raw[0] + 0.1 * vector(60))
    memory = TeachingMemory(64, IDENTITY)
    teach(memory, source=candidates[0], target=candidates[1])
    calls, original = [], torch.stack

    def stack(values, *args, **kwargs):
        calls.append(len(values))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(teaching.torch, "stack", stack)
    actual = memory.score(query, candidates, torch.zeros(len(candidates)))
    assert max(calls) <= teaching.BATCH_SIZE
    # Independent reference uses the complete small matrix only in this check.
    values = original([cue(p) for p in candidates]).to(torch.complex128)
    center = values.mean(0)
    values -= center
    values /= values.norm(dim=1, keepdim=True)
    q = cue(query).to(torch.complex128) - center
    q /= q.norm()
    source, target = values[0], values[1]
    activation = max(0.0, float((source.conj() @ q).real)) ** 4
    expected = (values.conj() @ (activation * target)).real
    assert actual["teaching_contributions"] == pytest.approx(expected.tolist(), abs=1e-12)
