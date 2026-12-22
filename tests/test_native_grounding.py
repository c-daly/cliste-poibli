"""Grounding must transfer a taught distinction and preserve its evidence boundary."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from cliste.codecs.features import DensePercept
from cliste.native.grounding import GroundingMemory, RegionDescriptor
from cliste.native.reading import SequenceCodebook
from cliste.codecs.representation import dimension_vectors, region_count

IDENTITY = ("a" * 64, "b" * 64)
DIM = 64


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def vector(index, scale=1):
    value = torch.zeros(DIM, dtype=torch.complex64)
    value[index] = scale
    return value


def teach(memory, key=None, *, lesson_id="first", inverted=False):
    # Same intended feature, different incidental features; the contrast varies
    # context symmetrically so a held-out context cannot answer the test by ID.
    values = torch.stack(
        [vector(0) + vector(2), vector(0) - vector(2), vector(1) + vector(2), vector(1) - vector(2)]
    )
    signs = torch.tensor([1, 1, -1, -1]) * (-1 if inverted else 1)
    return memory.teach(
        vector(20) if key is None else key,
        values,
        signs,
        lesson_id=lesson_id,
        source_refs=["positive-a", "positive-b", "negative-a", "negative-b"],
    )


def candidates():
    return torch.stack([vector(0) + vector(3), vector(1) + vector(3)])


def test_taught_distinction_transfers_to_new_context_and_supplies_examples():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    result = memory.query(vector(20), candidates())
    assert result["resolved"] and result["status"] == "resolved"
    assert result["scores"][0] > 0.5 and result["scores"][1] < -0.5
    assert result["positive_support"][0]["source_ref"].startswith("positive")
    assert result["negative_support"][1]["source_ref"].startswith("negative")
    # A different sign on the novel context does not change the taught feature.
    reversed_context = candidates() - 2 * vector(3)
    assert memory.query(vector(20), reversed_context)["scores"] == result["scores"]


def test_new_word_enrollment_does_not_change_existing_concept():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    before = memory.query(vector(20), candidates())
    teach(memory, vector(21), lesson_id="new-word", inverted=True)
    assert memory.query(vector(20), candidates()) == dict(
        before,
        lexical_matches=[
            dict(concept_id="concept-000001", similarity=1.0),
            dict(concept_id="concept-000002", similarity=0.0),
        ],
    )
    assert memory.query(vector(21), candidates())["scores"][0] < -0.5
    assert memory.describe()["concept_count"] == 2


def test_revocation_and_correction_are_independent_and_persist():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    teach(memory, vector(21), lesson_id="other")
    other_before = memory.query(vector(21), candidates())
    memory.revoke("first")
    assert memory.query(vector(20), candidates())["status"] == "needs_contrast"
    teach(memory, lesson_id="corrected", inverted=True)
    assert memory.query(vector(20), candidates())["scores"][0] < -0.5
    assert memory.query(vector(21), candidates()) == other_before
    restored = GroundingMemory.from_state(memory.state(), dim=DIM, identity=IDENTITY)
    assert restored.query(vector(20), candidates()) == memory.query(vector(20), candidates())
    assert restored.describe()["active_lesson_count"] == 2
    assert restored.describe()["lesson_count"] == 3


def test_word_similarity_resolves_without_target_label_and_unknown_is_visible():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    result = memory.query(vector(20) + 0.1j * vector(25), candidates())
    assert result["status"] == "resolved" and 0.99 < result["lexical_similarity"] < 1
    unknown = memory.query(vector(25), candidates())
    assert unknown["status"] == "unknown_word"
    assert not unknown["resolved"] and unknown["scores"] == []
    assert unknown["concept_id"] is None


def test_actual_position_bound_reader_forms_keep_letter_order_distinct():
    codebook = SequenceCodebook(dim=512)
    memory = GroundingMemory(512, IDENTITY)
    examples = torch.eye(2, 512, dtype=torch.complex64)
    memory.teach(codebook.encode("cup"), examples, torch.tensor([1, -1]), lesson_id="first-word")
    assert memory.query(codebook.encode("cup"), examples)["scores"][0] > 0.9
    assert memory.query(codebook.encode("puc"), examples)["status"] == "unknown_word"
    memory.teach(codebook.encode("puc"), examples, torch.tensor([-1, 1]), lesson_id="new-word")
    assert memory.query(codebook.encode("puc"), examples)["scores"][0] < -0.9
    assert memory.query(codebook.encode("cup"), examples)["scores"][0] > 0.9


def test_needs_contrast_does_not_report_constant_all_positive_predictions():
    memory = GroundingMemory(DIM, IDENTITY)
    memory.teach(vector(20), vector(0)[None], torch.tensor([1]), lesson_id="positive")
    result = memory.query(vector(20), candidates())
    assert result["status"] == "needs_contrast" and result["scores"] == []
    assert result["positive_support"][0]["lesson_id"] == "positive"
    assert result["negative_support"] == [None, None]
    memory.teach(vector(20), vector(1)[None], torch.tensor([-1]), lesson_id="negative")
    assert memory.query(vector(20), candidates())["status"] == "resolved"
    assert memory.describe()["concept_count"] == 1


def test_provenance_never_affects_fitting_or_query_scores():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    saved = memory.state()
    saved["lessons"][0]["source_refs"] = ["answer-is-no"] * 4
    changed = GroundingMemory.from_state(saved, dim=DIM, identity=IDENTITY)
    assert (
        memory.query(vector(20), candidates())["scores"]
        == changed.query(vector(20), candidates())["scores"]
    )


def test_complex_phase_and_positive_rescaling_preserve_real_inner_product_semantics():
    memory = GroundingMemory(DIM, IDENTITY)
    phases = torch.polar(torch.ones(DIM), torch.linspace(-3, 3, DIM))
    visual = torch.stack([vector(0), vector(1)]) * phases
    memory.teach(vector(20), visual, torch.tensor([1, -1]), lesson_id="phase")
    scores = memory.query(5 * vector(20), visual * 1e38)["scores"]
    assert scores[0] > 0.9 and scores[1] < -0.9


def test_zero_vectors_are_explicit_no_signal_not_nan_or_support():
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    zero = torch.zeros(DIM, dtype=torch.complex64)
    assert memory.query(zero, candidates())["status"] == "no_signal_word"
    result = memory.query(vector(20), zero[None])
    assert result["no_signal_regions"] == [0] and result["scores"] == [0]
    assert result["positive_support"] == [None] and result["negative_support"] == [None]
    with pytest.raises(ValueError, match="no-signal"):
        memory.teach(vector(20), zero[None], torch.tensor([1]), lesson_id="zero")


def test_empty_memory_is_visible_and_state_is_independently_owned():
    memory = GroundingMemory(DIM, IDENTITY)
    assert memory.query(vector(20), candidates())["status"] == "empty"
    teach(memory)
    state = memory.state()
    restored = GroundingMemory.from_state(state, dim=DIM, identity=IDENTITY)
    expected = restored.query(vector(20), candidates())
    state["concepts"][0]["word_form"].zero_()
    state["lessons"][0]["vectors"].zero_()
    assert restored.query(vector(20), candidates()) == expected
    assert memory.query(vector(20), candidates()) == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("identity", ["c" * 64, "b" * 64]),
        ("dim", 128),
        ("descriptor", "another"),
        ("codebook", "another"),
    ],
)
def test_incompatible_saved_namespace_is_rejected(field, value):
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    state = memory.state()
    state[field] = value
    with pytest.raises(ValueError, match="unsupported"):
        GroundingMemory.from_state(state, dim=DIM, identity=IDENTITY)


@pytest.mark.parametrize(
    "corruption",
    ["nan", "zero", "dtype", "shape", "sign", "duplicate", "unknown_concept", "active", "refs"],
)
def test_malformed_saved_examples_do_not_silently_load(corruption):
    memory = GroundingMemory(DIM, IDENTITY)
    teach(memory)
    state = memory.state()
    lesson = state["lessons"][0]
    if corruption == "nan":
        lesson["vectors"][0, 0] = complex(float("nan"), 0)
    elif corruption == "zero":
        lesson["vectors"][0].zero_()
    elif corruption == "dtype":
        lesson["vectors"] = lesson["vectors"].to(torch.complex128)
    elif corruption == "shape":
        lesson["vectors"] = lesson["vectors"][:, :32]
    elif corruption == "sign":
        lesson["signs"][0] = 0
    elif corruption == "duplicate":
        state["lessons"].append(deepcopy(lesson))
    elif corruption == "unknown_concept":
        lesson["concept_id"] = "concept-999999"
    elif corruption == "active":
        lesson["active"] = "yes"
    else:
        lesson["source_refs"] = []
    with pytest.raises(ValueError):
        GroundingMemory.from_state(state, dim=DIM, identity=IDENTITY)


def test_invalid_teaching_is_transactional_and_duplicate_ids_are_rejected():
    memory = GroundingMemory(DIM, IDENTITY)
    with pytest.raises(ValueError, match="signs"):
        memory.teach(vector(20), candidates(), torch.tensor([1, 0]), lesson_id="bad")
    assert memory.describe()["concept_count"] == 0
    teach(memory)
    with pytest.raises(ValueError, match="already exists"):
        teach(memory)
    with pytest.raises(ValueError, match="unknown"):
        memory.revoke("missing")


def retained(width=256, height=64):
    raw = torch.zeros((region_count(height, width), DIM), dtype=torch.complex64)
    raw[:, 0] = torch.arange(len(raw)) + 1
    return DensePercept(
        dimension_vectors(height, width, DIM),
        torch.zeros(DIM, dtype=torch.complex128),
        raw,
        *IDENTITY,
    )


def codec_fixture():
    calls = []

    def hidden(raw, scale):
        calls.append(raw.clone())
        grid = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
        channels = torch.linspace(-1, 1, 256)[None, :, None, None]
        return grid * channels + raw[:, 0].real[:, None, None, None] / scale

    return (
        SimpleNamespace(
            ready=lambda: None,
            identity=IDENTITY,
            dim=DIM,
            device=torch.device("cpu"),
            model=SimpleNamespace(max_batch=2, scale=2.0, _net=SimpleNamespace(hidden=hidden)),
        ),
        calls,
    )


def test_descriptor_consumes_saved_vectors_in_bounded_batches_without_source_pixels():
    codec, calls = codec_fixture()
    percept = retained()
    descriptor = RegionDescriptor(codec)
    result = descriptor.encode(percept)
    assert [len(call) for call in calls] == [2, 2, 1]
    assert torch.equal(torch.cat(calls), percept.raw)
    assert result.shape == percept.raw.shape and result.dtype == torch.complex64
    torch.testing.assert_close(result.norm(dim=1), torch.ones(len(result)))
    changed = deepcopy(percept)
    changed.source_pixels = torch.full((3, 64, 256), 255)
    changed.annotation = "expected label"
    changed.overview.zero_()
    assert torch.equal(result, descriptor.encode(changed))
    changed.raw[0, 0] += 100
    assert not torch.equal(result[0], descriptor.encode(changed)[0])


def test_descriptor_matches_explicit_channel_moments_and_projection_is_reproducible():
    codec, _ = codec_fixture()
    percept = retained(64)
    descriptor = RegionDescriptor(codec)
    hidden = codec.model._net.hidden(percept.raw, codec.model.scale)
    moments = torch.cat([hidden.mean((-2, -1)), hidden.std((-2, -1), correction=0)], 1)
    expected = moments.to(torch.complex64) @ descriptor.projection
    expected = (
        expected.to(torch.complex128) / expected.to(torch.complex128).norm(dim=1, keepdim=True)
    ).to(torch.complex64)
    assert torch.equal(descriptor.encode(percept), expected)
    assert torch.equal(descriptor.encode(percept), RegionDescriptor(codec).encode(percept))
    alternative = RegionDescriptor(codec, seed=42)
    assert alternative.name != descriptor.name
    assert not torch.equal(alternative.encode(percept), expected)


def test_descriptor_rejects_mismatched_percepts_and_changes_to_its_codec():
    codec, _ = codec_fixture()
    descriptor = RegionDescriptor(codec)
    wrong = retained()
    wrong.state_sha256 = "c" * 64
    with pytest.raises(ValueError, match="identity"):
        descriptor.encode(wrong)
    codec.identity = ("c" * 64, IDENTITY[1])
    with pytest.raises(ValueError, match="identity"):
        descriptor.encode(retained())
    codec.identity = IDENTITY
    codec.dim = 128
    with pytest.raises(ValueError, match="dimension"):
        descriptor.encode(retained())
