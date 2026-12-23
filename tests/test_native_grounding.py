"""Grounding must transfer a taught distinction and preserve its evidence boundary."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from cliste.codecs.features import DensePercept
from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes
from cliste.core.vector_storage import VectorMember
from cliste.life.lesson_evidence import LessonEvidence
from cliste.life.grounding import GroundingMemory, RegionDescriptor, WORD_FORM, POSITIVE, NEGATIVE
from cliste.codecs.visual_reading import SequenceCodebook
from cliste.codecs.representation import dimension_vectors, region_count

IDENTITY = ("a" * 64, "b" * 64)
DIM = 64


def new_grounding(dim=DIM) -> GroundingMemory:
    return GroundingMemory(Mind(Givens(dim=dim, time_dim=dim)), IDENTITY)


def restore_grounding(state, common_state) -> GroundingMemory:
    history = Memory.from_state(common_state)
    mind = Mind(history.context.givens, memory=history)
    return GroundingMemory.from_state(state, mind=mind, identity=IDENTITY)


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
    memory = new_grounding()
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
    memory = new_grounding()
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
    memory = new_grounding()
    teach(memory)
    teach(memory, vector(21), lesson_id="other")
    other_before = memory.query(vector(21), candidates())
    memory.revoke("first")
    assert memory.query(vector(20), candidates())["status"] == "needs_contrast"
    teach(memory, lesson_id="corrected", inverted=True)
    assert memory.query(vector(20), candidates())["scores"][0] < -0.5
    assert memory.query(vector(21), candidates()) == other_before
    restored = restore_grounding(memory.state(), memory.history.state())
    assert restored.query(vector(20), candidates()) == memory.query(vector(20), candidates())
    assert restored.describe()["active_lesson_count"] == 2
    assert restored.describe()["lesson_count"] == 3


def test_word_similarity_resolves_without_target_label_and_unknown_is_visible():
    memory = new_grounding()
    teach(memory)
    result = memory.query(vector(20) + 0.1j * vector(25), candidates())
    assert result["status"] == "resolved" and 0.99 < result["lexical_similarity"] < 1
    unknown = memory.query(vector(25), candidates())
    assert unknown["status"] == "unknown_word"
    assert not unknown["resolved"] and unknown["scores"] == []
    assert unknown["concept_id"] is None


def test_actual_position_bound_reader_forms_keep_letter_order_distinct():
    codebook = SequenceCodebook(dim=512)
    memory = new_grounding(dim=512)
    examples = torch.eye(2, 512, dtype=torch.complex64)
    memory.teach(codebook.encode("cup"), examples, torch.tensor([1, -1]), lesson_id="first-word")
    assert memory.query(codebook.encode("cup"), examples)["scores"][0] > 0.9
    assert memory.query(codebook.encode("puc"), examples)["status"] == "unknown_word"
    memory.teach(codebook.encode("puc"), examples, torch.tensor([-1, 1]), lesson_id="new-word")
    assert memory.query(codebook.encode("puc"), examples)["scores"][0] < -0.9
    assert memory.query(codebook.encode("cup"), examples)["scores"][0] > 0.9


def test_needs_contrast_does_not_report_constant_all_positive_predictions():
    memory = new_grounding()
    memory.teach(vector(20), vector(0)[None], torch.tensor([1]), lesson_id="positive")
    result = memory.query(vector(20), candidates())
    assert result["status"] == "needs_contrast" and result["scores"] == []
    assert result["positive_support"][0]["lesson_id"] == "positive"
    assert result["negative_support"] == [None, None]
    memory.teach(vector(20), vector(1)[None], torch.tensor([-1]), lesson_id="negative")
    assert memory.query(vector(20), candidates())["status"] == "resolved"
    assert memory.describe()["concept_count"] == 1


def test_provenance_never_affects_fitting_or_query_scores():
    memory = new_grounding()
    teach(memory)
    saved = memory.state()
    saved["lessons"][0]["source_refs"] = ["answer-is-no"] * 4
    changed = restore_grounding(saved, memory.history.state())
    assert (
        memory.query(vector(20), candidates())["scores"]
        == changed.query(vector(20), candidates())["scores"]
    )


def test_complex_phase_and_positive_rescaling_preserve_real_inner_product_semantics():
    memory = new_grounding()
    phases = torch.polar(torch.ones(DIM), torch.linspace(-3, 3, DIM))
    visual = torch.stack([vector(0), vector(1)]) * phases
    memory.teach(vector(20), visual, torch.tensor([1, -1]), lesson_id="phase")
    scores = memory.query(5 * vector(20), visual * 1e38)["scores"]
    assert scores[0] > 0.9 and scores[1] < -0.9


def test_zero_vectors_are_explicit_no_signal_not_nan_or_support():
    memory = new_grounding()
    teach(memory)
    zero = torch.zeros(DIM, dtype=torch.complex64)
    assert memory.query(zero, candidates())["status"] == "no_signal_word"
    result = memory.query(vector(20), zero[None])
    assert result["no_signal_regions"] == [0] and result["scores"] == [0]
    assert result["positive_support"] == [None] and result["negative_support"] == [None]
    with pytest.raises(ValueError, match="no-signal"):
        memory.teach(vector(20), zero[None], torch.tensor([1]), lesson_id="zero")


def test_empty_memory_is_visible_and_state_is_independently_owned():
    memory = new_grounding()
    assert memory.query(vector(20), candidates())["status"] == "empty"
    teach(memory)
    state = memory.state()
    common_state = memory.history.state()
    restored = restore_grounding(state, common_state)
    expected = restored.query(vector(20), candidates())
    state["concepts"][0]["first_lesson"] = "missing"
    state["lessons"][0]["source_refs"].clear()
    state["lessons"][0]["evidence"]["digest"] = "changed"
    for item in common_state["state"]["typed"].values():
        item["value"].zero_()
    for tensor in restored.lesson_evidence("first"):
        tensor.zero_()
    assert tensor_bytes(memory.state()) == 0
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
    memory = new_grounding()
    teach(memory)
    state = memory.state()
    state[field] = value
    with pytest.raises(ValueError, match="unsupported"):
        restore_grounding(state, memory.history.state())


@pytest.mark.parametrize(
    "corruption",
    [
        "duplicate",
        "unknown_concept",
        "active",
        "refs",
        "digest",
        "row",
        "first_lesson",
        "duplicate_evidence",
        "concept_order",
    ],
)
def test_malformed_saved_metadata_does_not_silently_load(corruption):
    memory = new_grounding()
    teach(memory)
    teach(memory, vector(21), lesson_id="other")
    state = memory.state()
    lesson = state["lessons"][0]
    if corruption == "duplicate":
        state["lessons"].append(deepcopy(lesson))
    elif corruption == "unknown_concept":
        lesson["concept_id"] = "concept-999999"
    elif corruption == "active":
        lesson["active"] = "yes"
    elif corruption == "refs":
        lesson["source_refs"] = []
    elif corruption == "digest":
        lesson["evidence"]["digest"] = "bad"
    elif corruption == "row":
        lesson["evidence"]["row"] = 999
    elif corruption == "first_lesson":
        state["concepts"][0]["first_lesson"] = "other"
    elif corruption == "duplicate_evidence":
        state["lessons"][1]["evidence"] = dict(lesson["evidence"])
    else:
        state["concepts"].reverse()
    with pytest.raises(ValueError):
        restore_grounding(state, memory.history.state())


@pytest.mark.parametrize(
    "corruption", ["zero", "dtype", "shape", "sign", "producer", "word_order", "empty_examples"]
)
def test_malformed_common_evidence_is_rejected_even_with_actual_receipt(corruption):
    source = new_grounding()
    teach(source)
    state = source.state()
    reference = state["lessons"][0]["evidence"]
    members = list(source.history.members(source.history.whole_at(reference["row"])))
    member = members[1]
    assert isinstance(member, VectorMember)
    assert isinstance(member.value, torch.Tensor)
    if corruption == "zero":
        members[1] = replace(member, value=torch.zeros_like(member.value))
    elif corruption == "dtype":
        members[1] = replace(member, value=member.value.to(torch.complex128))
    elif corruption == "shape":
        members[1] = replace(member, value=member.value[:32])
    elif corruption == "sign":
        members[1] = replace(member, representation="unqualified")
    elif corruption == "producer":
        members[1] = replace(member, producer=("foreign",))
    elif corruption == "word_order":
        members[0], members[1] = members[1], members[0]
    else:
        members = members[:1]
    target = new_grounding()
    state["lessons"][0]["evidence"] = LessonEvidence(target.mind).admit(members)
    with pytest.raises(ValueError):
        restore_grounding(state, target.history.state())


def test_nonfinite_checkpoint_evidence_is_rejected():
    memory = new_grounding()
    teach(memory)
    checkpoint = memory.history.state()
    for member in checkpoint["state"]["typed"].values():
        if member["representation"] == POSITIVE:
            member["value"][0] = complex(float("nan"), 0)
            break
    checkpoint["digest"] = content_digest(checkpoint["state"])
    with pytest.raises(ValueError):
        restore_grounding(memory.state(), checkpoint)


def test_same_ordinal_different_payload_does_not_validate_as_grounding():
    first, second = new_grounding(), new_grounding()
    teach(first)
    teach(second, inverted=True)
    assert torch.equal(first.history.whole_at(0), second.history.whole_at(0))
    with pytest.raises(ValueError, match="receipt"):
        restore_grounding(first.state(), second.history.state())


def test_grounding_admits_signed_evidence_and_keeps_it_through_revocation_and_replay():
    source, replay = new_grounding(dim=2048), new_grounding(dim=2048)
    rng = torch.Generator().manual_seed(0)
    key = torch.randn(2048, dtype=torch.complex64, generator=rng)
    visual = torch.randn(32, 2048, dtype=torch.complex64, generator=rng)
    visual *= torch.exp(torch.randn(32, 1, generator=rng) * 5)
    signs = torch.tensor([1, -1] * 16)
    for memory in (source, replay):
        memory.mind.admit_encoded(torch.ones(2048, dtype=torch.complex64), ticks=7)
        memory.mind.hold()
    working = source.mind.working
    source.teach(key, visual, signs, lesson_id="first")
    assert source.mind.working is working
    state = source.state()
    assert state["schema"] == 2 and tensor_bytes(state) == 0
    row = state["lessons"][0]["evidence"]["row"]
    assert row == 1
    assert byte_equal(source.history.time_at(0), source.history.time_at(row))
    members = source.history.members(source.history.whole_at(row))
    word_evidence, visual_evidence, sign_evidence = source.lesson_evidence("first")
    assert members[0].representation == WORD_FORM
    assert torch.equal(members[0].value, word_evidence)
    assert [item.representation for item in members[1:]] == [POSITIVE, NEGATIVE] * 16
    assert all(byte_equal(item.value, vector) for item, vector in zip(members[1:], visual_evidence))
    assert torch.equal(sign_evidence, signs.to(torch.float64))
    history_digest = source.history.state()["digest"]
    source.query(key, visual[:4])
    source.revoke("first")
    assert source.history.state()["digest"] == history_digest
    assert byte_equal(source.lesson_evidence("first")[0], word_evidence)
    replay.replay_lesson(source, "first")
    assert replay.state()["lessons"][0]["active"]
    replay.revoke("first")
    assert replay.state() == source.state()
    assert replay.history.state()["digest"] == history_digest
    assert all(
        byte_equal(x, y)
        for x, y in zip(
            replay.lesson_evidence("first"), (word_evidence, visual_evidence, sign_evidence)
        )
    )


def test_grounding_replay_rejects_mismatched_concept_enrollment_before_admission():
    source, replay = new_grounding(), new_grounding()
    teach(source)
    teach(source, lesson_id="later-lesson", inverted=True)
    teach(source, vector(21), lesson_id="other-concept")
    checkpoint = replay.history.state()["digest"]
    state = replay.state()
    for lesson_id in ("later-lesson", "other-concept"):
        with pytest.raises(ValueError, match="original enrollment"):
            replay.replay_lesson(source, lesson_id)
        assert replay.history.state()["digest"] == checkpoint
        assert replay.state() == state
    for lesson_id in ("first", "later-lesson", "other-concept"):
        replay.replay_lesson(source, lesson_id)
    assert replay.state() == source.state()
    assert replay.history.state()["digest"] == source.history.state()["digest"]


def test_invalid_teaching_is_transactional_and_duplicate_ids_are_rejected():
    memory = new_grounding()
    with pytest.raises(ValueError, match="signs"):
        memory.teach(vector(20), candidates(), torch.tensor([1, 0]), lesson_id="bad")
    assert memory.describe()["concept_count"] == 0
    assert len(memory.history) == 0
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
