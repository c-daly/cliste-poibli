"""Exact source membership and learned replay revision invariants."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.replay_evidence import ReplayEvidence
from cliste.core.rows import Rows
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember


def life(meanings=False):
    g = Givens(seed=2, dim=64, time_dim=64)
    if meanings:
        g = replace(Givens.colour(seed=2), innate_vision="model.pt", innate_sha256="a" * 64)
    memory = Memory._with_context(Context(g))
    memory._replay_rows(Rows(g.dim), Rows(g.time_dim))
    return memory, ReplayEvidence(memory, meanings=meanings)


def basis(memory, index):
    result = torch.zeros(memory.dim, dtype=torch.complex64)
    result[index] = 1
    return result


def test_lazy_admission_and_actual_repeated_description_members(monkeypatch):
    memory, evidence = life()
    a, b = basis(memory, 1), basis(memory, 2)
    values = torch.stack((a, b, a))
    memory._admit_replay(b, 1)
    assert evidence.revision_state() is None and memory._flat is not None

    def forbid_view(*args, **kwargs):
        pytest.fail("preparing evidence captured the whole history")

    with monkeypatch.context() as patch:
        patch.setattr(memory, "_represented_view", forbid_view)
        parts = evidence.admission_members(None, values)
    values.zero_()
    memory._admit_replay(b, 1, evidence=parts)
    memory._admit_replay(a, 1, evidence=evidence.admission_members(None, a[None]))
    memory._admit_replay(a, 1, evidence=[VectorMember(b, "foreign-coordinate-space")])
    expected = torch.stack((a, b, a, a))
    assert byte_equal(evidence.description_rows, expected)
    retained = memory.members(memory.whole_at(1), start=1)
    assert all(isinstance(item, VectorMember) for item in retained)
    assert all(item.representation == evidence.description_representation for item in retained)
    assert byte_equal(torch.stack([item.decoded() for item in retained]), expected[:3])
    assert evidence.revision_state() == {"schema": 1, "description_count": 4, "records": []}


def test_explicit_zero_scene_and_missing_external_scene_are_distinct_evidence():
    memory, evidence = life(meanings=True)
    trace, scene = basis(memory, 0), basis(memory, 1)
    zero = torch.zeros_like(scene)
    memory._admit_replay(trace, 1, evidence=evidence.admission_members(zero, None))
    memory._admit_replay(trace, 1)
    memory._admit_replay(trace, 1, evidence=evidence.admission_members(scene, None))
    assert byte_equal(evidence.scene_rows, torch.stack((zero, zero, scene)))
    _, actual = memory.members(memory.whole_at(0))
    assert (
        isinstance(actual, VectorMember) and actual.representation == evidence.scene_representation
    )
    assert byte_equal(actual.decoded(), zero)
    assert memory.member_count(memory.whole_at(1)) == 1
    restored = ReplayEvidence(Memory.from_state(memory.state()), meanings=True)
    assert byte_equal(restored.scene_rows, evidence.scene_rows)


@pytest.mark.parametrize("damage", ["duplicate", "producer", "precision", "width"])
def test_invalid_scene_claim_cannot_partially_extend_derived_views(damage):
    memory, evidence = life(meanings=True)
    a, b = basis(memory, 0), basis(memory, 1)
    parts = evidence.admission_members(a, a[None])
    memory._admit_replay(b, 1, evidence=parts)
    before = evidence.scene_rows.clone(), evidence.description_rows.clone()
    memory._admit_replay(b, 1, evidence=evidence.admission_members(b, b[None]))
    scene = parts[0]
    if damage == "duplicate":
        bad = [scene, scene]
    else:
        value = scene.decoded()
        if damage == "precision":
            value = value.to(torch.complex128)
        elif damage == "width":
            value = value[:16]
        producer = ("foreign",) if damage == "producer" else scene.producer
        bad = [VectorMember(value, scene.representation, producer)]
    memory._admit_replay(b, 1, evidence=bad)
    with pytest.raises(ValueError, match="invalid replay evidence|duplicate or unexpected"):
        evidence.validate()
    assert evidence._watermark == 1 and len(evidence._references) == 1
    assert byte_equal(evidence._scenes.rows, before[0])
    assert byte_equal(evidence._descriptions.rows, before[1])


def test_revisions_distinguish_repeated_origins_and_restore_exact_vectors():
    memory, evidence = life()
    a, b, c = (basis(memory, index) for index in (1, 2, 3))
    memory._admit_replay(c, 1, evidence=evidence.admission_members(None, torch.stack((a, a, b))))
    memory._admit_replay(c, 1, evidence=evidence.admission_members(None, a[None]))
    original_rows = torch.stack((a, a, b, a))
    original = content_digest(memory.state())
    revised = torch.stack((b, a, b, c))
    evidence.replace_descriptions(revised)
    state = evidence.revision_state()
    records = state["records"]
    assert state["description_count"] == 4
    assert [(record["row"], record["member"]) for record in records] == [(0, 1), (1, 1)]
    assert records[0]["member_digest"] == records[1]["member_digest"]
    assert records[0]["whole_digest"] != records[1]["whole_digest"]
    assert content_digest(memory.state()) == original
    restored_memory = Memory.from_state(memory.state())
    restored = ReplayEvidence(restored_memory, meanings=False)
    restored.restore_revisions(state)
    records[0]["vector"].zero_()
    assert byte_equal(restored.description_rows, revised)
    assert byte_equal(evidence.description_rows, revised)
    assert content_digest(restored_memory.state()) == original
    # Fresh admission appends an original; clearing only the learned revisions
    # reopens the actual retained members in order.
    restored_memory._admit_replay(c, 1, evidence=restored.admission_members(None, c[None]))
    assert byte_equal(restored.description_rows, torch.cat((revised, c[None])))
    restored.restore_revisions({"schema": 1, "description_count": 5, "records": []})
    assert byte_equal(restored.description_rows, torch.cat((original_rows, c[None])))
    restored.replace_descriptions(torch.cat((revised, c[None])))
    restored.replace_descriptions(torch.cat((original_rows, c[None])))
    assert restored.revision_state()["records"] == []


@pytest.mark.parametrize(
    "damage", ["missing", "count", "duplicate", "member", "whole_digest", "member_digest", "vector"]
)
def test_wrong_revision_receipts_leave_prior_learned_state_unchanged(damage):
    memory, evidence = life()
    a, b = basis(memory, 0), basis(memory, 1)
    memory._admit_replay(a, 1, evidence=evidence.admission_members(None, a[None]))
    evidence.replace_descriptions(b[None])
    before = evidence.revision_state()
    broken = deepcopy(before)
    if damage == "missing":
        broken = None
    elif damage == "count":
        broken["description_count"] = 2
    elif damage == "duplicate":
        broken["records"].append(deepcopy(broken["records"][0]))
    elif damage == "member":
        broken["records"][0][damage] += 1
    elif damage == "vector":
        broken["records"][0][damage][0] = torch.nan
    else:
        broken["records"][0][damage] = "f" * 64
    with pytest.raises(ValueError):
        evidence.restore_revisions(broken)
    assert byte_equal(evidence.description_rows, b[None])
    assert content_digest(evidence.revision_state()) == content_digest(before)


def test_identical_whole_identity_with_different_original_does_not_accept_revision():
    memory, evidence = life()
    other, foreign = life()
    a, b = basis(memory, 1), basis(memory, 2)
    memory._admit_replay(a, 1, evidence=evidence.admission_members(None, a[None]))
    other._admit_replay(a, 1, evidence=foreign.admission_members(None, b[None]))
    assert byte_equal(memory.whole_at(0), other.whole_at(0))
    evidence.replace_descriptions(b[None])
    with pytest.raises(ValueError, match="foreign description revision source"):
        foreign.restore_revisions(evidence.revision_state())
    with pytest.raises(ValueError, match="different Memory"):
        foreign.restore_revisions(evidence.revision_state(), view=memory.read_view())
