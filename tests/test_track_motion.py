"""Measured track evidence and the existing selection policy on common Memory."""

from dataclasses import replace

import pytest
import torch

from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal
from cliste.core.vector_storage import VectorMember
from cliste.life.track_motion import TrackMotion


def test_track_evidence_survives_common_restart_and_missing_feedback():
    mind = Mind(Givens())
    motion = TrackMotion(mind)
    targets = [
        mind.admit_encoded(torch.full((mind.givens.dim,), fill, dtype=torch.complex64), ticks=0)
        for fill in (1, 1j, -1)
    ]
    mind.hold()
    held = mind.working
    attempts = [
        motion.remember((0, 0), (0.11, 0.22), (0, 0), end, episode=target)
        for target, end in zip(targets, (None, (0.05, 0), (0, 0)), strict=True)
    ]
    assert mind.working is held
    expected = dict(attempts=attempts[1:], successes=attempts[1:2], matched_attempts=attempts)
    assert motion.evidence((0, 0), (0.11, 0.22), (0.05, 0)) == expected
    assert motion.movement((0, 0), episode=targets[0]) is None
    assert motion.movement((0, 0), episode=targets[2])["occurrence"] == attempts[2]
    view = mind.memory.read_view()
    missing, measured, zero = motion.records(view)
    assert len(missing.values(view)) == 3 and missing.effect(view) is None
    assert byte_equal(
        measured.effect(view),
        motion.motor.translation(torch.tensor([0.05, 0.0], dtype=torch.float64)),
    )
    assert byte_equal(zero.effect(view), torch.ones(mind.givens.dim, dtype=torch.complex64))

    saved = mind.memory.state()
    with pytest.raises(ValueError, match="already has a movement"):
        motion.remember((0, 0), (0, 0), (0, 0), (0, 0), episode=targets[0])
    assert mind.memory.state()["digest"] == saved["digest"]
    motion.validate_checkpoint(saved)
    restored = TrackMotion(Mind(Givens(), memory=Memory.from_state(saved)))
    restored.validate()
    assert restored.evidence((0, 0), (0.11, 0.22), (0.05, 0)) == expected
    foreign = restored.history.read_view()
    with pytest.raises(ValueError, match="different learner history"):
        motion.records(foreign)
    with pytest.raises(ValueError, match="outside this captured history"):
        measured.effect(foreign)


def test_bounded_recall_retains_full_bank_counts_and_chronological_ties(monkeypatch):
    mind = Mind(Givens())
    motion = TrackMotion(mind)
    start = (0, 0)
    before, after = (0, 0), (0.001, 0.015)
    state = motion.motor.state(torch.tensor(start, dtype=torch.float64))
    displacement = motion.motor.translation(torch.tensor(after, dtype=torch.float64))
    records = []
    ordinals = []
    tracks = (-0.22, -0.22)
    for i in range(257):
        if i == 128:
            mind.admit_encoded(torch.ones(mind.givens.dim, dtype=torch.complex64))
        if i == 256:
            tracks = (0.22, 0.22)
        ordinals.append(motion.remember(start, tracks, before, after))
        transition, _ = motion.motor.transition(
            state,
            torch.tensor(tracks, dtype=torch.float64),
            torch.tensor(before, dtype=torch.float64),
            torch.tensor(after, dtype=torch.float64),
        )
        records.append(transition)
    reference = motion.motor.recall_tracks(
        torch.stack(records), state=state, effect=displacement, levels=motion.levels
    )
    assert reference is not None
    recall = motion.motor.recall_tracks
    seen = []

    def bounded(bank, **kwargs):
        seen.append(len(bank))
        return recall(bank, **kwargs)

    monkeypatch.setattr(motion.motor, "recall_tracks", bounded)
    actual = motion.movement(start, displacement=after)
    assert seen == [256, 1]
    assert actual["occurrence"] == ordinals[reference["occurrence"]] == ordinals[0]
    assert actual["matches"] == reference["matches"] == 257
    assert actual["tracks"] == reference["tracks"]
    assert actual["effect_similarity"] == pytest.approx(reference["effect_similarity"], abs=1e-6)
    assert motion.evidence(start, (-0.22, -0.22), after) == dict(
        attempts=ordinals[:-1], successes=ordinals[:-1], matched_attempts=ordinals[:-1]
    )


def test_track_member_can_join_generic_encounters_and_corrupt_claims_are_rejected():
    mind = Mind(Givens())
    motion = TrackMotion(mind)
    row = motion.remember((0, 0), (0.11, 0.22), (0, 0), (0.05, 0))
    members = mind.memory.members(mind.memory.whole_at(row))
    assert isinstance(members[0], VectorMember)
    # The same raw motion member also participates in unrestricted generic memory.
    mind.admit_encoded(
        [members[0], torch.ones(mind.givens.dim, dtype=torch.complex64)], projection=members[0]
    )
    assert len(motion.records()) == 1
    motion.validate_checkpoint(mind.memory.state())

    # A claimed complete transition with another producer must not be reinterpreted.
    action = members[1]
    assert isinstance(action, VectorMember)
    corrupted = [members[0], replace(action, producer=("foreign",)), *members[2:]]
    mind.admit_encoded(corrupted, projection=members[0])
    with pytest.raises(ValueError, match="incompatible track encounter representation"):
        motion.records()
    with pytest.raises(ValueError, match="incompatible track encounter representation"):
        motion.validate_checkpoint(mind.memory.state())


def test_invalid_measured_effect_detected_before_selection_or_checkpoint():
    mind = Mind(Givens())
    motion = TrackMotion(mind)
    row = motion.remember((0, 0), (0.11, 0.22), (0, 0), (0.05, 0))
    members = mind.memory.members(mind.memory.whole_at(row))
    assert isinstance(members[0], VectorMember) and isinstance(members[4], VectorMember)
    altered = replace(members[4], value=torch.ones(mind.givens.dim, dtype=torch.complex64))
    mind.admit_encoded([*members[:4], altered], projection=members[0])
    view = mind.memory.read_view()
    with pytest.raises(ValueError, match="differs from the measured endpoints"):
        motion.records(view)[1].effect(view)
    with pytest.raises(ValueError, match="differs from the measured endpoints"):
        motion.validate()
    with pytest.raises(ValueError, match="differs from the measured endpoints"):
        motion.movement((0, 0), displacement=(0.05, 0))
    with pytest.raises(ValueError, match="differs from the measured endpoints"):
        motion.evidence((0, 0), (0.11, 0.22), (0.05, 0))
    with pytest.raises(ValueError, match="differs from the measured endpoints"):
        motion.validate_checkpoint(mind.memory.state())


def test_direct_movement_recall_preserves_earlier_effect_after_linked_new_measurement():
    mind = Mind(Givens())
    motion = TrackMotion(mind)
    first = motion.remember((0, 0), (0.11, 0.22), (0, 0), (0.05, 0))
    following = motion.remember((0, 0), (-0.22, -0.22), (0, 0), (-0.05, 0), episode=first)
    assert motion.movement((0, 0), episode=first)["occurrence"] == first
    assert motion.movement((0, 0), episode=following)["occurrence"] == following


def test_narrow_fixture_uses_real_link_projection_and_requires_reference():
    mind = Mind(Givens(dim=64))
    motion = TrackMotion(mind)
    with pytest.raises(ValueError, match="actual learner width"):
        motion.remember((0, 0), (0, 0), (0, 0), (0, 0))
    target = mind.admit_encoded(torch.ones(mind.givens.dim, dtype=torch.complex64))
    prefix = mind.memory.read_view()
    row = motion.remember((0, 0), (0, 0), (0, 0), (0, 0), episode=target)
    assert motion.records(prefix) == ()
    assert byte_equal(mind.memory.projection_at(row), mind.memory.whole_at(target))
    motion.validate()
    motion.validate_checkpoint(mind.memory.state())
    assert motion.movement((0, 0), episode=target)["occurrence"] == row
