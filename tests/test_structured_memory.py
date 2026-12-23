"""Regression checks for structural membership within a single timed encounter."""

import pytest
import torch

from cliste.core import Memory
from cliste.core.episodes import Episodes
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.rows import Rows
from cliste.core.similarity import cosine
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vsa import bundle


@pytest.fixture
def cues():
    generator = torch.Generator().manual_seed(8210)
    return torch.polar(torch.ones(7, 2048), torch.rand(7, 2048, generator=generator) * 6.28)


def test_nested_members_are_independent_states_with_one_encounter(cues):
    a, b, c, d, missing, *_ = cues
    memory = Memory(seed=917)
    time = memory.future(7)
    whole = memory.observe([[a, [b[None], a], a, c], d, b], ticks=7)
    group, _, _ = memory.parts(whole)
    _, inner, _, _ = memory.parts(group)

    assert len(memory) == 1
    assert byte_equal(memory.wholes, whole[None])
    assert byte_equal(memory.whole_at(0), whole)
    assert byte_equal(memory.times, time[None])
    assert len(memory.states) == 7  # four distinct leaves, two groups, one occurrence
    assert byte_equal(memory.parts(whole), torch.stack((group, d, b)))
    assert byte_equal(memory.parts(group), torch.stack((a, inner, a, c)))
    assert byte_equal(memory.parts(inner), torch.stack((b, a)))
    assert byte_equal(next(memory.nested(whole)), memory.parts(group))
    assert byte_equal(next(memory.nested(group)), memory.parts(inner))
    for part in (a, b, c, d, group, inner):
        assert byte_equal(memory.recall(part), part[None])
        assert byte_equal(memory.lookup([part])[0], whole[None])
    assert not len(memory.lookup([missing])[0])
    assert not len(memory.lookup([torch.stack((b, missing))])[0])
    assert memory.scores(a, experiences=True).shape == (1, 1)
    with pytest.raises(IndexError):
        memory.whole_at(1)


def test_identical_groups_have_distinct_identities_and_tied_occurrences(cues):
    a, b, c, d, *_ = cues
    memory = Memory()
    left = memory.observe([[a, b], c], ticks=5)
    right = memory.observe([[a, b], c], ticks=0)
    left_group = memory.parts(left)[0]
    right_group = memory.parts(right)[0]

    assert not byte_equal(left_group, right_group)
    assert not byte_equal(left, right)
    assert len(memory.states) == 7
    assert byte_equal(memory.parts(left_group), torch.stack((a, b)))
    assert byte_equal(memory.parts(right_group), torch.stack((a, b)))
    assert byte_equal(memory.times[0], memory.times[1])
    assert {content_digest(w) for w in memory.lookup([a])[0]} == {
        content_digest(left),
        content_digest(right),
    }
    assert byte_equal(memory.lookup([left_group])[0], left[None])
    assert byte_equal(memory.lookup([right_group])[0], right[None])
    reused = memory.observe(torch.stack((left_group, d)), ticks=4)
    assert len(memory) == 3
    assert len(memory.states) == 9
    assert byte_equal(memory.parts(reused), torch.stack((left_group, d)))
    assert byte_equal(next(memory.nested(reused)), torch.stack((a, b)))
    assert {content_digest(w) for w in memory.lookup([b])[0]} == {
        content_digest(left),
        content_digest(right),
        content_digest(reused),
    }
    assert byte_equal(memory.lookup([torch.stack((a, d))])[0], reused[None])


def test_timed_occurrences_remain_opaque_references_in_structural_groups(cues):
    x, y, z, *_ = cues
    memory = Memory()
    earlier = memory.observe(x, ticks=0)
    outer = memory.observe([[earlier, y], z], ticks=0)
    group = memory.parts(outer)[0]

    assert byte_equal(memory.wholes, torch.stack((earlier, outer)))
    assert byte_equal(memory.times[0], memory.times[1])
    assert byte_equal(memory.parts(group), torch.stack((earlier, y)))
    assert byte_equal(next(memory.nested(group)), x[None])
    assert byte_equal(memory.lookup([x])[0], earlier[None])
    assert byte_equal(memory.lookup([y])[0], outer[None])
    assert byte_equal(memory.lookup([group])[0], outer[None])
    assert {content_digest(w) for w in memory.lookup([earlier])[0]} == {
        content_digest(earlier),
        content_digest(outer),
    }


def test_grouped_candidates_use_cosine_evidence_for_noisy_joint_cues(cues):
    a, b, c, d, e, noise, *_ = cues
    memory = Memory()
    left = memory.observe([[a, b, a], c])
    right = memory.observe([[a, d], e])
    left_group, _ = memory.parts(left)
    right_group, _ = memory.parts(right)
    question = torch.stack((a + 0.1 * noise, d - 0.05 * noise))

    # Independent direct score over the whole, its group identity and its
    # distinct leaves. The duplicate a in the left group gives no extra vote.
    evidence = (
        torch.stack((left, left_group, a, b, c)),
        torch.stack((right, right_group, a, d, e)),
    )
    expected = torch.stack(
        [
            cosine(question.to(torch.complex128), rows.to(torch.complex128)).amax(1)
            for rows in evidence
        ],
        dim=1,
    )
    torch.testing.assert_close(memory.scores(question, experiences=True), expected)
    assert byte_equal(memory.recall(question, experiences=True, minimum=0.9), right[None])


def test_deep_shared_group_scores_match_distinct_evidence_oracle(cues):
    a, b, c, noise, *_ = cues
    memory = Memory()
    earlier = memory.observe(b)
    outer = memory.observe([[a, earlier], c])
    group = memory.parts(outer)[0]
    roots = [outer]
    groups = [group]
    for _ in range(31):
        # The same structure occurs twice inside each new group. The distinct
        # evidence set grows linearly even though leaf multiplicity doubles.
        outer = memory.observe([[group, group], c])
        group = memory.parts(outer)[0]
        roots.append(outer)
        groups.append(group)

    evidence = [torch.stack((earlier, b))]
    for index, root in enumerate(roots):
        evidence.append(torch.stack((root, a, earlier, c, *groups[: index + 1])))
    question = torch.stack((a, b, earlier, group, c + 0.07 * noise))
    expected = torch.stack(
        [
            cosine(question.to(torch.complex128), rows.to(torch.complex128)).amax(1)
            for rows in evidence
        ],
        dim=1,
    )
    torch.testing.assert_close(memory.scores(question, experiences=True), expected)
    assert len(memory) == len(roots) + 1
    assert len(memory.states) == 2 * len(roots) + 4
    assert {content_digest(w) for w in memory.lookup([a])[0]} == {content_digest(w) for w in roots}
    assert byte_equal(memory.lookup([b])[0], earlier[None])
    assert {content_digest(w) for w in memory.lookup([earlier])[0]} == {
        content_digest(w) for w in (earlier, *roots)
    }
    assert byte_equal(memory.lookup([group])[0], roots[-1][None])


@pytest.mark.parametrize("blend", [0.0, 1.0])
def test_structural_projection_matches_flat_encounter_and_clock(cues, blend):
    a, b, c, d, e, *_ = cues
    settings = Givens(seed=137, blend_scale=blend)
    grouped = Mind.born(settings)
    flat = Mind.born(settings)
    old = grouped.memory.observe(e, ticks=3)
    assert byte_equal(flat.memory.observe(e, ticks=3), old)
    outer = grouped.memory.observe([[a, [b, a], old], c], ticks=5)
    group = grouped.memory.parts(outer)[0]
    content = torch.stack((a, b, a, old, c))
    flat.memory.observe(content, ticks=5)
    # Grouped raw summation may reduce floating-point constituents in a
    # different order. Compare the actual projection and temporal blend.
    torch.testing.assert_close(grouped.episodes.bank[1], bundle(content))
    torch.testing.assert_close(grouped.episodes.bank, flat.episodes.bank)
    torch.testing.assert_close(grouped.memory.times, flat.memory.times, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grouped.context.vector, flat.context.vector, atol=1e-6, rtol=1e-6)
    assert grouped.now_tick() == flat.now_tick() == 8

    grouped.memory.observe(torch.stack((group, group, d)), ticks=4)
    flat.memory.observe(torch.stack((a, b, a, old, a, b, a, old, d)), ticks=4)
    torch.testing.assert_close(grouped.episodes.bank, flat.episodes.bank)
    torch.testing.assert_close(grouped.memory.times, flat.memory.times, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grouped.context.vector, flat.context.vector, atol=1e-6, rtol=1e-6)
    assert grouped.now_tick() == flat.now_tick() == 12


def test_group_identity_reserves_later_literal_members(cues):
    a, b, c, *_ = cues
    control = Memory(seed=87)
    foreign = control.observe(c)  # next whole phasor generated by this seed
    memory = Memory(seed=87)
    whole = memory.observe([[a, b], foreign])
    group, supplied = memory.parts(whole)

    assert byte_equal(supplied, foreign)
    assert not byte_equal(group, supplied)
    assert byte_equal(memory.parts(group), torch.stack((a, b)))
    with pytest.raises(ValueError, match="unknown whole"):
        memory.parts(supplied)
    assert byte_equal(memory.lookup([supplied])[0], whole[None])


def test_failed_group_admission_keeps_prior_history_and_next_identity(monkeypatch, cues):
    a, b, c, d, *_ = cues
    memory = Memory(seed=12)
    control = Memory(seed=12)
    for life in (memory, control):
        life.observe([[a, b], c], ticks=2)
    clock = memory.context.vector.clone()
    state = memory._association_state()
    wholes = memory.wholes
    times = memory.times
    stage = Rows.stage
    staged_states = []

    def fail(column, rows, count=None):
        if column is memory._times:
            assert staged_states
            raise RuntimeError("injected time-stage failure")
        result = stage(column, rows, count)
        if column is memory._states:
            staged_states.append(result)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Rows, "stage", fail)
        with pytest.raises(RuntimeError, match="injected"):
            memory.observe([[a, [b, d]], c], ticks=4)
    assert len(memory) == 1
    assert byte_equal(memory.wholes, wholes)
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.vector, clock)
    assert content_digest(memory._association_state()) == content_digest(state)
    assert byte_equal(
        memory.observe([[a, [b, d]], c], ticks=4),
        control.observe([[a, [b, d]], c], ticks=4),
    )
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )
    assert byte_equal(memory.times, control.times)
    assert byte_equal(memory.context.vector, control.context.vector)


def test_invalid_nested_tree_cannot_publish_members_or_advance_time(cues):
    a, b, c, *_ = cues
    memory = Memory(seed=21)
    control = Memory(seed=21)
    cycle = [a]
    cycle.append(cycle)
    invalid = (
        [],
        [[a, b], []],
        [[a, b], [c[:16]]],
        [[a, b], c.to(torch.complex128)],
        [[a, b], torch.stack((b, c))],
        cycle,
    )
    clock = memory.context.vector.clone()
    state = content_digest(memory._association_state())
    for parts in invalid:
        with pytest.raises(ValueError):
            memory.observe(parts, ticks=7)
        assert not len(memory)
        assert not len(memory.states)
        assert byte_equal(memory.context.vector, clock)
        assert content_digest(memory._association_state()) == state
    with pytest.raises(ValueError):
        memory.observe([[a, b], c], ticks=-1)
    assert byte_equal(memory.observe([[a, b], c]), control.observe([[a, b], c]))


def test_nonfinite_structural_projection_rejected_without_clock_blending(cues):
    a, b, *_ = cues
    huge = torch.full_like(a, 3e38)
    assert torch.isfinite(huge).all()
    memory = Memory(seed=21)
    control = Memory(seed=21)
    # Both literals are finite. Their structural sum exceeds complex64 range.
    clock = memory.context.vector.clone()
    state = content_digest(memory._association_state())
    with pytest.raises(ValueError, match="nonfinite structural projection"):
        memory.observe([[huge, huge], a], ticks=7)
    assert not len(memory)
    assert not len(memory.states)
    assert byte_equal(memory.context.vector, clock)
    assert content_digest(memory._association_state()) == state

    for life in (memory, control):
        life.observe([[huge], a], ticks=2)
    whole = memory.whole_at(0)
    group = memory.parts(whole)[0]
    clock = memory.context.vector.clone()
    state = content_digest(memory._association_state())
    times = memory.times
    # An ordinary tensor may reference an existing structural group, so this
    # otherwise flat input also needs the structural projection check.
    with pytest.raises(ValueError, match="nonfinite structural projection"):
        memory.observe(torch.stack((group, group)), ticks=7)
    assert len(memory) == 1
    assert byte_equal(memory.wholes, whole[None])
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.vector, clock)
    assert content_digest(memory._association_state()) == state
    assert byte_equal(memory.observe([[a, b]]), control.observe([[a, b]]))
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )


def test_schema3_rejects_overflowing_projection_of_finite_members(tmp_path, cues):
    a, b, c, *_ = cues
    memory = Memory()
    memory.observe([[a, b], c])
    path = tmp_path / "original"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    state = payload["state"]
    root = state["occurrences"][0]
    group = state["links"][root][0]
    left, right = state["links"][group]
    # Distinct finite vectors retain valid membership and state uniqueness,
    # yet their projected sum overflows. Rehash to exercise semantic checks.
    state["vectors"][left].fill_(3e38)
    state["vectors"][right].fill_(2.9e38)
    assert torch.isfinite(state["vectors"]).all()
    payload["digest"] = content_digest(state)
    corrupt = tmp_path / "overflow"
    torch.save(payload, corrupt)
    with pytest.raises(ValueError, match="nonfinite structural projection"):
        Memory.load(corrupt)


@pytest.mark.parametrize("damage", ["membership", "rng"])
def test_failed_episode_restore_preserves_caller_supplied_empty_memory(cues, damage):
    a, b, c, *_ = cues
    source = Mind.from_memory(Memory(seed=71))
    root = source.memory.observe([[a, b], c], ticks=5)
    state = source.episodes.state()
    associations = state["associations"]
    if damage == "membership":
        root_slot = associations["occurrences"][0]
        group = associations["links"][root_slot][0]
        associations["links"][group] += (group,)
    else:
        associations["rng"] = torch.zeros(5, dtype=torch.uint8)
    memory = Memory(seed=71)
    control = Memory(seed=71)
    before = content_digest(memory._association_state())
    clock = memory.context.vector.clone()

    with pytest.raises((ValueError, RuntimeError)):
        Episodes.from_state(memory.dim, state, time_dim=memory.dim, memory=memory)
    assert not len(memory)
    assert not len(memory.wholes)
    assert not len(memory.states)
    assert not len(memory.times)
    assert byte_equal(memory.context.vector, clock)
    assert content_digest(memory._association_state()) == before
    assert byte_equal(memory.observe([[a, b], c], ticks=5), root)
    assert content_digest(memory._association_state()) == content_digest(
        source.memory._association_state()
    )
    assert byte_equal(memory.wholes[0], control.observe([[a, b], c], ticks=5))
    assert byte_equal(memory.times, control.times)
    assert byte_equal(memory.context.vector, control.context.vector)


def test_legacy_flat_replay_is_indexed_with_its_original_times(cues):
    a, b, c, d, *_ = cues
    settings = Givens(seed=83)
    grouped = Mind.born(settings)
    control = Mind.born(settings)
    for life in (grouped, control):
        life.perceive_state(a)
        life.perceive_state(b)
    bank = grouped.episodes.bank.clone()
    times = grouped.memory.times
    assert grouped.memory._flat is not None
    old_wholes = control.memory.wholes

    new = grouped.memory.observe([[c, a], d], ticks=4)
    assert len(grouped.memory) == grouped.episodes.size == 3
    assert grouped.memory._flat is None
    assert byte_equal(grouped.memory.wholes[:2], old_wholes)
    assert byte_equal(grouped.memory.times[:2], times)
    assert byte_equal(grouped.episodes.bank[:2], bank)
    torch.testing.assert_close(grouped.episodes.bank[2], bundle(torch.stack((c, a, d))))
    assert byte_equal(grouped.memory.whole_at(2), new)


@pytest.mark.parametrize("width", [64, 2048])
def test_grouped_schema_roundtrip_keeps_roles_links_and_next_admission(tmp_path, cues, width):
    a, b, c, d, *_ = cues[:, :width].contiguous()
    memory = Memory(dim=width, seed=51)
    earlier = memory.observe(a, ticks=4)
    outer = memory.observe([[earlier, [b, c], b], d], ticks=7)
    group = memory.parts(outer)[0]
    inner = memory.parts(group)[1]
    path = tmp_path / "grouped"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == 3
    assert "givens" in payload["state"]
    assert isinstance(payload["state"]["occurrences"], tuple)
    assert len(payload["state"]["occurrences"]) == 2
    restored = Memory.load(path)

    assert restored.dim == width
    assert byte_equal(restored.wholes, memory.wholes)
    assert byte_equal(restored.states, memory.states)
    assert byte_equal(restored.times, memory.times)
    assert byte_equal(restored.context.vector, memory.context.vector)
    assert byte_equal(restored.parts(inner), torch.stack((b, c)))
    assert byte_equal(restored.parts(group), torch.stack((earlier, inner, b)))
    assert byte_equal(restored.lookup([b])[0], outer[None])
    assert byte_equal(restored.lookup([a])[0], earlier[None])
    assert byte_equal(
        memory.observe([[d, group], a], ticks=0),
        restored.observe([[d, group], a], ticks=0),
    )
    assert content_digest(restored._association_state()) == content_digest(
        memory._association_state()
    )
    assert byte_equal(restored.times, memory.times)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "empty",
        "short",
        "duplicate",
        "reversed",
        "nonlink",
        "bool",
        "wrong_role",
        "cycle",
        "orphan",
        "delayed_group",
        "legacy_1",
        "legacy_2",
    ],
)
def test_grouped_checkpoint_validates_role_and_membership_with_updated_digest(
    tmp_path, cues, damage
):
    a, b, c, d, *_ = cues
    memory = Memory()
    memory.observe([[a, b], c])
    memory.observe([a, [b, d]])
    path = tmp_path / "original"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    state = payload["state"]
    first, second = state["occurrences"]
    first_group = state["links"][first][0]

    if damage == "missing":
        del state["occurrences"]
    elif damage == "empty":
        state["occurrences"] = ()
    elif damage == "short":
        state["occurrences"] = (first,)
    elif damage == "duplicate":
        state["occurrences"] = (first, first)
    elif damage == "reversed":
        state["occurrences"] = (second, first)
    elif damage == "nonlink":
        state["occurrences"] = (0, second)
    elif damage == "bool":
        state["occurrences"] = (False, second)
    elif damage == "wrong_role":
        state["occurrences"] = (first_group, second)
    elif damage == "cycle":
        state["links"][first_group] += (first_group,)
    elif damage == "orphan":
        state["links"][first] = (state["links"][first][1],)
    elif damage == "delayed_group":
        # All nodes remain reachable in the final graph, but the group
        # allocated during the first encounter only becomes a member later.
        state["links"][first] = (state["links"][first][1],)
        state["links"][second] += (first_group,)
    elif damage == "legacy_1":
        payload["schema"] = 1
        del state["givens"]
    else:
        payload["schema"] = 2
    payload["digest"] = content_digest(state)
    corrupt = tmp_path / "corrupt"
    torch.save(payload, corrupt)
    with pytest.raises(ValueError):
        Memory.load(corrupt)
