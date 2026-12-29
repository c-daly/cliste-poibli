"""The sleep operation must discover structure without an author supplying groups."""

from itertools import product
import random

import pytest
import torch

from cliste.core import Memory, Mind
from cliste.core.givens import Givens
from cliste.core.sleep import sleep
from cliste.core.snapshot import load, save
from cliste.core.tensors import byte_equal
from cliste.core.vector_storage import VectorMember


def signals(n):
    gen = torch.Generator().manual_seed(1248)
    return torch.polar(torch.ones(n, 2048), torch.rand(n, 2048, generator=gen) * 6.28)


def leaves(parts):
    for part in parts:
        if isinstance(part, tuple):
            yield from leaves(part)
        else:
            yield part


def depth(part):
    return 1 + max(map(depth, part)) if isinstance(part, tuple) else 0


def test_sleep_regroups_familiar_parts_and_opens_them_after_restart(tmp_path):
    life = Mind.born(Givens(seed=17))
    m = life.memory
    x = signals(18)
    rows = [list(x[:16]) + [last] for last in x[16:]] * 6
    whole = m.observe_many(rows)[0]
    old = m.read_view()
    original = m.parts(whole)
    assert len(original) == 17
    clock = m.times
    report = sleep(life)
    assert report.member_joins == 15
    assert sleep(life).member_joins == report.member_joins
    assert len(m) == len(rows)
    assert byte_equal(m.times, clock)
    assert byte_equal(m.parts(whole), original)
    parts = m.consolidated_members(whole)
    assert len(parts) == 2 and depth(parts[0]) >= 4
    assert byte_equal(torch.stack(list(leaves(parts))), original)
    assert byte_equal(m.lookup([x[:2]])[0], m.wholes)

    # The discovered member goes through ordinary admission, then serves as
    # a cue alongside another actual experience. No dictionary at readback.
    a = m.observe([parts[0], x[17]])
    region, tail = m.parts(a)
    assert byte_equal(tail, x[17])
    later = m.observe([region, whole])
    assert byte_equal(m.lookup([torch.stack((region, whole))])[0], later[None])
    save(life, tmp_path)
    restored = load(tmp_path).memory
    assert byte_equal(restored.parts(later), torch.stack((region, whole)))
    assert byte_equal(restored.parts(whole), original)
    assert byte_equal(restored.parts(region), m.parts(region))
    assert byte_equal(restored.lookup([torch.stack((region, whole))])[0], later[None])
    assert byte_equal(torch.stack(list(leaves(restored.consolidated_members(whole)))), original)
    assert byte_equal(torch.stack(list(leaves(old.consolidated_members(whole)))), original)


@pytest.mark.parametrize("seed", [17, 89, 197])
def test_a_pair_loses_and_recovers_support_without_losing_a_trace(tmp_path, seed):
    a, b, c, d, e, f = signals(6)
    m = Memory(seed=seed)
    # Keep the per-side marginals in the same 1:2:2 proportions. In the
    # middle prefix the joint counts are exactly the independent product.
    linked = [[a, b], [c, d], [c, f], [e, d], [e, f]]
    cross = [[a, d], [a, f], [c, b], [e, b]] * 10 + linked[1:] * 15
    order = list(range(5))
    random.Random(seed).shuffle(order)
    exposure = [linked[i] for i in order] * 5
    whole = m.observe_many(exposure)[order.index(0)]
    prior = m.read_view()
    assert len(prior.consolidated_members(whole)) == 1
    m.observe_many(cross)
    assert len(m.consolidated_members(whole)) == 2
    assert len(prior.consolidated_members(whole)) == 1
    before = m.parts(whole)
    m.save(tmp_path / "history")
    restored = Memory.load(tmp_path / "history")
    assert len(restored.consolidated_members(whole)) == 2
    restored.observe_many(exposure)
    assert len(restored.consolidated_members(whole)) == 1
    assert byte_equal(restored.parts(whole), before)


def test_single_member_encounters_can_withdraw_a_join():
    a, b, c, d = signals(4)
    memory = Memory()
    whole = memory.observe_many([[a, b], [c, d]] * 6)[0]
    assert len(memory.consolidated_members(whole)) == 1

    # Separate sightings raise both marginals without adding any adjacent pairs.
    single = memory.observe_many([[a], [b]] * 100)[0]
    opened = memory.consolidated_members(whole)
    assert len(opened) == 2
    assert byte_equal(torch.stack(opened), memory.parts(whole))
    assert byte_equal(memory.consolidated_members(single)[0], a)


def test_reused_groups_can_join_despite_fresh_storage_identities():
    mind = Mind.born(Givens(seed=17))
    m = mind.memory
    a, b, c, d, e, f, g, h = signals(8)
    first, second, *_ = m.observe_many([[a, b], [c, d], [e, f], [e, h], [g, f], [g, h]] * 6)
    sleep(mind)
    (left,) = m.consolidated_members(first)
    (right,) = m.consolidated_members(second)
    # Each tail stays below min_pair. Only the two reused groups recur together.
    ids = m.observe_many([[left, right, tail] for tail in (a, c, e, g)] * 3)
    sleep(mind)
    for whole in ids:
        pair, tail = m.consolidated_members(whole)
        assert isinstance(pair, tuple)
        assert byte_equal(torch.stack([*pair, tail]), m.parts(whole))
        assert byte_equal(m.parts(pair[0]), torch.stack([a, b]))
        assert byte_equal(m.parts(pair[1]), torch.stack([c, d]))
    assert not byte_equal(m.parts(ids[0])[0], m.parts(ids[2])[0])


def test_changing_sleep_support_keeps_existing_reads_and_uses_the_new_dial():
    mind = Mind.born(Givens(min_pair=6))
    a, b, c, d = signals(4)
    whole = mind.memory.observe_many([[a, b], [c, d]] * 5)[0]
    old = mind.memory.read_view()
    assert sleep(mind).member_joins == 0
    mind.set_dials(min_pair=5)
    assert sleep(mind).member_joins == 1
    assert len(mind.memory.consolidated_members(whole)) == 1
    assert len(old.consolidated_members(whole)) == 2


def test_ties_keep_the_same_greedy_stop_as_text():
    # Once one of two equally supported pairs joins, the other has lift
    # exactly one. Preserve the unfavourable order case, too.
    a, b, c, d = signals(4)
    for first, second in (([a, b], [c, d]), ([c, d], [a, b])):
        m = Memory()
        front, back, *_ = m.observe_many([first, second] * 5)
        assert len(m.consolidated_members(front)) == 1
        assert len(m.consolidated_members(back)) == 2


def test_sleep_groups_moments_by_content_and_retains_every_occurrence(tmp_path):
    mind = Mind.born(Givens(seed=31))
    x = signals(8)
    for _ in range(7):
        for v in x:
            mind.perceive_state(v)
    bank = mind.memory
    original = bank.wholes
    assert len(original) == 56 and not byte_equal(original[0], original[8])
    assert sleep(mind).temporal_joins == 7
    opened = bank.consolidated_history()
    assert len(opened) == 7
    assert min(map(depth, opened)) >= 3
    assert byte_equal(torch.stack(list(leaves(opened))), original)
    save(mind, tmp_path)
    recovered = load(tmp_path).memory
    assert byte_equal(torch.stack(list(leaves(recovered.consolidated_history()))), original)
    assert byte_equal(recovered.times, bank.times)
    # These exact earlier whole identities can still be used as cues.
    new = recovered.observe([opened[0], opened[-1]])
    assert byte_equal(recovered.lookup([original[:2]])[0], new[None])
    assert recovered.member_count(new) == 2
    assert byte_equal(recovered.lookup([original[[0, 55]]])[0], new[None])


def test_identical_marginals_and_a_flat_pair_control():
    a, b, c, d = signals(4)
    x = Memory()
    ids = x.observe_many([list(row) for row in product((a, c), (b, d))] * 6)
    assert all(len(x.consolidated_members(w)) == 2 for w in ids)
    y = Memory()
    ids = y.observe_many([[a], [b, c], [d]] * 12)
    assert all(len(y.consolidated_members(w)) == y.member_count(w) for w in ids)
    # A single repeated moment is never paired across encounter boundaries
    # in the member stream.
    assert Memory().consolidated_history() == ()


def test_unchanged_surface_order_and_independent_ownership():
    a, b, c, d = signals(4)
    m = Memory()
    v = VectorMember(a, "test.signal")
    rows = m.observe_many([[v, b, c], [v, b, d]] * 6, projections=[b] * 12)
    read = m.consolidated_members(rows[0])
    assert isinstance(read[0], tuple)
    first, second, *rest = leaves(read)
    assert isinstance(first, VectorMember) and byte_equal(first.value, a)
    assert byte_equal(second, b) and byte_equal(rest[0], c)
    second.zero_()
    assert byte_equal(m.members(rows[0])[1], b)
