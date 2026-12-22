"""The batched hot path of sleep pinned against the per-item code it replaced.

Each reference below is the per-item implementation as it stood before batching, kept here
verbatim in substance: the batched code must give the same discrete outcomes (which units,
which rows, which ticks) and the same vectors to floating-point tolerance.
"""

import dataclasses
import math
import random

import pytest
import torch

from cliste.core import recall
from cliste.core.givens import Atoms, Givens, turn
from cliste.core.mind import Mind
from cliste.core.recall import context_of, cos
from cliste.core.replay import ReplayReport, _collect, _moments, replay
from cliste.core.text import MAX_PLACES, Units

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ---- references: the per-item code before batching
def ref_describe(units, ids):
    idx = torch.tensor(ids, dtype=torch.long, device=units.device)
    places = turn(units.atoms.place, torch.arange(len(ids)))
    return (units.normed[idx] * places).sum(0) * math.sqrt(units.givens.dim)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def ref_read_descriptions(units, descriptions):
    units_t = units.normed.conj().T
    out = []
    for s in range(0, len(descriptions), 16):
        block = descriptions[s : s + 16]
        seqs = [[] for _ in range(len(block))]
        first = [None] * len(block)
        alive = list(range(len(block)))
        for k in range(MAX_PLACES):
            if not alive:
                break
            probe = _unit(block[alive] * turn(units.atoms.place, -k))
            best, which = (probe @ units_t).real.max(1)
            still = []
            for r, b, w in zip(alive, best.tolist(), which.tolist()):
                start = first[r]
                if start is None:
                    first[r] = start = b
                if b < 0.5 * start:
                    continue
                seqs[r].append(w)
                still.append(r)
            alive = still
        out.extend(seqs)
    return out


def ref_when_of(mind, contexts, lo, hi):
    ctx = mind.context
    contexts = contexts.to(mind.device)
    coarse = ctx.clock & (ctx.taus > 1)
    if not bool(coarse.any()):
        coarse = ctx.clock
    probe = recall._unit(contexts[:, coarse])
    b = len(contexts)
    best = torch.full((b,), -float("inf"), device=mind.device)
    arg = torch.full((b,), lo, dtype=torch.long, device=mind.device)
    for start in range(lo, hi + 1, 65_536):
        ts = torch.arange(start, min(start + 65_536, hi + 1), device=mind.device)
        score = (probe @ ctx.ahead(ts, coarse).conj().T).real
        value, index = score.max(1)
        better = value > best
        best = torch.where(better, value, best)
        arg = torch.where(better, ts[index], arg)
    span = torch.arange(-32, 33, device=mind.device)
    ts = (arg[:, None] + span[None]).clamp(lo, hi)
    cand = ctx.ahead(ts.flatten(), ctx.clock).reshape(b, len(span), -1)
    fine = contexts[:, ctx.clock]
    score = (cand.conj() * fine[:, None]).real.sum(-1)
    return ts[torch.arange(b, device=mind.device), score.argmax(1)]


def ref_nearest(mind, rows, ticks, tick, direction):
    ctx = mind.context
    probe = ctx.ahead(ticks, ctx.clock)
    held = mind.episodes.times[rows][:, ctx.clock]
    confirmed = (recall._unit(held) * recall._unit(probe).conj()).real.sum(1) >= 0.5
    ok = confirmed & (direction * (ticks - tick) > 0)
    if not bool(ok.any()):
        return None
    dist = torch.where(ok, (ticks - tick).abs(), torch.full_like(ticks, 2**62))
    i = int(dist.argmin())
    return int(rows[i]), int(ticks[i])


def ref_step(mind, row, tick, context, direction, lo, hi):
    ctx, times = mind.context, mind.episodes.times
    if len(times) < 2:
        return None
    k = 0
    while True:
        room = (hi - tick) if direction > 0 else (tick - lo)
        delta = min(2**k, room)
        if delta <= 0:
            return None
        probe = context * ctx.ahead(direction * delta)
        dims = ctx.taus >= max(1.0, delta / 2)
        sims = cos(probe[None], times, dims)[0]
        sims[row] = -float("inf")
        top = sims.topk(min(8, len(times) - 1)).indices
        a, b = sorted((tick + direction, tick + direction * min(2 * delta, room)))
        ts = ref_when_of(mind, times[top], max(a, lo), min(b, hi))
        found = ref_nearest(mind, top, ts, tick, direction)
        if found is not None:
            r, t = found
            while True:
                near = context * ctx.ahead(t - tick)
                dims = ctx.taus >= max(1.0, abs(t - tick) / 2)
                sims = cos(near[None], times, dims)[0]
                sims[row] = -float("inf")
                pool = sims.topk(min(32, len(times) - 1)).indices
                a, b = sorted((tick + direction, t))
                again = ref_nearest(
                    mind, pool, ref_when_of(mind, times[pool], a, b), tick, direction
                )
                if again is None or abs(again[1] - tick) >= abs(t - tick):
                    break
                r, t = again
            return r, t, times[r]
        if delta == room:
            return None
        k += 1


def ref_replay(mind, budget, now_tick, mode="signals"):
    """replay() before batching: one chain stepped at a time, one _moments call a stretch."""
    report = ReplayReport()
    bank = mind.episodes.bank
    if mode == "none" or budget <= 0 or len(bank) == 0:
        return report
    g, ctx = mind.givens, mind.context
    mind.beliefs.grow_to(mind.units.size)
    now = ctx.vector
    row = int(recall.recall_at(mind, now[None]).argmax(1)[0])
    times = mind.episodes.times
    tick = int(ref_when_of(mind, times[row : row + 1], 0, now_tick)[0])
    context = context_of(mind, row)
    rows, ticks = [row], [tick]
    while len(rows) < budget:
        s = ref_step(mind, rows[-1], ticks[-1], context, -1, 0, now_tick)
        if s is None:
            break
        rows.append(s[0])
        ticks.append(s[1])
        context = s[2]
    rows.reverse()
    ticks.reverse()
    report.recent, report.recent_ticks = rows, ticks
    recent = torch.zeros(len(bank), dtype=torch.bool, device=mind.device)
    recent[torch.tensor(rows, device=mind.device)] = True
    mom = _moments(mind, rows, ticks, recent)
    report.surprise = [1.0 - b if math.isfinite(b) else 1.0 for b in mom["old_best"]]
    report.uncertainty = mom["unc"]
    _collect(report, mom, 0)
    n_starts = max(1, round(budget / g.replay_stretch))
    n_random = n_starts if mode == "uniform" else round(n_starts * g.replay_random)
    n_called = n_starts - n_random
    starts = []
    if n_called > 0:
        p = torch.tensor(
            [s + u + 1e-6 for s, u in zip(report.surprise, report.uncertainty)],
            dtype=torch.float64,
        )
        drawn = torch.multinomial(p, n_called, replacement=True, generator=mind.rng).tolist()
        for i in drawn:
            old = mom["old_row"][i]
            if old < 0:
                continue
            record = {
                "by": rows[i],
                "row": old,
                "surprise": report.surprise[i],
                "uncertainty": report.uncertainty[i],
            }
            starts.append(("called", old, record))
    if n_random > 0:
        t_rand = torch.randint(0, now_tick + 1, (n_random,), generator=mind.rng)
        report.random_ticks = t_rand.tolist()
        starts += [("random", int(r), None) for r in recall.moment_at(mind, t_rand).tolist()]
    if not starts:
        return report
    start_rows = torch.tensor([r for _, r, _ in starts], device=mind.device)
    start_ticks = ref_when_of(mind, times[start_rows], 0, now_tick).tolist()
    for (kind, r, record), t_r in zip(starts, start_ticks):
        s_rows, s_ticks, c = [r], [t_r], context_of(mind, r)
        while len(s_rows) < g.replay_stretch:
            s = ref_step(mind, s_rows[-1], s_ticks[-1], c, 1, 0, now_tick)
            if s is None:
                break
            s_rows.append(s[0])
            s_ticks.append(s[1])
            c = s[2]
        report.stretches.append(s_rows)
        report.kinds.append(kind)
        if record is not None:
            report.called.append(record)
        _collect(report, _moments(mind, s_rows, s_ticks, recent), len(report.stretches))
    return report


# ---- lives
def units_of(word_space, device="cpu", joins=40, seed=3):
    g = Givens(seed=4, word_space=word_space)
    u = Units(g, Atoms(g, device), device)
    rnd = random.Random(seed)
    for _ in range(joins):
        a, b = rnd.randrange(u.size), rnd.randrange(u.size)
        if u.space is not None and u.space in (a, b):
            continue
        u.add_join(a, b)
    return u


def ragged(u, n, seed=0, longest=40):
    rnd = random.Random(seed)
    seqs = [[rnd.randrange(u.size) for _ in range(rnd.randint(1, longest))] for _ in range(n)]
    seqs[3] = []  # an empty description
    if u.space is not None:
        seqs[5] = [0, u.space, 1, u.space, 2]
    return seqs


def frame_life(n, gaps, seed=0):
    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(seed)
    ticks, t = [], 0
    for i in range(n):
        m.tick(gaps[i % len(gaps)])
        t += gaps[i % len(gaps)]
        m.perceive_frame(torch.rand(g.sensors, g.features, generator=gen))
        ticks.append(t)
    return m, ticks


WORDS = "the dog runs a cat sits on mat red ball grass child plays near water boat".split()


def photo_and_reading_life(n_photos=40, seed=0, innate=False, frames=False, device="cpu"):
    """Photos with captions (some photos alike), each few photos a caption read unit by unit;
    with frames, every tenth photo is followed by a shot of 20 frames 2 ticks apart."""
    if innate:
        from cliste.codecs.innate import Innate, InnateNet

        torch.manual_seed(0)
        g = dataclasses.replace(
            Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
        )
        m = Mind.born(g, device, innate=Innate(InnateNet().state_dict(), device))
    else:
        g = Givens(seed=2)
        m = Mind.born(g, device)
    gen = torch.Generator().manual_seed(seed)
    rnd = random.Random(seed)
    looks = [torch.rand(g.sensors, g.features, generator=gen) for _ in range(6)]
    t = 0
    for i in range(n_photos):
        m.tick(g.photo_ticks)
        t += g.photo_ticks
        pix = (looks[i % 6] + 0.05 * torch.randn(g.sensors, g.features, generator=gen)).clamp(0, 1)
        caption = " ".join(rnd.choice(WORDS) for _ in range(rnd.randint(2, 6)))
        m.perceive_photo(pix, [caption, " ".join(reversed(caption.split()))])
        if i % 5 == 4:
            for u in m.units.read_text(caption):
                m.tick(5)
                t += 5
                m.perceive_reading(u)
        if frames and i % 10 == 9:
            shot = torch.rand(g.sensors, g.features, generator=gen)
            for _ in range(20):
                m.tick(2)
                t += 2
                noise = 0.02 * torch.randn(g.sensors, g.features, generator=gen)
                m.perceive_frame((shot + noise).clamp(0, 1))
    return m, t


# ---- describe
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("word_space", [False, True])
def test_describe_many_is_describe_for_each(device, word_space):
    u = units_of(word_space, device)
    seqs = ragged(u, 70)
    got = u.describe_many(seqs)
    assert got.shape == (len(seqs), u.givens.dim) and got.dtype == torch.complex64
    want = torch.stack([ref_describe(u, s) for s in seqs])
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-5)
    assert bool((got[3] == 0).all())  # the empty description is the zero vector
    assert u.describe_many([]).shape == (0, u.givens.dim)


# ---- read_descriptions
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("word_space", [False, True])
def test_read_descriptions_is_the_per_place_loop(device, word_space):
    u = units_of(word_space, device)
    seqs = ragged(u, 70)
    descriptions = torch.stack([ref_describe(u, s) for s in seqs])
    gen = torch.Generator().manual_seed(1)
    noise = torch.polar(
        torch.ones(9, u.givens.dim), torch.rand(9, u.givens.dim, generator=gen) * 6.3
    )
    # noise vectors stop where their own best similarity falls, and a long description reads
    # past many places
    long = ref_describe(u, [k % u.size for k in range(120)])[None]
    descriptions = torch.cat([descriptions, noise.to(device), -descriptions[:4], long])
    got = u.read_descriptions(descriptions)
    want = ref_read_descriptions(u, descriptions)
    assert got == want
    assert got[0] == seqs[0] and got[5] == seqs[5]
    assert u.read_descriptions(descriptions[:0]) == []


# ---- joins
def test_add_join_records_what_the_per_join_code_recorded():
    u = units_of(True, joins=0)
    rnd = random.Random(7)
    for _ in range(60):
        a, b = rnd.randrange(u.size), rnd.randrange(u.size)
        if u.space in (a, b):
            continue
        left, right = u.vectors[a].clone(), u.vectors[b].clone()
        v = left + u.shift(right, u.lengths[a])
        existing = int(u.resolve(v[None])[0])
        size = u.size
        new = u.add_join(a, b)
        if existing >= 0:
            assert new == existing and u.size == size
        else:
            assert new == size and u.size == size + 1
            assert u.lengths[new] == len(u.read_back(v[None])[0])
            assert torch.equal(u.vectors[new], v)
        assert u.result_id[-1] == new and (u.left_id[-1], u.right_id[-1]) == (a, b)
    again = Units.from_state(u.givens, u.atoms, u.state())
    assert again.lengths == u.lengths and again.result_id == u.result_id


# ---- merging appearances
def ref_merge(app):
    d, threshold = app.givens.dim, app.givens.join_threshold
    total = 0
    while True:
        valid = app.valid()
        removed = torch.zeros_like(valid)
        idx = torch.arange(app.cap, device=app.device)
        not_self = ~torch.eye(app.cap, dtype=torch.bool, device=app.device)
        merged = 0
        for s in range(0, app.givens.sensors, 32):
            protos = app._protos(app.sums[s : s + 32])
            sim = torch.einsum("scd,sed->sce", protos, protos.conj()).real / d
            v = valid[s : s + 32]
            ok = v[:, :, None] & v[:, None, :] & not_self[None]
            best, partner = sim.masked_fill(~ok, -float("inf")).max(2)
            mutual = (partner.gather(1, partner) == idx[None]) & (best >= threshold)
            mutual &= idx[None] < partner
            rows, cols = torch.nonzero(mutual, as_tuple=True)
            if len(rows):
                other = partner[rows, cols]
                app.sums[s + rows, cols] += app.sums[s + rows, other]
                removed[s + rows, other] = True
                merged += len(rows)
        if merged == 0:
            return total
        total += merged
        app._compact(valid & ~removed)


@pytest.mark.parametrize("device", DEVICES)
def test_merge_is_the_per_chunk_merge(device):
    from cliste.core.appearances import Appearances

    g = Givens(seed=2)
    gen = torch.Generator().manual_seed(3)
    app = Appearances(g, Atoms(g, device), device)
    base = torch.rand(g.sensors, 6, g.dim, generator=gen) * 6.3
    # six appearances a sensor: pairs drifted together, and chains of three
    phases = torch.cat([base, base + 0.5 * torch.randn(g.sensors, 6, g.dim, generator=gen)], 1)
    keep = torch.rand(g.sensors, 12, generator=gen) < 0.8
    sums = torch.polar(torch.ones_like(phases), phases) * keep[..., None]
    app.sums[:, :12] = sums.to(device)
    app.n = keep.sum(1).to(device)
    keep = torch.cat([keep, torch.zeros(g.sensors, app.cap - 12, dtype=torch.bool)], 1)
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
    app.sums = app.sums[torch.arange(g.sensors)[:, None].to(device), order.to(device)]
    ref = Appearances(g, Atoms(g, device), device)
    ref.sums, ref.n = app.sums.clone(), app.n.clone()
    want = ref_merge(ref)
    got = app.merge()
    assert want > 0 and got == want
    assert torch.equal(app.n, ref.n) and torch.equal(app.sums, ref.sums)


# ---- stepping
def _chains(m, ticks):
    rows = list(range(0, len(ticks), 3))
    return rows, [ticks[r] for r in rows], torch.stack([context_of(m, r) for r in rows])


@pytest.mark.parametrize("direction", [1, -1])
def test_steps_is_step_for_each_chain(direction):
    m, ticks = frame_life(40, [4, 200, 5, 37, 1000, 1])
    hi = ticks[-1]
    rows, chain_ticks, contexts = _chains(m, ticks)
    got = recall.steps(m, rows, chain_ticks, contexts, direction, 0, hi)
    want = [ref_step(m, r, t, c, direction, 0, hi) for r, t, c in zip(rows, chain_ticks, contexts)]
    assert [None if s is None else s[:2] for s in got] == [
        None if s is None else s[:2] for s in want
    ]
    for s, w in zip(got, want):
        if s is not None:
            assert torch.equal(s[2], w[2])
    assert any(s is None for s in got) or direction == -1


def test_step_walks_like_the_per_item_step():
    m, ticks = frame_life(40, [4, 200, 5, 37, 1000, 1])
    hi = ticks[-1]
    row, t, c = 39, hi, m.context.vector
    while True:
        s, w = recall.step(m, row, t, c, -1, 0, hi), ref_step(m, row, t, c, -1, 0, hi)
        assert (s is None) == (w is None)
        if s is None:
            break
        assert s[:2] == w[:2]
        row, t, c = s


def test_steps_with_no_chains_and_a_lone_moment():
    m, ticks = frame_life(1, [10])
    empty = torch.zeros(0, m.givens.time_dim, dtype=torch.complex64)
    assert recall.steps(m, [], [], empty, 1, 0, 10) == []
    assert recall.steps(m, [0], [10], m.episodes.times[:1], -1, 0, 10) == [None]


# ---- replay
def _same_report(got, want):
    for name in ("recent", "recent_ticks", "stretches", "kinds", "called", "random_ticks"):
        assert getattr(got, name) == getattr(want, name), name
    assert got.reading == want.reading and got.groups == want.groups
    assert torch.allclose(torch.tensor(got.surprise), torch.tensor(want.surprise), atol=1e-5)
    assert torch.allclose(torch.tensor(got.uncertainty), torch.tensor(want.uncertainty), atol=1e-5)
    assert len(got.scenes) == len(want.scenes)
    for (gs, gu, gw, gk), (ws, wu, ww, wk) in zip(got.scenes, want.scenes):
        assert gk == wk and torch.equal(gu, wu)
        assert torch.allclose(gw, ww, atol=1e-5)
        assert (gs is None) == (ws is None)
        if gs is not None:
            assert torch.allclose(gs, ws, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("innate", [False, True])
@pytest.mark.parametrize("mode", ["signals", "uniform"])
def test_replay_is_the_per_item_replay(innate, mode):
    m, t = photo_and_reading_life(innate=innate)
    state = m.rng.get_state()
    want = ref_replay(m, 40, t, mode)
    after = m.rng.get_state()
    m.rng.set_state(state)
    got = replay(m, 40, t, mode)
    assert torch.equal(m.rng.get_state(), after)
    assert len(got.stretches) >= 2
    _same_report(got, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("innate", [False, True])
def test_replay_among_frames_is_the_per_item_replay(innate, device):
    """Frame-dense life (moments 2 ticks apart beside photos 200 apart), as a watch stage gives."""
    m, t = photo_and_reading_life(innate=innate, frames=True, device=device)
    state = m.rng.get_state()
    want = ref_replay(m, 60, t, "signals")
    after = m.rng.get_state()
    m.rng.set_state(state)
    got = replay(m, 60, t, "signals")
    assert torch.equal(m.rng.get_state(), after)
    assert len(got.stretches) >= 2 and len(got.recent) > 20
    _same_report(got, want)
