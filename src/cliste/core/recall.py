"""Recall by the temporal context recorded with each moment.

- settle: a cue of k items (moment contents) with the ticks between them. Each item finds the
  moments whose content fits it; they vote their contexts, turned on to the last item; then
  passes re-weight each item's moments by agreement with the running estimate. A weak "now"
  term (gamma x similarity to Cliste's current context on the slow bands from now_from) favours
  the current stretch of experience.
- when_of: when a context was, read from its clock bands (pure clock: exactly Cliste's clock turned
  by its tick) by comparing with the clock turned to each candidate tick.
- moment_at: the moment whose clock part best fits a tick (used for random replay starts).
- step: from a moment and its context, the next or previous moment, by turning the context ahead
  (or back) 1, 2, 4, ... ticks and confirming candidates by their clock bands.
Ranges of ticks are handed in by the caller (the runner's or observer's range), never kept.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from cliste.core.associate import NothingToRecall
from cliste.core.context import Context
from cliste.core.host import to_device
from cliste.core.mind import Mind
from cliste.core.similarity import cos, unit as _unit
from cliste.core.vsa import fit_axis_coordinates

_CHUNK = 65_536  # candidate ticks compared at once
_FINE = 32  # ticks either side searched on every clock band
_CANDIDATES = 8  # moments whose ticks are read at each step distance
_POOL = 32  # moments checked around a found one, in case a nearer one missed the cut
_CONFIRM = 0.5  # how well a moment's clock bands must fit a tick for it to be its tick
_LEVELS_FIRST = 8  # step distances looked at together on the first look of a step
_LEVELS = 4  # and on each later look
_GRID = 2**23  # complex elements of turned clocks built at once
_MEMO = 2**26  # complex elements of unit contexts a replay keeps (512 MB); beyond, made each look


def now_logits(mind: Mind, gamma: float | None = None, now_from: int | None = None) -> torch.Tensor:
    """(N,) gamma x each moment's context's similarity to Cliste's current context on the "now"
    bands."""
    return _now_logits(mind, mind.episodes._contexts, gamma, now_from)


def _now_logits(
    mind: Mind, times: torch.Tensor, gamma: float | None = None, now_from: int | None = None
) -> torch.Tensor:
    g, ctx = mind.givens, mind.context
    gamma = g.now_gamma if gamma is None else gamma
    dims = ctx.now_dims if now_from is None else ctx.taus >= now_from
    if gamma == 0 or not bool(dims.any()) or len(times) == 0:
        return torch.zeros(len(times), device=mind.device)
    return gamma * cos(ctx.vector[None], times, dims)[0]


def settle(
    mind: Mind, items: list[torch.Tensor], back: torch.Tensor | list[int], *, now: bool = True
) -> torch.Tensor:
    """The context of the last cue item, (B, time_dim). items[j] is (B, D): the content of cue
    item j; back gives the ticks from each item to the last ((k,) for all cues, or (B, k))."""
    g, ctx = mind.givens, mind.context
    bank, times = mind.episodes._trace_rows()
    if len(bank) == 0:
        raise NothingToRecall("Cliste has no memories yet")
    b = items[0].shape[0]
    back_t = torch.as_tensor(back, dtype=torch.long)
    if back_t.dim() == 1:
        back_t = back_t[None].expand(b, -1)
    prior = _now_logits(mind, times) if now else torch.zeros(len(bank), device=mind.device)
    items = [it.to(mind.device) for it in items]
    find = [g.find_sharpness * cos(it, bank) + prior[None] for it in items]
    ahead = [ctx.ahead(back_t[:, j]) for j in range(len(items))]

    def rebuild(logits: list[torch.Tensor]) -> torch.Tensor:
        est = torch.zeros(b, g.time_dim, dtype=torch.complex64, device=mind.device)
        for j in range(len(items)):
            w = torch.softmax(logits[j], 1).to(torch.complex64)
            est = est + _unit(w @ times) * ahead[j]
        return est

    est = rebuild(find)
    for _ in range(g.settle_passes):
        target = _unit(est)
        est = rebuild(
            [
                find[j] + g.time_sharpness * cos(target * ahead[j].conj(), times)
                for j in range(len(items))
            ]
        )
    return est


def recall_at(mind: Mind, contexts: torch.Tensor, dims: torch.Tensor | None = None) -> torch.Tensor:
    """(B, N) attention over Cliste's moments by how well their contexts fit each context."""
    sims = cos(contexts.to(mind.device), mind.episodes._contexts, dims)
    return torch.softmax(mind.givens.time_sharpness * sims, 1)


def when_of(mind: Mind, contexts: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """For each context (B, time_dim), the tick in [lo, hi] its clock bands fit best."""
    return when_of_context(mind.context, contexts, lo, hi)


def when_of_context(ctx: Context, contexts: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """Read clock coordinates without requiring a Mind or an episode bank."""
    contexts = contexts.to(ctx.device)
    coarse = ctx.clock & (ctx.taus > 1)
    if not bool(coarse.any()):
        coarse = ctx.clock
    fit = fit_axis_coordinates(
        _unit(contexts[:, coarse])[None],
        contexts[None, :, ctx.clock],
        ctx.base[coarse][None],
        ctx.base[ctx.clock][None],
        [(lo, hi)],
        radius=_FINE,
        probe_chunk=_CHUNK,
        max_grid_elements=_GRID,
    )
    return fit.coordinates[0]


def moment_at(mind: Mind, ticks: torch.Tensor) -> torch.Tensor:
    """(B,) the moment whose clock part best fits each tick."""
    ctx = mind.context
    weights = recall_at(mind, ctx.ahead(ticks.to(mind.device)), ctx.clock)
    return weights.argmax(1)


def context_of(mind: Mind, row: int) -> torch.Tensor:
    """A moment's context: its own block, exactly."""
    return mind.episodes._contexts[row].clone()


# What the looks of one replay share, derived from Cliste's givens and moments, which do not
# change during replay: band indices and context vectors made unit on each set of bands.
# Kept only by the call that made it; never stored.
Memo = dict[object, torch.Tensor]


def _bands(mind: Mind, memo: Memo, name: object, keep: Callable[[float], bool]) -> torch.Tensor:
    """The dimensions of the bands whose tau passes `keep`, in order, as an index on the
    device: the same dimensions as the mask on context.taus, read from the givens so that
    choosing them never waits for the device."""
    if name not in memo:
        assert mind.givens.bands is not None
        taus = [float(t) for t, d in mind.givens.bands for _ in range(d)]
        memo[name] = to_device([i for i, t in enumerate(taus) if keep(t)], mind.device)
    return memo[name]


def _clocks(mind: Mind, memo: Memo) -> tuple[torch.Tensor, torch.Tensor]:
    """The clock bands, and the coarse ones when_of searches a whole range on: the clock
    bands slower than one tick, or all of them if there are none."""
    blend_from = mind.givens.blend_from
    clock = _bands(mind, memo, "clock", lambda t: t < blend_from)
    coarse = _bands(mind, memo, "coarse", lambda t: 1 < t < blend_from)
    return clock, (coarse if len(coarse) else clock)


def _when_in(
    mind: Mind,
    contexts: torch.Tensor,
    lo: list[int],
    hi: list[int],
    clocks: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """when_of for groups of contexts, each group with a range of ticks of its own: contexts
    (P, W, time_dim), group p searched in [lo[p], hi[p]]; clocks from _clocks. Returns (P, W)
    ticks. The same search as when_of: the coarse bands over the whole range, then every clock
    band near the best; the ranges are searched together, in pieces of at most _GRID turned
    elements."""
    ctx = mind.context
    clock, coarse = clocks
    fit = fit_axis_coordinates(
        _unit(contexts[..., coarse]),
        contexts[..., clock],
        ctx.base[coarse][None],
        ctx.base[clock][None],
        list(zip(lo, hi, strict=True)),
        radius=_FINE,
        max_grid_elements=_GRID,
    )
    return fit.coordinates


def _look(
    mind: Mind,
    contexts: torch.Tensor,
    rows: list[int],
    ticks: list[int],
    turns: list[int],
    width: int,
    lo: list[int],
    hi: list[int],
    direction: int,
    memo: Memo,
) -> list[tuple[int, int] | None]:
    """Many looks at once, one hand-over to the host. Look p: the context contexts[p] (of the
    moment rows[p], at ticks[p]) turned by turns[p] ticks; the `width` other moments whose
    contexts fit it best on the bands slow enough to tell that distance are candidates; each
    candidate tick is read in [lo[p], hi[p]] and kept only if its clock bands confirm it; the
    confirmed one nearest after (direction 1) or before ticks[p], as (row, tick), or None."""
    ctx, times, dev = mind.context, mind.episodes._contexts, mind.device
    assert mind.givens.bands is not None
    p = len(rows)
    probe = contexts * ctx.ahead(to_device(turns, dev))
    k = min(width, len(times) - 1)
    top = torch.empty(p, k, dtype=torch.long, device=dev)
    taus = sorted({float(t) for t, _ in mind.givens.bands})
    groups: dict[float, list[int]] = {}  # by the slowest bands that tell the distance
    for i, turn_i in enumerate(turns):
        least = max(1.0, abs(turn_i) / 2)
        groups.setdefault(next((t for t in taus if t >= least), float("inf")), []).append(i)
    for key, members in groups.items():
        g = to_device(members, dev)

        def at_or_above(t: float, cutoff: float = key) -> bool:
            return t >= cutoff

        dims = _bands(mind, memo, ("from", key), at_or_above)
        # cos(probe, times, dims), stored contexts made unit once a replay while the memo has room
        theirs = memo.get(("times", key))
        if theirs is None:
            theirs = _unit(times[:, dims])
            kept = sum(
                v.numel()
                for name, v in memo.items()
                if isinstance(name, tuple) and name[0] == "times"
            )
            if kept + theirs.numel() <= _MEMO:
                memo[("times", key)] = theirs
        sims = (_unit(probe[g][:, dims]) @ theirs.conj().T).real
        own = to_device([rows[i] for i in members], dev)
        sims[torch.arange(len(members), device=dev), own] = -float("inf")
        top[g] = sims.topk(k, dim=1).indices
    held = times[top]  # (P, k, time_dim)
    clocks = _clocks(mind, memo)
    ts = _when_in(mind, held, lo, hi, clocks)
    turned = ctx.ahead(ts.flatten(), clocks[0]).reshape(p, k, -1)
    fits = (_unit(held[..., clocks[0]]) * _unit(turned).conj()).real.sum(-1) >= _CONFIRM
    tick = to_device(ticks, dev)[:, None]
    ok = fits & (direction * (ts - tick) > 0)
    dist = torch.where(ok, (ts - tick).abs(), torch.full_like(ts, 2**62))
    nearest = dist.argmin(1, keepdim=True)
    seen = torch.cat(
        [ok.any(1, keepdim=True).long(), top.gather(1, nearest), ts.gather(1, nearest)], 1
    )
    return [(r, t) if f else None for f, r, t in seen.tolist()]


def step(
    mind: Mind,
    row: int,
    tick: int,
    context: torch.Tensor,
    direction: int,
    lo: int,
    hi: int,
    memo: Memo | None = None,
) -> tuple[int, int, torch.Tensor] | None:
    """The moment just after (direction 1) or before (-1) the moment `row`, which happened at
    `tick` in `context`: (row, tick, context) of that moment, or None.

    Cliste's context is turned ahead 1, 2, 4, ... ticks; at each distance the moments whose context
    fits best, on the bands slow enough to tell that distance, are candidates; each candidate's
    tick is read from its clock bands and kept only if they confirm it; the nearest is the next,
    after a wider look around it in case a nearer one missed the cut. memo: see Memo; a caller
    stepping many times over unchanged moments may hand the same one to every step."""
    return steps(mind, [row], [tick], context[None], direction, lo, hi, memo)[0]


def steps(
    mind: Mind,
    rows: list[int],
    ticks: list[int],
    contexts: torch.Tensor,
    direction: int,
    lo: int,
    hi: int,
    memo: Memo | None = None,
) -> list[tuple[int, int, torch.Tensor] | None]:
    """step() for many chains at once: chain i is the moment rows[i], at ticks[i], in
    contexts[i] (n, time_dim). Each look takes several step distances (1, 2, 4, ...) of every
    chain still looking, together; a chain takes the nearest distance that found a moment, as
    step does, and then the wider looks around what was found are taken for all such chains
    together, until none finds a nearer one."""
    times = mind.episodes._contexts
    out: list[tuple[int, int, torch.Tensor] | None] = [None] * len(rows)
    if not rows or len(times) < 2:
        return out
    dev = mind.device
    memo = {} if memo is None else memo
    rooms = [(hi - t) if direction > 0 else (t - lo) for t in ticks]
    found: dict[int, tuple[int, int]] = {}
    looking = [i for i in range(len(rows)) if rooms[i] > 0]
    k0, levels = 0, _LEVELS_FIRST
    while looking:
        chain, deltas = [], []
        for i in looking:
            for k in range(k0, k0 + levels):
                chain.append(i)
                deltas.append(min(2**k, rooms[i]))
                if deltas[-1] == rooms[i]:
                    break
        spans = [
            sorted((ticks[i] + direction, ticks[i] + direction * min(2 * d, rooms[i])))
            for i, d in zip(chain, deltas)
        ]
        seen = _look(
            mind,
            contexts[to_device(chain, dev)],
            [rows[i] for i in chain],
            [ticks[i] for i in chain],
            [direction * d for d in deltas],
            _CANDIDATES,
            [max(a, lo) for a, _ in spans],
            [min(b, hi) for _, b in spans],
            direction,
            memo,
        )
        per: dict[int, list[tuple[int, tuple[int, int] | None]]] = {}
        for i, d, s in zip(chain, deltas, seen):
            per.setdefault(i, []).append((d, s))
        still = []
        for i in looking:
            hit = next((s for _, s in per[i] if s is not None), None)
            if hit is not None:
                found[i] = hit
            elif per[i][-1][0] != rooms[i]:
                still.append(i)
        looking = still
        k0, levels = k0 + levels, _LEVELS
    near = list(found)  # a nearer moment may have missed the cut: look again around each
    while near:
        again = _look(
            mind,
            contexts[to_device(near, dev)],
            [rows[i] for i in near],
            [ticks[i] for i in near],
            [found[i][1] - ticks[i] for i in near],
            _POOL,
            [min(ticks[i] + direction, found[i][1]) for i in near],
            [max(ticks[i] + direction, found[i][1]) for i in near],
            direction,
            memo,
        )
        still = []
        for i, s in zip(near, again):
            if s is not None and abs(s[1] - ticks[i]) < abs(found[i][1] - ticks[i]):
                found[i] = s
                still.append(i)
        near = still
    for i, (r, t) in found.items():
        out[i] = (r, t, context_of(mind, r))
    return out


def what_came_next(
    mind: Mind, items: list[torch.Tensor], back: torch.Tensor | list[int], n: int, hi: int
) -> list[list[int]]:
    """For each cue: settle on when its last item was, then step n moments on."""
    ctx = mind.context
    est = settle(mind, items, back)
    ticks = when_of(mind, est, 0, hi)
    here = recall_at(mind, est).argmax(1)
    out: list[list[int]] = []
    for b in range(len(est)):
        t = int(ticks[b])
        phases = est[b] / est[b].abs().clamp_min(1e-9)
        context = torch.where(ctx.clock, ctx.ahead(t), phases)
        row = int(here[b])
        rows: list[int] = []
        for _ in range(n):
            s = step(mind, row, t, context, 1, 0, hi)
            if s is None:
                break
            row, t, context = s
            rows.append(row)
        out.append(rows)
    return out
