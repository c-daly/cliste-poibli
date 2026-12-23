"""Sleep replay: what Cliste brings back, chosen by Cliste's own signals.

1. The recent stretch: from now Cliste steps back moment by moment by temporal context, as many
   moments as Cliste experienced since the last sleep (the budget, handed to sleep by the runner).
2. Each recent moment is settled by content against all Cliste's moments (chained recall). Two
   signals come of it: surprise (1 - its best similarity to any older moment) and uncertainty
   (how weak the beliefs are of the units it holds or brings to mind).
3. As many moments again are replayed in stretches of replay_stretch moments: most start at
   the old moment a recent one called up (recent moments drawn in proportion to surprise +
   uncertainty); a share (replay_random) start at a random tick. Mode "uniform" starts every
   stretch at a random tick (the control); mode "none" replays nothing. With
   `replay_score="information_gain"` the recent moments are drawn instead by the information
   Cliste's beliefs would likely gain from each (`information_gain`); the random share is unchanged.
Every replayed moment is settled by content; the units it held or brought to mind and the
scene it gives them are returned for enrichment, and the units of replayed reading moments are
returned in order as sequences for joins. Row numbers only name moments to the caller and the
observer; replay itself moves by Cliste's context and clock.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from cliste.core.givens import project_out
from cliste.core.host import to_device
from cliste.core.mind import Mind
from cliste.core.recall import (
    Memo,
    context_of,
    cos,
    moment_at,
    recall_at,
    step,
    steps,
    when_of,
)

MODES = ("signals", "uniform", "none")
_BATCH = 64
_RELATED = 32  # moments a reading moment's scene is drawn from
_BROUGHT = 8  # units brought to mind that enrichment credits
_PRIOR = 1.0  # a unit's prior count in the information gain: a new unit's payoff is finite
# A moment's content this like one unit is that unit, read: a reading moment's content is its
# unit (1.0); a photo with a one-unit caption is 1/sqrt(2) = 0.71 like it (vision and text at
# equal strength), with more units less.
_READ_FLOOR = 0.85
_STRONG = 0.1  # recalled at this share of a pass's largest weight: not recalled again


@dataclass
class ReplayReport:
    recent: list[int] = field(default_factory=list)
    recent_ticks: list[int] = field(default_factory=list)
    surprise: list[float] = field(default_factory=list)
    uncertainty: list[float] = field(default_factory=list)
    gain: list[float] = field(default_factory=list)
    stretches: list[list[int]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    called: list[dict] = field(default_factory=list)
    random_ticks: list[int] = field(default_factory=list)
    reading: list[list[int]] = field(default_factory=list)
    scenes: list[tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, str]] = field(
        default_factory=list
    )
    groups: list[int] = field(default_factory=list)  # the stretch each scene's moment is in
    seconds: float = 0.0


def reading_units(
    mind: Mind, vectors: torch.Tensor | None = None, floor: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The unit each moment content is most like, and whether it is that unit, read."""
    if floor is None:
        floor = _READ_FLOOR
    sims = cos(mind.episodes._content if vectors is None else vectors, mind.units.bound())
    best, unit = sims.max(1)
    return unit, best >= floor


_MOST_HELD = 64  # the most units one moment is taken to hold (a caption holds a few dozen)


def _choose_many(
    mind: Mind, batches: list[torch.Tensor]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Separate the units held in each trace from its residual using matching pursuit.

    At each round, fit all units chosen so far by least squares. Keep each batch's
    stopping condition independent and synchronize the batches once per round.
    The result pairs chosen unit indices (-1 for padding) with each residual.
    """
    bound = mind.units.bound()
    d = mind.givens.dim
    state = []
    for vectors in batches:
        n, dev = len(vectors), vectors.device
        state.append(
            {
                "vectors": vectors,
                "chosen": torch.full((n, 0), -1, dtype=torch.long, device=dev),
                "taken": torch.zeros(n, len(bound), dtype=torch.bool, device=dev),
                "choosing": torch.ones(n, dtype=torch.bool, device=dev),
                "left": vectors.clone(),
                "floor": 1e-3 * vectors.norm(dim=1),
                "rows": torch.arange(n, device=dev),
            }
        )
    going = list(range(len(batches)))
    for _ in range(min(_MOST_HELD, len(bound))):
        if not going:
            break
        for i in going:
            s = state[i]
            left = s["left"]
            coeff = ((left @ bound.conj().T).real / d).masked_fill(s["taken"], -torch.inf)
            best, s["unit"] = coeff.max(1)
            noise = left.norm(dim=1) / (math.sqrt(2.0) * d)
            s["choosing"] = s["choosing"] & (best > 4 * noise) & (left.norm(dim=1) > s["floor"])
        still = torch.stack([state[i]["choosing"].any() for i in going]).tolist()
        going = [i for i, more in zip(going, still) if more]
        for i in going:
            s = state[i]
            choosing, unit, vectors = s["choosing"], s["unit"], s["vectors"]
            s["taken"][s["rows"], unit] |= choosing
            chosen = torch.cat([s["chosen"], torch.where(choosing, unit, -1)[:, None]], 1)
            real = chosen >= 0
            b = bound[chosen.clamp_min(0)] * real[..., None]  # (B, rounds, D)
            gram = b.conj() @ b.transpose(1, 2) + torch.diag_embed((~real).to(b.dtype))
            fit = torch.linalg.solve_ex(gram, b.conj() @ vectors[..., None]).result
            s["left"] = vectors - (fit.transpose(1, 2) @ b)[:, 0]
            s["chosen"] = chosen
    return [(s["chosen"], s["left"]) for s in state]


def _visions(mind: Mind, batches: list[torch.Tensor]) -> list[torch.Tensor]:
    """Remove fitted text components while preserving empty batches and their order."""
    out = [vectors.clone() for vectors in batches]
    some = [i for i, vectors in enumerate(batches) if len(vectors) and mind.units.size]
    for i, (_, left) in zip(some, _choose_many(mind, [batches[i] for i in some])):
        out[i] = left
    return out


def _settle_content(
    mind: Mind, contents: torch.Tensor, selves: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chained recall, never recalling the moment itself. The first pass is by content; each
    later pass also carries the contexts of what was recalled (weighted chain_time_weight), so
    the chain follows what things were like and when they were. Each pass leaves out the moments
    an earlier pass recalled strongly (weight at least _STRONG of that pass's largest), so the
    chain reaches further than the moment's near-duplicates. Returns the passes' blends summed,
    each weighted by its best fit (all Cliste recalled, a weak late pass counting little), the first
    pass's similarities, and the passes' best fits summed (how many moments' worth the blend holds).
    """
    g = mind.givens
    bank, times = mind.episodes._trace_rows()
    lam = g.chain_time_weight
    cue = contents.clone()
    norms = cue.norm(dim=1, keepdim=True)
    first = torch.empty(0, device=mind.device)
    total = torch.zeros_like(cue)
    held = torch.zeros(len(cue), device=mind.device)
    when: torch.Tensor | None = None
    idx = torch.arange(len(cue), device=mind.device)
    done = torch.zeros(len(cue), len(bank), dtype=torch.bool, device=mind.device)
    done[idx, selves] = True
    for p in range(g.chain_passes):
        c = cos(cue, bank)
        if when is not None and lam > 0:
            c = (c + lam * cos(when, times)) / (1 + lam)
        c = c.masked_fill(done, -float("inf"))
        if p == 0:
            first = c
        w = torch.softmax(g.time_sharpness * c, 1)
        w = torch.nan_to_num(w, nan=0.0)  # a cue with nothing left to recall
        blend = w.to(torch.complex64) @ bank
        strength = torch.nan_to_num(c.max(1).values, neginf=0.0).clamp_min(0.0)
        total = total + strength[:, None] * blend
        held = held + strength
        done |= w >= _STRONG * w.max(1, keepdim=True).values
        cue = cue + blend * (norms / blend.norm(dim=1, keepdim=True).clamp_min(1e-9))
        context = w.to(torch.complex64) @ times
        when = context if when is None else when + context
    return total, first, held


def _brought(
    mind: Mind, blend: torch.Tensor, held: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The units a recalled blend brings to mind, and how strongly: each unit's presence in the
    blend less its presence in Cliste's average moment, taken off once (brought_base "once") or as many
    times as the blend holds a moment ("scaled", with `held` from _settle_content)."""
    bound = mind.units.bound()
    base = (bound.conj() @ mind.episodes._content.mean(0)).real
    times = held[:, None] if mind.givens.brought_base == "scaled" and held is not None else 1.0
    score = (blend @ bound.conj().T).real - times * base[None]
    if mind.units.space is not None:  # the space ends a word; it is never brought to mind
        score[:, mind.units.space] = -torch.inf
    value, index = score.topk(min(_BROUGHT, score.shape[1]), 1)
    value = value.clamp_min(0)
    return index, value / value.sum(1, keepdim=True).clamp_min(1e-9)


def information_gain(
    mind: Mind,
    scenes: torch.Tensor,
    units: torch.Tensor,
    weights: torch.Tensor,
    inside: torch.Tensor,
    ev: torch.Tensor,
    means: torch.Tensor,
    base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """What replaying each moment would likely teach Cliste's beliefs, per unit it brings to mind: the
    chance the moment concerns the unit (its weight) times what one full observation of the
    moment's scene would give the unit's belief, the Kullback-Leibler divergence of the belief
    after from the belief before. Two parts, (moments, units) each: sharpening (how much more
    certain) and correction (how far it would move what the unit means). sigma^2 is per
    dimension: (1 - |baseline|^2) / D. Exactly zero outside `inside`, even for a scene that is NaN.
    """
    d = mind.givens.dim
    s = project_out(scenes, mind.beliefs.presence) / math.sqrt(d)  # at a belief's scale
    at = units.clamp(min=0, max=max(len(ev) - 1, 0))
    n = ev[at].clamp_min(0) if len(ev) else torch.zeros_like(weights)
    sigma2 = max(1.0 - float(base.abs().pow(2).sum()), 1e-9) / d
    sharpen = (d / 2) * (torch.log1p(1 / (n + _PRIOR)) - 1 / (n + _PRIOR + 1))
    if len(means):
        far = (s[:, None, :] - means[at]).abs().pow(2).sum(-1)
    else:
        far = torch.zeros_like(weights)
    correct = n / (2 * sigma2 * (n + 1) ** 2) * far
    zero = torch.zeros_like(weights)  # gate by where: a missing (NaN) scene must give exactly 0
    return (
        torch.where(inside, weights * sharpen, zero),
        torch.where(inside, weights * correct, zero),
    )


def _moments(
    mind: Mind,
    rows: list[int],
    ticks: list[int],
    recent: torch.Tensor,
    signals: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, list]:
    """Settle each moment by content; what the signals and enrichment need. signals is the
    beliefs (evidence, distinctiveness), when the caller has already read them."""
    return _moments_of(mind, [rows], recent, signals)[0]


_RECORDS = (
    "best",
    "arg",
    "unc",
    "gain",
    "unit",
    "reading",
    "units",
    "weights",
    "keep",
    "has_scene",
)


def _moments_of(
    mind: Mind,
    groups: list[list[int]],
    recent: torch.Tensor,
    signals: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> list[dict[str, list]]:
    """_moments for several groups of moments (rows). Each group is settled in batches of
    _BATCH moments exactly as on its own; the batches of all the groups are taken together,
    the units their vectors hold chosen together, with one hand-over to the host at the end."""
    bank, g, b = mind.episodes._content, mind.givens, mind.beliefs
    ev, z = signals if signals is not None else (b.evidence(), b.distinctiveness())
    n_beliefs = min(len(ev), len(z))
    n_bank, sqrt_d = len(bank), math.sqrt(g.dim)
    source = mind.episodes._scenes if mind.innate is not None else None
    batches = [
        (k, rows[s : s + _BATCH])
        for k, rows in enumerate(groups)
        for s in range(0, len(rows), _BATCH)
    ]
    parts: list[dict[str, torch.Tensor]] = []
    for _, chunk in batches:
        r = to_device(chunk, mind.device)
        cont = bank[r]
        blend, first, held = _settle_content(mind, cont, r)
        old = first.masked_fill(recent[None], -float("inf"))
        best, arg = old.max(1)
        unit, reading = reading_units(mind, cont)
        bi, bw = _brought(mind, blend, held)
        # what each moment held or brought to mind: its units brought to mind, and the unit it
        # read when it was reading
        units = torch.cat([bi, unit[:, None]], 1)
        weights = torch.cat([bw, reading.to(bw.dtype)[:, None]], 1)
        keep = weights > 0
        inside = keep & (units < n_beliefs)
        if mind.units.space is not None:  # the space has no beliefs: it adds no uncertainty
            inside = inside & (units != mind.units.space)
        at = units.clamp(max=max(n_beliefs - 1, 0))
        u = 1.0 / (1.0 + ev[at].clamp_min(0)) / (1.0 + z[at]) if n_beliefs else torch.zeros_like(bw)
        count = inside.sum(1)
        unc = torch.where(
            count > 0, (u * inside).sum(1) / count.clamp_min(1), torch.zeros_like(bw[:, 0])
        )
        # a seen moment's scene: its meaning (innate vision), or its vision without the caption
        seen = source[r] if source is not None else cont
        # a reading moment's scene is drawn from the related moments that were not reading
        value, index = first.topk(min(_RELATED, n_bank - 1), dim=1)
        w = torch.softmax(g.time_sharpness * value, 1)
        _, is_read = reading_units(mind, bank[index.flatten()])
        w = torch.where(is_read.reshape(index.shape), torch.zeros_like(w), w)
        total = w.sum(1)
        pool = source if source is not None else bank
        drawn = ((w / total[:, None]).to(torch.complex64)[:, None, :] @ pool[index])[:, 0]
        has_scene = ~reading | (total >= 1e-3)
        parts.append(
            {
                "best": best, "arg": arg, "unc": unc, "unit": unit, "reading": reading,
                "units": units, "weights": weights, "keep": keep, "inside": inside, "has_scene": has_scene,
                "seen": seen, "drawn": drawn,
            }
        )  # fmt: skip
    if source is None:  # the vision of each, without the caption: every batch chosen together
        left = _visions(mind, [p["seen"] for p in parts] + [p["drawn"] for p in parts])
        for p, seen, drawn in zip(parts, left[: len(parts)], left[len(parts) :]):
            p["seen"], p["drawn"] = seen, drawn
    for p in parts:
        seen = p["seen"] / p["seen"].norm(dim=1, keepdim=True).clamp_min(1e-9) * sqrt_d
        drawn = p["drawn"] / p["drawn"].norm(dim=1, keepdim=True).clamp_min(1e-9) * sqrt_d
        p["scenes"] = torch.where(p["reading"][:, None], drawn, seen)
    if g.replay_score == "information_gain":
        means, base = b.mean_scenes(), b.average_scene()
        for p in parts:  # one batch each: the gain of every moment in it at once
            sharpen, correct = information_gain(
                mind, p["scenes"], p["units"], p["weights"],
                p["inside"] & p["has_scene"][:, None], ev, means, base,
            )  # fmt: skip
            p["gain"] = (sharpen + correct).sum(1)
    else:
        for p in parts:
            p["gain"] = torch.zeros_like(p["unc"])
    # one hand-over to the host for every batch, then the per-moment records
    host = {k: torch.cat([p[k] for p in parts]).cpu() for k in _RECORDS} if parts else {}
    out: list[dict[str, list]] = [
        {
            k: []
            for k in (
                "old_best",
                "old_row",
                "unc",
                "gain",
                "scene",
                "unit",
                "read",
                "units",
                "weights",
            )
        }
        for _ in groups
    ]
    offset = 0
    for (k, chunk), p in zip(batches, parts):
        o = out[k]
        for i in range(len(chunk)):
            j = offset + i
            b_i = float(host["best"][j])
            o["old_best"].append(b_i)
            o["old_row"].append(int(host["arg"][j]) if math.isfinite(b_i) else -1)
            o["unc"].append(float(host["unc"][j]))
            o["gain"].append(float(host["gain"][j]))
            o["scene"].append(p["scenes"][i] if bool(host["has_scene"][j]) else None)
            o["unit"].append(int(host["unit"][j]))
            o["read"].append(bool(host["reading"][j]))
            o["units"].append(host["units"][j][host["keep"][j]])
            o["weights"].append(host["weights"][j][host["keep"][j]])
        offset += len(chunk)
    return out


def _simultaneous(mind: Mind) -> dict[int, range]:
    """Group adjacent encounters only when their pure clock coordinates agree.

    A question and several returns can share a tick. Temporal steps move strictly
    between ticks. Within a tick retain admission order, without inventing offsets.
    The first clock coordinate is only a cheap filter for the full comparison.
    """
    times = mind.episodes._contexts
    clock = mind.context.clock.nonzero().flatten()
    if len(times) < 2 or not len(clock):
        return {}
    first = times[:, clock[0]]
    adjacent = (first[1:] == first[:-1]).nonzero().flatten()
    if not len(adjacent):
        return {}
    # A true entry joins the rows on either side. Pad the ends with breaks.
    joins = torch.zeros(len(times) + 1, device=times.device, dtype=torch.bool)
    for block in adjacent.split(max(1, 2**20 // times.shape[1])):
        joins[block + 1] = (times[block][:, clock] == times[block + 1][:, clock]).all(1)
    edges = (joins[:-1] != joins[1:]).nonzero().flatten().reshape(-1, 2)
    groups: dict[int, range] = {}
    for start, last in edges.tolist():
        group = range(start, last + 1)
        groups.update(dict.fromkeys(group, group))
    return groups


def _stretches(
    mind: Mind,
    rows: list[int],
    ticks: list[int],
    now_tick: int,
    memo: Memo,
    simultaneous: dict[int, range],
) -> list[tuple[list[int], list[int]]]:
    """Each start stepped on to a stretch of up to replay_stretch moments; the stretches are
    stepped together, one step of every unfinished stretch at once. A step is taken from the
    moment reached, in its own context."""
    limit = mind.givens.replay_stretch
    out: list[tuple[list[int], list[int]]] = []
    for row, tick in zip(rows, ticks):
        # Keep the actual starting occurrence first, even in a short stretch.
        stop = simultaneous[row].stop if row in simultaneous else row + 1
        group = list(range(row, min(row + limit, stop)))
        out.append((group, [tick] * len(group)))
    times = mind.episodes._contexts
    going = [i for i, (held, _) in enumerate(out) if len(held) < limit]
    while going:
        last = [out[i][0][-1] for i in going]
        here = times[to_device(last, mind.device)]
        taken = steps(mind, last, [out[i][1][-1] for i in going], here, 1, 0, now_tick, memo)
        still = []
        for i, s in zip(going, taken):
            if s is None:
                continue
            group = list(simultaneous.get(s[0], range(s[0], s[0] + 1))[: limit - len(out[i][0])])
            out[i][0].extend(group)
            out[i][1].extend([s[1]] * len(group))
            if len(out[i][0]) < limit:
                still.append(i)
        going = still
    return out


def _sequences(read: list[bool], units: list[int]) -> list[list[int]]:
    out, cur = [], []
    for r, u in zip(read, units):
        if r:
            cur.append(u)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _collect(report: ReplayReport, mom: dict[str, list], group: int) -> None:
    report.reading.extend(_sequences(mom["read"], mom["unit"]))
    for scene, units, weights, read in zip(mom["scene"], mom["units"], mom["weights"], mom["read"]):
        report.scenes.append((scene, units, weights, "read" if read else "seen"))
        report.groups.append(group)


def replay(mind: Mind, budget: int, now_tick: int, mode: str = "signals") -> ReplayReport:
    """Select replay stretches while advancing the learner's replay RNG coherently."""
    # This operation grows the belief table and consumes the continuing RNG.
    # Its successive internal reads use one retained prefix.
    with mind._writer_lock, mind.episodes._capture_lock():
        return _replay(mind, budget, now_tick, mode)


def _replay(mind: Mind, budget: int, now_tick: int, mode: str) -> ReplayReport:
    if mode not in MODES:
        raise ValueError(f"replay mode must be one of {MODES}, got {mode!r}")
    report = ReplayReport()
    bank = mind.episodes._content
    if mode == "none" or budget <= 0 or len(bank) == 0:
        return report
    start = time.perf_counter()
    g, ctx = mind.givens, mind.context
    mind.beliefs.grow_to(mind.units.size)
    # 1. the recent stretch, stepping back from now by Cliste's context
    now = ctx.vector
    row = int(recall_at(mind, now[None]).argmax(1)[0])
    times = mind.episodes._contexts
    tick = int(when_of(mind, times[row : row + 1], 0, now_tick)[0])
    simultaneous = _simultaneous(mind)
    rows: list[int] = []
    ticks: list[int] = []
    memo: Memo = {}  # Cliste's moments do not change during replay: every step shares it
    while len(rows) < budget:
        group = simultaneous.get(row, range(row, row + 1))
        held = group[::-1][: budget - len(rows)]
        rows.extend(held)
        ticks.extend([tick] * len(held))
        if len(rows) == budget:
            break
        previous = step(mind, row, tick, context_of(mind, row), -1, 0, now_tick, memo)
        if previous is None:
            break
        row, tick, _ = previous
    rows.reverse()
    ticks.reverse()
    report.recent, report.recent_ticks = rows, ticks
    recent = torch.zeros(len(bank), dtype=torch.bool, device=mind.device)
    recent[torch.tensor(rows, device=mind.device)] = True
    # Cliste's beliefs do not change during replay: their signals are read once
    signals = (mind.beliefs.evidence(), mind.beliefs.distinctiveness())
    mom = _moments(mind, rows, ticks, recent, signals)
    report.surprise = [1.0 - b if math.isfinite(b) else 1.0 for b in mom["old_best"]]
    report.uncertainty = mom["unc"]
    report.gain = mom["gain"]
    _collect(report, mom, 0)
    # 2. more stretches: called up by the recent moments, or at random ticks
    n_starts = max(1, round(budget / g.replay_stretch))
    n_random = n_starts if mode == "uniform" else round(n_starts * g.replay_random)
    n_called = n_starts - n_random
    starts: list[tuple[str, int, dict | None]] = []
    if n_called > 0:
        if g.replay_score == "information_gain":
            score = [x + 1e-6 for x in report.gain]
        else:
            score = [s + u + 1e-6 for s, u in zip(report.surprise, report.uncertainty)]
        p = torch.tensor(score, dtype=torch.float64)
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
        starts += [("random", int(r), None) for r in moment_at(mind, t_rand).tolist()]
    if not starts:
        report.seconds = time.perf_counter() - start
        return report
    # when each start happened, read from all their clock bands in one pass over Cliste's life
    start_rows = torch.tensor([r for _, r, _ in starts], device=mind.device)
    start_ticks = when_of(mind, times[start_rows], 0, now_tick).tolist()
    stretches = _stretches(
        mind, [r for _, r, _ in starts], start_ticks, now_tick, memo, simultaneous
    )
    # each stretch settled as on its own, all of them taken together
    moms = _moments_of(mind, [s_rows for s_rows, _ in stretches], recent, signals)
    for (kind, _, start_record), (s_rows, _), mom in zip(starts, stretches, moms):
        report.stretches.append(s_rows)
        report.kinds.append(kind)
        if start_record is not None:
            report.called.append(start_record)
        _collect(report, mom, len(report.stretches))
    report.seconds = time.perf_counter() - start
    return report
