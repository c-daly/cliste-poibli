"""Sleep: lasting structure reworked from Cliste's episodes. Only lasting structure changes.

1. Units from what Cliste has read. Every stored description is read back into Cliste's current
   units (cleanup: identity is similarity). Adjacent pairs are counted and their lift
   computed; the best pair (count >= min_pair, lift > 1) is joined, the join applied to the
   read-back sequences, and so on until the natural stop. The counts are then discarded, and
   every description is stored again in terms of the new units (reconsolidation). Traces
   are not touched.
2. Appearances that have drifted together are merged.

Iteration 3 (spec §7): sleep first replays (replay.py): the recent stretch, and stretches called
up by Cliste's own signals or started at random. The units of replayed reading join the stored
descriptions as sequences for step 1, so a book's order, which lives only in Cliste's context, can
make units. After the merges, second-hand beliefs fade, then each replayed moment gives its scene
to the units it held or brought to mind (enrichment).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from cliste.core.mind import Mind
from cliste.core.replay import ReplayReport, replay
from cliste.core.text import Units

SEP = -1


@dataclass
class SleepReport:
    joins_added: int
    merges: int
    seconds: float
    units: int
    descriptions: int
    joins: list[tuple[str, str]] = field(default_factory=list)  # (left, right), as spelled
    replay: ReplayReport | None = None
    gains: dict[int, dict[str, float]] = field(default_factory=dict)  # unit -> seen/read weight


def _apply(seq: np.ndarray, a: int, b: int, new: int) -> np.ndarray:
    hits = np.flatnonzero((seq[:-1] == a) & (seq[1:] == b))
    if a == b and len(hits) > 1:  # runs like x x x: take occurrences left to right, no overlap
        keep, last = [], -2
        for h in hits.tolist():
            if h > last + 1:
                keep.append(h)
                last = h
        hits = np.array(keep, dtype=np.int64)
    if len(hits) == 0:
        return seq
    seq = seq.copy()
    seq[hits] = new
    return np.delete(seq, hits + 1)


def learn_joins(
    sequences: list[list[int]], units: Units, min_pair: int, never: int | None = None
) -> tuple[list[list[int]], int]:
    parts: list[np.ndarray] = []
    for s in sequences:
        parts.append(np.asarray(s, dtype=np.int64))
        parts.append(np.array([SEP], dtype=np.int64))
    seq = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    added = 0
    while len(seq) > 1:
        a, b = seq[:-1], seq[1:]
        ok = (a != SEP) & (b != SEP)
        if never is not None:
            ok &= (a != never) & (b != never)
        if not ok.any():
            break
        v = units.size
        uniq, cnt = np.unique(a[ok] * v + b[ok], return_counts=True)
        unit = np.bincount(seq[seq != SEP], minlength=v).astype(np.float64)
        pa, pb = uniq // v, uniq % v
        lifts = cnt * float(ok.sum()) / (unit[pa] * unit[pb])
        lifts[cnt < min_pair] = -np.inf
        k = int(np.argmax(lifts))
        if not lifts[k] > 1.0:
            break
        x, y = int(pa[k]), int(pb[k])
        seq = _apply(seq, x, y, units.add_join(x, y))
        added += 1
    out: list[list[int]] = []
    cur: list[int] = []
    for u in seq.tolist():
        if u == SEP:
            out.append(cur)
            cur = []
        else:
            cur.append(u)
    return out, added


def enrich(mind: Mind, report: ReplayReport) -> dict[int, dict[str, float]]:
    """Each replayed moment gives its scene to the units it held or brought to mind
    (second-hand, weighted). A moment that brought no scene gives nothing."""
    gains: dict[int, dict[str, float]] = {}
    scenes: list[torch.Tensor] = []
    units_all: list[torch.Tensor] = []
    weights_all: list[torch.Tensor] = []
    which: list[torch.Tensor] = []
    for scene, units, weights, kind in report.scenes:
        if scene is None or len(units) == 0:
            continue
        units_c, weights_c = units.cpu(), weights.cpu()
        if mind.units.space is not None:
            keep = units_c != mind.units.space
            units_c, weights_c = units_c[keep], weights_c[keep]
            if len(units_c) == 0:
                continue
        which.append(torch.full((len(units_c),), len(scenes), dtype=torch.long))
        scenes.append(scene)
        units_all.append(units_c)
        weights_all.append(weights_c)
        for u, w in zip(units_c.tolist(), weights_c.tolist()):
            entry = gains.setdefault(int(u), {"seen": 0.0, "read": 0.0})
            entry[kind] += float(w)
    if scenes:  # every scene to all its units at once
        mind.beliefs.add_seconds(
            torch.stack([s.to(mind.device) for s in scenes]),
            torch.cat(which),
            torch.cat(units_all),
            torch.cat(weights_all),
        )
    return gains


def consolidate(mind: Mind, rep: ReplayReport | None = None) -> SleepReport:
    """Update lasting structure using the supplied replay, without selecting it."""
    with mind._writer_lock, mind.episodes._capture_lock():
        start = time.perf_counter()
        units = mind.units
        descriptions = mind.episodes._description_vectors
        stored = units.read_descriptions(descriptions) if len(descriptions) else []
        extra = rep.reading if rep is not None else []
        first_join = units.joins
        sequences, added = learn_joins(
            stored + extra, units, mind.givens.min_pair, never=units.space
        )
        made = list(zip(units.left_id[first_join:], units.right_id[first_join:]))
        spelled = units.spellings([i for pair in made for i in pair])
        joins = list(zip(spelled[0::2], spelled[1::2]))
        mind.beliefs.grow_to(mind.units.size)
        if stored:
            mind.episodes.replace_descriptions(mind.units.describe_many(sequences[: len(stored)]))
        merges = mind.appearances.merge()
        mind.beliefs.fade_second(mind.givens.second_fade)
        gains = enrich(mind, rep) if rep is not None else {}
        seconds = time.perf_counter() - start
        return SleepReport(
            added, merges, seconds, mind.units.size, len(stored), joins, replay=rep, gains=gains
        )


def sleep(mind: Mind, *, budget: int = 0, now_tick: int = 0, mode: str = "signals") -> SleepReport:
    with mind._writer_lock:
        start = time.perf_counter()
        rep = replay(mind, budget, now_tick, mode) if mode != "none" and budget > 0 else None
        report = consolidate(mind, rep)
        report.seconds = time.perf_counter() - start
        return report
