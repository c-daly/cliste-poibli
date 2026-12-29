"""Recursive consolidation of ordered sequences. The owner retains the actual parts."""

from collections.abc import Mapping, Sequence, Set
from typing import Protocol

import numpy as np

from cliste.core.membership import IndexedMember

SEP = -1


class JoinTarget(Protocol):
    @property
    def size(self) -> int: ...

    def add_join(self, a: int, b: int) -> int: ...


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
    sequences: list[list[int]], units: JoinTarget, min_pair: int, never: int | None = None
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


class _Regions:
    """Apply the same joins to ordinary ordered membership and encounter order.

    During a pass, a symbol means a particular retained state or a previously
    joined pair. The returned membership refers back to the *actual* slots of
    each occurrence. Repeated observations never lose their distinct identities.
    """

    def __init__(self, size: int) -> None:
        self._base = size
        self._pairs: list[tuple[int, int]] = []

    @property
    def size(self) -> int:
        return self._base + len(self._pairs)

    def add_join(self, a: int, b: int) -> int:
        self._pairs.append((a, b))
        return self.size - 1

    def unpack(self, roots: Sequence[int], parts: Sequence[int]) -> tuple[IndexedMember, ...]:
        """Restore grouping around occurrence-specific parts, retaining duplicates."""
        pending = list(reversed(roots))
        opened: list[IndexedMember] = []
        leaves = iter(parts)
        while pending:
            slot = pending.pop()
            if slot == SEP:
                right, left = opened.pop(), opened.pop()
                opened.append((left, right))
            elif slot < self._base:
                opened.append(next(leaves))
            else:
                left, right = self._pairs[slot - self._base]
                pending.extend((SEP, right, left))
        assert next(leaves, None) is None
        return tuple(opened)


class Consolidation:
    """The same sleep operation within encounters and over their actual order.

    One ordered member sequence per occurrence, never a pair across two rows.
    For temporal adjacency a whole is one item. Occurrences with the same
    ordered direct parts share statistical support, but keep their own identity.
    """

    def __init__(
        self,
        links: Mapping[int, tuple[int, ...]],
        occurrences: tuple[int, ...],
        groups: Set[int],
        min_pair: int,
    ) -> None:
        # Like projection, open structural membership only. A reference to a
        # timed whole is evidence of that exact event. Children precede parents.
        canonical: dict[int, int] = {}
        shapes: dict[tuple[int, ...], int] = {}
        for group in sorted(groups):
            shape = tuple(canonical.get(i, i) for i in links[group])
            canonical[group] = shapes.setdefault(shape, group)

        parts: dict[int, int] = {}
        episodes: dict[tuple[int, ...], int] = {}
        rows: list[list[int]] = []
        order: list[int] = []
        for whole in occurrences:
            members = links[whole]
            if canonical:
                members = tuple(canonical.get(i, i) for i in members)
            order.append(episodes.setdefault(members, len(episodes)))
            # Singletons count toward member frequency even without a neighbour.
            rows.append([parts.setdefault(x, len(parts)) for x in members])

        # The two orders have different opportunities (a neighbour inside a
        # moment vs. a following moment). Keep their lift denominators separate.
        pieces = _Regions(len(parts))
        grouped, self.member_joins = learn_joins(rows, pieces, min_pair)
        self.members: dict[tuple[int, ...], tuple[IndexedMember, ...]] = {}
        for whole, row, result in zip(occurrences, rows, grouped, strict=True):
            if len(result) < len(row):
                key = links[whole]
                if key not in self.members:
                    self.members[key] = pieces.unpack(result, key)

        stretches = _Regions(len(episodes))
        (timeline,), self.temporal_joins = learn_joins([order], stretches, min_pair)
        self.history = (
            stretches.unpack(timeline, occurrences) if self.temporal_joins else occurrences
        )
