"""Coherent read-only access to a published prefix of ordinary memory."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set
from functools import cached_property
from itertools import groupby, islice
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from cliste.core.givens import Givens
from cliste.core.joins import Consolidation
from cliste.core.membership import (
    IndexedMember,
    Member,
    include_group_scores,
    project_members,
    projection_vector,
)
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import (
    State,
    StateReadView,
    StateStorage,
    VectorMember,
    VectorMemberMetadata,
    ordinary_rows,
)
from cliste.core.vsa import bundle

if TYPE_CHECKING:
    from cliste.core.memory import Memory


type Question = torch.Tensor | VectorMember | Sequence[State]
type Query = torch.Tensor | tuple[State, ...]
_SCORE_ELEMENTS = 2**24


def occurrence_projection(
    storage: StateStorage | StateReadView,
    links: Mapping[int, tuple[int, ...]],
    groups: Set[int],
    projections: Mapping[int, int],
    root: int,
) -> torch.Tensor:
    """Resolve one occurrence projection using the canonical member operation."""
    if root in projections:
        return projection_vector(storage.at(projections[root]), storage.dim)
    return project_members(links[root], links, groups.__contains__, storage.tensor_at)


class MemoryReader:
    """Shared association and readback operations over one captured history."""

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def read_view(self) -> MemoryView:
        raise NotImplementedError

    def _read_for_queries(self, queries: Sequence[Query]) -> MemoryView:
        return self.read_view()

    def _rows(self, x: torch.Tensor, *, allow_empty: bool = False) -> torch.Tensor:
        return ordinary_rows(x, self.dim, allow_empty=allow_empty)

    @property
    def states(self) -> torch.Tensor:
        """Every distinct state, including the wholes. A detached copy."""
        storage = self.read_view()._storage
        if storage.typed:
            raise ValueError("use iter_states for represented content")
        return storage.dense_rows.clone()

    def iter_states(self) -> Iterator[State]:
        """Read independent copies of stored states in captured logical score order."""
        return self.read_view()._storage.iter_states()

    @property
    def wholes(self) -> torch.Tensor:
        view = self.read_view()
        return view._storage.tensor_rows(torch.tensor(view._occurrences, dtype=torch.long))

    @property
    def times(self) -> torch.Tensor:
        rows = self.read_view()._time_rows
        # A released view can leave the CUDA copy in flight on a reader's stream.
        if rows.is_cuda:
            rows.record_stream(torch.cuda.current_stream(rows.device))
        return rows.clone()

    def whole_at(self, row: int) -> torch.Tensor:
        """Resolve a captured replay row to its exact occurrence identity."""
        if type(row) is not int or not 0 <= row < len(self):
            raise IndexError("unknown occurrence")
        view = self.read_view()
        return view._storage.tensor_at(view._occurrences[row]).clone()

    def occurrence_index(self, whole: torch.Tensor) -> int | None:
        """Find an exact timed whole identity in one captured prefix."""
        rows = self._rows(whole).cpu()
        view = self.read_view()
        slot = view._resolve_whole(rows)
        if slot is None:
            return None
        row = bisect_left(view._occurrences, slot)
        return row if row < len(view._occurrences) and view._occurrences[row] == slot else None

    def time_at(self, row: int) -> torch.Tensor:
        """Read only the captured encounter's retained time vector."""
        if type(row) is not int or not 0 <= row < len(self):
            raise IndexError("unknown occurrence")
        value = self.read_view()._time_rows[row]
        if value.is_cuda:
            value.record_stream(torch.cuda.current_stream(value.device))
        return value.clone()

    def projection_at(self, row: int) -> torch.Tensor:
        """Read one retained occurrence projection without scanning other rows."""
        view = self.read_view()
        if type(row) is not int or not 0 <= row < len(view):
            raise IndexError("unknown occurrence")
        return view._projection_at(view._occurrences[row]).clone()

    def _whole(self, whole: torch.Tensor) -> int | None:
        rows = self._rows(whole).cpu()
        return self.read_view()._resolve_whole(rows)

    def _member_view(self, whole: torch.Tensor) -> tuple[MemoryView, tuple[int, ...]]:
        rows = self._rows(whole).cpu()
        view = self.read_view()
        slot = view._resolve_whole(rows)
        if slot is None:
            raise ValueError("unknown whole")
        return view, view._links[slot]

    def parts(self, whole: torch.Tensor) -> torch.Tensor:
        """Open one exact whole identity without nearest-neighbor cleanup."""
        view, slots = self._member_view(whole)
        if any(slot in view._storage.typed for slot in slots):
            raise ValueError("use members for represented content")
        return view._storage.tensor_rows(torch.tensor(slots))

    def member_count(self, whole: torch.Tensor) -> int:
        """Count the direct members of an exact whole without decoding payloads."""
        _, slots = self._member_view(whole)
        return len(slots)

    def members(
        self, whole: torch.Tensor, *, start: int = 0, stop: int | None = None
    ) -> tuple[State, ...]:
        """Read an ordered member range, owning only the selected represented vectors."""
        view, slots = self._member_view(whole)
        stop = len(slots) if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(slots):
            raise ValueError("invalid member range")
        return view._storage.members(slots[start:stop])

    def consolidated_members(self, whole: torch.Tensor) -> tuple[Member, ...]:
        """Group recurring neighbours for reuse as ordinary nested members.

        The original order and all identities remain available through members().
        The grouping belongs to the same history prefix as the requested whole.
        """
        view, slots = self._member_view(whole)
        return view._open_groups(view._regions.members.get(slots, slots))

    def consolidated_history(self) -> tuple[Member, ...]:
        """Open recurring stretches with their original timed wholes as leaves."""
        view = self.read_view()
        return view._open_groups(view._regions.history)

    def occurrence_member_metadata(
        self, row: int, *, start: int = 0, stop: int | None = None
    ) -> tuple[VectorMemberMetadata | None, ...]:
        """Describe direct members at an actual occurrence ordinal without payload reads.

        Ordinary vectors (including whole references) have no represented metadata.
        """
        view = self.read_view()
        if type(row) is not int or not 0 <= row < len(view):
            raise IndexError("unknown occurrence")
        slots = view._links[view._occurrences[row]]
        stop = len(slots) if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(slots):
            raise ValueError("invalid member range")
        represented = view._storage.typed
        return tuple(
            represented[slot].metadata() if slot in represented else None
            for slot in slots[start:stop]
        )

    def projection(self, whole: torch.Tensor) -> torch.Tensor:
        """Read a chosen or derived occurrence projection at retained precision."""
        rows = self._rows(whole).cpu()
        view = self.read_view()
        slot = view._resolve_whole(rows)
        if slot is None or slot in view._groups:
            raise ValueError("unknown encounter")
        return view._projection_at(slot).clone()

    def nested(self, wholes: torch.Tensor) -> Iterator[torch.Tensor]:
        """Open referenced wholes within the same captured history."""
        rows = self._rows(wholes, allow_empty=True).cpu()
        return self.read_view()._nested(rows)

    def _traces(self, first: int) -> Iterator[torch.Tensor]:
        return self.read_view()._trace_rows(first)

    def _cue_member(self, cue: State) -> State:
        if isinstance(cue, VectorMember):
            return cue.owned()
        rows = self._rows(cue)
        if len(rows) != 1:
            raise ValueError("expected one vector per cue")
        return rows[0]

    def _query(self, cues: Question) -> Query:
        if isinstance(cues, torch.Tensor):
            return self._rows(cues)
        if isinstance(cues, VectorMember):
            return (self._cue_member(cues),)
        if not isinstance(cues, Sequence) or isinstance(cues, (str, bytes)) or not len(cues):
            raise ValueError("expected one or more state cues")
        return tuple(self._cue_member(cue) for cue in cues)

    @staticmethod
    def _validate_selection(minimum: float, tolerance: float) -> None:
        if not -1 <= minimum <= 1 or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("invalid minimum or tie tolerance")

    def scores(self, cues: Question, *, experiences: bool = False) -> torch.Tensor:
        """Score full compatible states, using maximum member evidence per occurrence."""
        query = self._query(cues)
        view = self._read_for_queries((query,))
        return view._score(query, experiences=experiences)

    def recall(
        self,
        cues: Question,
        *,
        experiences: bool = False,
        minimum: float = -1.0,
        tolerance: float = 1e-6,
    ) -> torch.Tensor:
        """Return copies of all equally good answers, with equal evidence per cue."""
        self._validate_selection(minimum, tolerance)
        query = self._query(cues)
        view = self._read_for_queries((query,))
        slots = view._select_slots(
            view._score(query, experiences=experiences),
            1,
            len(query),
            experiences,
            minimum,
            tolerance,
        )[0]
        if view._storage.typed and any(slot in view._storage.typed for slot in slots.tolist()):
            raise ValueError("use recall_members for represented content")
        return view._storage.tensor_rows(slots)

    def recall_members(
        self, cues: Question, *, minimum: float = -1.0, tolerance: float = 1e-6
    ) -> tuple[State, ...]:
        """Read all best-matching actual states, including exact represented values."""
        self._validate_selection(minimum, tolerance)
        query = self._query(cues)
        view = self._read_for_queries((query,))
        slots = view._select_slots(
            view._score(query, experiences=False), 1, len(query), False, minimum, tolerance
        )[0]
        return view._storage.members(slots.tolist())

    def recall_many(
        self,
        questions: torch.Tensor,
        *,
        experiences: bool = False,
        minimum: float = -1.0,
        tolerance: float = 1e-6,
    ) -> list[torch.Tensor]:
        """Batch independent questions [batch, cues, dim] within one history prefix."""
        if not isinstance(questions, torch.Tensor) or questions.ndim != 3 or not questions.numel():
            raise ValueError("expected one or more cues per question")
        self._validate_selection(minimum, tolerance)
        n, k, _ = questions.shape
        query = self._query(questions.flatten(0, 1))
        view = self._read_for_queries((query,))
        raw = view._score(query, experiences=experiences)
        slots = view._select_slots(raw, n, k, experiences, minimum, tolerance)
        return [view._storage.tensor_rows(row) for row in slots]

    def lookup(
        self,
        questions: Sequence[Question],
        *,
        device: str | torch.device = "cpu",
        minimum: float = 1 - 1e-6,
    ) -> list[torch.Tensor]:
        """Ask matching experience questions over one prefix, in bounded batches."""
        self._validate_selection(minimum, 1e-6)
        queries = [self._query(q) for q in questions]
        if not queries:
            return []
        # Reject unavailable or malformed query devices before promoting a
        # legacy flat history into its indexed representation.
        torch.empty(0, dtype=torch.complex64).to(device)
        view = self._read_for_queries(queries)
        groups: dict[int, list[int]] = defaultdict(list)
        answers: dict[int, torch.Tensor] = {}
        for i, q in enumerate(queries):
            if isinstance(q, torch.Tensor):
                groups[len(q)].append(i)
            else:
                slots = view._select_slots(
                    view._score(q, experiences=True, device=device),
                    1,
                    len(q),
                    True,
                    minimum,
                    1e-6,
                )[0]
                answers[i] = view._storage.tensor_rows(slots)
        for width, indices in groups.items():
            size = max(1, 256 // width)
            for start in range(0, len(indices), size):
                which = indices[start : start + size]
                rows = []
                for i in which:
                    query = queries[i]
                    assert isinstance(query, torch.Tensor)
                    rows.append(query)
                batch = torch.stack(rows).to(device)
                found = view.recall_many(batch, experiences=True, minimum=minimum)
                answers.update(zip(which, found, strict=True))
        return [answers[i] for i in range(len(queries))]

    def follow(
        self,
        answers: Sequence[torch.Tensor],
        contexts: Sequence[torch.Tensor],
        *,
        device: str | torch.device = "cpu",
        minimum: float = 1 - 1e-6,
    ) -> list[torch.Tensor]:
        """Ask again over the same history prefix with each returned member and context."""
        self._validate_selection(minimum, 1e-6)
        cues = [self._rows(c, allow_empty=True).cpu() for c in contexts]
        pairs = [
            (self._rows(rows, allow_empty=True), context)
            for rows, context in zip(answers, cues, strict=True)
        ]
        if not any(len(rows) for rows, _ in pairs):
            return [torch.empty((0, self.dim), dtype=torch.complex64) for _ in pairs]
        view = self.read_view()
        calls = [
            (
                i,
                (
                    torch.vstack((context, part))
                    if isinstance(part, torch.Tensor)
                    else (*context, part)
                ),
            )
            for i, (rows, context) in enumerate(pairs)
            for w in rows
            for part in view.members(w)
        ]
        hits = view.lookup([q for _, q in calls], device=device, minimum=minimum)
        groups: list[list[torch.Tensor]] = [[] for _ in answers]
        for (i, _), group in zip(calls, hits, strict=True):
            groups[i].append(group)
        return [torch.cat(g) if g else view._storage.dense_rows[:0].clone() for g in groups]


class MemoryView(MemoryReader):
    """A fixed occurrence prefix with shared, owned backing payloads.

    Capture holds the owner's publication lock only while taking the immutable
    metadata and existing payload prefixes. Appends can proceed during reads.
    The current live clock belongs to the writer, independently of this history.
    """

    def __init__(
        self,
        owner: object,
        storage: StateReadView,
        times: torch.Tensor,
        links: Mapping[int, tuple[int, ...]],
        occurrences: Sequence[int],
        groups: Set[int],
        projections: Mapping[int, int],
        min_pair: int = Givens.min_pair,
    ) -> None:
        self._owner = owner
        self._storage = storage
        self._time_rows = times
        self._links = MappingProxyType(dict(links))
        self._occurrences = tuple(occurrences)
        self._min_pair = min_pair
        self._groups = frozenset(groups)
        self._projections = MappingProxyType(dict(projections))

    @property
    def dim(self) -> int:
        return self._storage.dim

    def __len__(self) -> int:
        return len(self._occurrences)

    @property
    def watermark(self) -> int:
        """Number of committed occurrences visible to this read."""
        return len(self)

    def is_current(self, memory: Memory) -> bool:
        """Whether this prefix includes every occurrence of the given live owner."""
        return memory._view_is_current(self._owner, self.watermark)

    def belongs_to(self, memory: Memory) -> bool:
        """Whether this captured prefix belongs to the given history owner."""
        return memory._owns_view(self._owner)

    def read_view(self) -> MemoryView:
        return self

    @cached_property
    def _regions(self) -> Consolidation:
        # Derived solely from this immutable prefix, including after a reload.
        return Consolidation(self._links, self._occurrences, self._groups, self._min_pair)

    def _open_groups(self, parts: tuple[IndexedMember, ...]) -> tuple[Member, ...]:
        """Materialize only the requested membership, with independent owned leaves."""

        def open_part(part: IndexedMember) -> Member:
            if isinstance(part, int):
                return self._storage.members([part])[0]
            return tuple(open_part(child) for child in part)

        return tuple(open_part(part) for part in parts)

    def _resolve_whole(self, rows: torch.Tensor) -> int | None:
        if len(rows) != 1:
            return None
        slot = self._storage.slots.get(content_digest(rows[0]))
        if slot is None or slot not in self._links:
            return None
        return slot if byte_equal(self._storage.tensor_at(slot), rows[0]) else None

    def _nested(self, rows: torch.Tensor) -> Iterator[torch.Tensor]:
        for whole in rows:
            slot = self._resolve_whole(whole[None])
            if slot is None:
                raise ValueError("unknown whole")
            for part in self._links[slot]:
                if part in self._links:
                    if any(member in self._storage.typed for member in self._links[part]):
                        raise ValueError("use members for represented content")
                    yield self._storage.tensor_rows(torch.tensor(self._links[part]))

    def _projection_at(self, root: int) -> torch.Tensor:
        return occurrence_projection(
            self._storage, self._links, self._groups, self._projections, root
        )

    def _trace_rows(self, first: int) -> Iterator[torch.Tensor]:
        """Project actual members for replay in bounded batches."""
        pending = islice(self._occurrences, first, None)

        def trace_width(root: int) -> int | None:
            members = self._links[root]
            if root in self._projections or any(slot in self._groups for slot in members):
                return None
            return len(members)

        for width, group in groupby(pending, key=trace_width):
            if width is None:
                for root in group:
                    yield self._projection_at(root).to(torch.complex64)[None].clone()
                continue
            count = max(1, 2**20 // (self.dim * width))
            while batch := list(islice(group, count)):
                slots = torch.tensor([self._links[root] for root in batch], dtype=torch.long)
                member_rows = self._storage.tensor_rows(slots.flatten())
                yield (
                    member_rows
                    if width == 1
                    else bundle(member_rows.view(len(batch), width, self.dim))
                )

    def _score(
        self,
        cues: Query,
        *,
        experiences: bool,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        raw = self._storage.scores(cues, device=device, block_elements=_SCORE_ELEMENTS)
        if not experiences or not len(self):
            return raw
        include_group_scores(raw, self._links, self._groups)
        groups = [(w, *self._links[w]) for w in self._occurrences]
        slots = torch.tensor([i for row in groups for i in row])
        owners = torch.arange(len(groups)).repeat_interleave(
            torch.tensor([len(row) for row in groups])
        )
        out = raw.new_full((len(raw), len(self)), -torch.inf)
        return out.scatter_reduce_(
            1, owners.expand(len(raw), -1), raw.index_select(1, slots), reduce="amax"
        )

    def _select_slots(
        self,
        raw: torch.Tensor,
        n: int,
        k: int,
        experiences: bool,
        minimum: float,
        tolerance: float,
    ) -> list[torch.Tensor]:
        if not raw.numel():
            return [torch.empty(0, dtype=torch.long) for _ in range(n)]
        scores = raw.view(n, k, -1).mean(1)
        keep = (scores >= scores.amax(1, keepdim=True) - tolerance) & (scores >= minimum)
        indices = keep.nonzero()[:, 1]
        if experiences:
            indices = torch.tensor(self._occurrences)[indices]
        return list(indices.split(keep.sum(1).tolist()))
