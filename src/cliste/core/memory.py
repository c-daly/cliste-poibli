"""Memory of independent vectors and the occasions they shared.

Storage indices express membership only. Cosine sees every stored vector.
Nothing here knows which cues are sounds, images, actions or other memories.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Literal, Self, overload

import torch

from cliste.core.context import Context, valid_context_vector
from cliste.core.givens import Givens
from cliste.core.history import (
    MemoryReader,
    MemoryView,
    Query,
    Question as Question,
    occurrence_projection,
)
from cliste.core.host import to_host
from cliste.core.membership import (
    Member,
    MembershipAdmission,
    evidence_slots,
    prepare_membership,
    project_members,
    projection_vector,
    select_projection,
)
from cliste.core.rows import Rows
from cliste.core.snapshot_io import atomic_save
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes
from cliste.core.vector_storage import State, StateStorage, VectorMember


ASSOCIATION_FIELDS = frozenset({"rng", "vectors", "links"})
STRUCTURED_ASSOCIATION_FIELDS = ASSOCIATION_FIELDS | {"occurrences"}
TYPED_ASSOCIATION_FIELDS = STRUCTURED_ASSOCIATION_FIELDS | {"typed", "projections"}
PREDICTIVE_ASSOCIATION_FIELDS = TYPED_ASSOCIATION_FIELDS | {"predictors"}


@dataclass(frozen=True)
class RecordedEncounter:
    """One previously retained encounter and its exact recorded time row."""

    parts: Sequence[Member]
    time: torch.Tensor
    projection: State | None = None


class Memory(MemoryReader):
    """One space. Each encounter adds one whole and links it to its actual parts."""

    def __init__(self, dim: int = Givens.dim, *, seed: int = 1) -> None:
        self._initialize(Context(self._settings(dim, seed)))

    @staticmethod
    def _settings(dim: int, seed: int) -> Givens:
        if type(dim) is not int or dim < 14 or type(seed) is not int or not 0 <= seed < 2**40:
            raise ValueError("invalid clock width or seed")
        return Givens(dim=dim, time_dim=dim, seed=seed, blend_scale=0.0)

    @classmethod
    def _with_context(cls, context: Context) -> Self:
        """Keep the original width, device and temporal representation of an existing life."""
        memory = cls.__new__(cls)
        memory._initialize(context)
        return memory

    @classmethod
    def from_history(
        cls,
        settings: Givens,
        clock: torch.Tensor,
        encounters: Iterable[RecordedEncounter],
        *,
        device: torch.device | str = "cpu",
    ) -> Self:
        """Import a row-indexed history and its live clock without reenacting it.

        The source order and identity seed determine all new whole identities.
        `whole_at(row)` resolves the original encounter index after restart.
        The supplied clock can differ from the last recorded time. Nothing is
        published to an existing life, even if a later record is invalid.
        """
        if (
            not isinstance(settings, Givens)
            or type(settings.dim) is not int
            or settings.dim < 1
            or type(settings.time_dim) is not int
            or settings.time_dim < 1
            or type(settings.seed) is not int
            or not 0 <= settings.seed * 1_000_003 + 173 < 2**64
        ):
            raise ValueError("expected core temporal settings")
        if not valid_context_vector(clock, settings.time_dim, torch.complex128):
            raise ValueError("invalid historical clock")
        memory = cls._with_context(Context(settings, device=device, vector=clock))
        for encounter in encounters:
            if not isinstance(encounter, RecordedEncounter):
                raise ValueError("expected a recorded encounter")
            when = encounter.time
            if not valid_context_vector(when, settings.time_dim, torch.complex64):
                raise ValueError("invalid historical occurrence time")
            members = memory._normalize_members(encounter.parts)
            draft, selected, _ = memory._draft(
                members, encounter.projection, project_ordinary=bool(settings.blend_scale)
            )
            memory._publish(draft, when, selected)
        return memory

    def _initialize(self, context: Context) -> None:
        self._lock = RLock()
        self._history_owner = object()
        self._view_cache: MemoryView | None = None
        self._clock = context
        self._config = context.givens
        self._min_pair = getattr(self._config, "min_pair", Givens.min_pair)
        dim, seed = self._config.dim, self._config.seed
        self._rng = torch.Generator().manual_seed(seed * 1_000_003 + 173)
        self._storage = StateStorage(dim)
        self._flat: Rows | None = None
        self._times = Rows(self._config.time_dim, context.device)
        self._links: dict[int, tuple[int, ...]] = {}
        self._occurrences: list[int] = []
        self._groups: set[int] = set()
        self._projections: dict[int, int] = {}

    @property
    def _states(self) -> Rows:
        return self._storage.dense

    @property
    def dim(self) -> int:
        return self._config.dim

    def __len__(self) -> int:
        with self._lock:
            return len(self._times)

    def _set_min_pair(self, min_pair: int) -> None:
        """Apply the live sleep dial to future views, preserving captured reads."""
        with self._lock:
            if self._min_pair != min_pair:
                self._min_pair = min_pair
                self._view_cache = None

    def read_view(self) -> MemoryView:
        """Capture a coherent published history without copying retained vectors.

        The same immutable view can be reused until the next occurrence. A
        reader retaining an older view keeps its original prefix after append.
        """
        with self._lock:
            self._index()
            if self._view_cache is None or self._view_cache.watermark != len(self._times):
                self._view_cache = MemoryView(
                    self._history_owner,
                    self._storage.read_view(),
                    self._times.rows,
                    self._links,
                    self._occurrences,
                    self._groups,
                    self._projections,
                    self._min_pair,
                )
            return self._view_cache

    def _view_is_current(self, owner: object, watermark: int) -> bool:
        with self._lock:
            return owner is self._history_owner and watermark == len(self._times)

    def _represented_view(self) -> MemoryView | None:
        """Capture represented content only if the history already contains it."""
        with self._lock:
            return self.read_view() if self._storage.typed else None

    def _owns_view(self, owner: object) -> bool:
        return owner is self._history_owner

    def _read_for_queries(self, queries: Sequence[Query]) -> MemoryView:
        with self._lock:
            if self._flat is not None:
                # Reject invalid cues before migrating lazy flat history.
                for cues in queries:
                    if isinstance(cues, torch.Tensor):
                        if (cues.abs().amax(1) == 0).any():
                            raise ValueError("a zero cue has no direction")
                    else:
                        for cue in cues:
                            value = cue.decoded() if isinstance(cue, VectorMember) else cue
                            if not torch.any(value != 0):
                                raise ValueError("a zero cue has no direction")
            return self.read_view()

    def _replay_rows(self, bank: Rows, times: Rows) -> tuple[Rows, Rows]:
        """Attach a replay view, taking ownership of flat rows on first use."""
        with self._lock:
            if (bank.dim, times.dim, bank.device, times.device) != (
                self.dim,
                self._config.time_dim,
                self._clock.device,
                self._clock.device,
            ) or len(bank) != len(times):
                raise ValueError("incompatible episode representation")
            if len(bank) and (len(self) or self._flat is not None):
                raise ValueError("cannot combine two recorded histories")
            if not len(self) and self._flat is None:
                self._finish_device_write()
                self._flat, self._times = bank, times
                self._view_cache = None
            # Only the first adapter receives the live flat buffer. Later
            # adapters use their own derived cache over the same history;
            # sharing mutable cache lengths would couple independent readers.
            return bank, self._times

    def _index(self) -> None:
        """Index an existing one-vector history only when exact associations are needed.

        A historical life can be several gigabytes. Its replay rows and times are
        already complete. Assign the same deterministic wholes in admission order,
        without writing new occurrences or touching the clock.
        """
        # Inspecting or saving an empty memory must keep attached replay views
        # on the same columns until the first successful admission.
        if self._flat is None or not len(self._flat):
            return
        storage = StateStorage(self.dim)
        storage.dense.reserve(2 * len(self._flat))
        rng = self._rng
        links: dict[int, tuple[int, ...]] = {}
        occurrences: list[int] = []
        for trace in self._flat.rows:
            draft = prepare_membership((trace.cpu(),), storage, rng)
            length, typed = storage.stage(draft.added)
            storage.publish(length, typed, draft.slots)
            links.update(draft.links)
            occurrences.append(draft.whole)
            rng = draft.rng
        self._storage, self._rng = storage, rng
        self._links, self._occurrences = links, occurrences
        self._flat = None
        self._view_cache = None

    @property
    def context(self) -> Context:
        """Live clock; concurrent advancement uses the owner's advance method."""
        return self._clock

    @property
    def times(self) -> torch.Tensor:
        """Copy the committed time column without forcing lazy membership indexing."""
        with self._lock:
            rows = self._times.rows
            if rows.is_cuda:
                rows.record_stream(torch.cuda.current_stream(rows.device))
            return rows.clone()

    def time_at(self, row: int) -> torch.Tensor:
        """Read one committed time row without forcing flat-history indexing."""
        with self._lock:
            if type(row) is not int or not 0 <= row < len(self._times):
                raise IndexError("unknown occurrence")
            value = self._times.rows[row]
            if value.is_cuda:
                value.record_stream(torch.cuda.current_stream(value.device))
            return value.clone()

    def projection_at(self, row: int) -> torch.Tensor:
        """Resolve one occurrence directly, keeping flat replay histories lazy."""
        with self._lock:
            if type(row) is not int or not 0 <= row < len(self._times):
                raise IndexError("unknown occurrence")
            if self._flat is not None:
                value = self._flat.rows[row]
                if value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
            else:
                value = occurrence_projection(
                    self._storage,
                    self._links,
                    self._groups,
                    self._projections,
                    self._occurrences[row],
                )
            return value.clone()

    def advance(self, ticks: int) -> None:
        """Advance the continuing clock in the same serialization as admission."""
        if type(ticks) is not int or ticks < 0:
            raise ValueError("ticks must be a nonnegative integer")
        with self._lock:
            future = self._clock.fork()
            future.tick(ticks)
            self._finish_device_write()
            self._clock._commit(future)

    def future(self, ticks: int) -> torch.Tensor:
        """A future time cue at the memory width, without advancing the clock."""
        if type(ticks) is not int or ticks <= 0:
            raise ValueError("expected a positive tick count")
        with self._lock:
            later = self._clock.fork()
            later.tick(ticks)
            state = later.as_state()
            self._finish_device_write()
            return state

    def goal(
        self,
        wanted: torch.Tensor,
        future: torch.Tensor,
        *context: torch.Tensor,
        need: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bundle a target and time with ordinary cues. Keep legacy need= calls readable."""
        if need is not None:
            context = (*context, need)
        rows = [self._rows(v).cpu() for v in (wanted, future, *context)]
        if any(len(x) != 1 for x in rows):
            raise ValueError("expected a single state for each goal constituent")
        return self.observe(torch.cat(rows), ticks=0)

    def _member_tree(self, parts: Sequence[Member]) -> tuple[Member, ...]:
        if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)) or not len(parts):
            raise ValueError("expected a nonempty member sequence")
        members: list[Member] = []
        for part in parts:
            if isinstance(part, VectorMember):
                members.append(part.owned())
            elif isinstance(part, torch.Tensor):
                rows = self._rows(part)
                if len(rows) != 1:
                    raise ValueError("expected one vector per structured member")
                members.append(rows[0].cpu().clone())
            else:
                members.append(self._member_tree(part))
        return tuple(members)

    def _normalize_members(self, parts: Sequence[Member]) -> tuple[Member, ...]:
        try:
            return self._member_tree(parts)
        except RecursionError as exc:
            raise ValueError("cyclic or too deeply nested members") from exc

    def observe(
        self,
        parts: torch.Tensor | Sequence[Member],
        *,
        ticks: int = 1,
        projection: State | None = None,
    ) -> torch.Tensor:
        """Give this occurrence a fresh phasor. Share only byte-identical members.

        A nested sequence describes a structural group with its own identity.
        Only the enclosing encounter has an occurrence time. A vector may also
        reference an earlier whole. Preserve order and multiplicity for readback.
        Represented members require an explicit projection chosen from the
        actual retained content of the encounter.
        """
        whole = self._admit(parts, ticks, identify=True, projection=projection)
        assert whole is not None
        return whole

    @overload
    def observe_many(
        self,
        encounters: Sequence[torch.Tensor | Sequence[Member]],
        *,
        ticks: int | Sequence[int] = 1,
        projections: Sequence[State | None] | None = None,
        expected_start: int | None = None,
        last_replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_times: Literal[False] = False,
    ) -> list[torch.Tensor]: ...

    @overload
    def observe_many(
        self,
        encounters: Sequence[torch.Tensor | Sequence[Member]],
        *,
        ticks: int | Sequence[int] = 1,
        projections: Sequence[State | None] | None = None,
        expected_start: int | None = None,
        last_replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_times: Literal[True],
    ) -> tuple[list[torch.Tensor], torch.Tensor]: ...

    def observe_many(
        self,
        encounters: Sequence[torch.Tensor | Sequence[Member]],
        *,
        ticks: int | Sequence[int] = 1,
        projections: Sequence[State | None] | None = None,
        expected_start: int | None = None,
        last_replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_times: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], torch.Tensor]:
        """Admit all encounters in order as one atomic history publication.

        Each encounter owns its own identity and recorded time. A failed later
        encounter cannot publish an earlier one, consume an identity draw, or
        advance the live clock. Existing read views remain independent.
        Optionally return owned CPU copies of the newly committed time rows.
        An expected start ordinal protects callers that prepared learning state
        against a retained prefix before entering this transaction. Independent
        clock advances remain valid because occurrence times are assigned here.
        Optional replay buffers receive the final encounter's actual projection
        and time before publication, including for structured or typed members.
        """
        if not isinstance(encounters, Sequence) or isinstance(encounters, (str, bytes)):
            raise ValueError("expected a sequence of encounters")
        if type(return_times) is not bool:
            raise ValueError("return_times must be boolean")
        if expected_start is not None and (type(expected_start) is not int or expected_start < 0):
            raise ValueError("expected a nonnegative start ordinal")
        count = len(encounters)
        if last_replay_out is not None and not count:
            raise ValueError("a replay output requires at least one encounter")
        if type(ticks) is int:
            if ticks < 0:
                raise ValueError("expected a nonnegative tick count")
            durations = [ticks] * count
        elif isinstance(ticks, Sequence) and not isinstance(ticks, (str, bytes)):
            durations = list(ticks)
        else:
            raise ValueError("expected elapsed ticks for each encounter")
        if len(durations) != count or any(
            type(value) is not int or value < 0 for value in durations
        ):
            raise ValueError("expected matching nonnegative tick counts")
        if projections is None:
            projections = [None] * count
        if (
            not isinstance(projections, Sequence)
            or isinstance(projections, (str, bytes))
            or len(projections) != count
        ):
            raise ValueError("expected matching encounter projections")
        with self._lock:
            if expected_start is not None and expected_start != len(self._times):
                raise ValueError("retained memory changed during admission preparation")
            if not count:
                return (
                    (
                        [],
                        torch.empty(
                            (0, self._config.time_dim), dtype=torch.complex64, device="cpu"
                        ),
                    )
                    if return_times
                    else []
                )

            # A single encounter already has an atomic admission path. Stage
            # its time and optional replay outputs without copying retained metadata.
            if count == 1:
                times = (
                    torch.empty((1, self._config.time_dim), dtype=torch.complex64, device="cpu")
                    if return_times
                    else None
                )
                whole = self._admit(
                    encounters[0],
                    durations[0],
                    identify=True,
                    projection=projections[0],
                    replay_out=last_replay_out,
                    time_out=times,
                )
                assert whole is not None
                return ([whole], times) if times is not None else [whole]

            # The staged owner borrows immutable retained payloads and copies
            # only append metadata, RNG, clock and row handles/lengths. Appends
            # use spare capacity or grow the staged buffer as usual.
            staged = copy(self)
            staged._lock = RLock()
            staged._history_owner = object()
            staged._view_cache = None
            staged._storage = self._storage.fork()
            staged._times = self._times.fork()
            staged._flat = None if self._flat is None else self._flat.fork()
            staged._clock = self._clock.fork()
            staged._rng = self._rng.clone_state()
            staged._links = self._links.copy()
            staged._occurrences = self._occurrences.copy()
            staged._groups = self._groups.copy()
            staged._projections = self._projections.copy()
            wholes = []
            try:
                for parts, duration, projection in zip(
                    encounters, durations, projections, strict=True
                ):
                    whole = staged._admit_members(
                        parts, duration, identify=True, projection=projection
                    )
                    assert whole is not None
                    wholes.append(whole)
                times = to_host(staged._times.rows[-count:]) if return_times else None
                if last_replay_out is not None:
                    staged._stage_replay_outputs(
                        last_replay_out,
                        staged.projection_at(len(staged) - 1),
                        staged._times.rows[-1],
                    )
            except Exception:
                staged._finish_device_write()
                raise

            # Preserve the live time Rows and Context identities used by replay
            # clients attached to the owner. Only publish the completed batch.
            self._storage, self._rng = staged._storage, staged._rng
            self._times.buf, self._times.n = staged._times.buf, staged._times.n
            self._flat = staged._flat
            self._links, self._occurrences = staged._links, staged._occurrences
            self._groups, self._projections = staged._groups, staged._projections
            self._clock._commit(staged._clock)
            self._view_cache = None
            return (wholes, times) if times is not None else wholes

    def _admit(
        self,
        parts: torch.Tensor | Sequence[Member],
        ticks: int,
        *,
        identify: bool,
        projection: State | None = None,
        replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        expected_start: int | None = None,
        time_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Admit one row, optionally staging its core replay content and actual time."""
        # A rejected first indexed admission must also preserve the existing flat
        # replay representation. Conversion creates fresh storage and membership.
        with self._lock:
            self._check_admission_start(expected_start)
            previous = (self._flat, self._storage, self._rng, self._links, self._occurrences)
            previous_view = self._view_cache
            # A row stage can reserve a larger buffer before another column
            # fails. Keep the original backing handles until publication.
            columns = [self._storage.dense, self._times]
            if self._flat is not None:
                columns.append(self._flat)
            buffers = [column.buf for column in columns]
            try:
                whole = self._admit_members(
                    parts,
                    ticks,
                    identify=identify,
                    projection=projection,
                    replay_out=replay_out,
                    time_out=time_out,
                )
            except Exception:
                if previous[0] is not None and self._flat is None:
                    self._flat, self._storage, self._rng, self._links, self._occurrences = previous
                for column, buffer in zip(columns, buffers, strict=True):
                    column.buf = buffer
                self._view_cache = previous_view
                self._finish_device_write()
                raise
            self._view_cache = None
            return whole

    def _check_admission_start(self, expected_start: int | None) -> None:
        if expected_start is not None:
            if type(expected_start) is not int or expected_start < 0:
                raise ValueError("expected a nonnegative start ordinal")
            if expected_start != len(self._times):
                raise ValueError("retained memory changed during admission preparation")

    def _admit_replay(
        self,
        trace: torch.Tensor,
        ticks: int,
        *,
        evidence: Sequence[Member] = (),
        expected_start: int | None = None,
        replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Retain a replay trace with optional ordered evidence in the same encounter."""
        if not isinstance(trace, torch.Tensor) or trace.shape != (self.dim,):
            raise ValueError("expected one replay trace")
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise ValueError("expected a sequence of replay evidence")
        if not evidence:
            self._admit(
                trace, ticks, identify=False, replay_out=replay_out, expected_start=expected_start
            )
            return

        # Resolve an existing structural identity exactly as a trace-only replay
        # would resolve it. Preserve that reference, and retain its actual expanded
        # content explicitly so the other evidence never changes the projection.
        with self._lock:
            self._check_admission_start(expected_start)
            trace = self._rows(trace)[0].cpu().clone()
            members: list[Member] = [trace, *evidence]
            projection: State = trace
            slot = self._storage.slots.get(content_digest(trace))
            if slot is not None and slot in self._groups:
                content = project_members(
                    (slot,), self._links, self._groups.__contains__, self._storage.tensor_at
                )
                # A projected value can itself equal a structural identity. In
                # that case retain the literal value in its own representation.
                expanded = self._storage.slots.get(content_digest(content))
                projection = (
                    VectorMember(content, "cliste.replay-projection.v1")
                    if expanded is not None and expanded in self._groups
                    else content
                )
                members.append(projection)
            self._admit(
                members, ticks, identify=False, projection=projection, replay_out=replay_out
            )

    def _admit_members(
        self,
        parts: torch.Tensor | Sequence[Member],
        ticks: int,
        *,
        identify: bool,
        projection: State | None,
        replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        time_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if type(ticks) is not int or ticks < 0:
            raise ValueError("expected a nonnegative tick count")
        members: Sequence[Member]
        if isinstance(parts, torch.Tensor):
            rows = self._rows(parts).clone()
            members = ()
        else:
            rows = None
            members = self._normalize_members(parts)

        if (
            replay_out is not None
            and not identify
            and ((rows is None and projection is None) or (rows is not None and len(rows) != 1))
        ):
            raise ValueError("replay outputs require one replay admission with a projection")
        flat = (
            rows is not None
            and self._flat is not None
            and not identify
            and len(rows) == 1
            and projection is None
        )
        draft = None
        selected = None
        content = None
        replay_content = None
        if not flat:
            self._index()
            if rows is not None:
                members = tuple(rows.cpu())
            draft, selected, content = self._draft(
                members,
                projection,
                project_ordinary=rows is None and bool(self._config.blend_scale),
            )
            if identify and replay_out is not None:
                # Compute the actual prospective projection from the same
                # membership that will be published, independently of clock blending.
                replay_content = content if content is not None else self._project_draft(draft)

        future = self._clock.fork()
        if self._config.blend_scale:
            from cliste.core.vsa import bundle

            if content is None:
                assert rows is not None
                content = rows[0] if len(rows) == 1 else bundle(rows)
            when = future.encounter(content, ticks)
        else:
            future.tick(ticks)
            when = future.vector
        if not valid_context_vector(when, self._config.time_dim, torch.complex64) or not (
            valid_context_vector(future.vector, self._config.time_dim, torch.complex64)
        ):
            raise ValueError("invalid encounter clock state")
        if time_out is not None:
            time_out.copy_(when.detach()[None])
        if replay_out is not None and not identify:
            # A trace can refer to an existing structural group. In that
            # case the draft's actual projection is the expanded content.
            if content is None:
                assert rows is not None
                content = rows[0]
            self._stage_replay_outputs(replay_out, content, when)
        if flat:
            assert rows is not None and self._flat is not None
            # This very column is also the replay view. Publish both lengths together.
            n = self._flat.stage(rows, 1)
            t = self._times.stage(when[None], 1)
            self._finish_device_write()
            self._flat.n, self._times.n = n, t
            whole = None
        else:
            assert draft is not None
            whole = self._publish(
                draft,
                when,
                selected,
                replay_out=replay_out if identify else None,
                replay_content=replay_content,
            )
            self._flat = None
        self._clock._commit(future)
        return whole

    def _stage_replay_outputs(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor],
        content: torch.Tensor,
        when: torch.Tensor,
    ) -> None:
        """Populate caller-owned CPU replay buffers before publishing admission."""
        if not isinstance(outputs, tuple) or len(outputs) != 2:
            raise ValueError("expected a projection buffer and a time buffer")
        projection_out, time_out = outputs
        for buffer, width in ((projection_out, self.dim), (time_out, self._config.time_dim)):
            if (
                not isinstance(buffer, torch.Tensor)
                or buffer.shape != (width,)
                or buffer.device.type != "cpu"
                or buffer.dtype != torch.complex64
                or buffer.layout != torch.strided
            ):
                raise ValueError("invalid replay output buffer")
        if projection_out.untyped_storage().data_ptr() == time_out.untyped_storage().data_ptr():
            raise ValueError("replay output buffers require distinct storage")
        projection_out.copy_(content)
        time_out.copy_(when)

    def _finish_device_write(self) -> None:
        # CPU publication is synchronous. On CUDA, make the staged rows and
        # clock visible before a different reader or publisher stream can use
        # the published prefix. Only the writer's stream needs to finish.
        if self._times.device.type == "cuda":
            torch.cuda.current_stream(self._times.device).synchronize()

    def _draft(
        self,
        members: Sequence[Member],
        projection: State | None,
        *,
        project_ordinary: bool,
    ) -> tuple[MembershipAdmission, int | None, torch.Tensor | None]:
        """Prepare and validate the same membership for live and historical admission."""
        if projection is not None:
            projection = self._cue_member(projection)
        try:
            draft = prepare_membership(members, self._storage, self._rng)
        except RecursionError as exc:
            raise ValueError("too deeply nested members") from exc
        if (
            projection is not None
            or self._storage.typed
            or any(isinstance(value, VectorMember) for value in draft.added)
        ):
            selected = select_projection(
                draft, self._storage, self._links, self._groups, projection
            )
            if selected is not None:
                return draft, selected[0], selected[1]
        content = None
        if (
            project_ordinary
            or len(draft.links) > 1
            or any(slot in self._groups for slot in draft.links[draft.whole])
        ):
            # Validate the grouped replay projection even without a clock blend.
            content = self._project_draft(draft)
        return draft, None, content

    def _project_draft(self, draft: MembershipAdmission) -> torch.Tensor:
        def vector_at(slot: int) -> torch.Tensor:
            value = draft.at(slot, self._storage)
            assert isinstance(value, torch.Tensor)
            return value

        return project_members(
            draft.links[draft.whole],
            ChainMap(draft.links, self._links),
            lambda slot: slot in self._groups or slot in draft.links,
            vector_at,
        )

    def _publish(
        self,
        draft: MembershipAdmission,
        when: torch.Tensor,
        projection: int | None = None,
        *,
        replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        replay_content: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Publish all new membership together with one encounter and its time."""
        # Publish all columns together. A failed stage cannot change a previous row.
        n, typed = self._storage.stage(draft.added)
        t = self._times.stage(when[None], 1)
        self._finish_device_write()
        if replay_out is not None:
            assert replay_content is not None
            self._stage_replay_outputs(replay_out, replay_content, when)
        self._storage.publish(n, typed, draft.slots)
        self._times.n = t
        self._rng = draft.rng
        self._links.update(draft.links)
        self._occurrences.append(draft.whole)
        self._groups.update(slot for slot in draft.links if slot != draft.whole)
        if projection is not None:
            self._projections[draft.whole] = projection
        whole = draft.added[-1]
        assert isinstance(whole, torch.Tensor)
        return whole

    def remember(
        self, questions: Sequence[torch.Tensor], answers: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Record questions and link each to its actual returns from a common earlier read."""
        with self._lock:
            pairs = [
                (self._rows(q), self._rows(rows, allow_empty=True))
                for q, rows in zip(questions, answers, strict=True)
            ]
            for question, rows in pairs:
                for whole in rows:
                    slot = self._whole(whole)
                    if slot is None:
                        raise ValueError("unknown whole")
                if self._storage.typed:
                    for whole in (*question, *rows):
                        slot = self._whole(whole)
                        if slot is not None and slot in self._groups:
                            evidence = evidence_slots(
                                (slot,), self._links, self._groups.__contains__
                            )
                            if any(member in self._storage.typed for member in evidence):
                                raise ValueError(
                                    "represented group requires an explicit projection"
                                )
            log = []
            for q, rows in pairs:
                asked = self.observe(q)
                for w in rows:
                    self.observe(torch.stack((asked, w.cpu())), ticks=0)
                log.append(asked)
            return log

    def ask(
        self, cues: torch.Tensor, *, minimum: float = 1 - 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recall before writing. Return the question whole and all matching experiences."""
        found = self.recall(cues, experiences=True, minimum=minimum)
        return self.remember([cues], [found])[0], found

    def _association_state(self) -> dict:
        """The only durable content for a multipart encounter. Time is stored once per row."""
        with self._lock:
            self._index()
            state = dict(
                rng=self._rng.get_state(),
                links=self._links.copy(),
                **self._storage.snapshot_fields(),
            )
            if self._groups or self._projections:
                state["occurrences"] = tuple(self._occurrences)
            if self._projections:
                state.setdefault("typed", {})
                state["projections"] = self._projections.copy()
            return state

    def save(self, path: Path) -> None:
        """Write one self-contained checkpoint, never over an existing one."""
        atomic_save(path, self.state(), replace=False)

    def storage_bytes(self) -> tuple[int, int]:
        """Count retained encounter tensors and continuing state tensor bytes.

        Excludes Python metadata and unused allocation capacity. Does not
        materialize or hash the retained content.
        """
        with self._lock:
            content = (
                tensor_bytes(self._flat.rows)
                if self._flat is not None
                else self._storage.payload_bytes()
            )
            encounters = content + tensor_bytes(self._times.rows)
            total = (
                encounters + tensor_bytes(self._clock.state()) + tensor_bytes(self._rng.get_state())
            )
            return encounters, total

    def state(self) -> dict:
        """Return an independently owned checkpoint for embedding or file storage."""
        with self._lock:
            schema, state = self._checkpoint_state()
        return dict(schema=schema, state=state, digest=content_digest(state))

    def _checkpoint_state(self) -> tuple[int, dict]:
        """Copy one committed checkpoint under the publication lock."""
        clock = self._clock.state()["vector"]
        if not valid_context_vector(clock, self._config.time_dim, torch.complex128):
            raise ValueError("invalid clock")
        state = dict(
            dim=self.dim,
            seed=self._config.seed,
            clock=clock,
            times=self.times.cpu(),
            **self._association_state(),
        )
        # Preserve the original format whenever it can describe the live clock.
        # Slow bands can change after an encounter, and time can pass without a write.
        settings = self._config
        if not isinstance(settings, Givens):
            raise ValueError("expected core temporal settings")
        try:
            # Schema 1 remains the default public representation on write.
            # Other widths carry explicit Givens, as existing Mind exports do.
            standard = self.dim == Givens.dim and settings == self._settings(
                self.dim, settings.seed
            )
        except ValueError:
            # An inherited Context can carry settings outside the standard constructor.
            standard = False
        if (
            self._groups
            or self._projections
            or not standard
            or (len(self) and not byte_equal(self._times.rows[-1], self._clock.vector))
        ):
            state["givens"] = settings.to_json()
        if "predictors" in state:
            schema = 5
        elif self._projections:
            schema = 4
        elif self._groups:
            schema = 3
        else:
            schema = 2 if "givens" in state else 1
        return schema, state

    @classmethod
    def load(cls, path: Path, *, device: torch.device | str = "cpu") -> Self:
        return cls.from_state(
            torch.load(path, map_location="cpu", weights_only=True), device=device
        )

    @classmethod
    def from_state(cls, payload: dict, *, device: torch.device | str = "cpu") -> Self:
        """Restore the same validated schema from an embedded checkpoint."""
        if (
            not isinstance(payload, dict)
            or type(payload.get("schema")) is not int
            or payload.get("schema") not in (1, 2, 3, 4, 5)
            or not isinstance(payload.get("state"), dict)
            or content_digest(payload["state"]) != payload.get("digest")
        ):
            raise ValueError("invalid independent memory checkpoint")
        state = payload["state"]
        fields = {"dim", "seed", "clock", "times"}
        schema = payload["schema"]
        extended = schema != 1
        if extended:
            fields.add("givens")
        if schema == 5:
            fields.update(PREDICTIVE_ASSOCIATION_FIELDS)
        elif schema == 4:
            fields.update(TYPED_ASSOCIATION_FIELDS)
        elif schema == 3:
            fields.update(STRUCTURED_ASSOCIATION_FIELDS)
        else:
            fields.update(ASSOCIATION_FIELDS)
        if set(state) != fields:
            raise ValueError("invalid independent memory fields")
        if extended:
            settings = Givens.from_json(state["givens"])
            if settings.dim != state["dim"] or settings.seed != state["seed"]:
                raise ValueError("inconsistent memory settings")
        else:
            settings = cls._settings(state["dim"], state["seed"])
        clock = state["clock"]
        if not valid_context_vector(clock, settings.time_dim, torch.complex128):
            raise ValueError("invalid clock")
        memory = cls._with_context(Context(settings, device=device, vector=clock))
        memory._restore(state)
        if (
            not extended
            and len(memory)
            and not byte_equal(memory._times.rows[-1], memory._clock.vector)
        ):
            raise ValueError("clock disagrees with last encounter")
        return memory

    def _restore(
        self, state: dict, *, validate: Callable[[MemoryView], None] | None = None
    ) -> None:
        """Restore a history, optionally validating component receipts before publication."""
        with self._lock:
            try:
                self._restore_state(state, validate=validate)
            except Exception:
                self._finish_device_write()
                raise

    def _restore_state(
        self, state: dict, *, validate: Callable[[MemoryView], None] | None = None
    ) -> None:
        if len(self._storage) or len(self._times):
            raise ValueError("expected empty memory for restore")
        typed_format = "typed" in state or "projections" in state
        if typed_format and (
            not isinstance(state.get("typed"), dict)
            or not isinstance(state.get("projections"), dict)
            or not state["projections"]
            or "occurrences" not in state
        ):
            raise ValueError("invalid represented association fields")
        if "predictors" in state and (
            not typed_format or not isinstance(state["predictors"], dict) or not state["predictors"]
        ):
            raise ValueError("invalid predictor association fields")
        storage = StateStorage.from_state(
            self.dim, state["vectors"], state.get("typed"), state.get("predictors")
        )
        links = state["links"]
        # The tensor digest sorts mapping keys. Separately protect the encounter
        # order that aligns each whole with its clock row.
        if (
            not isinstance(links, dict)
            or any(type(w) is not int for w in links)
            or list(links) != sorted(links)
        ):
            raise ValueError("invalid associations")
        if "occurrences" in state:
            roots = state["occurrences"]
            if (
                not isinstance(roots, tuple)
                or not roots
                or any(type(slot) is not int or slot not in links for slot in roots)
                or any(left >= right for left, right in zip(roots, roots[1:]))
                or (len(roots) == len(links) and not typed_format)
            ):
                raise ValueError("invalid occurrence index")
            occurrences = list(roots)
        else:
            occurrences = list(links)
        groups = links.keys() - set(occurrences)
        times = state["times"]
        if not isinstance(times, torch.Tensor) or times.ndim != 2:
            raise ValueError("invalid memory time column")
        for block in times.split(max(1, 2**20 // self._times.dim)):
            if not torch.isfinite(block).all():
                raise ValueError("nonfinite time state")
        length = self._times.stage(times, len(occurrences))
        used: set[int] = set()
        unattached: set[int] = set()
        for whole, members in links.items():
            if (
                whole in used
                or not 0 <= whole < len(storage)
                or whole in storage.typed
                or not isinstance(members, tuple)
                or not members
                or any(type(i) is not int or not 0 <= i < whole for i in members)
            ):
                raise ValueError("invalid membership")
            used.update((whole, *members))
            # Each new structural group is attached during its own encounter.
            # An acyclic group referenced by a later group is carried by that
            # parent, until the timed root publishes the complete tree.
            unattached.difference_update(members)
            if whole in groups:
                unattached.add(whole)
            elif unattached:
                raise ValueError("unreferenced structural group in encounter")
        if used != set(range(len(storage))):
            raise ValueError("unlinked or missing state")
        if unattached:
            raise ValueError("unreferenced structural group")
        projections = state.get("projections", {})
        if (
            any(
                type(root) is not int or type(slot) is not int for root, slot in projections.items()
            )
            or list(projections) != sorted(projections)
            or projections.keys() - set(occurrences)
        ):
            raise ValueError("invalid projection index")
        if groups or typed_format:
            for root in occurrences:
                members = links[root]
                if typed_format:
                    evidence = evidence_slots(members, links, groups.__contains__)
                    projection = projections.get(root)
                    if projection is not None:
                        if projection not in evidence or projection in groups:
                            raise ValueError(
                                "projection must select an actual member of the encounter"
                            )
                        projection_vector(storage.at(projection), self.dim)
                        continue
                    if any(slot in storage.typed for slot in evidence):
                        raise ValueError("represented content requires a life-width projection")
                if any(slot in groups for slot in members):
                    project_members(members, links, groups.__contains__, storage.tensor_at)
        rng = self._rng.clone_state()
        rng.set_state(state["rng"])
        if validate is not None:
            validate(
                MemoryView(
                    self._history_owner,
                    storage.read_view(),
                    self._times.buf[:length],
                    links,
                    occurrences,
                    groups,
                    projections,
                    self._min_pair,
                )
            )
        self._finish_device_write()
        self._storage, self._times.n = storage, length
        self._rng = rng
        self._flat = None
        self._links = links.copy()
        self._occurrences, self._groups = occurrences, groups
        self._projections = projections.copy()
        self._view_cache = None
