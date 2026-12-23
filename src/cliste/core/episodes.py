"""Replay projections and learned revisions of a continuing memory.

Public reads are independent copies. Core calculations borrow private tensor views for
the duration of a read. Descriptions have their own count because a photo can have several.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import repeat
from threading import RLock
from typing import Any

import torch

from cliste import regions
from cliste.core.history import MemoryView
from cliste.core.host import to_host
from cliste.core.memory import (
    ASSOCIATION_FIELDS,
    PREDICTIVE_ASSOCIATION_FIELDS,
    STRUCTURED_ASSOCIATION_FIELDS,
    TYPED_ASSOCIATION_FIELDS,
    Memory,
)
from cliste.core.replay_evidence import ReplayEvidence
from cliste.core.rows import Rows
from cliste.core.vector_storage import VectorMember


class Episodes:
    def __init__(
        self,
        dim: int,
        device: torch.device | str = "cpu",
        time_dim: int | None = None,
        meanings: bool = False,
    ) -> None:
        self.dim = dim
        self.time_dim = time_dim
        self.device = torch.device(device)
        self._memory: Memory | None = None
        self._bank = Rows(dim, self.device)
        self._times = Rows(time_dim, self.device) if time_dim is not None else None
        self._descriptions: Rows | None = Rows(dim, self.device)
        self._meanings = Rows(dim, self.device) if meanings else None
        self._keeps_meanings = meanings
        self._evidence: ReplayEvidence | None = None
        self._bank_lock = RLock()
        # Derived from the append-only owner. This avoids scanning or capturing
        # the entire history to check source order on every sensory admission.
        self._region_watermark = 0
        self._region_end: int | None = None

    def connect(self, memory: Memory) -> None:
        """Use one occurrence table. Older snapshots supply one content vector per row."""
        if self._memory is memory:
            return
        if self._memory is not None or self._times is None:
            raise ValueError("expected timed episodes without another owner")
        if self.description_count or (self._meanings is not None and len(self._meanings)):
            raise ValueError("separate replay evidence requires the historical reader")
        watermark = len(memory)
        view = memory._represented_view()
        if view is not None:
            self._region_end = regions.validate_memory(view)
            watermark = len(view)
        evidence = ReplayEvidence(memory, meanings=self._keeps_meanings)
        evidence.validate()
        self._attach_memory(memory, evidence, watermark)

    def _attach_memory(self, memory: Memory, evidence: ReplayEvidence, watermark: int) -> None:
        assert self._times is not None
        self._bank, self._times = memory._replay_rows(self._bank, self._times)
        self._memory = memory
        self._evidence = evidence
        self._descriptions = self._meanings = None
        self._region_watermark = watermark

    @property
    def size(self) -> int:
        return len(self._memory) if self._memory is not None else len(self._bank)

    @property
    def _content(self) -> torch.Tensor:
        return self._capture_replay()[0]

    def _capture_replay(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pin aligned replay and time rows, serializing only the derived cache updates."""
        with self._bank_lock:
            memory = self._memory
            if memory is None:
                return self._bank.rows, None if self._times is None else self._times.rows
            assert self._times is not None
            with memory._lock:
                content, times = self._bank.rows, self._times.rows
                blocks = memory._traces(len(content)) if len(content) < len(times) else None
                if times.is_cuda:
                    times.record_stream(torch.cuda.current_stream(times.device))
            if blocks is not None:
                # The captured iterator owns its fixed history prefix. Memory
                # can keep admitting experiences while this reader decodes it.
                staged = self._bank.fork()
                try:
                    for block in blocks:
                        staged.extend(block)
                finally:
                    memory._finish_device_write()
                self._bank = staged
                content = self._bank.rows
            if content.is_cuda:
                content.record_stream(torch.cuda.current_stream(content.device))
            return content, times

    def _trace_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow content and time from the same committed prefix for replay operations."""
        content, times = self._capture_replay()
        if times is None:
            raise ValueError("these episodes keep no context")
        return content, times

    @property
    def _contexts(self) -> torch.Tensor:
        if self._times is None:
            raise ValueError("these episodes keep no context")
        if self._memory is None:
            return self._times.rows
        with self._memory._lock:
            rows = self._times.rows
            if rows.is_cuda:
                rows.record_stream(torch.cuda.current_stream(rows.device))
            return rows

    @property
    def _scenes(self) -> torch.Tensor:
        if self._evidence is not None:
            return self._evidence.scene_rows
        if self._meanings is None:
            raise ValueError("these episodes keep no meanings")
        return self._meanings.rows

    @property
    def _description_vectors(self) -> torch.Tensor:
        if self._evidence is not None:
            return self._evidence.description_rows
        assert self._descriptions is not None
        return self._descriptions.rows

    def content_at(self, indices: torch.Tensor) -> torch.Tensor:
        """Copy just the selected content rows, in query order."""
        return self._content.index_select(0, indices)

    @property
    def description_count(self) -> int:
        return len(self._description_vectors)

    def descriptions_at(self, indices: torch.Tensor) -> torch.Tensor:
        return self._description_vectors.index_select(0, indices)

    @property
    def bank(self) -> torch.Tensor:
        return self._content.clone()

    @property
    def times(self) -> torch.Tensor:
        return self._contexts.clone()

    @property
    def meanings(self) -> torch.Tensor:
        return self._scenes.clone()

    @property
    def descriptions(self) -> torch.Tensor:
        return self._description_vectors.clone()

    @property
    def regions(self) -> tuple[dict | None, ...]:
        """Reconstruct owned sensor details from a captured common Memory prefix."""
        count = self.size
        view = None if self._memory is None else self._memory._represented_view()
        if view is None:
            return (None,) * count
        return tuple(regions.read_observation(view, row) for row in range(len(view)))

    @property
    def detailed_count(self) -> int:
        """Count episodes with sensory detail without exporting their tensors."""
        view = None if self._memory is None else self._memory._represented_view()
        return 0 if view is None else regions.detailed_count(view)

    def search_regions(self, cues: torch.Tensor):
        """Score constituent cues against retained detail without exporting the bank."""
        count = self.size
        view = None if self._memory is None else self._memory._represented_view()
        if view is None:
            return regions.search(repeat(None, count), cues)
        return regions.search_memory(view, cues)

    def _last_region_end(self, row: int) -> int | None:
        """Check the captured suffix if another caller appended to shared Memory."""
        if self._region_watermark == row:
            return self._region_end
        assert self._memory is not None
        view = self._memory._represented_view()
        if view is None:
            return None
        if len(view) != row:
            raise ValueError("retained memory changed during admission preparation")
        return regions.validate_memory(view, start=self._region_watermark, after=self._region_end)

    def add(
        self,
        trace: torch.Tensor,
        descriptions: torch.Tensor | None,
        context: torch.Tensor | None = None,
        meaning: torch.Tensor | None = None,
        *,
        observation: dict | None = None,
        ticks: int = 0,
        replay_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> int:
        """Stage optional details before admitting the moment on the owning clock."""
        if self._memory is None:
            if ticks or (context is None) != (self._times is None):
                raise ValueError("a moment's context is written exactly when episodes keep context")
            if replay_out is not None:
                raise ValueError("replay outputs require connected memory")
        elif context is not None or trace.shape != (self.dim,):
            raise ValueError("the memory supplies the context of each observation")
        if (meaning is not None) != self._keeps_meanings:
            raise ValueError("a moment's meaning is written exactly when episodes keep meanings")
        row = self.size
        evidence: tuple[VectorMember, ...] = ()
        source_end: int | None = None
        if observation is not None:
            if self._memory is None:
                raise ValueError("sensor details require connected Memory")
            evidence = regions.memory_members(observation, self.dim)
            source_end = observation["end"]
        if self._memory is not None:
            assert self._evidence is not None
            evidence += self._evidence.admission_members(meaning, descriptions)
            with self._memory._lock:
                if source_end is not None:
                    last = self._last_region_end(row)
                    if last is not None and source_end <= last:
                        raise ValueError("empty or unordered sensor episode")
                self._memory._admit_replay(
                    trace, ticks, evidence=evidence, expected_start=row, replay_out=replay_out
                )
                if source_end is not None:
                    self._region_end = source_end
                    self._region_watermark = row + 1
                elif self._region_watermark == row:
                    self._region_watermark = row + 1
                return row

        # A failed copy can only touch unused capacity in the standalone reader.
        pending: list[tuple[Rows, int]] = [(self._bank, self._bank.stage(trace[None], 1))]
        if self._times is not None and context is not None:
            pending.append((self._times, self._times.stage(context[None], 1)))
        if self._meanings is not None and meaning is not None:
            pending.append((self._meanings, self._meanings.stage(meaning[None], 1)))
        if descriptions is not None:
            assert self._descriptions is not None
            pending.append((self._descriptions, self._descriptions.stage(descriptions)))
        for column, size in pending:
            column.n = size
        return row

    def replace_descriptions(self, new: torch.Tensor) -> None:
        if self._evidence is not None:
            self._evidence.replace_descriptions(new)
            return
        updated = Rows(self.dim, self.device)
        updated.n = updated.stage(new)
        self._descriptions = updated

    @contextmanager
    def _capture_lock(self) -> Iterator[None]:
        """Serialize checkpoint capture with derived rows, revisions and admission."""
        with self._bank_lock:
            if self._memory is None:
                yield
            else:
                assert self._evidence is not None
                with self._evidence._lock, self._memory._lock:
                    yield

    def state(self) -> dict[str, Any]:
        if self._memory is not None:
            assert self._evidence is not None
            with self._capture_lock():
                row = self.size
                self._region_end = self._last_region_end(row)
                self._region_watermark = row
                out: dict[str, Any] = {}
                if self._memory._links:
                    out["associations"] = self._memory._association_state()
                else:
                    out["bank"] = to_host(self._content)
                revisions = self._evidence.revision_state()
                if revisions is not None:
                    out["description_revisions"] = revisions
                out["times"] = to_host(self._contexts)
                return out

        assert self._descriptions is not None
        out = {"descriptions": to_host(self._descriptions.rows), "bank": to_host(self._content)}
        if self._times is not None:
            out["times"] = to_host(self._contexts)
        if self._meanings is not None:
            out["meanings"] = to_host(self._scenes)
        return out

    @classmethod
    def from_state(
        cls,
        dim: int,
        state: dict[str, Any],
        device: torch.device | str = "cpu",
        time_dim: int | None = None,
        meanings: bool = False,
        *,
        memory: Memory | None = None,
    ) -> Episodes:
        if "regions" in state:
            raise ValueError("separate sensor detail checkpoint requires the historical reader")
        ep = cls(dim, device, time_dim, meanings)
        if memory is not None:
            return ep._restore_connected(memory, state)
        if "associations" in state or "description_revisions" in state:
            raise ValueError("expected one memory for multipart episodes")
        ep._load_columns(
            state,
            (
                ("bank", ep._bank),
                ("times", ep._times),
                ("meanings", ep._meanings),
                ("descriptions", ep._descriptions),
            ),
        )
        return ep

    def _restore_connected(self, memory: Memory, state: dict[str, Any]) -> Episodes:
        if (
            len(memory)
            or memory.dim != self.dim
            or memory.context.givens.time_dim != self.time_dim
            or memory.context.device != self.device
        ):
            raise ValueError("expected one compatible empty memory for episodes")
        for key in ("meanings", "descriptions"):
            if key in state:
                value = state[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.dtype != torch.complex64
                    or value.shape != (0, self.dim)
                ):
                    raise ValueError(
                        "separate replay evidence checkpoint requires the historical reader"
                    )

        if "associations" not in state:
            if "description_revisions" in state:
                raise ValueError("description revisions require retained evidence")
            self._load_columns(state, (("bank", self._bank), ("times", self._times)))
            self.connect(memory)
            return self

        associations = state["associations"]
        if (
            "bank" in state
            or not isinstance(associations, dict)
            or set(associations)
            not in (
                ASSOCIATION_FIELDS,
                STRUCTURED_ASSOCIATION_FIELDS,
                TYPED_ASSOCIATION_FIELDS,
                PREDICTIVE_ASSOCIATION_FIELDS,
            )
        ):
            raise ValueError("invalid episode associations")
        evidence = ReplayEvidence(memory, meanings=self._keeps_meanings)

        def validate(view: MemoryView) -> None:
            self._region_end = regions.validate_memory(view)
            evidence.restore_revisions(state.get("description_revisions"), view=view)

        memory._restore({**associations, "times": state["times"]}, validate=validate)
        self._attach_memory(memory, evidence, len(memory))
        return self

    def _load_columns(
        self, state: dict[str, Any], columns: tuple[tuple[str, Rows | None], ...]
    ) -> None:
        for key, column in columns:
            if (key in state) != (column is not None):
                raise ValueError(f"unexpected or missing episode column {key}")
            if column is not None:
                values = state[key]
                column.n = column.stage(values, self.size if key in ("times", "meanings") else None)
                # Detect corrupted data without duplicating whole columns in a mask.
                for block in values.split(max(1, 2**20 // column.dim)):
                    if not torch.isfinite(block).all():
                        raise ValueError(f"non-finite episode column {key}")
