"""Replay view of a memory, plus optional descriptions, meanings and sensor detail.

Public reads are independent copies. Core calculations borrow private tensor views for
the duration of a read. Descriptions have their own count because a photo can have several.
"""

from __future__ import annotations

from typing import Any

import torch

from cliste import regions
from cliste.core.host import copy_state, to_host
from cliste.core.memory import Memory
from cliste.core.rows import Rows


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
        self._descriptions = Rows(dim, self.device)
        self._meanings = Rows(dim, self.device) if meanings else None
        self._regions: list[dict | None] = []

    def connect(self, memory: Memory) -> None:
        """Use one occurrence table. Older snapshots supply one content vector per row."""
        if self._memory is memory:
            return
        if self._memory is not None or self._times is None:
            raise ValueError("expected timed episodes without another owner")
        self._bank, self._times = memory._replay_rows(self._bank, self._times)
        self._memory = memory

    @property
    def size(self) -> int:
        return len(self._memory) if self._memory is not None else len(self._bank)

    def _align_details(self) -> None:
        """Fill optional detail columns for ordinary encounters with no supplied detail."""
        if self._regions and len(self._regions) < self.size:
            self._regions.extend([None] * (self.size - len(self._regions)))
        if self._meanings is not None and len(self._meanings) < self.size:
            column = self._meanings
            column.reserve(self.size)
            column.buf[len(column) : self.size].zero_()
            column.n = self.size

    @property
    def _content(self) -> torch.Tensor:
        # A derived, device-local replay view. Only the memory owns membership and time.
        if self._memory is not None and len(self._bank) < self.size:
            for block in self._memory._traces(len(self._bank)):
                self._bank.extend(block)
        return self._bank.rows

    @property
    def _contexts(self) -> torch.Tensor:
        if self._times is None:
            raise ValueError("these episodes keep no context")
        return self._times.rows

    @property
    def _scenes(self) -> torch.Tensor:
        self._align_details()
        if self._meanings is None:
            raise ValueError("these episodes keep no meanings")
        return self._meanings.rows

    def content_at(self, indices: torch.Tensor) -> torch.Tensor:
        """Copy just the selected content rows, in query order."""
        return self._content.index_select(0, indices)

    @property
    def description_count(self) -> int:
        return len(self._descriptions)

    def descriptions_at(self, indices: torch.Tensor) -> torch.Tensor:
        return self._descriptions.rows.index_select(0, indices)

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
        return self._descriptions.rows.clone()

    @property
    def regions(self) -> tuple[dict | None, ...]:
        """Detached sensor details for export. Recall uses the owned records directly."""
        self._align_details()
        return tuple(map(copy_state, self._regions)) if self._regions else (None,) * self.size

    @property
    def detailed_count(self) -> int:
        """Count episodes with sensory detail without exporting their tensors."""
        return sum(event is not None for event in self._regions)

    def search_regions(self, cues: torch.Tensor):
        """Score constituent cues against retained detail without exporting the bank."""
        self._align_details()
        return regions.search(self._regions or (None,) * self.size, cues)

    def validate_observation(self, observation: dict) -> None:
        last = next((e["end"] for e in reversed(self._regions) if e is not None), None)
        regions.validate([observation], dim=self.dim, after=last)

    def add(
        self,
        trace: torch.Tensor,
        descriptions: torch.Tensor | None,
        context: torch.Tensor | None = None,
        meaning: torch.Tensor | None = None,
        *,
        observation: dict | None = None,
        ticks: int = 0,
    ) -> int:
        """Stage optional details before admitting the moment on the owning clock."""
        if self._memory is None:
            if ticks or (context is None) != (self._times is None):
                raise ValueError("a moment's context is written exactly when episodes keep context")
        elif context is not None or trace.shape != (self.dim,):
            raise ValueError("the memory supplies the context of each observation")
        if (meaning is None) != (self._meanings is None):
            raise ValueError("a moment's meaning is written exactly when episodes keep meanings")
        if observation is not None:
            self.validate_observation(observation)
        owned = copy_state(observation) if observation is not None else None
        # A failed copy can only touch unused capacity. The next write reuses that tail.
        self._align_details()
        row = self.size
        pending: list[tuple[Rows, int]] = []
        if self._memory is None:
            pending.append((self._bank, self._bank.stage(trace[None], 1)))
            if self._times is not None and context is not None:
                pending.append((self._times, self._times.stage(context[None], 1)))
        if self._meanings is not None and meaning is not None:
            pending.append((self._meanings, self._meanings.stage(meaning[None], 1)))
        if descriptions is not None:
            pending.append((self._descriptions, self._descriptions.stage(descriptions)))

        if self._memory is not None:
            self._memory._admit(trace, ticks, identify=False)
        if observation is not None or self._regions:
            details = self._regions or [None] * row
            details.append(owned)
            self._regions = details
        for column, size in pending:
            column.n = size
        return row

    def replace_descriptions(self, new: torch.Tensor) -> None:
        updated = Rows(self.dim, self.device)
        updated.n = updated.stage(new)
        self._descriptions = updated

    def state(self) -> dict[str, Any]:
        self._align_details()
        out: dict[str, Any] = {"descriptions": to_host(self._descriptions.rows)}
        if self._memory is not None and self._memory._links:
            # Store issued identities and membership, never a second, derived bank.
            out["associations"] = self._memory._association_state()
        else:
            out["bank"] = to_host(self._content)
        if self._times is not None:
            out["times"] = to_host(self._contexts)
        if self._meanings is not None:
            out["meanings"] = to_host(self._scenes)
        if self._regions:
            out["regions"] = regions.snapshot(self._regions, dim=self.dim)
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
        ep = cls(dim, device, time_dim, meanings)
        if "associations" in state:
            if memory is None or len(memory) or "bank" in state:
                raise ValueError("expected one memory for multipart episodes")
            memory._restore({**state["associations"], "times": state["times"]})
            ep.connect(memory)
        for key, column in (
            ("bank", ep._bank),
            ("times", ep._times),
            ("meanings", ep._meanings),
            ("descriptions", ep._descriptions),
        ):
            if ep._memory is not None and key in ("bank", "times"):
                continue
            if (key in state) != (column is not None):
                raise ValueError(f"unexpected or missing episode column {key}")
            if column is not None:
                values = state[key]
                column.n = column.stage(values, ep.size if key in ("times", "meanings") else None)
                # Detect corrupted data without duplicating whole columns in a mask.
                for block in values.split(max(1, 2**20 // column.dim)):
                    if not torch.isfinite(block).all():
                        raise ValueError(f"non-finite episode column {key}")
        if "regions" in state:
            ep._regions = regions.restore(state["regions"], dim)
            if len(ep._regions) != ep.size:
                raise ValueError("sensor detail does not align with episodes")
        return ep
