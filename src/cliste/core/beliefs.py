"""Cliste's beliefs: for each unit, the bundle of the scenes it was read with, plus presence; and
the same bundle over every moment (the average scene). Rows are aligned with Cliste's units'
storage positions. Evidence is read from the presence component; distinctiveness compares a
unit's mean scene with the average scene against what that many random scenes would give.
Each item's own presence component is removed before the presence atom is added, so the
evidence readout counts items exactly.

Iteration 3 adds second-hand sums: scenes sleep gave a unit from replayed moments that held it
or brought it to mind, weighted, fading each sleep. Every reading of a belief uses the combined
sums, first + second_weight x second, unless it asks for first-hand only."""

from __future__ import annotations

import math

import torch

from cliste.core.givens import amount_of, project_out
from cliste.core.host import to_host
from cliste.core.rows import Rows


class Beliefs:
    def __init__(
        self,
        dim: int,
        presence: torch.Tensor,
        device: torch.device | str = "cpu",
        second_weight: float = 0.25,
        baseline: str = "every_scene",
        distinctiveness_by: str = "significance",
    ) -> None:
        self.dim = dim
        self.device = torch.device(device)
        self.presence = presence.to(self.device)
        self.second_weight = second_weight
        self._sums = Rows(dim, self.device)
        self._second = Rows(dim, self.device)
        self.average = torch.zeros(dim, dtype=torch.complex64, device=self.device)
        self.baseline = baseline
        self.distinctiveness_by = distinctiveness_by

    @property
    def size(self) -> int:
        return len(self._sums)

    @property
    def first_sums(self) -> torch.Tensor:
        return self._sums.rows

    @property
    def second_sums(self) -> torch.Tensor:
        return self._second.rows

    @property
    def sums(self) -> torch.Tensor:
        return self.first_sums + self.second_weight * self.second_sums

    def grow_to(self, n: int) -> None:
        for rows in (self._sums, self._second):
            if n > len(rows):
                rows.extend(
                    torch.zeros(n - len(rows), self.dim, dtype=torch.complex64, device=self.device)
                )

    def add(self, scene: torch.Tensor, units: torch.Tensor) -> None:
        """units: distinct storage positions of the units read in this moment."""
        units = units.to(self.device)
        item = (project_out(scene, self.presence) + self.presence)[None].expand(len(units), -1)
        self._sums.buf.index_add_(0, units, item)

    def add_seconds(
        self, scenes: torch.Tensor, which: torch.Tensor, units: torch.Tensor, weights: torch.Tensor
    ) -> None:
        """Many second-hand gains at once: unit units[j] gains weights[j] x (scenes[which[j]]
        + presence)."""
        items = project_out(scenes.to(self.device), self.presence) + self.presence
        w = weights.to(self.device, torch.float32)[:, None]
        self._second.buf.index_add_(0, units.to(self.device), items[which.to(self.device)] * w)

    def fade_second(self, factor: float) -> None:
        self._second.buf[: len(self._second)] *= factor

    def add_average(self, scene: torch.Tensor) -> None:
        self.average += project_out(scene, self.presence) + self.presence

    def evidence(self) -> torch.Tensor:
        return amount_of(self.sums, self.presence)

    def first_evidence(self) -> torch.Tensor:
        return amount_of(self.first_sums, self.presence)

    def second_evidence(self) -> torch.Tensor:
        return amount_of(self.second_sums, self.presence)

    def mean_scenes(self, first_only: bool = False) -> torch.Tensor:
        sums = self.first_sums if first_only else self.sums
        ev = amount_of(sums, self.presence).clamp_min(1.0)[:, None]
        return project_out(sums, self.presence) / ev / math.sqrt(self.dim)

    def average_scene(self) -> torch.Tensor:
        """The scene every unit's meaning is measured against. every_scene: every scene Cliste has
        seen (photos and frames). word_occasions: the scenes units were read or replayed with,
        from Cliste's retained sums (all units' sums over all their evidence), so moments without
        words do not move it."""
        total = self.sums.sum(0) if self.baseline == "word_occasions" else self.average
        n = float(amount_of(total, self.presence).clamp_min(1.0))
        return project_out(total, self.presence) / n / math.sqrt(self.dim)

    def distinctiveness(self, first_only: bool = False) -> torch.Tensor:
        """How far a unit's mean scene lies from the baseline at unit scale, over sigma
        (sigma^2 = 1 - |g|^2). significance: also times sqrt(evidence), about 1 for a unit whose
        scenes look like random scenes. size: the distance alone; evidence is its own signal."""
        g = self.average_scene()
        sigma = math.sqrt(max(1.0 - float(g.abs().pow(2).sum()), 1e-9))
        ev = self.first_evidence() if first_only else self.evidence()
        means = self.mean_scenes(first_only)
        spread = ev.clamp_min(0).sqrt() if self.distinctiveness_by == "significance" else 1.0
        z = (means - g[None]).norm(dim=1) * spread / sigma
        return torch.where(ev >= 1, z, torch.zeros_like(z))

    def state(self) -> dict[str, torch.Tensor]:
        return {
            "sums": to_host(self.first_sums),
            "second": to_host(self.second_sums),
            "average": to_host(self.average),
        }

    @classmethod
    def from_state(
        cls,
        dim: int,
        presence: torch.Tensor,
        state: dict[str, torch.Tensor],
        device: torch.device | str = "cpu",
        second_weight: float = 0.25,
        baseline: str = "every_scene",
        distinctiveness_by: str = "significance",
    ) -> Beliefs:
        b = cls(dim, presence, device, second_weight, baseline, distinctiveness_by)
        b._sums = Rows(dim, b.device, state["sums"])
        second = state.get("second")
        b._second = Rows(dim, b.device, second if second is not None else state["sums"] * 0)
        b.average = state["average"].to(b.device).clone()
        return b
