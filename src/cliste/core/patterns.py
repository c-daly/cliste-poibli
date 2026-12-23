"""Bounded, reusable acquired vector exemplars with stable handles."""

from dataclasses import dataclass

import torch

from cliste.core.host import to_host
from cliste.core.vsa import merge_top_two


@dataclass(frozen=True)
class VocabularyConfig:
    max_entries: int = 2048
    threshold: float = 0.95
    margin: float = 0.0
    position_restricted: bool = False
    query_batch: int = 64
    bank_chunk: int = 512

    def validate(self) -> None:
        for name in ("max_entries", "query_batch", "bank_chunk"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"invalid {name}")
        if not -1 <= self.threshold <= 1 or not 0 <= self.margin <= 2:
            raise ValueError("invalid similarity policy")
        if type(self.position_restricted) is not bool:
            raise ValueError("invalid position restriction")


class PatternBank:
    def __init__(
        self, dim: int, config: VocabularyConfig, device: torch.device | str = "cpu"
    ) -> None:
        if type(dim) is not int or dim < 1:
            raise ValueError("invalid pattern dimension")
        config.validate()
        self.dim, self.config, self.device = dim, config, torch.device(device)
        self.vectors = torch.empty(
            (config.max_entries, dim), dtype=torch.complex64, device=self.device
        )
        self.slots = torch.full((config.max_entries,), -1, dtype=torch.int64, device=self.device)
        self.n = 0

    @torch.no_grad()
    def fork(self) -> "PatternBank":
        """Prepare an independent bank on the same device with the active exemplars."""
        bank = PatternBank(self.dim, self.config, self.device)
        bank.copy_from(self)
        return bank

    def _copy_active(self, vectors: torch.Tensor, slots: torch.Tensor) -> None:
        # Both writes target unused capacity of an empty destination. A failed
        # copy leaves no published exemplars, and a retry overwrites this tail.
        count = len(vectors)
        self.vectors[:count].copy_(vectors)
        self.slots[:count].copy_(slots)
        self.n = count

    @torch.no_grad()
    def copy_from(self, other: "PatternBank") -> None:
        """Copy the active exemplars into an empty bank with matching settings."""
        if type(self.n) is not int or self.n != 0:
            raise ValueError("destination pattern bank must be empty")
        if (
            not isinstance(other, PatternBank)
            or self.dim != other.dim
            or self.config != other.config
        ):
            raise ValueError("incompatible pattern bank settings")
        active = other.state(copy=False)
        self._copy_active(active["vectors"], active["slots"])

    def state(self, *, copy: bool = True) -> dict[str, torch.Tensor]:
        """Export compact owned CPU tensors or borrow the device-local active prefix.

        Borrowed views reference the bank's backing storage and require exclusive
        access. Use the owned export for compact checkpoint serialization.
        """
        if type(copy) is not bool:
            raise ValueError("state copy must be boolean")
        count = self.n
        if type(count) is not int or not 0 <= count <= self.config.max_entries:
            raise ValueError("invalid active pattern count")
        vectors, slots = self.vectors[:count], self.slots[:count]
        if copy:
            vectors, slots = to_host(vectors), to_host(slots)
        return dict(vectors=vectors, slots=slots)

    @staticmethod
    def _validated_state(
        dim: int,
        config: VocabularyConfig,
        state: dict[str, torch.Tensor],
        *,
        role_count: int | None,
        unit_phasors: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if type(dim) is not int or dim < 1:
            raise ValueError("invalid pattern dimension")
        config.validate()
        if role_count is not None and (type(role_count) is not int or role_count < 1):
            raise ValueError("invalid pattern role count")
        if type(unit_phasors) is not bool:
            raise ValueError("unit phasor validation must be boolean")
        if not isinstance(state, dict) or state.keys() != {"vectors", "slots"}:
            raise ValueError("invalid pattern bank fields")
        vectors, slots = state["vectors"], state["slots"]
        if (
            not isinstance(vectors, torch.Tensor)
            or vectors.ndim != 2
            or vectors.shape[1] != dim
            or vectors.dtype != torch.complex64
            or vectors.device.type != "cpu"
            or vectors.layout != torch.strided
            or len(vectors) > config.max_entries
            or not torch.isfinite(vectors).all()
        ):
            raise ValueError("invalid pattern vectors or capacity")
        if (
            not isinstance(slots, torch.Tensor)
            or slots.shape != (len(vectors),)
            or slots.dtype != torch.int64
            or slots.device.type != "cpu"
            or slots.layout != torch.strided
        ):
            raise ValueError("invalid pattern slots")
        if role_count is not None and ((slots < 0) | (slots >= role_count)).any():
            raise ValueError("invalid pattern slots for declared roles")
        if unit_phasors and not torch.allclose(
            vectors.abs(), torch.ones_like(vectors.real), atol=1e-5, rtol=0
        ):
            raise ValueError("invalid pattern unit phasors")
        return vectors, slots

    @torch.no_grad()
    def restore(
        self,
        state: dict[str, torch.Tensor],
        *,
        role_count: int | None = None,
        unit_phasors: bool = False,
    ) -> None:
        """Restore a validated CPU checkpoint into this empty bank's existing capacity."""
        if type(self.n) is not int or self.n != 0:
            raise ValueError("destination pattern bank must be empty")
        vectors, slots = self._validated_state(
            self.dim, self.config, state, role_count=role_count, unit_phasors=unit_phasors
        )
        self._copy_active(vectors, slots)

    @classmethod
    @torch.no_grad()
    def from_state(
        cls,
        dim: int,
        config: VocabularyConfig,
        state: dict[str, torch.Tensor],
        device: torch.device | str = "cpu",
        *,
        role_count: int | None = None,
        unit_phasors: bool = False,
    ) -> "PatternBank":
        """Validate a compact CPU checkpoint and restore independently owned exemplars.

        Callers with a declared role space can require its range and, when the
        representation uses unit phasors, require their retained precision.
        """
        vectors, slots = cls._validated_state(
            dim, config, state, role_count=role_count, unit_phasors=unit_phasors
        )
        bank = cls(dim, config, device)
        bank._copy_active(vectors, slots)
        return bank

    @torch.no_grad()
    def scores(
        self, queries: torch.Tensor, slots: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounded full-dimensional cosine; ties keep the earlier stable handle."""
        if queries.ndim != 2 or queries.shape[1] != self.dim or queries.dtype != torch.complex64:
            raise ValueError("invalid feature queries")
        if not torch.isfinite(queries).all():
            raise ValueError("nonfinite feature query")
        if self.config.position_restricted and (slots is None or slots.shape != (len(queries),)):
            raise ValueError("position-restricted queries require local slots")
        queries = queries.to(self.device)
        all_ids, all_values = [], []
        for qstart in range(0, len(queries), self.config.query_batch):
            q = queries[qstart : qstart + self.config.query_batch]
            values = torch.full((len(q), 2), -float("inf"), device=self.device)
            ids = torch.full((len(q), 2), -1, device=self.device, dtype=torch.long)
            qnorm = q.norm(dim=-1).clamp_min(1e-20)
            for start in range(0, self.n, self.config.bank_chunk):
                vectors = self.vectors[start : min(self.n, start + self.config.bank_chunk)]
                similarities = (q @ vectors.conj().T).real
                similarities = similarities / (
                    qnorm[:, None] * vectors.norm(dim=-1)[None].clamp_min(1e-20)
                )
                similarities = similarities.clamp(-1, 1)
                if self.config.position_restricted:
                    assert slots is not None
                    allowed = (
                        slots[qstart : qstart + len(q)].to(self.device)[:, None]
                        == self.slots[start : start + len(vectors)][None]
                    )
                    similarities.masked_fill_(~allowed, -float("inf"))
                values, ids = merge_top_two(values, ids, similarities, start)
            all_ids.append(ids)
            all_values.append(values)
        if not len(queries):
            return torch.empty((0, 2), dtype=torch.long, device=self.device), torch.empty(
                (0, 2), device=self.device
            )
        return torch.cat(all_ids), torch.cat(all_values)

    def match(
        self, queries: torch.Tensor, slots: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids, values = self.scores(queries, slots)
        valid = (values[:, 0] >= self.config.threshold) & (
            values[:, 0] - values[:, 1] >= self.config.margin
        )
        return torch.where(valid, ids[:, 0], -1), values

    @torch.no_grad()
    def admit_ordered(
        self, features: torch.Tensor, acquire: bool = True
    ) -> tuple[torch.Tensor, int]:
        """Admit a bounded vector sequence with its ordered sampling roles."""
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or len(features) > 1024:
            raise ValueError("invalid bounded admission batch")
        slots = torch.arange(len(features), device=self.device)
        return self.admit(features, slots, acquire=acquire)

    @torch.no_grad()
    def admit(
        self, features: torch.Tensor, slots: torch.Tensor, *, acquire: bool = True
    ) -> tuple[torch.Tensor, int]:
        """Causal bounded admission of a small proposal batch with supplied roles.

        Slots restrict comparisons only when configured; they are supplied sampling roles.
        Large dot products are batched on device; bounded sequential decisions preserve
        causal admission of immutable exemplars.
        """
        if (
            features.ndim != 2
            or features.shape[1] != self.dim
            or len(features) > 1024
            or slots.shape != (len(features),)
            or slots.dtype != torch.int64
            or type(acquire) is not bool
        ):
            raise ValueError("invalid bounded admission batch")
        features, slots = features.to(self.device), slots.to(self.device)
        ids, values = self.scores(features, slots)
        before = self.n
        if not acquire:
            valid = (values[:, 0] >= self.config.threshold) & (
                values[:, 0] - values[:, 1] >= self.config.margin
            )
            return torch.where(valid, ids[:, 0], -1).cpu(), before
        norm = features.norm(dim=1).clamp_min(1e-20)
        pair = (
            ((features @ features.conj().T).real / (norm[:, None] * norm[None])).clamp(-1, 1).cpu()
        )
        ids_cpu, vals = ids.cpu(), values.cpu()
        chosen: list[int] = []
        added: list[int] = []
        # Each new exemplar affects subsequent admission, a genuine causal dependency.
        slots_cpu = slots.cpu().tolist()
        for row in range(len(features)):
            candidates = [(float(vals[row, k]), int(ids_cpu[row, k])) for k in range(2)]
            candidates.extend(
                (float(pair[row, earlier]), before + j)
                for j, earlier in enumerate(added)
                if not self.config.position_restricted or slots_cpu[row] == slots_cpu[earlier]
            )
            candidates.sort(key=lambda item: (-item[0], item[1]))
            (best, slot), (second, _) = candidates[:2]
            if best >= self.config.threshold:
                chosen.append(slot if best - second >= self.config.margin else -1)
            elif before + len(added) < self.config.max_entries:
                chosen.append(before + len(added))
                added.append(row)
            else:
                chosen.append(-1)
        if added:
            selected = torch.tensor(added, device=self.device)
            stop = before + len(added)
            self.vectors[before:stop].copy_(features[selected])
            self.slots[before:stop].copy_(slots[selected])
            self.n = stop
        return torch.tensor(chosen, dtype=torch.int64), before
