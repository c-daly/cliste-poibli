"""Immutable numerical dependencies for reconstructing retained residual vectors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vsa import bind, bundle


@dataclass(frozen=True, init=False, eq=False)
class PredictorBank:
    """Shared source rows and ordered composition roles, independently of a model.

    Source indices preserve the provenance of individual rows. The references
    in a residual select integer row positions in this frozen bank.
    Roles are numerical operands in their actual retained precision.
    """

    _vectors: torch.Tensor
    _roles: torch.Tensor
    _source_indices: torch.Tensor | None
    identity: str

    def __init__(
        self,
        vectors: torch.Tensor,
        roles: torch.Tensor,
        source_indices: torch.Tensor | None = None,
    ) -> None:
        for field in (vectors, roles):
            if (
                not isinstance(field, torch.Tensor)
                or field.layout != torch.strided
                or field.dtype != torch.complex64
                or field.ndim != 2
                or not field.numel()
            ):
                raise ValueError("expected nonempty complex64 predictor rows and roles")
        if vectors.shape[1] != roles.shape[1]:
            raise ValueError("predictor rows and roles must have the same width")
        if source_indices is not None and (
            not isinstance(source_indices, torch.Tensor)
            or source_indices.layout != torch.strided
            or source_indices.dtype != torch.int64
            or source_indices.shape != (len(vectors),)
            or (source_indices < 0).any()
        ):
            raise ValueError("invalid predictor source indices")
        # Freeze realized operands once. No mutable external model or tensor
        # is consulted for the lifetime of this dependency.
        object.__setattr__(self, "_vectors", self._copy(vectors))
        object.__setattr__(self, "_roles", self._copy(roles))
        object.__setattr__(self, "_source_indices", self._copy(source_indices))
        for field in (self._vectors, self._roles):
            for block in field.split(max(1, 2**20 // self.width)):
                if not torch.isfinite(block).all():
                    raise ValueError("nonfinite predictor operands")
        object.__setattr__(self, "identity", content_digest(self._state()))

    @staticmethod
    def _copy(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        return value.detach().cpu().contiguous().resolve_conj().resolve_neg().clone()

    @property
    def width(self) -> int:
        return self._vectors.shape[1]

    @property
    def vectors(self) -> torch.Tensor:
        return self._vectors.clone()

    @property
    def roles(self) -> torch.Tensor:
        return self._roles.clone()

    @property
    def source_indices(self) -> torch.Tensor | None:
        return self._copy(self._source_indices)

    def compose(self, references: torch.Tensor) -> torch.Tensor:
        """Compose one actual base vector or an explicit all-minus-one fallback.

        Bound reconstruction to one reference row. Keeping the full ordered
        reduction preserves the numerical operation of the original writers.
        """
        if (
            not isinstance(references, torch.Tensor)
            or references.layout != torch.strided
            or references.dtype != torch.int64
            or references.shape != (len(self._roles),)
        ):
            raise ValueError("invalid predictor references")
        refs = references.detach().cpu().resolve_neg()
        if (refs == -1).all():
            return self._vectors.new_zeros(self.width)
        if ((refs < 0) | (refs >= len(self._vectors))).any():
            raise ValueError("invalid or partial predictor references")
        base = bundle(bind(self._vectors.index_select(0, refs), self._roles))
        if not torch.isfinite(base).all():
            raise ValueError("nonfinite predictor output")
        return base

    def _state(self) -> dict:
        return dict(vectors=self._vectors, roles=self._roles, source_indices=self._source_indices)

    def state(self) -> dict:
        return dict(vectors=self.vectors, roles=self.roles, source_indices=self.source_indices)

    @classmethod
    def from_state(cls, state: dict) -> PredictorBank:
        if not isinstance(state, dict) or set(state) != {"vectors", "roles", "source_indices"}:
            raise ValueError("invalid predictor bank fields")
        return cls(**state)

    def same(self, other: PredictorBank) -> bool:
        if self is other:
            return True
        if self.identity != other.identity:
            return False
        a, b = self._source_indices, other._source_indices
        indices_equal = a is b or (a is not None and b is not None and byte_equal(a, b))
        return (
            indices_equal
            and byte_equal(self._vectors, other._vectors)
            and byte_equal(self._roles, other._roles)
        )
