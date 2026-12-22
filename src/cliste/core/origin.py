"""Working-content provenance shared by visual lives."""

import math
from typing import Literal, Protocol

import torch


Origin = Literal["observed", "recalled"]
ORIGINS: tuple[Origin, Origin] = ("observed", "recalled")


class OriginSettings(Protocol):
    """Provenance settings for fixed-resolution and packed visual encodings."""

    @property
    def seed(self) -> int: ...

    @property
    def origin_dim(self) -> int: ...


def origin_codes(spec: OriginSettings, device: torch.device | str = "cpu") -> torch.Tensor:
    """Two innate role codes, generated independently of the temporal context."""
    generator = torch.Generator().manual_seed(spec.seed * 1_000_003 + 29)
    phases = torch.rand(2, spec.origin_dim, generator=generator, dtype=torch.float32)
    phases = phases * (2 * math.pi) - math.pi
    return torch.polar(torch.ones_like(phases), phases).to(device)


def _tensor(value: object, shape: tuple[int, ...], dtype: torch.dtype, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain finite values")
    return value


def origin_label(origin: torch.Tensor, codes: torch.Tensor) -> Origin:
    """Read the role by batched similarity, refusing undeclared or ambiguous origins."""
    _tensor(origin, (codes.shape[1],), torch.complex64, "working origin")
    candidates = codes.to(origin.device)
    scores = (origin[None] @ candidates.conj().T).real[0]
    which = int(scores.argmax())
    if not torch.equal(origin, candidates[which]):
        raise ValueError("working origin does not match a declared observed/recalled code")
    return ORIGINS[which]
