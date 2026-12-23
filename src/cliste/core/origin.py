"""Working-content origin roles shared by continuing learners."""

import math
from typing import Literal, Protocol

import torch


Origin = Literal["observed", "recalled", "constructed"]
ORIGINS: tuple[Origin, Origin] = ("observed", "recalled")


class OriginSettings(Protocol):
    """Settings for independently generated working origin roles."""

    @property
    def seed(self) -> int: ...

    @property
    def origin_dim(self) -> int: ...


def _codes(spec: OriginSettings, count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(spec.seed * 1_000_003 + 29)
    phases = torch.rand(count, spec.origin_dim, generator=generator, dtype=torch.float32)
    phases = phases * (2 * math.pi) - math.pi
    return torch.polar(torch.ones_like(phases), phases)


def origin_codes(spec: OriginSettings, device: torch.device | str = "cpu") -> torch.Tensor:
    """Two innate role codes, generated independently of the temporal context."""
    return _codes(spec, 2).to(device)


def constructed_origin(spec: OriginSettings) -> torch.Tensor:
    """Independent role for constructed work, following the two selection roles."""
    return _codes(spec, 3)[2]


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
