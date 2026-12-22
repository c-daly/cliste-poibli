"""Explicit operations over native VSA content, without sensory inputs.

Feature exchanges operate on supplied encoder positions, not segmented objects.
Blending compatible images produces overlays, not a qualified scene generator.
"""

from __future__ import annotations

import math

import torch

from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.codecs.representation import decode_dimensions, region_count, valid_digest


def validate_percept(percept: DensePercept) -> tuple[int, int]:
    if not isinstance(percept, DensePercept):
        raise ValueError("native DensePercept required")
    if not valid_digest(percept.state_sha256) or not valid_digest(percept.checkpoint_sha256):
        raise ValueError("percept must identify its acquisition codec")
    raw = percept.raw
    if not isinstance(raw, torch.Tensor) or raw.ndim != 2 or raw.shape[1] < 64:
        raise ValueError("invalid regional content")
    dim = raw.shape[1]
    for value, shape, dtype in (
        (raw, raw.shape, torch.complex64),
        (percept.dimensions, (2, dim), torch.complex128),
        (percept.overview, (dim,), torch.complex128),
    ):
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.dtype != dtype
            or value.device.type != "cpu"
            or not torch.isfinite(value).all()
        ):
            raise ValueError("native work requires finite CPU vectors of the declared shape")
    height, width = decode_dimensions(percept.dimensions)
    if len(raw) != region_count(height, width):
        raise ValueError("regional count differs from retained dimensions")
    return height, width


def clone_percept(percept: DensePercept) -> DensePercept:
    validate_percept(percept)
    return DensePercept(
        dimensions=percept.dimensions.detach().clone(),
        overview=percept.overview.detach().clone(),
        raw=percept.raw.detach().clone(),
        state_sha256=percept.state_sha256,
        checkpoint_sha256=percept.checkpoint_sha256,
    )


@torch.no_grad()
def blend(left: DensePercept, right: DensePercept, weight: float) -> DensePercept:
    """Return (1-weight)*left + weight*right in their common native chart."""
    shape = validate_percept(left)
    if (
        validate_percept(right) != shape
        or (left.state_sha256, left.checkpoint_sha256)
        != (right.state_sha256, right.checkpoint_sha256)
        or not byte_equal(left.dimensions, right.dimensions)
    ):
        raise ValueError("blending requires identical native geometry and codec identities")
    if type(weight) not in (float, int) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("blend weight must be finite and within [0,1]")
    if weight == 0:
        return clone_percept(left)
    if weight == 1:
        return clone_percept(right)
    result = clone_percept(left)
    # Bounded batches preserve the research path's c128 arithmetic and single cast.
    for start in range(0, len(result.raw), 64):
        stop = start + 64
        result.raw[start:stop] = (
            (1 - weight) * left.raw[start:stop].to(torch.complex128)
            + weight * right.raw[start:stop].to(torch.complex128)
        ).to(torch.complex64)
    result.overview.copy_((1 - weight) * left.overview + weight * right.overview)
    validate_percept(result)
    return result


def validate_vectors(value: torch.Tensor, shape: tuple, device: torch.device) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != torch.complex64
        or value.device != device
        or not torch.isfinite(value).all()
    ):
        raise ValueError("finite complex64 vectors on one device required")


def validate_selection(raw, slots, codes, bank) -> None:
    if not isinstance(raw, torch.Tensor) or raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError("nonempty regional rows required")
    validate_vectors(raw, raw.shape, raw.device)
    if (
        not isinstance(slots, torch.Tensor)
        or slots.dtype != torch.int64
        or slots.shape != (len(raw), 2)
        or (slots < 0).any()
        or (slots >= 64).any()
        or (slots[:, 0] == slots[:, 1]).any()
    ):
        raise ValueError("two distinct feature positions required per regional row")
    validate_vectors(codes, (64, raw.shape[1]), raw.device)
    if not isinstance(bank, torch.Tensor) or bank.ndim != 2 or not len(bank):
        raise ValueError("nonempty candidate pattern bank required")
    validate_vectors(bank, (len(bank), raw.shape[1]), raw.device)
    if (
        bank.eq(0).all(-1).any()
        or not ((codes.abs() - 1).abs() <= 32 * torch.finfo(torch.float32).eps).all()
    ):
        raise ValueError("nonzero patterns and unitary place codes required")


@torch.no_grad()
def exchange(raw: torch.Tensor, constituents: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """Apply the bound difference; a zero update preserves the original bytes."""
    if not isinstance(raw, torch.Tensor) or raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError("nonempty regional rows required")
    validate_vectors(raw, raw.shape, raw.device)
    for value in (constituents, places):
        validate_vectors(value, (len(raw), 2, raw.shape[1]), raw.device)
    if not ((places.abs() - 1).abs() <= 32 * torch.finfo(torch.float32).eps).all():
        raise ValueError("exchange place keys must be unitary")
    delta = (constituents[:, 0] - constituents[:, 1]) * (places[:, 1] - places[:, 0])
    result = torch.where(delta.eq(0).all(dim=1)[:, None], raw, raw + delta)
    if not torch.isfinite(result).all():
        raise ValueError("feature exchange overflow")
    return result


@torch.no_grad()
def select_pairs(predicted, slots, codes, bank) -> dict[str, torch.Tensor]:
    """Select acquired pairs using the weighted difference objective.

    Each request uses bounded K-by-D and K-by-K workspaces. This preserves the
    demonstrated float64 ranking and row-major ties, including diagonal no-ops.
    """
    validate_selection(predicted, slots, codes, bank)
    precise = bank.to(torch.complex128)
    centered = torch.view_as_real(precise - precise[:1]).flatten(1)
    places = codes[slots.to(predicted.device)].to(torch.complex128)
    handles = torch.empty((len(predicted), 2), dtype=torch.int64, device=predicted.device)
    objective = torch.empty(len(predicted), dtype=torch.float64, device=predicted.device)
    for index, target in enumerate(predicted.to(torch.complex128)):
        weights = (places[index, 1] - places[index, 0]).abs().square()
        weighted = centered * weights.repeat_interleave(2)
        norms = (weighted * centered).sum(1)
        gram = weighted @ centered.T
        projection = weighted @ torch.view_as_real(target).flatten()
        target_norm = (weights * target.abs().square()).sum()
        costs = (
            norms[:, None]
            + norms[None, :]
            - 2 * gram
            - 2 * projection[:, None]
            + 2 * projection[None, :]
            + target_norm
        )
        costs.diagonal().fill_(target_norm)
        if not torch.isfinite(costs).all():
            raise ValueError("nonfinite pattern-selection costs")
        winner = costs.flatten().argmin()
        pair = torch.stack((winner // len(bank), winner % len(bank)))
        handles[index] = pair
        residual = target - (precise[pair[0]] - precise[pair[1]])
        objective[index] = (weights * residual.abs().square()).sum()
    return dict(handles=handles, objective=objective)
