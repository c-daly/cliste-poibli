"""Differentiable native VSA constituents for bounded representation refinement.

These helpers retain the exact local halo crop, overview path, place binding and
complex precision of the saved codec. The caller supplies its training objective and schedule.
"""

from __future__ import annotations

import torch

from cliste.codecs.perception import _phase
from cliste.codecs.vision import NativeModel, place_codes

PhasePair = tuple[torch.Tensor, torch.Tensor]


def encoder_phases(
    model: NativeModel, local80: torch.Tensor, overview64: torch.Tensor
) -> PhasePair:
    """Return differentiable complex64 [batch, 64, dimension] constituents."""
    model._ready()
    local = model._pixels(local80, 80)
    coarse = model._pixels(overview64, 64)
    if len(local) != len(coarse):
        raise ValueError("local and overview batches differ")
    with torch.autocast(device_type=model.device.type, enabled=False):
        local_field = model._net.trunk(local - 0.5)[:, :, 1:9, 1:9]
        coarse_field = model._net.trunk(coarse - 0.5)
        phases = tuple(
            _phase(model._net.local(field).flatten(2).transpose(1, 2))
            for field in (local_field, coarse_field)
        )
    if any(not bool(torch.isfinite(value).all()) for value in phases):
        raise ValueError("nonfinite native encoder phases")
    return phases[0], phases[1]


def reconstruct_with_phases(
    model: NativeModel,
    local80: torch.Tensor,
    overview64: torch.Tensor,
    grids: torch.Tensor,
) -> tuple[torch.Tensor, PhasePair]:
    """Reuse encoder tensors for reconstruction and an encoder-only objective."""
    phases = encoder_phases(model, local80, overview64)
    if (
        grids.shape != (len(local80), 8, 8, 2)
        or grids.dtype != torch.float32
        or not bool(torch.isfinite(grids).all())
        or bool((grids.abs() > 1).any())
    ):
        raise ValueError("context batch/grid mismatch")
    with torch.autocast(device_type=model.device.type, enabled=False):
        codes = place_codes(model)[None]
        raw, coarse = ((value * codes).sum(1).to(torch.complex128) for value in phases)
        prediction = model._net.paint_native(raw, coarse, grids.to(model.device), model.scale)
    if not bool(torch.isfinite(prediction).all()):
        raise ValueError("nonfinite native reconstruction")
    return prediction, phases


def phase_distance(candidate: PhasePair, reference: PhasePair) -> torch.Tensor:
    """Per-region equal local/overview complex MSE; phase wraparound is natural."""
    if len(candidate) != 2 or len(reference) != 2:
        raise ValueError("phase distance requires local and overview pairs")
    shape = candidate[0].shape
    if len(shape) != 3 or shape[0] < 1 or shape[1] != 64 or shape[2] < 64:
        raise ValueError("expected nonempty native constituent phase arrays")
    if any(
        value.shape != shape
        or value.dtype != torch.complex64
        or value.device != candidate[0].device
        or not bool(torch.isfinite(value).all())
        for value in (*candidate, *reference)
    ):
        raise ValueError("phase arrays have incompatible shape, precision, device or values")
    losses = []
    for current, fixed in zip(candidate, reference, strict=True):
        difference = current - fixed.detach()
        losses.append((difference.real.square() + difference.imag.square()).mean((1, 2)))
    return (losses[0] + losses[1]) * 0.5


def phase_preservation_loss(
    model: NativeModel,
    teacher: NativeModel,
    local80: torch.Tensor,
    overview64: torch.Tensor,
    *,
    phases: PhasePair | None = None,
) -> torch.Tensor:
    """Per-region loss against a frozen teacher on the same incoming pixels.

    Both paths use their operative constituents. Teachers never receive gradients;
    no saved-memory pixels, identity labels or decoder outputs supply the targets.
    """
    teacher._ready()
    if (
        teacher.component != "none"
        or teacher.checkpoint_sha256 is None
        or any(parameter.requires_grad for parameter in teacher._net.parameters())
    ):
        raise ValueError("preservation requires a frozen saved teacher")
    if (
        model.dim != teacher.dim
        or model.device != teacher.device
        or model.scale != teacher.scale
        or not torch.equal(model._net.places, teacher._net.places)
    ):
        raise ValueError("preservation teacher and candidate VSA conventions differ")
    current = encoder_phases(model, local80, overview64) if phases is None else phases
    if len(current[0]) != len(local80):
        raise ValueError("preservation phases differ from input batch")
    with torch.no_grad():
        reference = encoder_phases(teacher, local80, overview64)
    return phase_distance(current, reference)
