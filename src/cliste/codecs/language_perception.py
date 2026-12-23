"""Fixed spatial readout of retained visual VSA for the language bridge.

This is supplied sensory readout machinery, not a semantic model. It consumes
saved percepts only and leaves their full native-resolution vectors untouched.
"""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn.functional as F

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.codecs.visual_operations import validate_percept
from cliste.codecs.representation import overview_role, region_origins

READOUT_VERSION = "native-hidden-global-area4-overview4-v1"


class VisualReadoutMetadata(TypedDict):
    version: str
    shape: list[int]
    dtype: str
    detail: str
    overview: str
    scope: str


def visual_readout_metadata() -> VisualReadoutMetadata:
    return {
        "version": READOUT_VERSION,
        "shape": [32, 256],
        "dtype": "float32",
        "detail": (
            "Lift all retained regional sums; average overlap on the global eight-pixel "
            "cell grid; integrate cell areas into sixteen equal native-coordinate rectangles."
        ),
        "overview": (
            "Unbind the retained overview role; lift its saved vector; average its 8x8 "
            "cells into sixteen 2x2-cell bins, including the existing letterbox."
        ),
        "scope": (
            "First sixteen rows are native detail, last sixteen are overview, each in "
            "row-major order. Fixed readout discards finer spatial arrangement; original "
            "sensory vectors are preserved separately. No pixels or labels enter this readout."
        ),
    }


def _area_weights(length: int, cells: int, device: torch.device) -> torch.Tensor:
    """Pixel-length intersection of each eight-pixel cell with four equal bins."""
    starts = torch.arange(cells, device=device, dtype=torch.float32) * 8
    ends = (starts + 8).clamp_max(length)
    edges = torch.arange(5, device=device, dtype=torch.float32) * (length / 4)
    return (
        torch.minimum(edges[1:, None], ends) - torch.maximum(edges[:-1, None], starts)
    ).clamp_min(0)


@torch.no_grad()
def language_visual_features(codec: FeatureCodec, percept: DensePercept) -> torch.Tensor:
    """Return float32[32,256] on the codec device from the saved VSA alone.

    Overlapping region estimates are averaged *before* global spatial pooling so
    the same native area has the same weight whether one or four regions cover it.
    Partial edge cells contribute their actual area. No native pixels are resized.
    """
    codec.ready()
    height, width = validate_percept(percept)
    if (percept.state_sha256, percept.checkpoint_sha256) != codec.identity:
        raise ValueError("language readout percept codec identity mismatch")
    if percept.raw.shape[1] != codec.dim:
        raise ValueError("language readout percept dimension mismatch")
    rows, columns = (height + 7) // 8, (width + 7) // 8
    origins = region_origins(height, width).to(codec.device)
    sums = torch.zeros((rows * columns, 256), device=codec.device, dtype=torch.float32)
    counts = torch.zeros(rows * columns, device=codec.device, dtype=torch.float32)
    offset = torch.arange(8, device=codec.device)
    # The codec bounds the expensive decoder lift to at most its native microbatch.
    for start in range(0, len(origins), codec.model.max_batch):
        raw = percept.raw[start : start + codec.model.max_batch].to(codec.device)
        with torch.autocast(device_type=codec.device.type, enabled=False):
            hidden = codec.model._net.hidden(raw, codec.model.scale)
        where = origins[start : start + len(raw)] // 8
        ys = where[:, 0, None, None] + offset[None, :, None]
        xs = where[:, 1, None, None] + offset[None, None, :]
        valid = ((ys < rows) & (xs < columns)).flatten()
        indices = (ys * columns + xs).flatten()[valid]
        values = hidden.permute(0, 2, 3, 1).reshape(-1, 256)[valid].float()
        sums.index_add_(0, indices, values)
        counts.index_add_(0, indices, torch.ones_like(indices, dtype=torch.float32))
    if (counts == 0).any():
        raise ValueError("language readout native grid contains uncovered cells")
    field = (sums / counts[:, None]).reshape(rows, columns, 256)
    row_weights = _area_weights(height, rows, codec.device)
    column_weights = _area_weights(width, columns, codec.device)
    detail = torch.einsum("ah,hwc,bw->abc", row_weights, field, column_weights)
    detail = detail / (height * width / 16)
    raw_overview = percept.overview * overview_role(codec.dim).conj()
    with torch.autocast(device_type=codec.device.type, enabled=False):
        overview = codec.model._net.hidden(raw_overview[None].to(codec.device), codec.model.scale)
    overview = F.avg_pool2d(overview.float(), 2)[0].permute(1, 2, 0)
    result = torch.cat((detail.reshape(16, 256), overview.reshape(16, 256)))
    if not torch.isfinite(result).all():
        raise ValueError("language readout produced nonfinite features")
    return result.contiguous()
