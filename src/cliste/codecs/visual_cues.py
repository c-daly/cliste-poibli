"""Visible-feature cue construction without hidden pixel access."""

import torch
import torch.nn.functional as F

from cliste.codecs.vision import place_codes
from cliste.codecs.features import FeatureCodec


def exact_matches(query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Indices within the familiar-cue relative L2 tolerance used for encounter recall."""
    return ((bank - query).norm(dim=1) <= 1e-5 * query.norm().clamp_min(1e-12)).nonzero().flatten()


def eligible_features(local_visibility: torch.Tensor) -> torch.Tensor:
    """Return [B,64] terms whose complete 22x22 receptive field is visible.

    Visibility is extracted with the same border replication as RGB. The frozen
    three stride-2 Conv4x4 layers have receptive field 22 and output stride 8.
    Retained feature j covers inclusive local80 coordinates 1+8*j through 22+8*j
    on each axis, centered at 11.5+8*j. Frozen BatchNorm uses stored statistics.
    """
    if (
        local_visibility.ndim != 4
        or local_visibility.shape[1:] != (3, 80, 80)
        or local_visibility.dtype not in (torch.bool, torch.uint8)
        or not ((local_visibility == 0) | (local_visibility == 1)).all()
        or not torch.equal(local_visibility[:, :1].expand_as(local_visibility), local_visibility)
    ):
        raise ValueError("expected identical three-channel 0/1 visibility [B,3,80,80]")
    with torch.autocast(device_type=local_visibility.device.type, enabled=False):
        counts = F.conv2d(
            local_visibility[:, :1].float(),
            torch.ones((1, 1, 22, 22), dtype=torch.float32, device=local_visibility.device),
            stride=8,
            padding=7,
        )[:, :, 1:9, 1:9]
    return (counts == 484).flatten(1)


@torch.no_grad()
def compose_visible(
    codec: FeatureCodec, features: torch.Tensor, eligible: torch.Tensor
) -> torch.Tensor:
    """Bind in original precision/order, zero unavailable terms, then sum."""
    codec.ready()
    if (
        features.dtype != torch.complex64
        or features.ndim != 3
        or features.shape[1:] != (64, codec.dim)
        or not torch.isfinite(features).all()
        or eligible.dtype != torch.bool
        or eligible.shape != features.shape[:2]
    ):
        raise ValueError("expected complex64[B,64,D] features and bool[B,64] eligibility")
    if not eligible.any(1).all():
        raise ValueError("partial cue has zero fully visible feature terms")
    with torch.autocast(device_type=codec.device.type, enabled=False):
        terms = features.to(codec.device) * place_codes(codec.model)[None]
        terms.masked_fill_(~eligible.to(codec.device)[..., None], 0)
        return terms.sum(1)
