"""Differential-drive velocity geometry, default command levels and coordinate basis."""

from itertools import product
import math
from collections.abc import Sequence

import torch

from cliste.core.vsa import coordinate_key, unbind

TRACK_LEVELS = (-0.22, -0.11, 0.0, 0.11, 0.22)
TRACKS = tuple(pair for pair in product(TRACK_LEVELS, repeat=2) if abs(pair[1] - pair[0]) <= 0.22)


def spatial_frequencies(seed=61210):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(3, 2048, generator=generator) * torch.tensor([[12.0], [12.0], [2.0]])


def body_coordinates(pose: Sequence[float], heading: float) -> list[float]:
    """Express a planar pose in axes aligned with the supplied body heading."""
    x, y, yaw = pose
    return [
        x * math.cos(heading) + y * math.sin(heading),
        y * math.cos(heading) - x * math.sin(heading),
        math.remainder(yaw - heading, 2 * math.pi),
    ]


def measured_body_effect(
    before: Sequence[float], after: Sequence[float], frequencies: torch.Tensor
) -> tuple[torch.Tensor, list[float]]:
    """Encode the realized planar transformation and measure its body-frame change."""
    coordinates = torch.tensor(
        [body_coordinates(pose, before[2]) for pose in (before, after)], dtype=torch.float64
    )
    keys = coordinate_key(coordinates, frequencies)
    return unbind(keys[1], keys[0]), (coordinates[1] - coordinates[0]).tolist()


def velocity_command(selection, spacing):
    """Linear and angular velocity for a recalled track pair; abstention requests a stop."""
    left, right = selection["tracks"] if selection is not None else (0.0, 0.0)
    if not all(map(math.isfinite, (left, right, spacing))) or spacing <= 0:
        raise ValueError("track speeds must be finite and track spacing must be positive")
    return {"cmd_vel": [(left + right) / 2, (right - left) / spacing]}
