"""Differential-drive velocity geometry, default command levels and coordinate basis."""

from itertools import product
import math

import torch

TRACK_LEVELS = (-0.22, -0.11, 0.0, 0.11, 0.22)
TRACKS = tuple(pair for pair in product(TRACK_LEVELS, repeat=2) if abs(pair[1] - pair[0]) <= 0.22)


def spatial_frequencies(seed=61210):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(3, 2048, generator=generator) * torch.tensor([[12.0], [12.0], [2.0]])


def velocity_command(selection, spacing):
    """Linear and angular velocity for a recalled track pair; abstention requests a stop."""
    left, right = selection["tracks"] if selection is not None else (0.0, 0.0)
    if not all(map(math.isfinite, (left, right, spacing))) or spacing <= 0:
        raise ValueError("track speeds must be finite and track spacing must be positive")
    return {"cmd_vel": [(left + right) / 2, (right - left) / spacing]}
