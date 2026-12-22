"""The original random-feature sensor grid and its opponent-colour transform."""

from __future__ import annotations

import math
import torch

from cliste.core.givens import Givens, OPPONENT, RGB


def _opponent(features: int, colour_weight: float) -> torch.Tensor:
    """(features, features), applied to z-scored pixels (channels last within each pixel): each
    pixel's R, G, B become its brightness (R+G+B)/3 and its colour differences R-G and
    B-(R+G)/2, the differences scaled by colour_weight. The random features then see these."""
    t = torch.zeros(features, features)
    for p in range(features // 3):
        r, g, b = 3 * p, 3 * p + 1, 3 * p + 2
        t[[r, g, b], r] = 1.0 / 3.0
        t[r, g], t[g, g] = colour_weight, -colour_weight
        t[r, b], t[g, b], t[b, b] = -0.5 * colour_weight, -0.5 * colour_weight, colour_weight
    return t


class Encoder:
    """Fixed random-feature phasor encoding, bound with the sensor atom (swappable later)."""

    def __init__(self, givens: Givens, device: torch.device | str = "cpu") -> None:
        if givens.encoder not in (RGB, OPPONENT):
            raise ValueError(f"unknown encoder {givens.encoder!r}")
        self.givens = givens
        self.device = torch.device(device)
        g = torch.Generator().manual_seed(givens.seed)
        weights = torch.randn(givens.features, givens.dim, generator=g) / math.sqrt(givens.length2)
        atoms = torch.rand(givens.sensors, givens.dim, generator=g) * 2 * math.pi
        if givens.encoder == OPPONENT:
            assert givens.colour_weight is not None  # checked by Givens
            weights = _opponent(givens.features, givens.colour_weight) @ weights
        self.weights = weights.to(self.device)
        self.atoms = atoms.to(self.device)

    def encode(self, pixels: torch.Tensor, sensors: torch.Tensor) -> torch.Tensor:
        z = (pixels.to(self.device, torch.float32) - self.givens.mu) / self.givens.scale
        phase = z @ self.weights + self.atoms[sensors.to(self.device)]
        return torch.polar(torch.ones_like(phase), phase)

    def unbind(self, vectors: torch.Tensor, sensors: torch.Tensor) -> torch.Tensor:
        """Remove the sensor binding, leaving the form alone."""
        atoms = self.atoms[sensors.to(self.device)]
        return vectors * torch.polar(torch.ones_like(atoms), -atoms)
