"""Cliste's innate visual space: the visual codec provided at initialization.

An encoder from the 64 x 64 colour square behind Cliste's patches to 2,048 phases,
and a decoder back. Its fixed weights can be trained on photos alone (rebuilding them and
matching two views of one photo), without text, labels or pretrained models. During Cliste's
operation, gradients and batch-norm statistics are frozen. The weights file lives in Cliste's
home, guarded by its SHA-256."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

D = 2048


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _phase(angles: torch.Tensor) -> torch.Tensor:
    return torch.polar(torch.ones_like(angles), angles)


def _as_real(u: torch.Tensor) -> torch.Tensor:
    return torch.cat([u.real, u.imag], 1)


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = [3, 64, 128, 256, 256]
        self.convs = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.GELU()
                )
                for i in range(4)
            ]
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 16, 1024), nn.GELU(), nn.Linear(1024, D)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 3, 64, 64) in [0, 1]
        return _phase(self.head(self.convs(x - 0.5)))


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lift = nn.Sequential(nn.Linear(2 * D, 1024), nn.GELU(), nn.Linear(1024, 256 * 16))
        c = [256, 256, 128, 64]
        self.ups = nn.Sequential(
            *[
                nn.Sequential(
                    nn.ConvTranspose2d(c[i], c[i + 1], 4, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.GELU()
                )
                for i in range(3)
            ],
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.ups(self.lift(_as_real(u)).reshape(-1, 256, 4, 4))


class InnateNet(nn.Module):
    """Fixed visual model with the established encoder and decoder parameter names."""

    def __init__(self) -> None:
        super().__init__()
        self.ie, self.idec = _Encoder(), _Decoder()


class Innate:
    D = D
    _CHUNK = 1024

    def __init__(self, state: dict[str, torch.Tensor], device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.net = InnateNet().to(self.device)
        self.net.load_state_dict(state)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @classmethod
    def load(cls, path: Path | str, sha256: str, device: torch.device | str = "cpu") -> Innate:
        found = file_sha256(path)
        if found != sha256:
            raise ValueError(f"innate vision checksum mismatch at {path}: {found} != {sha256}")
        return cls(torch.load(path, map_location=device, weights_only=True), device)

    @torch.no_grad()
    def meanings(self, squares: torch.Tensor) -> torch.Tensor:
        """(n, 64, 64, 3) in [0, 1] -> (n, D) unit phasors."""
        x = squares.to(self.device, torch.float32).permute(0, 3, 1, 2)
        return torch.cat(
            [self.net.ie(x[s : s + self._CHUNK]) for s in range(0, len(x), self._CHUNK)]
        )

    @torch.no_grad()
    def paint(self, vectors: torch.Tensor) -> torch.Tensor:
        """(n, D) -> (n, 64, 64, 3) in [0, 1]."""
        u = vectors.to(self.device, torch.complex64)
        pics = torch.cat(
            [self.net.idec(u[s : s + self._CHUNK]) for s in range(0, len(u), self._CHUNK)]
        )
        return pics.permute(0, 2, 3, 1)
