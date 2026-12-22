"""Independent functional PatchSum reference; no production or spike model imports."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def checkpoint_state(dim: int = 16) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(719)
    state: dict[str, torch.Tensor] = {}

    def normal(shape: tuple[int, ...], scale: float = 0.025) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32) * scale

    state["places"] = torch.rand((64, dim), generator=generator) * (2 * math.pi) - math.pi
    for section, channels in (("trunk", (3, 64, 128, 256)), ("ups", (256, 128, 64))):
        for i, (incoming, outgoing) in enumerate(zip(channels, channels[1:])):
            prefix = f"{section}.{i}"
            shape = (outgoing, incoming) if section == "trunk" else (incoming, outgoing)
            state[f"{prefix}.0.weight"] = normal((*shape, 4, 4))
            state[f"{prefix}.0.bias"] = normal((outgoing,))
            state[f"{prefix}.1.weight"] = 1 + normal((outgoing,))
            state[f"{prefix}.1.bias"] = normal((outgoing,))
            state[f"{prefix}.1.running_mean"] = normal((outgoing,))
            state[f"{prefix}.1.running_var"] = 1 + normal((outgoing,)).abs()
            state[f"{prefix}.1.num_batches_tracked"] = torch.tensor(23, dtype=torch.int64)
    state["local.weight"] = normal((dim, 256, 1, 1), 0.05)
    state["local.bias"] = normal((dim,))
    state["lift.weight"] = normal((256, 2 * dim))
    state["lift.bias"] = normal((256,))
    state["ups.2.weight"] = normal((64, 3, 4, 4))
    state["ups.2.bias"] = normal((3,))
    return state


def write_checkpoint(path: Path, dim: int = 16) -> str:
    torch.save(checkpoint_state(dim), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _batch_norm(x: torch.Tensor, state: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    return F.batch_norm(
        x,
        state[f"{prefix}.running_mean"],
        state[f"{prefix}.running_var"],
        state[f"{prefix}.weight"],
        state[f"{prefix}.bias"],
        training=False,
        eps=1e-5,
    )


def bound_locals(images: torch.Tensor, state: dict[str, torch.Tensor]) -> torch.Tensor:
    x = images - 0.5
    for i in range(3):
        prefix = f"trunk.{i}"
        x = F.conv2d(x, state[f"{prefix}.0.weight"], state[f"{prefix}.0.bias"], 2, 1)
        x = F.gelu(_batch_norm(x, state, f"{prefix}.1"))
    angles = F.conv2d(x, state["local.weight"], state["local.bias"]).flatten(2).transpose(1, 2)
    local = torch.polar(torch.ones_like(angles), angles)
    places = torch.polar(torch.ones_like(state["places"]), state["places"])
    return local * places.unsqueeze(0)


def encode(images: torch.Tensor, state: dict[str, torch.Tensor]) -> torch.Tensor:
    return bound_locals(images, state).sum(dim=1).to(torch.complex128)


def paint(raw: torch.Tensor, state: dict[str, torch.Tensor]) -> torch.Tensor:
    phase = raw.to(torch.complex64)
    phase = phase / torch.clamp(torch.abs(phase), min=1e-12)
    places = torch.polar(torch.ones_like(state["places"]), state["places"])
    read = phase.unsqueeze(1) * torch.conj(places).unsqueeze(0)
    real = torch.cat((read.real, read.imag), dim=-1)
    x = F.linear(real, state["lift.weight"], state["lift.bias"])
    x = x.reshape(len(raw), 8, 8, 256).permute(0, 3, 1, 2)
    for i in range(2):
        prefix = f"ups.{i}"
        x = F.conv_transpose2d(x, state[f"{prefix}.0.weight"], state[f"{prefix}.0.bias"], 2, 1)
        x = F.gelu(_batch_norm(x, state, f"{prefix}.1"))
    return F.conv_transpose2d(x, state["ups.2.weight"], state["ups.2.bias"], 2, 1).sigmoid()
