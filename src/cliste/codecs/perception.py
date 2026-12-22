"""Frozen PatchSum perception for retained VSA content (milestone 1.1, R2/R3/R7/R12).

The checkpoint architecture and arithmetic are preserved independently of research scripts.
Raw content is bundled in complex64, then retained in complex128. Only the painter's
temporary readout is normalized. The workspace estimate bounds numerical chunk size;
it does not include model weights, returned tensors, or backend workspaces.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn


def configure_perceptual_execution() -> None:
    """Opt in at new-command startup, before CUDA initialization; never called on import."""
    workspace = ":4096:8"
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != workspace:
        raise RuntimeError("configure perceptual execution before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _phase(angles: torch.Tensor) -> torch.Tensor:
    return torch.polar(torch.ones_like(angles), angles)


class _PatchSum(nn.Module):
    """Original 42-key RGB architecture; learned places use row-major 8 by 8 order."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        channels = (3, 64, 128, 256)
        self.trunk = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(channels[i], channels[i + 1], 4, 2, 1),
                    nn.BatchNorm2d(channels[i + 1]),
                    nn.GELU(),
                )
                for i in range(3)
            ]
        )
        self.local = nn.Conv2d(256, dim, 1)
        self.places = nn.Parameter(torch.empty(64, dim))
        self.lift = nn.Linear(2 * dim, 256)
        up_channels = (256, 128, 64)
        self.ups = nn.Sequential(
            *[
                nn.Sequential(
                    nn.ConvTranspose2d(up_channels[i], up_channels[i + 1], 4, 2, 1),
                    nn.BatchNorm2d(up_channels[i + 1]),
                    nn.GELU(),
                )
                for i in range(2)
            ],
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def codes(self) -> torch.Tensor:
        return _phase(self.places)

    def encode_raw(self, images: torch.Tensor) -> torch.Tensor:
        angles = self.local(self.trunk(images - 0.5)).flatten(2).transpose(1, 2)
        return (_phase(angles) * self.codes()[None]).sum(1).to(torch.complex128)

    def paint(self, phase: torch.Tensor) -> torch.Tensor:
        places = (phase[:, None] * self.codes().conj()[None]).reshape(-1, self.dim)
        real = torch.cat((places.real, places.imag), dim=1)
        hidden = self.lift(real).reshape(len(phase), 8, 8, 256).permute(0, 3, 1, 2)
        return self.ups(hidden)


def _checkpoint_shapes(dim: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "places": (64, dim),
        "local.weight": (dim, 256, 1, 1),
        "local.bias": (dim,),
        "lift.weight": (256, 2 * dim),
        "lift.bias": (256,),
        "ups.2.weight": (64, 3, 4, 4),
        "ups.2.bias": (3,),
    }
    for section, channels in (("trunk", (3, 64, 128, 256)), ("ups", (256, 128, 64))):
        for i, (incoming, outgoing) in enumerate(zip(channels, channels[1:])):
            convolution = (outgoing, incoming) if section == "trunk" else (incoming, outgoing)
            shapes[f"{section}.{i}.0.weight"] = (*convolution, 4, 4)
            shapes[f"{section}.{i}.0.bias"] = (outgoing,)
            for name in ("weight", "bias", "running_mean", "running_var"):
                shapes[f"{section}.{i}.1.{name}"] = (outgoing,)
            shapes[f"{section}.{i}.1.num_batches_tracked"] = ()
    return shapes


def _validate_checkpoint(state: object) -> tuple[dict[str, torch.Tensor], int]:
    if not isinstance(state, dict):
        raise ValueError("PatchSum checkpoint must be a tensor state dictionary")
    places = state.get("places")
    if not isinstance(places, torch.Tensor) or places.ndim != 2 or places.shape[0] != 64:
        raise ValueError("PatchSum checkpoint requires places shaped [64, D]")
    dim = places.shape[1]
    if dim < 1:
        raise ValueError("PatchSum dimension must be positive")
    shapes = _checkpoint_shapes(dim)
    if state.keys() != shapes.keys():
        raise ValueError("PatchSum checkpoint must contain exactly the original 42 keys")
    for name, shape in shapes.items():
        tensor = state[name]
        dtype = torch.int64 if name.endswith("num_batches_tracked") else torch.float32
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
        ):
            raise ValueError(f"invalid checkpoint tensor {name}: expected {shape}, {dtype}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite checkpoint tensor {name}")
        if name.endswith(("running_var", "num_batches_tracked")) and (tensor < 0).any():
            raise ValueError(f"negative BatchNorm state in {name}")
    return state, dim


class PatchSumVision:
    """Hash-identified frozen RGB perception, with bounded device transfer and computation."""

    def __init__(
        self,
        net: _PatchSum,
        checkpoint_sha256: str,
        max_batch: int,
        workspace_mib: float,
    ) -> None:
        self._net = net.eval().requires_grad_(False)
        self.dim = net.dim
        self.device = net.places.device
        self.checkpoint_sha256 = checkpoint_sha256
        self.max_batch = max_batch
        self.workspace_mib = workspace_mib

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_sha256: str,
        device: torch.device | str = "cpu",
        max_batch: int = 4,
        workspace_mib: float = 256,
    ) -> PatchSumVision:
        """Verify bytes and all tensor contracts before strictly loading the original model."""
        if type(max_batch) is not int or not 1 <= max_batch <= 4:
            raise ValueError("max_batch must be an integer from 1 to 4")
        if (
            isinstance(workspace_mib, bool)
            or not isinstance(workspace_mib, (int, float))
            or not math.isfinite(workspace_mib)
            or workspace_mib <= 0
        ):
            raise ValueError("workspace_mib must be finite and positive")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256)
        ):
            raise ValueError("expected_sha256 must be a 64-digit hexadecimal SHA-256")
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected_sha256.lower():
                raise ValueError(f"PatchSum checkpoint checksum mismatch: {digest}")
            stream.seek(0)
            state, dim = _validate_checkpoint(
                torch.load(stream, map_location="cpu", weights_only=True)
            )
        # Construction must neither advance the caller's RNG nor inherit a default dtype.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            net = _PatchSum(dim).to(dtype=torch.float32)
        net.load_state_dict(state, strict=True)
        return cls(net.to(device=device), digest, max_batch, float(workspace_mib))

    @property
    def estimated_workspace_bytes_per_sample(self) -> int:
        return 8 * 64 * self.dim * 8

    @property
    def effective_batch_size(self) -> int:
        """Declared chunk ceiling; raise if the estimate cannot admit even one sample."""
        budget = int(self.workspace_mib * (1 << 20))
        fit = budget // self.estimated_workspace_bytes_per_sample
        if fit < 1:
            raise ValueError(
                f"one example requires estimated workspace "
                f"{self.estimated_workspace_bytes_per_sample} bytes; budget is {budget} bytes "
                "(increase workspace_mib explicitly)"
            )
        return min(self.max_batch, fit)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Independent parameter/buffer copies for integrity checks, retaining original keys."""
        return {name: value.detach().clone() for name, value in self._net.state_dict().items()}

    def _chunks(self, count: int) -> Iterator[tuple[int, int]]:
        if count:
            size = self.effective_batch_size
            for start in range(0, count, size):
                yield start, min(count, start + size)

    @staticmethod
    def _check_shape(tensor: torch.Tensor, tail: tuple[int, ...], dtype: torch.dtype) -> None:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.ndim != len(tail) + 1
            or tuple(tensor.shape[1:]) != tail
            or tensor.dtype != dtype
        ):
            raise ValueError(f"expected {dtype} tensor shaped [B, {', '.join(map(str, tail))}]")

    @staticmethod
    def _check_finite(tensor: torch.Tensor) -> None:
        if not torch.isfinite(tensor).all():
            raise ValueError("perceptual tensor contains nonfinite values")

    def _output(self, count: int, tail: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if count:
            _ = self.effective_batch_size
        return torch.empty((count, *tail), device=self.device, dtype=dtype)

    @staticmethod
    def _readout(raw: torch.Tensor) -> torch.Tensor:
        phase = raw.to(torch.complex64)
        PatchSumVision._check_finite(phase)
        return phase / phase.abs().clamp_min(1e-12)

    @torch.no_grad()
    def encode_raw(self, images: torch.Tensor) -> torch.Tensor:
        """Bundle float32 BCHW pixels in complex64, then promote the unnormalized sum."""
        self._check_shape(images, (3, 64, 64), torch.float32)
        output = self._output(len(images), (self.dim,), torch.complex128)
        with torch.autocast(device_type=self.device.type, enabled=False):
            for start, stop in self._chunks(len(images)):
                chunk = images[start:stop].to(self.device)
                self._check_finite(chunk)
                if ((chunk < 0) | (chunk > 1)).any():
                    raise ValueError("perceptual pixels must lie in [0, 1]")
                encoded = self._net.encode_raw(chunk)
                self._check_finite(encoded)
                output[start:stop] = encoded
        return output

    @torch.no_grad()
    def paint_raw(self, raw: torch.Tensor) -> torch.Tensor:
        """Read only the supplied bundled content through the original frozen painter."""
        self._check_shape(raw, (self.dim,), torch.complex128)
        output = self._output(len(raw), (3, 64, 64), torch.float32)
        with torch.autocast(device_type=self.device.type, enabled=False):
            for start, stop in self._chunks(len(raw)):
                phase = self._readout(raw[start:stop].to(self.device))
                painted = self._net.paint(phase)
                self._check_finite(painted)
                output[start:stop] = painted
        return output
