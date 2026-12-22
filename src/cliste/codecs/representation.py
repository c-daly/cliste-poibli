"""Native sensory geometry and source-free VSA records; no authored image-size catalogue."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from cliste.core.snapshot_io import atomic_save as atomic_save, digest as digest
from cliste.core.vsa import bind, coordinate_key

CORE, HALO, STRIDE = 64, 8, 48
FORMAT = "cliste-native-regions-v1"
DEFAULT_MAX_PIXELS = 16_777_216
DEFAULT_MAX_VECTOR_BYTES = 1 << 30


def valid_digest(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def region_count(height: int, width: int) -> int:
    for value in (height, width):
        if type(value) is not int or not 1 <= value <= (1 << 63) - 1:
            raise ValueError("native dimensions must be positive signed-64-bit integers")
    return (1 + (max(0, height - CORE) + STRIDE - 1) // STRIDE) * (
        1 + (max(0, width - CORE) + STRIDE - 1) // STRIDE
    )


def check_resources(
    height: int,
    width: int,
    dim: int,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_vector_bytes: int = DEFAULT_MAX_VECTOR_BYTES,
) -> int:
    count = region_count(height, width)
    if type(dim) is not int or dim < 64:
        raise ValueError("native VSA dimension must be at least 64 for the 63-bit geometry code")
    for value in (max_pixels, max_vector_bytes):
        if type(value) is not int or value <= 0:
            raise ValueError("resource budgets must be positive integers")
    vector_bytes = (count + 3) * dim * 16
    if height * width > max_pixels or vector_bytes > max_vector_bytes:
        raise ValueError(
            f"native {height}x{width} requires {height*width} pixels, {count} regions and {vector_bytes} vector bytes; budgets are {max_pixels} pixels/{max_vector_bytes} vector bytes; increase explicit resources, never silently resize"
        )
    return count


def region_origins(height: int, width: int) -> torch.Tensor:
    region_count(height, width)
    rows = (
        torch.arange(1 + (max(0, height - CORE) + STRIDE - 1) // STRIDE, dtype=torch.int64) * STRIDE
    )
    cols = (
        torch.arange(1 + (max(0, width - CORE) + STRIDE - 1) // STRIDE, dtype=torch.int64) * STRIDE
    )
    return torch.stack(torch.meshgrid(rows, cols, indexing="ij"), -1).reshape(-1, 2)


def _image(image: torch.Tensor) -> None:
    if (
        not isinstance(image, torch.Tensor)
        or image.ndim != 3
        or image.shape[0] != 3
        or min(image.shape[1:]) < 1
        or image.dtype not in (torch.uint8, torch.float32)
    ):
        raise ValueError("expected nonempty CHW RGB uint8 or normalized float32 image")
    if image.dtype == torch.float32 and (
        not torch.isfinite(image).all() or ((image < 0) | (image > 1)).any()
    ):
        raise ValueError("float32 image must be finite in [0,1]")


def _origins(origins: torch.Tensor, height: int, width: int) -> None:
    if (
        not isinstance(origins, torch.Tensor)
        or origins.dtype != torch.int64
        or origins.ndim != 2
        or origins.shape[1] != 2
        or not len(origins)
        or (origins < 0).any()
        or (origins[:, 0] >= height).any()
        or (origins[:, 1] >= width).any()
    ):
        raise ValueError("expected nonempty int64 [regions,2] origins inside the native rectangle")


def extract_regions(
    image: torch.Tensor, origins: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather only requested windows; preserve uint8 exactly, including repeated coordinates."""
    _image(image)
    height, width = image.shape[1:]
    _origins(origins, height, width)
    origins = origins.to(image.device)
    offset = torch.arange(-HALO, CORE + HALO, device=image.device)
    rows = (origins[:, 0, None] + offset).clamp(0, height - 1)
    cols = (origins[:, 1, None] + offset).clamp(0, width - 1)
    local = image[:, rows[:, :, None], cols[:, None, :]].permute(1, 0, 2, 3).contiguous()
    target = local[:, :, HALO : HALO + CORE, HALO : HALO + CORE].contiguous()
    core = torch.arange(CORE, device=image.device)
    mask = (
        (origins[:, 0, None, None] + core[None, :, None] < height)
        & (origins[:, 1, None, None] + core[None, None, :] < width)
    )[:, None]
    return local, target, mask


def overview_geometry(height: int, width: int) -> tuple[int, int, int, int]:
    region_count(height, width)
    scale = CORE / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    return h, w, (CORE - h) // 2, (CORE - w) // 2


def overview(image: torch.Tensor) -> torch.Tensor:
    """Bilinear antialiased64 view, clipped to [0,1] before centered black letterboxing.

    Clipping restores the normalized RGB range after floating-point accumulation;
    native source pixels and detail-region targets are unchanged.
    """
    _image(image)
    values = image.float() / 255 if image.dtype == torch.uint8 else image
    h, w, top, left = overview_geometry(*image.shape[1:])
    resized = F.interpolate(
        values[None], size=(h, w), mode="bilinear", align_corners=False, antialias=True
    )[0]
    # Antialias accumulation can overshoot white by several float32 ULPs. Restore
    # the convex interpolation range here; neural input validation remains strict.
    resized = resized.clamp(0, 1)
    return F.pad(resized, (left, CORE - left - w, top, CORE - top - h))


def context_grids(height: int, width: int, origins: torch.Tensor) -> torch.Tensor:
    """Native cell centers mapped through the letterbox to grid_sample's half-pixel chart."""
    _origins(origins, height, width)
    h, w, top, left = overview_geometry(height, width)
    centers = torch.arange(8, device=origins.device, dtype=torch.float32) * 8 + 4
    y = (origins[:, 0, None].float() + centers).clamp(0, height)
    x = (origins[:, 1, None].float() + centers).clamp(0, width)
    y = 2 * (top + y * (h / height)) / CORE - 1
    x = 2 * (left + x * (w / width)) / CORE - 1
    return torch.stack((x[:, None, :].expand(-1, 8, -1), y[:, :, None].expand(-1, -1, 8)), -1)


@lru_cache(maxsize=8)
def _geometry_basis(dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if type(dim) is not int or dim < 64:
        raise ValueError("geometry code needs at least64 complex coordinates")
    # Orthogonal Fourier bit components; generated numeric machinery, not a size lookup.
    angles = (
        2
        * math.pi
        * torch.arange(1, 64, dtype=torch.float64)[:, None]
        * torch.arange(dim, dtype=torch.float64)[None]
        / dim
    )
    bits = torch.polar(torch.ones_like(angles), angles)
    generator = torch.Generator().manual_seed(2026100817)
    role_angles = (torch.rand((4, dim), generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
    spatial = (torch.rand((3, dim), generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
    return bits, torch.polar(torch.ones_like(role_angles), role_angles), spatial


def dimension_vectors(height: int, width: int, dim: int) -> torch.Tensor:
    region_count(height, width)
    bits, roles, _ = _geometry_basis(dim)
    values = torch.tensor([height, width], dtype=torch.int64)
    signs = (((values[:, None] >> torch.arange(63)) & 1) * 2 - 1).double()
    return (signs.to(torch.complex128) @ bits) / math.sqrt(63) * roles[:2]


def decode_dimensions(vectors: torch.Tensor) -> tuple[int, int]:
    if (
        not isinstance(vectors, torch.Tensor)
        or vectors.dtype != torch.complex128
        or vectors.ndim != 2
        or vectors.shape[0] != 2
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError("invalid two-vector VSA geometry")
    value = vectors.detach().cpu()
    bits, roles, _ = _geometry_basis(value.shape[1])
    coefficients = (value * roles[:2].conj()) @ bits.conj().T * (math.sqrt(63) / value.shape[1])
    signs = torch.where(coefficients.real >= 0, 1.0, -1.0)
    if coefficients.imag.abs().max() > 1e-7 or (coefficients.real - signs).abs().max() > 1e-7:
        raise ValueError("uncertain or invalid VSA dimension bits")
    powers = torch.ones(63, dtype=torch.int64) << torch.arange(63)
    dimensions = ((signs > 0).to(torch.int64) * powers).sum(1).tolist()
    height, width = dimensions
    region_count(height, width)
    rebuilt = dimension_vectors(height, width, value.shape[1])
    if not torch.allclose(value, rebuilt, rtol=0, atol=1e-7):
        raise ValueError("dimension code contains unexplained content")
    return height, width


def overview_role(dim: int, device: torch.device | str = "cpu") -> torch.Tensor:
    return _geometry_basis(dim)[1][2].to(device)


def spatial_keys(
    origins: torch.Tensor, dim: int, *, scale: float = 1.0, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Generated compositional x/y/log-scale roles, independent of image-size catalogues."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("spatial scale must be finite and positive")
    if origins.ndim != 2 or origins.shape[1] != 2:
        raise ValueError("positions require [N,2] row/column coordinates")
    _, roles, bases = _geometry_basis(dim)
    coordinates = origins.to(device=device, dtype=torch.float64) / CORE
    levels = torch.full((len(origins), 1), math.log2(scale), device=device, dtype=torch.float64)
    key = coordinate_key(
        torch.cat((coordinates, levels), 1),
        bases.to(device),
        dtype=torch.complex128,
        phase_wrap=False,
    )
    return bind(key, roles[3].to(device))


def taper(device: torch.device | str = "cpu") -> torch.Tensor:
    axis = torch.arange(CORE, device=device, dtype=torch.float32)
    weight = torch.minimum(axis + 1, CORE - axis).clamp_max(CORE - STRIDE) / (CORE - STRIDE)
    return weight[:, None] * weight[None, :]


class NativeAssembler:
    """CPU bounded scatter-add; storage scales with output pixels, not unfolded windows."""

    def __init__(self, height: int, width: int, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> None:
        region_count(height, width)
        if type(max_pixels) is not int or max_pixels <= 0 or height * width > max_pixels:
            raise ValueError(f"output requires {height*width} pixels; budget={max_pixels}")
        self.height, self.width = height, width
        self.total = torch.zeros((3, height * width), dtype=torch.float32)
        self.weights = torch.zeros(height * width, dtype=torch.float32)

    def add(self, regions: torch.Tensor, origins: torch.Tensor) -> None:
        _origins(origins, self.height, self.width)
        if (
            regions.dtype != torch.float32
            or regions.shape != (len(origins), 3, CORE, CORE)
            or not torch.isfinite(regions).all()
        ):
            raise ValueError("assembly requires finite float32 region outputs")
        origins, regions = origins.cpu(), regions.detach().cpu()
        offset = torch.arange(CORE)
        y, x = (
            origins[:, 0, None, None] + offset[None, :, None],
            origins[:, 1, None, None] + offset[None, None, :],
        )
        valid = (y < self.height) & (x < self.width)
        indices = (
            (y * self.width + x)
            .expand(-1, CORE, CORE)
            .clamp(0, self.height * self.width - 1)
            .reshape(-1)
        )
        weights = (valid * taper()).float()
        self.weights.scatter_add_(0, indices, weights.reshape(-1))
        values = (regions * weights[:, None]).permute(1, 0, 2, 3).reshape(3, -1)
        self.total.scatter_add_(1, indices[None].expand(3, -1), values)

    def finish(self) -> torch.Tensor:
        if (self.weights <= 0).any():
            raise ValueError("native region set does not cover the complete image")
        return (self.total / self.weights[None]).reshape(3, self.height, self.width)


@dataclass(frozen=True)
class NativePercept:
    dimensions: torch.Tensor
    overview: torch.Tensor
    regions: torch.Tensor
    state_sha256: str
    checkpoint_sha256: str | None

    def geometry(
        self,
        *,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_vector_bytes: int = DEFAULT_MAX_VECTOR_BYTES,
    ) -> tuple[int, int]:
        if not valid_digest(self.state_sha256) or (
            self.checkpoint_sha256 is not None and not valid_digest(self.checkpoint_sha256)
        ):
            raise ValueError("invalid percept model identity")
        height, width = decode_dimensions(self.dimensions)
        dim = self.dimensions.shape[1]
        count = check_resources(
            height, width, dim, max_pixels=max_pixels, max_vector_bytes=max_vector_bytes
        )
        if self.overview.shape != (dim,) or self.regions.shape != (count, dim):
            raise ValueError("missing content or region count does not match VSA geometry")
        if any(
            t.dtype != torch.complex128 or t.device.type != "cpu" or not torch.isfinite(t).all()
            for t in (self.dimensions, self.overview, self.regions)
        ):
            raise ValueError("percept requires finite CPU complex128 vectors")
        return height, width

    def save(
        self,
        path: Path | str,
        *,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_vector_bytes: int = DEFAULT_MAX_VECTOR_BYTES,
    ) -> str:
        if self.checkpoint_sha256 is None:
            raise ValueError("ephemeral percept cannot be saved; save/reload its exact model first")
        self.geometry(max_pixels=max_pixels, max_vector_bytes=max_vector_bytes)
        return atomic_save(
            path,
            dict(
                schema=1,
                kind=FORMAT,
                dimensions=self.dimensions,
                overview=self.overview,
                regions=self.regions,
                state_sha256=self.state_sha256,
                checkpoint_sha256=self.checkpoint_sha256,
            ),
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_sha256: str,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_vector_bytes: int = DEFAULT_MAX_VECTOR_BYTES,
    ) -> NativePercept:
        if not valid_digest(expected_sha256) or digest(path) != expected_sha256:
            raise ValueError("native percept checksum mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        keys = {
            "schema",
            "kind",
            "dimensions",
            "overview",
            "regions",
            "state_sha256",
            "checkpoint_sha256",
        }
        if (
            not isinstance(payload, dict)
            or payload.keys() != keys
            or type(payload["schema"]) is not int
            or payload["schema"] != 1
            or payload["kind"] != FORMAT
        ):
            raise ValueError("invalid native percept schema")
        result = cls(**{k: payload[k] for k in keys - {"schema", "kind"}})
        if result.checkpoint_sha256 is None:
            raise ValueError("stored percept lacks checkpoint identity")
        result.geometry(max_pixels=max_pixels, max_vector_bytes=max_vector_bytes)
        return result
