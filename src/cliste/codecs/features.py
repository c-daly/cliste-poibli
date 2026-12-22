"""Factor the frozen codec without changing its numerical representation."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from cliste.codecs.perception import _phase
from cliste.codecs.vision import NativeModel, place_codes
from cliste.codecs.representation import (
    NativePercept,
    check_resources,
    dimension_vectors,
    extract_regions,
    overview,
    overview_role,
    region_origins,
    spatial_keys,
)


@dataclass
class DensePercept:
    """Unplaced complex64 sums; overview/dimensions keep their original representation."""

    dimensions: torch.Tensor
    overview: torch.Tensor
    raw: torch.Tensor
    state_sha256: str
    checkpoint_sha256: str

    def state(self) -> dict[str, Any]:
        return dict(vars(self))


class FeatureCodec:
    def __init__(self, model: NativeModel) -> None:
        if model.component != "none" or model.checkpoint_sha256 is None:
            raise ValueError("vocabulary requires an immutable saved codec")
        self.model = model
        self.dim, self.device = model.dim, model.device
        self.identity = (model.state_sha256, model.checkpoint_sha256)

    def place_codes(self) -> torch.Tensor:
        return place_codes(self.model)

    def ready(self) -> None:
        self.model._ready()
        if (self.model.state_sha256, self.model.checkpoint_sha256) != self.identity:
            raise ValueError("codec changed during vocabulary life")

    @torch.no_grad()
    def features(self, local80: torch.Tensor) -> torch.Tensor:
        self.ready()
        pixels = self.model._pixels(local80, 80)
        with torch.autocast(device_type=self.device.type, enabled=False):
            field = self.model._net.trunk(pixels - 0.5)[:, :, 1:9, 1:9]
            angles = self.model._net.local(field).flatten(2).transpose(1, 2)
            return _phase(angles)

    @torch.no_grad()
    def compose(self, features: torch.Tensor) -> torch.Tensor:
        self.ready()
        if (
            features.dtype != torch.complex64
            or features.ndim != 3
            or features.shape[1:] != (64, self.dim)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("expected finite complex64[B,64,D] features")
        with torch.autocast(device_type=self.device.type, enabled=False):
            return (features.to(self.device) * self.place_codes()[None]).sum(1)

    @torch.no_grad()
    def regions(
        self, pixels: torch.Tensor
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        self.ready()
        h, w = pixels.shape[1:]
        check_resources(
            h,
            w,
            self.dim,
            max_pixels=self.model.max_pixels,
            max_vector_bytes=self.model.max_vector_bytes,
        )
        origins = region_origins(h, w)
        for start in range(0, len(origins), self.model.max_batch):
            where = origins[start : start + self.model.max_batch]
            local, _, _ = extract_regions(pixels, where)
            # Preserve the original device-side float conversion/division order.
            local = local.to(self.device, dtype=torch.float32) / (
                255 if pixels.dtype == torch.uint8 else 1
            )
            features = self.features(local)
            yield where, features, self.compose(features)

    @torch.no_grad()
    def envelope(self, pixels: torch.Tensor) -> dict[str, Any]:
        self.ready()
        h, w = pixels.shape[1:]
        coarse = overview(pixels)[None].to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            raw = self.model._net.encode_raw(coarse)[0].cpu() * overview_role(self.dim)
        return dict(
            dimensions=dimension_vectors(h, w, self.dim),
            overview=raw,
            state_sha256=self.identity[0],
            checkpoint_sha256=self.identity[1],
        )

    @torch.no_grad()
    def encode_dense(self, pixels: torch.Tensor) -> DensePercept:
        envelope = self.envelope(pixels)
        raw = torch.cat([raw.cpu() for _, _, raw in self.regions(pixels)])
        return DensePercept(raw=raw, **envelope)

    @torch.no_grad()
    def materialize_dense(self, percept: DensePercept) -> NativePercept:
        self.ready()
        from cliste.codecs.representation import decode_dimensions

        if (percept.state_sha256, percept.checkpoint_sha256) != self.identity:
            raise ValueError("percept codec namespace mismatch")
        h, w = decode_dimensions(percept.dimensions)
        check_resources(
            h,
            w,
            self.dim,
            max_pixels=self.model.max_pixels,
            max_vector_bytes=self.model.max_vector_bytes,
        )
        origins = region_origins(h, w)
        if (
            percept.raw.shape != (len(origins), self.dim)
            or percept.raw.dtype != torch.complex64
            or not torch.isfinite(percept.raw).all()
        ):
            raise ValueError("invalid factorized dense vectors")
        placed = torch.empty((len(origins), self.dim), dtype=torch.complex128)
        for start in range(0, len(origins), self.model.max_batch):
            where = origins[start : start + self.model.max_batch]
            placed[start : start + len(where)] = (
                percept.raw[start : start + len(where)].to(self.device, torch.complex128)
                * spatial_keys(where, self.dim, device=self.device)
            ).cpu()
        result = NativePercept(percept.dimensions, percept.overview, placed, *self.identity)
        result.geometry(
            max_pixels=self.model.max_pixels, max_vector_bytes=self.model.max_vector_bytes
        )
        return result
