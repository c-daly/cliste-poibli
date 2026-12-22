"""Variable native-image VSA codec with explicit component-refinement boundaries."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from cliste.codecs.perception import _PatchSum, _phase, _validate_checkpoint
from cliste.codecs.representation import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MAX_VECTOR_BYTES,
    FORMAT,
    NativeAssembler,
    NativePercept,
    check_resources,
    context_grids,
    dimension_vectors,
    extract_regions,
    overview,
    overview_geometry,
    overview_role,
    region_origins,
    spatial_keys,
    valid_digest,
)
from cliste.core.snapshot_io import atomic_save, digest

MODEL_FORMAT = "cliste-native-model-v1"
ENCODER_NAMES = (
    "trunk.0.0.weight",
    "trunk.0.0.bias",
    "trunk.0.1.weight",
    "trunk.0.1.bias",
    "trunk.1.0.weight",
    "trunk.1.0.bias",
    "trunk.1.1.weight",
    "trunk.1.1.bias",
    "trunk.2.0.weight",
    "trunk.2.0.bias",
    "trunk.2.1.weight",
    "trunk.2.1.bias",
    "local.weight",
    "local.bias",
)
DECODER_NAMES = (
    "lift.weight",
    "lift.bias",
    "ups.0.0.weight",
    "ups.0.0.bias",
    "ups.0.1.weight",
    "ups.0.1.bias",
    "ups.1.0.weight",
    "ups.1.0.bias",
    "ups.1.1.weight",
    "ups.1.1.bias",
    "ups.2.weight",
    "ups.2.bias",
    "context.weight",
    "context.bias",
)


def _bytes(value: torch.Tensor) -> memoryview:
    return memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
            b.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        )
    )


def sample_context(hidden: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear border sampling with gather backward, compatible with deterministic CUDA.

    CUDA grid_sample backward is nondeterministic; geometry is fixed and needs no gradient.
    The four batched gathers retain gradients into the overview VSA/painter path.
    """
    x = ((grid[..., 0] + 1) * 4 - 0.5).clamp(0, 7)
    y = ((grid[..., 1] + 1) * 4 - 0.5).clamp(0, 7)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp_max(7), (y0 + 1).clamp_max(7)
    wx, wy = x - x0, y - y0
    flat = hidden.flatten(2)

    def take(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
        ids = (row * 8 + col).flatten(1)[:, None].expand(-1, hidden.shape[1], -1)
        return flat.gather(2, ids).reshape_as(hidden)

    return (
        take(y0, x0) * ((1 - wy) * (1 - wx))[:, None]
        + take(y0, x1) * ((1 - wy) * wx)[:, None]
        + take(y1, x0) * (wy * (1 - wx))[:, None]
        + take(y1, x1) * (wy * wx)[:, None]
    )


class _NativeNet(_PatchSum):
    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.context = nn.Conv2d(256, 256, 1)
        nn.init.zeros_(self.context.weight)
        if self.context.bias is not None:
            nn.init.zeros_(self.context.bias)

    def local_raw(self, images: torch.Tensor) -> torch.Tensor:
        field = self.trunk(images - 0.5)[:, :, 1:9, 1:9]
        angles = self.local(field).flatten(2).transpose(1, 2)
        return (_phase(angles) * self.codes()[None]).sum(1).to(torch.complex128)

    def hidden(self, raw: torch.Tensor, scale: float) -> torch.Tensor:
        read = raw.to(torch.complex64) / scale
        places = read[:, None] * self.codes().conj()[None]
        features = torch.cat((places.real, places.imag), -1)
        return self.lift(features).reshape(len(raw), 8, 8, 256).permute(0, 3, 1, 2)

    def paint_native(
        self,
        raw: torch.Tensor,
        coarse: torch.Tensor,
        grid: torch.Tensor,
        scale: float,
        *,
        context_enabled: bool = True,
    ) -> torch.Tensor:
        hidden = self.hidden(raw, scale)
        if context_enabled:
            global_hidden = self.hidden(coarse, scale)
            sampled = sample_context(global_hidden, grid)
            hidden = hidden + self.context(sampled)
        return self.ups(hidden)


def place_codes(model: NativeModel) -> torch.Tensor:
    """Use the common network interface of saved research and installed models.

    Keep gradients available to encoder refinement. Older model wrappers have
    the same network and checkpoint format but no place-code accessor.
    """
    return model._net.codes()


class NativeModel:
    def __init__(
        self,
        net: _NativeNet,
        scale: float,
        source_sha256: str,
        *,
        component: str = "none",
        max_batch: int = 4,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_vector_bytes: int = DEFAULT_MAX_VECTOR_BYTES,
    ) -> None:
        if component not in ("none", "encoder", "decoder", "joint"):
            raise ValueError("component must be none, encoder, decoder or joint")
        if type(max_batch) is not int or not 1 <= max_batch <= 4:
            raise ValueError("native microbatch must be an integer from1 to4")
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("magnitude scale must be finite and positive")
        if not valid_digest(source_sha256):
            raise ValueError("invalid inherited checkpoint identity")
        check_resources(1, 1, net.dim, max_pixels=max_pixels, max_vector_bytes=max_vector_bytes)
        self._net = net.eval().requires_grad_(False)
        self.dim, self.scale, self.device = net.dim, float(scale), net.places.device
        self.source_sha256, self.component, self.max_batch = source_sha256, component, max_batch
        self.max_pixels, self.max_vector_bytes = max_pixels, max_vector_bytes
        allowed = set(
            ENCODER_NAMES
            if component == "encoder"
            else (
                DECODER_NAMES
                if component == "decoder"
                else ENCODER_NAMES + DECODER_NAMES if component == "joint" else ()
            )
        )
        self.trainable_names = tuple(k for k, _ in net.named_parameters() if k in allowed)
        for name, parameter in net.named_parameters():
            parameter.requires_grad_(name in allowed)
        self._initial = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        self.fixed_names = tuple(k for k in self._initial if k not in allowed)
        self._identity_versions: tuple[tuple[str, int, int], ...] | None = None
        self._state_identity: str | None = None
        self._checkpoint_versions: tuple[tuple[str, int, int], ...] | None = None
        self._checkpoint_digest: str | None = None
        self._checkpoint_state: str | None = None
        self._initial_metadata = (self.scale, self.source_sha256, self.dim)

    def _versions(self) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (name, id(value), value._version)
            for name, value in list(self._net.named_parameters()) + list(self._net.named_buffers())
        )

    @property
    def state_sha256(self) -> str:
        versions = self._versions()
        if versions != self._identity_versions:
            h = hashlib.sha256(
                json.dumps(
                    dict(
                        format=MODEL_FORMAT,
                        percept=FORMAT,
                        dim=self.dim,
                        scale=self.scale,
                        source=self.source_sha256,
                    ),
                    sort_keys=True,
                ).encode()
            )
            for name, value in sorted(self._net.state_dict().items()):
                h.update(name.encode())
                h.update(str(value.dtype).encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(_bytes(value))
            self._state_identity, self._identity_versions = h.hexdigest(), versions
        assert self._state_identity is not None
        return self._state_identity

    @property
    def checkpoint_sha256(self) -> str | None:
        if self._checkpoint_digest is None:
            return None
        if self._versions() != self._checkpoint_versions:
            if self.state_sha256 != self._checkpoint_state:
                return None
            self._checkpoint_versions = self._versions()
        return self._checkpoint_digest

    def parameters(self) -> Iterator[nn.Parameter]:
        return (p for _, p in self.named_parameters())

    def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        return (
            (name, p) for name, p in self._net.named_parameters() if name in self.trainable_names
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self._net.state_dict().items()}

    def integrity(self) -> dict[str, Any]:
        state = self._net.state_dict()
        changed = [
            k for k, v in state.items() if k not in self._initial or not _equal(v, self._initial[k])
        ]
        changed_fixed = [k for k in changed if k not in self.trainable_names]
        missing, unexpected = sorted(self._initial.keys() - state.keys()), sorted(
            state.keys() - self._initial.keys()
        )
        finite = all(bool(torch.isfinite(v).all()) for v in state.values())
        training = [k for k, m in self._net.named_modules() if m.training]
        flags = all(
            p.requires_grad == (name in self.trainable_names)
            for name, p in self._net.named_parameters()
        )
        metadata = (self.scale, self.source_sha256, self.dim) == self._initial_metadata
        return dict(
            valid=finite
            and not changed_fixed
            and not missing
            and not unexpected
            and not training
            and flags
            and metadata,
            finite=finite,
            trainable_names=list(self.trainable_names),
            fixed_names=list(self.fixed_names),
            trainable_count=len(self.trainable_names),
            fixed_count=len(self.fixed_names),
            state_count=len(state),
            changed_fixed=changed_fixed,
            changed_trainable=[k for k in changed if k in self.trainable_names],
            missing_keys=missing,
            unexpected_keys=unexpected,
            training_modules=training,
            gradient_contract_valid=flags,
            metadata_unchanged=metadata,
            state_sha256=self.state_sha256,
            checkpoint_sha256=self.checkpoint_sha256,
            source_sha256=self.source_sha256,
        )

    def _ready(self) -> None:
        if any(m.training for m in self._net.modules()):
            raise RuntimeError(
                "all native modules and normalization state must remain in evaluation mode"
            )
        if (self.scale, self.source_sha256, self.dim) != self._initial_metadata:
            raise RuntimeError("native model metadata changed")

    def _pixels(self, values: torch.Tensor, side: int) -> torch.Tensor:
        if (
            values.dtype != torch.float32
            or values.ndim != 4
            or values.shape[1:] != (3, side, side)
            or not 1 <= len(values) <= self.max_batch
        ):
            raise ValueError(f"expected float32[1..{self.max_batch},3,{side},{side}]")
        if not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("native neural pixels must be finite in[0,1]")
        return values.to(self.device)

    def reconstruct_batch(
        self, local80: torch.Tensor, overview64: torch.Tensor, grids: torch.Tensor
    ) -> torch.Tensor:
        self._ready()
        local = self._pixels(local80, 80)
        coarse = self._pixels(overview64, 64)
        if (
            len(local) != len(coarse)
            or grids.shape != (len(local), 8, 8, 2)
            or grids.dtype != torch.float32
            or not torch.isfinite(grids).all()
            or (grids.abs() > 1).any()
        ):
            raise ValueError("context batch/grid mismatch")
        with torch.autocast(device_type=self.device.type, enabled=False):
            raw, global_raw = self._net.local_raw(local), self._net.encode_raw(coarse)
            result = self._net.paint_native(raw, global_raw, grids.to(self.device), self.scale)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite native reconstruction")
        return result

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> NativePercept:
        self._ready()
        if not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("expected native CHW RGB")
        height, width = image.shape[1:]
        count = check_resources(
            height,
            width,
            self.dim,
            max_pixels=self.max_pixels,
            max_vector_bytes=self.max_vector_bytes,
        )
        coarse = overview(image)[None].to(self.device)
        origins = region_origins(height, width)
        regions = torch.empty((count, self.dim), dtype=torch.complex128)
        with torch.autocast(device_type=self.device.type, enabled=False):
            global_raw = self._net.encode_raw(coarse)[0].cpu() * overview_role(self.dim)
            for start in range(0, count, self.max_batch):
                where = origins[start : start + self.max_batch]
                local, _, _ = extract_regions(image, where)
                local = local.to(self.device, dtype=torch.float32) / (
                    255 if image.dtype == torch.uint8 else 1
                )
                raw = self._net.local_raw(local)
                regions[start : start + len(where)] = (
                    raw * spatial_keys(where, self.dim, device=self.device)
                ).cpu()
        result = NativePercept(
            dimension_vectors(height, width, self.dim),
            global_raw,
            regions,
            self.state_sha256,
            self.checkpoint_sha256,
        )
        result.geometry(max_pixels=self.max_pixels, max_vector_bytes=self.max_vector_bytes)
        return result

    def _geometry(
        self, percept: NativePercept, explicit_diagnostic_mismatch: bool
    ) -> tuple[int, int]:
        self._ready()
        shape = percept.geometry(max_pixels=self.max_pixels, max_vector_bytes=self.max_vector_bytes)
        if percept.regions.shape[1] != self.dim:
            raise ValueError("native percept dimension mismatch")
        if not explicit_diagnostic_mismatch and (
            percept.state_sha256 != self.state_sha256
            or percept.checkpoint_sha256 != self.checkpoint_sha256
        ):
            raise ValueError(
                "native percept/model identity mismatch; compatibility requires explicit diagnostic opt-in"
            )
        return shape

    @torch.no_grad()
    def decode(
        self,
        percept: NativePercept,
        *,
        explicit_diagnostic_mismatch: bool = False,
        overview_control: str = "correct",
        overview_override: torch.Tensor | None = None,
        position_control: str = "correct",
        content_control: str = "correct",
    ) -> torch.Tensor:
        height, width = self._geometry(percept, explicit_diagnostic_mismatch)
        if (
            overview_control not in ("correct", "zero", "permuted")
            or position_control not in ("correct", "shuffled", "shifted")
            or content_control not in ("correct", "zero", "cyclic")
        ):
            raise ValueError("unknown native diagnostic control")
        origins = region_origins(height, width)
        assembler = NativeAssembler(height, width, max_pixels=self.max_pixels)
        coarse = percept.overview if overview_override is None else overview_override
        if (
            coarse.dtype != torch.complex128
            or coarse.shape != (self.dim,)
            or not torch.isfinite(coarse).all()
        ):
            raise ValueError("invalid overview override")
        coarse = coarse.to(self.device) * overview_role(self.dim, self.device).conj()
        if overview_control == "zero":
            coarse = torch.zeros_like(coarse)
        elif overview_control == "permuted":
            permutation = torch.randperm(self.dim, generator=torch.Generator().manual_seed(808))
            coarse = coarse[permutation.to(self.device)]
        count = len(origins)
        with torch.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, count, self.max_batch):
                ids = torch.arange(start, min(count, start + self.max_batch))
                where = origins[ids]
                sources = (ids + 1) % count if content_control == "cyclic" else ids
                keys = (
                    origins[(sources + 1) % count]
                    if position_control == "shuffled"
                    else origins[sources]
                )
                if position_control == "shifted":
                    keys = keys + torch.tensor([0, 48])
                raw = (
                    percept.regions[sources].to(self.device)
                    * spatial_keys(keys, self.dim, device=self.device).conj()
                )
                if content_control == "zero":
                    raw = torch.zeros_like(raw)
                output = self._net.paint_native(
                    raw,
                    coarse[None].expand(len(ids), -1),
                    context_grids(height, width, where).to(self.device),
                    self.scale,
                )
                assembler.add(output, where)
        return assembler.finish()

    @torch.no_grad()
    def decode_overview(
        self, percept: NativePercept, *, explicit_diagnostic_mismatch: bool = False
    ) -> torch.Tensor:
        height, width = self._geometry(percept, explicit_diagnostic_mismatch)
        raw = (percept.overview * overview_role(self.dim).conj())[None].to(self.device)
        output = self.legacy_decode(raw)[0].cpu()
        h, w, top, left = overview_geometry(height, width)
        return F.interpolate(
            output[None, :, top : top + h, left : left + w],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0]

    @torch.no_grad()
    def legacy_encode(self, images: torch.Tensor) -> torch.Tensor:
        """Original no-halo 64-square encoding for the declared legacy diagnostic."""
        self._ready()
        pixels = self._pixels(images, 64)
        with torch.autocast(device_type=self.device.type, enabled=False):
            raw = self._net.encode_raw(pixels).to(torch.complex128)
        if not torch.isfinite(raw).all():
            raise ValueError("nonfinite legacy VSA encoding")
        return raw

    @torch.no_grad()
    def legacy_decode(self, raw: torch.Tensor) -> torch.Tensor:
        self._ready()
        if (
            raw.dtype != torch.complex128
            or raw.ndim != 2
            or raw.shape[1] != self.dim
            or not 1 <= len(raw) <= self.max_batch
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("invalid legacy raw VSA batch")
        with torch.autocast(device_type=self.device.type, enabled=False):
            result = self._net.ups(self._net.hidden(raw.to(self.device), self.scale))
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite legacy readout")
        return result

    def save(self, path: Path | str) -> str:
        if not self.integrity()["valid"]:
            raise RuntimeError("refusing invalid native model export")
        checksum = atomic_save(
            path,
            dict(
                schema=1,
                kind=MODEL_FORMAT,
                percept_format=FORMAT,
                scale=self.scale,
                source_sha256=self.source_sha256,
                state_sha256=self.state_sha256,
                state={k: v.cpu() for k, v in self.state_dict().items()},
            ),
        )
        self._checkpoint_digest, self._checkpoint_versions = checksum, self._versions()
        self._checkpoint_state = self.state_sha256
        return checksum

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_sha256: str,
        component: str = "none",
        device: torch.device | str = "cpu",
        max_batch: int = 4,
        **budgets: int,
    ) -> NativeModel:
        if not valid_digest(expected_sha256) or digest(path) != expected_sha256:
            raise ValueError("native checkpoint checksum mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        keys = {
            "schema",
            "kind",
            "percept_format",
            "scale",
            "source_sha256",
            "state_sha256",
            "state",
        }
        if (
            not isinstance(payload, dict)
            or payload.keys() != keys
            or type(payload["schema"]) is not int
            or payload["schema"] != 1
            or payload["kind"] != MODEL_FORMAT
            or payload["percept_format"] != FORMAT
        ):
            raise ValueError("invalid native checkpoint schema")
        state = payload["state"]
        if (
            not isinstance(state, dict)
            or "context.weight" not in state
            or "context.bias" not in state
        ):
            raise ValueError("missing native context tensors")
        base, dim = _validate_checkpoint(
            {k: v for k, v in state.items() if not k.startswith("context.")}
        )
        for key, shape in (("context.weight", (256, 256, 1, 1)), ("context.bias", (256,))):
            value = state[key]
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32
                or value.shape != shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError("invalid native context tensor")
        if len(state) != len(base) + 2:
            raise ValueError("unexpected native checkpoint tensor")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            net = _NativeNet(dim).float()
        net.load_state_dict(state, strict=True)
        result = cls(
            net.to(device),
            payload["scale"],
            payload["source_sha256"],
            component=component,
            max_batch=max_batch,
            **budgets,
        )
        if result.state_sha256 != payload["state_sha256"]:
            raise ValueError("native checkpoint state identity mismatch")
        result._checkpoint_digest, result._checkpoint_versions = expected_sha256, result._versions()
        result._checkpoint_state = result.state_sha256
        return result
