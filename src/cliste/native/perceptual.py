"""A continuing perceptual life whose retained raw VSA vectors supply its readout.

The frozen sensory module is innate. Acquired state contains bundled content, encounter
contexts and one working record, with its own represented observed/recalled origin. Source
files and observer records do not enter this module. Episode ordinals select explicit
readback; they are not a partial-cue retrieval mechanism.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol, cast

import torch

from cliste.core.context import Context
from cliste.core.context import default_bands
from cliste.core.host import to_host
from cliste.core.rows import Rows
from cliste.core.origin import (
    Origin as Origin,
    ORIGINS as ORIGINS,
    OriginSettings as OriginSettings,
    _tensor,
    origin_codes as origin_codes,
    origin_label as origin_label,
)


class PerceptualVision(Protocol):
    @property
    def dim(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def checkpoint_sha256(self) -> str: ...

    @property
    def effective_batch_size(self) -> int: ...

    def encode_raw(self, images: torch.Tensor) -> torch.Tensor: ...

    def paint_raw(self, raw: torch.Tensor) -> torch.Tensor: ...


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


@dataclass(frozen=True)
class PerceptualSpec:
    """The immutable representation and temporal settings of one perceptual life."""

    model_sha256: str
    dim: int
    seed: int = 1
    time_dim: int = 2048
    tick_ms: int = 10
    photo_ticks: int = 200
    bands: tuple[tuple[int, int], ...] | None = None
    blend_from: int = 100
    blend_scale: float = 1.0
    now_from: int = 10_000
    architecture: str = "patchsum-v1"
    preprocessing: str = "rgb-centre-square-box64-contiguous-chw-float32-v1"
    raw_encoding: str = "complex64-bound-sum-to-complex128-v1"
    readout: str = "complex128-to-complex64-before-phase-v1"
    channels: int = 3
    side: int = 64
    places: int = 64
    origin_dim: int = 2048
    origin_encoding: str = "seed-times1000003-plus29-float32-phasors-v1"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.model_sha256) is None
        ):
            raise ValueError("model_sha256 must be a lowercase SHA-256 digest")
        for name in ("dim", "time_dim", "tick_ms", "blend_from", "now_from"):
            _integer(getattr(self, name), name, 1)
        _integer(self.photo_ticks, "photo_ticks")
        _integer(self.seed, "seed")
        if self.seed * 1_000_003 + 29 >= 2**64:
            raise ValueError("seed is too large for the declared origin/clock generators")
        if self.blend_from <= 1:
            raise ValueError("blend_from must be above 1, leaving pure clock bands")
        if (
            isinstance(self.blend_scale, bool)
            or not isinstance(self.blend_scale, (int, float))
            or not math.isfinite(self.blend_scale)
            or self.blend_scale < 0
        ):
            raise ValueError("blend_scale must be finite and nonnegative")
        object.__setattr__(self, "blend_scale", float(self.blend_scale))
        fixed = {
            "architecture": "patchsum-v1",
            "preprocessing": "rgb-centre-square-box64-contiguous-chw-float32-v1",
            "raw_encoding": "complex64-bound-sum-to-complex128-v1",
            "readout": "complex128-to-complex64-before-phase-v1",
            "channels": 3,
            "side": 64,
            "places": 64,
            "origin_dim": 2048,
            "origin_encoding": "seed-times1000003-plus29-float32-phasors-v1",
        }
        for name, expected in fixed.items():
            actual = getattr(self, name)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"unsupported {name}: {actual!r}")
        if self.bands is None:
            object.__setattr__(self, "bands", default_bands(self.time_dim))
        bands = self.bands
        if not isinstance(bands, tuple) or not bands:
            raise ValueError("bands must be a nonempty tuple of (tau, dimensions)")
        for band in bands:
            if not isinstance(band, tuple) or len(band) != 2:
                raise ValueError("each band must contain tau and dimensions")
            _integer(band[0], "band tau", 1)
            _integer(band[1], "band dimensions", 1)
        if sum(n for _, n in bands) != self.time_dim:
            raise ValueError("band dimensions must sum to time_dim")
        if not any(t < self.blend_from for t, _ in bands):
            raise ValueError("temporal settings must include a pure clock band")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> PerceptualSpec:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name, value in pairs:
                if name in out:
                    raise ValueError(f"duplicate specification field {name!r}")
                out[name] = value
            return out

        data = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("specification must contain exactly the declared fields")
        bands = data["bands"]
        if not isinstance(bands, list) or any(not isinstance(b, list) for b in bands):
            raise ValueError("serialized bands must be a list of pairs")
        data["bands"] = tuple(tuple(b) for b in bands)
        return cls(**data)


@dataclass(frozen=True)
class WorkingState:
    content: torch.Tensor
    context: torch.Tensor
    origin: torch.Tensor
    episode: int

    def origin_label(self, codes: torch.Tensor) -> Origin:
        return origin_label(self.origin, codes)


class PerceptualMind:
    def __init__(self, vision: PerceptualVision, spec: PerceptualSpec) -> None:
        if vision.dim != spec.dim or vision.checkpoint_sha256 != spec.model_sha256:
            raise ValueError(
                "vision and perceptual specification identify different representations"
            )
        self.vision = vision
        self.spec = spec
        self.device = torch.device(vision.device)
        self.content = Rows(spec.dim, self.device, dtype=torch.complex128)
        self.contexts = Rows(spec.time_dim, self.device)
        self.context = Context(spec, self.device)
        self.origin_codes = origin_codes(spec, self.device)
        self.working: WorkingState | None = None

    @classmethod
    def born(cls, vision: PerceptualVision, seed: int = 1) -> PerceptualMind:
        return cls(vision, PerceptualSpec(vision.checkpoint_sha256, vision.dim, seed=seed))

    @property
    def size(self) -> int:
        return len(self.content)

    @property
    def working_origin(self) -> Origin | None:
        return None if self.working is None else self.working.origin_label(self.origin_codes)

    @torch.no_grad()
    def observe(self, image: torch.Tensor, ticks: int | None = None) -> int:
        """Append one external observation and replace working content, as one logical update."""
        _tensor(image, (3, 64, 64), torch.float32, "image")
        return self.observe_batch(image[None], ticks=ticks)[0]

    @torch.no_grad()
    def observe_batch(self, images: torch.Tensor, ticks: int | None = None) -> list[int]:
        """Encode independent images together, then admit their ordered batch atomically."""
        ticks = self.spec.photo_ticks if ticks is None else _integer(ticks, "ticks")
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must be a BCHW tensor")
        _tensor(images, (len(images), 3, 64, 64), torch.float32, "images")
        if bool(((images < 0) | (images > 1)).any()):
            raise ValueError("image pixels must be in [0, 1]")
        if not len(images):
            return []
        encoded = self.vision.encode_raw(images)
        _tensor(encoded, (len(images), self.spec.dim), torch.complex128, "encoded content")
        return self.observe_encoded_batch(encoded, ticks=ticks)

    @torch.no_grad()
    def observe_encoded_batch(self, raws: torch.Tensor, ticks: int | None = None) -> list[int]:
        """Admit raw VSA observations; callers must supply the declared encoder's output."""
        ticks = self.spec.photo_ticks if ticks is None else _integer(ticks, "ticks")
        if not isinstance(raws, torch.Tensor) or raws.ndim != 2:
            raise ValueError("encoded content must be a matrix")
        count = len(raws)
        _tensor(raws, (count, self.spec.dim), torch.complex128, "encoded content")
        if raws.device != self.device:
            raise ValueError("encoded content must be on the vision device")
        if not count:
            return []
        raws = raws.detach()
        prospective = self.context.fork()
        encounters = torch.empty(
            (count, self.spec.time_dim), dtype=torch.complex64, device=self.device
        )
        # Each blend changes the next encounter context: this loop is a causal dependency,
        # unlike neural encoding, which is independent across the bounded input batch.
        for index in range(count):
            encounters[index].copy_(prospective.encounter(raws[index], ticks))
        first, stop = self.size, self.size + count
        episode_ids = list(range(first, stop))
        working = WorkingState(
            raws[-1].clone(), encounters[-1].clone(), self.origin_codes[0].clone(), stop - 1
        )
        self.content.reserve(stop)
        self.contexts.reserve(stop)
        # Writes target unused capacity. If either copy fails, logical lengths, context and
        # working state remain untouched. No clone of the existing episode bank is needed.
        self.content.buf[first:stop].copy_(raws)
        self.contexts.buf[first:stop].copy_(encounters)
        self.content.n = self.contexts.n = stop
        self.context = prospective
        self.working = working
        return episode_ids

    @torch.no_grad()
    def advance(self, ticks: int) -> None:
        """Pass explicit encounter time without adding observations or replacing work."""
        ticks = _integer(ticks, "ticks")
        prospective = self.context.fork()
        prospective.tick(ticks)
        self.context = prospective

    @torch.no_grad()
    def recall_episode(self, index: int) -> None:
        """Select retained content explicitly; this creates no external observation."""
        _integer(index, "episode")
        if index >= self.size:
            raise ValueError(f"no episode {index}; this life holds {self.size} episodes")
        self.working = WorkingState(
            self.content.rows[index].clone(),
            self.contexts.rows[index].clone(),
            self.origin_codes[1].clone(),
            index,
        )

    @torch.no_grad()
    def render_working(self) -> torch.Tensor:
        if self.working is None:
            raise ValueError("no working content to render")
        return self.vision.paint_raw(self.working.content[None])[0]

    def state(self) -> dict[str, Any]:
        """A detached, compact CPU copy of acquired state, without source files or caches."""
        working = self.working
        return {
            "content": to_host(self.content.rows),
            "contexts": to_host(self.contexts.rows),
            "current_context": self.context.state()["vector"],
            "working": (
                None
                if working is None
                else {
                    "content": to_host(working.content),
                    "context": to_host(working.context),
                    "origin": to_host(working.origin),
                    "episode": working.episode,
                }
            ),
        }

    @classmethod
    def from_state(
        cls, vision: PerceptualVision, spec: PerceptualSpec, state: dict[str, Any]
    ) -> PerceptualMind:
        """Validate exact representations before any storage conversion can narrow them."""
        if not isinstance(state, dict) or set(state) != {
            "content",
            "contexts",
            "current_context",
            "working",
        }:
            raise ValueError("perceptual state must contain exactly the declared fields")
        raw = state["content"]
        if not isinstance(raw, torch.Tensor) or raw.ndim != 2:
            raise ValueError("content must be a matrix")
        count = len(raw)
        _tensor(raw, (count, spec.dim), torch.complex128, "content")
        contexts = _tensor(state["contexts"], (count, spec.time_dim), torch.complex64, "contexts")
        current = _tensor(
            state["current_context"], (spec.time_dim,), torch.complex128, "current context"
        )
        codes = origin_codes(spec)
        saved = state["working"]
        if saved is not None:
            if not isinstance(saved, dict) or set(saved) != {
                "content",
                "context",
                "origin",
                "episode",
            }:
                raise ValueError("working state must contain exactly the declared fields")
            index = _integer(saved["episode"], "working episode")
            if index >= count:
                raise ValueError("working episode is outside acquired memory")
            content = _tensor(saved["content"], (spec.dim,), torch.complex128, "working content")
            context = _tensor(
                saved["context"], (spec.time_dim,), torch.complex64, "working context"
            )
            origin = _tensor(saved["origin"], (spec.origin_dim,), torch.complex64, "working origin")
            origin_label(origin, codes)
            if not torch.equal(content.to(raw.device), raw[index]) or not torch.equal(
                context.to(contexts.device), contexts[index]
            ):
                raise ValueError("working content/context disagree with their source episode")
        mind = cls(vision, spec)
        mind.content = Rows(spec.dim, mind.device, raw, dtype=torch.complex128)
        mind.contexts = Rows(spec.time_dim, mind.device, contexts)
        mind.context = Context(spec, mind.device, vector=current)
        if saved is not None:
            mind.working = WorkingState(
                saved["content"].to(mind.device).clone(),
                saved["context"].to(mind.device).clone(),
                saved["origin"].to(mind.device).clone(),
                cast(int, saved["episode"]),
            )
        return mind
