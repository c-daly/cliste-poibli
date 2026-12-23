"""Fixed-frame perception over the common Mind and its retained raw VSA members."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol

import torch

from cliste.core.context import default_bands
from cliste.core.givens import Givens
from cliste.core.history import MemoryView
from cliste.core.host import to_host
from cliste.core.memory import Memory, RecordedEncounter
from cliste.core.mind import Mind, PreparedAdmission
from cliste.core.tensors import byte_equal
from cliste.core.vector_storage import VectorMember, VectorMemberMetadata
from cliste.core.working import WorkingState, snapshot_working, working_state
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


def _dense_tensor(
    value: object, shape: tuple[int, ...], dtype: torch.dtype, name: str
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError(f"{name} must be a dense tensor")
    return _tensor(value, shape, dtype, name)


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
    blend_scale: float = 0.0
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
        if self.seed * 1_000_003 + 173 >= 2**64:
            raise ValueError("seed is too large for the declared life generators")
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


FIXED_FRAME_KIND = "cliste-fixed-frame"
FIXED_FRAME_SCHEMA = 1
_REPRESENTATION = "cliste.fixed-frame.patchsum-v1:"


def _settings(spec: PerceptualSpec) -> Givens:
    return Givens(
        dim=spec.dim,
        seed=spec.seed,
        time_dim=spec.time_dim,
        tick_ms=spec.tick_ms,
        photo_ticks=spec.photo_ticks,
        bands=spec.bands,
        blend_from=spec.blend_from,
        blend_scale=spec.blend_scale,
        now_from=spec.now_from,
    )


def _check_vision(vision: PerceptualVision, spec: PerceptualSpec) -> None:
    if vision.dim != spec.dim or vision.checkpoint_sha256 != spec.model_sha256:
        raise ValueError("vision and perceptual specification identify different representations")


def _member(spec: PerceptualSpec, raw: torch.Tensor) -> VectorMember:
    return VectorMember(raw, _REPRESENTATION + spec.model_sha256, (spec.model_sha256,))


def _claims_fixed(representation: str) -> bool:
    return representation.startswith("cliste.fixed-frame.")


def _check_member(spec: PerceptualSpec, item: VectorMemberMetadata) -> None:
    if (
        item.representation != _REPRESENTATION + spec.model_sha256
        or item.producer != (spec.model_sha256,)
        or item.width != spec.dim
        or item.dtype != torch.complex128
        or item.packed_bits is not None
        or item.residual
    ):
        raise ValueError("invalid fixed-frame member representation or model")


def checkpoint_fixed_indices(history: dict, spec: PerceptualSpec) -> tuple[int, ...]:
    """Validate and locate fixed-frame claims in an already checked Memory checkpoint."""
    state = history["state"]
    typed = state.get("typed", {})
    if not typed:
        return ()
    checked: set[int] = set()
    rows = []
    for row, root in enumerate(state["occurrences"]):
        slots = state["links"][root]
        claims = [
            slot for slot in slots if slot in typed and _claims_fixed(typed[slot]["representation"])
        ]
        if not claims:
            continue
        if len(slots) != 1 or state["projections"].get(root) != slots[0]:
            raise ValueError("fixed-frame occurrence must project its one actual raw member")
        slot = slots[0]
        if slot not in checked:
            _check_member(spec, VectorMemberMetadata.from_state(typed[slot]))
            checked.add(slot)
        rows.append(row)
    return tuple(rows)


class FixedFramePerception:
    """A frozen fixed-frame codec attached to the learner's single Memory and Workspace."""

    def __init__(self, mind: Mind, vision: PerceptualVision, spec: PerceptualSpec) -> None:
        _check_vision(vision, spec)
        self._settings = _settings(spec)
        if mind.givens != self._settings or mind.device != torch.device(vision.device):
            raise ValueError("fixed-frame perception requires a compatible learner")
        self._mind, self._memory = mind, mind.memory
        self._vision, self._spec = vision, spec

    @property
    def mind(self) -> Mind:
        return self._mind

    @property
    def vision(self) -> PerceptualVision:
        return self._vision

    @property
    def spec(self) -> PerceptualSpec:
        return self._spec

    @property
    def representation(self) -> str:
        return _REPRESENTATION + self.spec.model_sha256

    @property
    def default_ticks(self) -> int:
        return self.spec.photo_ticks

    def ready(self) -> None:
        _check_vision(self.vision, self.spec)
        if (
            self.mind.perception is not self
            or self.mind.memory is not self._memory
            or self.mind.givens != self._settings
            or self.mind.device != torch.device(self.vision.device)
        ):
            raise ValueError("fixed-frame perception belongs to a different or detached learner")

    def on_hold(self) -> None:
        """The frozen codec has no provisional inference state to release."""

    def _fixed_row(self, view: MemoryView, row: int) -> bool:
        metadata = view.occurrence_member_metadata(row)
        claims = [
            item for item in metadata if item is not None and _claims_fixed(item.representation)
        ]
        if not claims:
            return False
        if len(metadata) != 1:
            raise ValueError("a fixed-frame occurrence requires one raw member")
        _check_member(self.spec, claims[0])
        return True

    def _fixed_raw(self, view: MemoryView, row: int) -> torch.Tensor | None:
        if not self._fixed_row(view, row):
            return None
        (member,) = view.members(view.whole_at(row))
        assert isinstance(member, VectorMember) and isinstance(member.value, torch.Tensor)
        if not byte_equal(view.projection_at(row), member.value):
            raise ValueError("fixed-frame projection differs from its raw member")
        return member.value

    def raw_at(self, row: int) -> torch.Tensor:
        """Read an eligible raw occurrence as an exact, owned CPU vector."""
        self.ready()
        raw = self._fixed_raw(self.mind.memory.read_view(), row)
        if raw is None:
            raise ValueError("occurrence does not contain a fixed-frame observation")
        return raw

    def eligible_indices(self) -> tuple[int, ...]:
        """Ordinals of the fixed-frame observations in one captured prefix."""
        self.ready()
        view = self.mind.memory.read_view()
        return tuple(row for row in range(len(view)) if self._fixed_raw(view, row) is not None)

    def raws(self) -> torch.Tensor:
        """Explicit detached export of eligible fixed-frame rows in occurrence order."""
        self.ready()
        view = self.mind.memory.read_view()
        indices = [row for row in range(len(view)) if self._fixed_row(view, row)]
        result = torch.empty((len(indices), self.spec.dim), dtype=torch.complex128)
        for index, row in enumerate(indices):
            raw = self._fixed_raw(view, row)
            assert raw is not None
            result[index].copy_(raw)
        return result

    def _read_working(self, view: MemoryView, row: int) -> torch.Tensor:
        raw = self._fixed_raw(view, row)
        return raw if raw is not None else to_host(view.projection_at(row).to(torch.complex64))

    def read_working(self, row: int) -> torch.Tensor:
        self.ready()
        return self._read_working(self.mind.memory.read_view(), row)

    def _image_batch(self, sequence: Any) -> torch.Tensor:
        shape = (self.spec.channels, self.spec.side, self.spec.side)
        if isinstance(sequence, (list, tuple)):
            for image in sequence:
                _dense_tensor(image, shape, torch.float32, "image")
            images = (
                torch.stack(sequence) if sequence else torch.empty((0, *shape), dtype=torch.float32)
            )
        else:
            if not isinstance(sequence, torch.Tensor) or sequence.ndim != 4:
                raise ValueError("images must be a BCHW tensor")
            images = sequence
        _dense_tensor(images, (len(images), *shape), torch.float32, "images")
        if bool(((images < 0) | (images > 1)).any()):
            raise ValueError("image pixels must be in [0, 1]")
        return images

    @torch.no_grad()
    def prepare_batch(
        self,
        sequence: Any,
        *,
        start: int,
        held: bool,
        encoded: bool = False,
        acquire: bool = True,
        source_ids: Any = None,
        **settings: Any,
    ) -> PreparedAdmission:
        """Encode or validate a batch; the Mind publishes all content and clock updates."""
        if settings:
            raise TypeError(f"unknown fixed-frame acquisition settings: {sorted(settings)}")
        if type(encoded) is not bool or type(acquire) is not bool:
            raise ValueError("acquisition flags must be boolean")
        self.ready()
        if encoded:
            if not isinstance(sequence, torch.Tensor) or sequence.ndim != 2:
                raise ValueError("encoded content must be a matrix")
            incoming = sequence
        else:
            incoming = self._image_batch(sequence)
        count = len(incoming)
        if source_ids is not None and (
            not isinstance(source_ids, Sequence)
            or isinstance(source_ids, (str, bytes))
            or len(source_ids) != count
            or any(source is not None and not isinstance(source, str) for source in source_ids)
        ):
            raise ValueError("expected an optional source identifier per observation")
        if encoded:
            raws = incoming
        elif count:
            raws = self.vision.encode_raw(incoming)
        else:
            return PreparedAdmission([], [], None, lambda: None)
        _dense_tensor(raws, (count, self.spec.dim), torch.complex128, "encoded content")
        if raws.device != torch.device(self.vision.device):
            raise ValueError("encoded content must be on the vision device")
        if not count:
            return PreparedAdmission([], [], None, lambda: None)
        owned = to_host(raws)
        members = [_member(self.spec, raw) for raw in owned]
        work = None if held else to_host(owned[-1])
        return PreparedAdmission([(member,) for member in members], members, work, lambda: None)

    @torch.no_grad()
    def observe_encoded_batch(self, raws: torch.Tensor, ticks: int | None = None) -> list[int]:
        """Admit actual encoded outputs through the same transactional learner path."""
        self.ready()
        return self.mind.observe_batch(raws, ticks=ticks, encoded=True)

    def _checked_working(
        self, saved: Any, held: bool, view: MemoryView, count: int
    ) -> WorkingState[torch.Tensor] | None:
        if type(held) is not bool or (held and saved is None):
            raise ValueError("invalid fixed-frame working hold")
        if saved is None:
            return None
        if (
            not isinstance(saved, dict)
            or set(saved) != {"content", "context", "origin", "episode", "provenance", "history"}
            or saved["provenance"] is not None
            or not isinstance(saved["history"], list)
            or saved["history"]
        ):
            raise ValueError("invalid selected fixed-frame working state")
        row = _integer(saved["episode"], "working episode")
        if row >= count:
            raise ValueError("working episode is outside acquired memory")
        content = self._read_working(view, row)
        value = saved["content"]
        raw_selected = content.dtype == torch.complex128
        # Generic admission selects its common complex64 replay projection.
        # Explicit fixed-frame admission and recall select the original raw.
        if isinstance(value, torch.Tensor) and value.dtype == torch.complex64:
            content = content.to(torch.complex64)
        actual = _dense_tensor(value, (self.spec.dim,), content.dtype, "working content")
        context = _dense_tensor(
            saved["context"], (self.spec.time_dim,), torch.complex64, "working context"
        )
        origin = _dense_tensor(
            saved["origin"], (self.spec.origin_dim,), torch.complex64, "working origin"
        )
        label = origin_label(origin, self.mind.origin_codes)
        if raw_selected and content.dtype != torch.complex128 and label != "observed":
            raise ValueError("recalled fixed-frame working content requires original precision")
        if not byte_equal(to_host(actual), content) or not byte_equal(
            to_host(context), to_host(view.time_at(row))
        ):
            raise ValueError("working content/context disagree with their source episode")
        return WorkingState(content, to_host(context), to_host(origin), row)

    @staticmethod
    def _working_snapshot(work: WorkingState[Any]) -> dict:
        if not isinstance(work.content, torch.Tensor):
            raise ValueError("invalid fixed-frame working content")
        return snapshot_working(work, to_host)

    @torch.no_grad()
    def render_working(self) -> torch.Tensor:
        with self.mind._writer_lock:
            self.ready()
            view = self.mind.memory.read_view()
            saved = working_state(self.mind.working, self._working_snapshot)
            selected = self._checked_working(saved, self.mind.working_held, view, len(view))
            if selected is None:
                raise ValueError("no working content to render")
            if selected.content.dtype != torch.complex128:
                raise ValueError("working content is not a fixed-frame observation")
            return self.vision.paint_raw(selected.content[None].to(self.vision.device))[0]

    def export_checkpoint(self, *, history: dict, copy: bool) -> dict:
        """Store the actual shared history once and validate the selected raw content."""
        self.ready()
        checkpoint_fixed_indices(history, self.spec)
        count = len(history["state"]["times"])
        saved = working_state(self.mind.working, self._working_snapshot)
        held = self.mind.working_held
        self._checked_working(saved, held, self.mind.memory.read_view(), count)
        return {
            "schema": FIXED_FRAME_SCHEMA,
            "kind": FIXED_FRAME_KIND,
            "spec": self.spec.to_json(),
            "memory": history,
            "working": saved,
            "working_held": held,
        }


def _configure(vision: PerceptualVision, spec: PerceptualSpec, memory: Memory | None) -> Mind:
    _check_vision(vision, spec)
    mind = Mind(_settings(spec), memory=memory, device=vision.device, origin_settings=spec)
    mind.perception = FixedFramePerception(mind, vision, spec)
    return mind


def create_perceptual_mind(
    vision: PerceptualVision, spec: PerceptualSpec | None = None, *, seed: int = 1
) -> Mind:
    """Create a common learner configured with the frozen fixed-frame codec."""
    if spec is None:
        spec = PerceptualSpec(vision.checkpoint_sha256, vision.dim, seed=seed)
    return _configure(vision, spec, None)


def fixed_frame(mind: Mind) -> FixedFramePerception:
    component = mind.perception
    if not isinstance(component, FixedFramePerception) or component.mind is not mind:
        raise ValueError("learner is not configured for fixed-frame perception")
    component.ready()
    return component


def _legacy_memory(vision: PerceptualVision, spec: PerceptualSpec, state: dict) -> Memory:
    raw = state["content"]
    if not isinstance(raw, torch.Tensor) or raw.ndim != 2:
        raise ValueError("content must be a matrix")
    count = len(raw)
    _dense_tensor(raw, (count, spec.dim), torch.complex128, "content")
    contexts = _dense_tensor(state["contexts"], (count, spec.time_dim), torch.complex64, "contexts")
    current = _dense_tensor(
        state["current_context"], (spec.time_dim,), torch.complex128, "current context"
    )

    def records():
        for value, when in zip(raw, contexts, strict=True):
            member = _member(spec, value)
            yield RecordedEncounter((member,), when, member)

    return Memory.from_history(_settings(spec), current, records(), device=vision.device)


def restore_perceptual_mind(vision: PerceptualVision, spec: PerceptualSpec, state: dict) -> Mind:
    """Restore a fixed-frame learner, including explicit historical raw-state import."""
    _check_vision(vision, spec)
    if not isinstance(state, dict):
        raise ValueError("invalid fixed-frame checkpoint")
    if set(state) == {"content", "contexts", "current_context", "working"}:
        memory = _legacy_memory(vision, spec, state)
        held = False
        saved = state["working"]
        if saved is not None:
            if not isinstance(saved, dict) or set(saved) != {
                "content",
                "context",
                "origin",
                "episode",
            }:
                raise ValueError("invalid historical fixed-frame working state")
            _dense_tensor(saved["content"], (spec.dim,), torch.complex128, "working content")
            saved = {**saved, "provenance": None, "history": []}
    else:
        if (
            set(state) != {"schema", "kind", "spec", "memory", "working", "working_held"}
            or type(state["schema"]) is not int
            or state["schema"] != FIXED_FRAME_SCHEMA
            or state["kind"] != FIXED_FRAME_KIND
            or state["spec"] != spec.to_json()
        ):
            raise ValueError("invalid fixed-frame checkpoint or specification")
        memory = Memory.from_state(state["memory"], device=vision.device)
        held, saved = state["working_held"], state["working"]
        checkpoint_fixed_indices(state["memory"], spec)
    mind = _configure(vision, spec, memory)
    component = fixed_frame(mind)
    view = memory.read_view()
    work = component._checked_working(saved, held, view, len(view))
    mind.workspace.restore(work, held)
    return mind
