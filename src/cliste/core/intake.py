"""Durable input scheduling metadata, never a source of remembered content.

The cursor identifies an input and the next candidate to decode. It deliberately contains
no source path, pixels, captions or semantic labels. Its matching vector state is published
in the same snapshot. The temporal vector, rather than a fabricated age counter, continues
to represent encounter time.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


@dataclass(frozen=True)
class IntakeCursor:
    source_kind: Literal["image", "folder", "video"]
    source_sha256: str
    start_frame: int = 0
    stop_frame: int | None = None
    every: int = 1
    batch_size: int = 4
    ticks: int = 200
    checkpoint_batches: int = 8
    next_ordinal: int = 0
    admitted: int = 0
    start_episode: int = 0
    status: Literal["in-progress", "paused", "complete"] = "in-progress"
    device: str = "cpu"
    schema: int = 1

    def __post_init__(self) -> None:
        if type(self.schema) is not int or self.schema != 1:
            raise ValueError("unsupported intake cursor schema")
        if self.source_kind not in ("image", "folder", "video"):
            raise ValueError("unsupported intake source kind")
        if not isinstance(self.source_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.source_sha256
        ):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if self.status not in ("in-progress", "paused", "complete"):
            raise ValueError("unsupported intake status")
        if not isinstance(self.device, str) or not re.fullmatch(
            r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", self.device
        ):
            raise ValueError("intake device must be cpu, cuda or cuda:N")
        for name in ("start_frame", "ticks", "next_ordinal", "admitted", "start_episode"):
            _integer(getattr(self, name), name)
        for name in ("every", "batch_size", "checkpoint_batches"):
            _integer(getattr(self, name), name, 1)
        if self.stop_frame is not None:
            _integer(self.stop_frame, "stop_frame", self.start_frame + 1)
            candidates = (self.stop_frame - self.start_frame + self.every - 1) // self.every
            if self.admitted > candidates:
                raise ValueError("intake admitted count exceeds the selected range")
        if self.source_kind != "video" and (
            self.start_frame != 0 or self.stop_frame is not None or self.every != 1
        ):
            raise ValueError("image and folder intake require the full ordered source")
        if self.source_kind == "image" and self.admitted > 1:
            raise ValueError("one image cannot admit more than one observation")
        if self.next_ordinal != self.start_frame + self.admitted * self.every:
            raise ValueError("next_ordinal disagrees with the admitted selection prefix")

    def validate_episode_count(self, episodes: int) -> None:
        """Reject a cursor ahead of memory, allowing other intake between its batches."""
        _integer(episodes, "episodes")
        if self.start_episode + self.admitted > episodes:
            raise ValueError("intake progress disagrees with the saved episode count")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, data: object) -> IntakeCursor:
        if not isinstance(data, dict) or set(data) != {field.name for field in fields(cls)}:
            raise ValueError("intake cursor must contain exactly the declared fields")
        return cls(**data)

    @classmethod
    def from_json(cls, raw: str) -> IntakeCursor:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name, value in pairs:
                if name in out:
                    raise ValueError(f"duplicate intake field {name!r}")
                out[name] = value
            return out

        data = json.loads(raw, object_pairs_hook=unique)
        return cls.from_dict(data)
