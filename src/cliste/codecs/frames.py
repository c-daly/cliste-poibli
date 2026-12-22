"""Video into Cliste's sensor grid: centre square, greyscale or colour, side x side, cut into patches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class ClipError(RuntimeError):
    """A video could not be read."""


@dataclass
class Clip:
    name: str
    frames: torch.Tensor  # (T, side, side) or (T, side, side, 3), float32 in [0, 1], on CPU
    fps: float

    def __len__(self) -> int:
        return int(self.frames.shape[0])


def square(image: np.ndarray, side: int) -> torch.Tensor:
    """Centre square, area-resized to side x side, in [0, 1].
    (H, W) -> (side, side); (H, W, C) -> (side, side, C)."""
    h, w = image.shape[:2]
    c = min(h, w)
    top, left = (h - c) // 2, (w - c) // 2
    # a copy: torch.from_numpy wants a writable array, and decoders may hand back read-only ones
    crop = torch.from_numpy(np.array(image[top : top + c, left : left + c], order="C")).float()
    if crop.dim() == 2:
        return F.interpolate(crop[None, None], size=(side, side), mode="area")[0, 0] / 255.0
    resized = F.interpolate(crop.permute(2, 0, 1)[None], size=(side, side), mode="area")[0]
    return resized.permute(1, 2, 0) / 255.0


def load_clip(path: Path | str, side: int, channels: int = 1) -> Clip:
    path = Path(path)
    if not path.is_file():
        raise ClipError(f"no such video: {path}")
    try:
        import av
    except ImportError as exc:
        raise ClipError("video input requires cliste-codecs[video]") from exc
    fmt = "gray" if channels == 1 else "rgb24"
    frames: list[torch.Tensor] = []
    fps = 25.0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ClipError(f"no video stream in {path}")
            rate = container.streams.video[0].average_rate
            fps = float(rate) if rate else 25.0
            for frame in container.decode(video=0):
                frames.append(square(frame.to_ndarray(format=fmt), side))
    except ClipError:
        raise
    except Exception as exc:  # PyAV raises several error types for unreadable input
        raise ClipError(f"could not read {path}: {exc}") from exc
    if not frames:
        raise ClipError(f"no frames decoded from {path}")
    return Clip(name=str(path.resolve()), frames=torch.stack(frames), fps=fps)


def patches(frames: torch.Tensor, grid: int, patch: int) -> torch.Tensor:
    """(T, side, side[, C]) -> (T, grid*grid, patch*patch*C); sensor index = row * grid + col;
    within a patch, pixels row-major with channels last."""
    t = frames.shape[0]
    c = 1 if frames.dim() == 3 else frames.shape[3]
    x = frames.reshape(t, grid, patch, grid, patch, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(t, grid * grid, patch * patch * c)


def picture(patch_values: torch.Tensor, grid: int, patch: int, channels: int = 1) -> torch.Tensor:
    """(grid*grid, patch*patch*channels) -> (side, side) or (side, side, channels): the inverse of
    patches() for one frame."""
    x = patch_values.reshape(grid, grid, patch, patch, channels).permute(0, 2, 1, 3, 4)
    x = x.reshape(grid * patch, grid * patch, channels)
    return x[..., 0] if channels == 1 else x
