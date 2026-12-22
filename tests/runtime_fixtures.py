"""Shared fixtures: a planted synthetic stream and a tiny-video writer."""

import os
from pathlib import Path

import av
import numpy as np
import pytest
import torch

# Reserve the workspace before any test initializes CUDA. This does not enable
# deterministic algorithms; perceptual tests still opt in through the guarded API.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

CHECKER = torch.tensor([0.0, 1.0] * 8)
PATTERNS = {
    "A": torch.zeros(16),  # sensor 0 in scene X
    "C": torch.ones(16),  # sensor 0 in scene Y
    "B": CHECKER,  # sensor 1 in scene X  (A always with B)
    "D": 1.0 - CHECKER,  # sensor 1 in scene Y  (C always with D)
    "E": torch.linspace(0.0, 1.0, 16),  # sensor 2, independent of the scene
    "F": torch.linspace(1.0, 0.0, 16),
}


def planted_stream(n: int = 160, seed: int = 0, noise: float = 0.02):
    g = torch.Generator().manual_seed(seed)
    frames = 0.5 + noise * torch.randn(n, 256, 16, generator=g)
    scene = torch.rand(n, generator=g) < 0.5
    other = torch.rand(n, generator=g) < 0.5
    jitter = lambda: noise * torch.randn(16, generator=g)  # noqa: E731
    for t in range(n):
        frames[t, 0] = (PATTERNS["A"] if scene[t] else PATTERNS["C"]) + jitter()
        frames[t, 1] = (PATTERNS["B"] if scene[t] else PATTERNS["D"]) + jitter()
        frames[t, 2] = (PATTERNS["E"] if other[t] else PATTERNS["F"]) + jitter()
    return frames.clamp(0.0, 1.0), scene, other


@pytest.fixture
def planted():
    frames, scene, other = planted_stream()
    return frames, scene, other, PATTERNS


def write_video(path: Path, frames: np.ndarray, fps: int = 10) -> Path:
    """frames: (T, H, W) uint8 greyscale with even H and W. Written as MPEG-4."""
    t, h, w = frames.shape
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for f in frames:
            rgb = np.repeat(f[:, :, None], 3, axis=2)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture
def make_video():
    return write_video


def moving_bar_frames(t: int = 40, h: int = 64, w: int = 96) -> np.ndarray:
    frames = np.zeros((t, h, w), dtype=np.uint8)
    for i in range(t):
        x = (i * 3) % w
        frames[i, :, x : x + 8] = 255
    return frames


@pytest.fixture
def bar_video(tmp_path, make_video):
    return make_video(tmp_path / "bar.mp4", moving_bar_frames())


@pytest.fixture
def clip_from_patches():
    def build(name: str, patches: torch.Tensor, fps: float = 10.0):
        from cliste.codecs.frames import Clip, picture

        frames = torch.stack([picture(p, 16, 4) for p in patches])
        return Clip(name=name, frames=frames, fps=fps)

    return build
