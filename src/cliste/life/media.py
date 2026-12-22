"""Bounded media intake and optional annotations outside operative memory.

Source fingerprints and decoded ordinals identify an acquisition plan. Media timestamps
remain observer metadata: this module never chooses encounter ticks. Video resumption scans
presentation-order decoder output from the beginning rather than seeking by a rounded time.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import av
import numpy as np
import torch
from PIL import Image, ImageOps

from cliste.codecs.frames import patches, square
from cliste.core.givens import Givens

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
MediaKind = Literal["image", "folder", "video"]


def pil_tensor(source: Image.Image) -> torch.Tensor:
    """Shared still/video RGB, centre-square, BOX-64 preprocessing, on CPU."""
    rgb = source.convert("RGB")
    width, height = rgb.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    crop = rgb.crop((left, top, left + side, top + side))
    pixels = np.asarray(crop.resize((64, 64), Image.Resampling.BOX)).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().to(torch.float32).div_(255)


def image_tensor(data: bytes) -> torch.Tensor:
    """Decode one image using the fixed-resolution intake transform."""
    with Image.open(io.BytesIO(data)) as source:
        return pil_tensor(source)


def decode_native_image(data: bytes) -> torch.Tensor:
    """Decode full-resolution, EXIF-oriented RGB bytes into a CPU CHW tensor."""
    with Image.open(io.BytesIO(data)) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        values = np.asarray(rgb).copy()
    return torch.from_numpy(values).permute(2, 0, 1).contiguous()


def load_native_image(path: Path | str) -> torch.Tensor:
    """Load an image without resizing, cropping or quality-dependent filtering."""
    return decode_native_image(Path(path).read_bytes())


def _image(pixels: torch.Tensor) -> Image.Image:
    """Channel-first RGB as bytes or unit floats."""
    if pixels.dtype != torch.uint8:
        pixels = pixels.clamp(0, 1).mul(255).round().to(torch.uint8)
    return Image.fromarray(pixels.detach().cpu().permute(1, 2, 0).numpy())


def png_bytes(pixels: torch.Tensor) -> bytes:
    output = io.BytesIO()
    _image(pixels).save(output, format="PNG")
    return output.getvalue()


def write_image(pixels: torch.Tensor, path: Path | str) -> None:
    """Write a native-resolution observer artifact without touching mind state."""
    _image(pixels).save(path, format="PNG")


class MediaError(ValueError):
    """A source cannot be read consistently under its frozen acquisition identity."""


@dataclass(frozen=True, order=True)
class AnnotatedImage:
    """Optional input format pairing an image with a text sidecar."""

    image: Path
    text: Path


def annotated_images(
    folder: Path | str, *, suffixes: frozenset[str] = IMAGE_SUFFIXES
) -> tuple[list[AnnotatedImage], int]:
    """Discover explicit image/text pairs and count unpaired images."""
    folder = Path(folder)
    if not folder.is_dir():
        raise MediaError(f"no such folder: {folder}")
    images, skipped = [], 0
    for path in sorted(folder.resolve().iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            text = path.with_suffix(".txt")
            if text.is_file():
                images.append(AnnotatedImage(path, text))
            else:
                skipped += 1
    return images, skipped


def read_annotations(source: AnnotatedImage) -> list[str]:
    """Read the supplied text lines of an annotated input."""
    lines = source.text.read_text(encoding="utf-8", errors="replace").splitlines()
    return [line.strip() for line in lines if line.strip()]


def load_image_frame(path: Path | str, side: int, channels: int) -> torch.Tensor:
    """Decode a still image using the same spatial transform as video frames."""
    try:
        with Image.open(path) as image:
            converted = image.convert("RGB" if channels == 3 else "L")
            return square(np.asarray(converted), side)
    except MemoryError:
        raise
    except (
        Exception
    ) as exc:  # Pillow decoders can raise different exceptions for unreadable inputs.
        raise MediaError(f"could not read {path}: {exc}") from exc


def image_patches(path: Path | str, givens: Givens) -> torch.Tensor:
    """Encode a file's pixels for the configured sensor grid."""
    frame = load_image_frame(path, givens.side, givens.channels)
    return patches(frame[None], givens.grid, givens.patch)[0]


@dataclass
class MediaReadStats:
    """Decoder counters, excluding PyAV's codec-internal native buffers."""

    decoded_frames: int = 0
    emitted_samples: int = 0
    max_preprocessed_in_reader: int = 0


@dataclass(frozen=True)
class MediaSample:
    image: torch.Tensor
    ordinal: int
    metadata: dict[str, object]


@dataclass(frozen=True)
class _File:
    path: Path
    name: str
    sha256: str
    signature: tuple[int, int, int, int]


def _signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _inspect_file(path: Path, name: str) -> _File:
    before = _signature(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if before != _signature(path):
        raise MediaError(f"source changed while fingerprinting: {path}")
    return _File(path, name, digest.hexdigest(), before)


def _unchanged(source: _File) -> None:
    if _signature(source.path) != source.signature:
        raise MediaError(f"source changed after inspection: {source.path}")


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MediaError(f"{name} must be an integer at least {minimum}")
    return value


def _read_image(
    source: _File, decoder: Callable[[bytes], torch.Tensor] | None = None
) -> torch.Tensor:
    """Release compressed bytes before handing decoded pixels to the controller."""
    _unchanged(source)
    data = source.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise MediaError(f"image changed after inspection: {source.path}")
    try:
        return (image_tensor if decoder is None else decoder)(data)
    except (OSError, ValueError) as exc:
        raise MediaError(f"could not decode image {source.path}: {exc}") from exc


def _sample(
    image: torch.Tensor, ordinal: int, metadata: dict[str, object], stats: MediaReadStats
) -> MediaSample:
    stats.emitted_samples += 1
    stats.max_preprocessed_in_reader = max(stats.max_preprocessed_in_reader, 1)
    return MediaSample(image, ordinal, metadata)


@dataclass(frozen=True)
class MediaSource:
    """Ephemeral source discovery; only kind/fingerprint enter the durable cursor.

    Folders contain immediate supported image files in filename order. Subdirectories and
    caption files are excluded. Byte-identical moved sources retain the same fingerprint.
    """

    kind: MediaKind
    fingerprint: str
    count: int | None
    path: Path
    _files: tuple[_File, ...] = field(repr=False)

    def iter_samples(
        self,
        *,
        start_ordinal: int = 0,
        start_frame: int = 0,
        stop_frame: int | None = None,
        every: int = 1,
        stop_requested: Callable[[], bool] | None = None,
        stats: MediaReadStats | None = None,
        image_decoder: Callable[[bytes], torch.Tensor] | None = None,
        frame_decoder: Callable[[av.VideoFrame], torch.Tensor] | None = None,
    ) -> Generator[MediaSample, None, None]:
        """Yield one selected image at a time; callers own bounded batching.

        Optional decoders change only pixel admission. Omission preserves the
        original centre-square BOX64 path for all existing callers.

        Video ordinals are absolute decoded frame indices. ``start_ordinal`` is a resume
        lower bound, while selection remains aligned to ``start_frame`` and ``every``.
        An explicit generator.close() releases the decoder when a caller stops early.
        """
        _integer(start_ordinal, "start_ordinal")
        _integer(start_frame, "start_frame")
        _integer(every, "every", 1)
        if stop_frame is not None:
            _integer(stop_frame, "stop_frame", 1)
            if stop_frame <= start_frame:
                raise MediaError("stop_frame must be after start_frame")
        if self.kind != "video" and (start_frame != 0 or stop_frame is not None or every != 1):
            raise MediaError("frame selection applies only to video sources")
        stop = stop_requested if stop_requested is not None else lambda: False
        counts = stats if stats is not None else MediaReadStats()
        try:
            if self.kind == "video":
                yield from self._video(
                    start_ordinal, start_frame, stop_frame, every, stop, counts, frame_decoder
                )
            else:
                yield from self._images(start_ordinal, stop, counts, image_decoder)
        except (MediaError, GeneratorExit):
            raise
        except (OSError, ValueError, av.error.FFmpegError) as exc:
            raise MediaError(f"could not read {self.path}: {exc}") from exc

    def _images(
        self,
        start: int,
        stop: Callable[[], bool],
        stats: MediaReadStats,
        decoder: Callable[[bytes], torch.Tensor] | None = None,
    ) -> Iterator[MediaSample]:
        if self.kind == "folder":
            names = tuple(p.name for p in _folder_files(self.path))
            if names != tuple(source.name for source in self._files):
                raise MediaError(f"folder members changed after inspection: {self.path}")
        for ordinal in range(start, len(self._files)):
            if stop():
                return
            source = self._files[ordinal]
            # Do not retain a local image/sample while suspended at yield: the caller
            # can release the completed batch before decoding another one.
            yield _sample(
                _read_image(source, decoder),
                ordinal,
                {
                    "source_kind": self.kind,
                    "source": str(source.path),
                    "source_sha256": source.sha256,
                    "ordinal": ordinal,
                    "relative_name": source.name,
                    "frame_pts": None,
                    "time_base_num": None,
                    "time_base_den": None,
                },
                stats,
            )

    def _video(
        self,
        start: int,
        first: int,
        end: int | None,
        every: int,
        stop: Callable[[], bool],
        stats: MediaReadStats,
        decoder: Callable[[av.VideoFrame], torch.Tensor] | None = None,
    ) -> Iterator[MediaSample]:
        source = self._files[0]
        if stop() or (end is not None and start >= end):
            return
        _unchanged(source)
        decoded = 0
        with av.open(str(source.path)) as container:
            if not container.streams.video:
                raise MediaError(f"no video stream in {source.path}")
            stream = container.streams.video[0]
            # Keep native decoder parallelism bounded as well as our selected-image buffer.
            stream.codec_context.thread_count = 1
            frames = iter(container.decode(video=0))
            while end is None or decoded < end:
                if stop():
                    return
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                ordinal = decoded
                decoded += 1
                stats.decoded_frames += 1
                if ordinal < max(start, first) or (ordinal - first) % every:
                    continue
                if stop():
                    return
                _unchanged(source)
                time_base = frame.time_base
                yield _sample(
                    pil_tensor(frame.to_image()) if decoder is None else decoder(frame),
                    ordinal,
                    {
                        "source_kind": "video",
                        "source": str(source.path),
                        "source_sha256": source.sha256,
                        "ordinal": ordinal,
                        "frame_pts": frame.pts,
                        "time_base_num": None if time_base is None else time_base.numerator,
                        "time_base_den": None if time_base is None else time_base.denominator,
                    },
                    stats,
                )
            if decoded == 0:
                raise MediaError(f"no frames decoded from {source.path}")
            _unchanged(source)


def _folder_files(path: Path) -> list[Path]:
    return sorted(
        (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )


def inspect_source(path: Path | str) -> MediaSource:
    """Fingerprint source bytes without decoding images or loading a whole clip into RAM."""
    path = Path(path).resolve()
    try:
        if path.is_dir():
            entries = tuple(_inspect_file(p, p.name) for p in _folder_files(path))
            if not entries:
                raise MediaError(f"no supported image files in folder: {path}")
            identity = json.dumps(
                {
                    "format": "cliste-image-folder-v1",
                    "files": [[f.name, f.sha256] for f in entries],
                },
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            fingerprint = hashlib.sha256(identity).hexdigest()
            return MediaSource("folder", fingerprint, len(entries), path, entries)
        if not path.is_file():
            raise MediaError(f"no such media source: {path}")
        source = _inspect_file(path, path.name)
        kind: MediaKind = "image" if path.suffix.lower() in IMAGE_SUFFIXES else "video"
        return MediaSource(kind, source.sha256, 1 if kind == "image" else None, path, (source,))
    except OSError as exc:
        raise MediaError(f"could not inspect {path}: {exc}") from exc
