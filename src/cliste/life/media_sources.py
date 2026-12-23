"""Bounded, caption-free URL intake for the maintained visual teaching loop.

URLs, source hashes and media timestamps are observer provenance, not learner input.
Images retain their native dimensions. ZIP members are read in place, never extracted.
The caller must close a partially consumed iterator to release downloaded temporary data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import hashlib
import http.client
import importlib.util
import io
import ipaddress
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from typing import Literal, cast
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
import zipfile

import av
from PIL import Image, ImageOps, UnidentifiedImageError

SourceKind = Literal["auto", "image", "archive", "video", "youtube"]
Progress = Callable[[dict[str, object]], None]
Cancel = Callable[[], bool]
_MIB = 1024 * 1024
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"}
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


class MediaSourceError(ValueError):
    """The requested source cannot be imported under the stated bounds."""


class ImportCancelled(MediaSourceError):
    """The caller canceled intake; earlier accepted observations remain its responsibility."""


@dataclass(frozen=True)
class SourceOptions:
    max_items: int = 24
    max_download_bytes: int = 256 * _MIB
    max_expanded_bytes: int = 512 * _MIB
    max_item_bytes: int = 32 * _MIB
    max_pixels: int = 16_000_000
    start_seconds: float = 0.0
    end_seconds: float | None = 10.0
    sample_seconds: float = 1.0
    timeout_seconds: float = 15.0
    max_seconds: float = 300.0

    def __post_init__(self) -> None:
        for name, upper in (
            ("max_items", 128),
            ("max_download_bytes", 256 * _MIB),
            ("max_expanded_bytes", 512 * _MIB),
            ("max_item_bytes", 32 * _MIB),
            ("max_pixels", 16_000_000),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
                raise MediaSourceError(f"{name} must be an integer from 1 to {upper}")
        for name in ("start_seconds", "sample_seconds", "timeout_seconds", "max_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise MediaSourceError(f"{name} must be finite")
        if self.start_seconds < 0 or self.sample_seconds <= 0:
            raise MediaSourceError("start_seconds must be nonnegative and sample_seconds positive")
        if not 0 < self.timeout_seconds <= 30 or not 0 < self.max_seconds <= 600:
            raise MediaSourceError("timeout_seconds must be in (0, 30], max_seconds in (0, 600]")
        if self.end_seconds is not None and (
            isinstance(self.end_seconds, bool)
            or not isinstance(self.end_seconds, (float, int))
            or not math.isfinite(self.end_seconds)
            or not self.start_seconds < self.end_seconds <= self.start_seconds + 300
        ):
            raise MediaSourceError("end_seconds must follow start_seconds by at most 300 seconds")


@dataclass(frozen=True)
class SourceItem:
    image_bytes: bytes
    filename: str
    provenance: dict[str, object]


def _youtube_command() -> list[str] | None:
    executable = shutil.which("yt-dlp")
    if executable is not None:
        return [executable]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    return None


def capabilities() -> dict[str, bool]:
    """Report installed intake support without contacting any source."""
    return {
        "image": True,
        "archive": True,
        "video": True,
        "youtube": _youtube_command() is not None,
    }


def _check(cancelled: Cancel | None, deadline: float) -> None:
    if cancelled is not None and cancelled():
        raise ImportCancelled("Import canceled")
    if time.monotonic() >= deadline:
        raise MediaSourceError("Source import exceeded its time limit")


def _progress(callback: Progress | None, phase: str, **values: object) -> None:
    if callback is not None:
        callback({"phase": phase, **values})


def _url_parts(url: str) -> tuple[str, str, int, str]:
    if not isinstance(url, str) or not url or len(url) > 8192:
        raise MediaSourceError(
            "A nonempty HTTP or HTTPS URL of at most 8192 characters is required"
        )
    if any(ord(char) <= 32 or ord(char) == 127 for char in url) or "\\" in url:
        raise MediaSourceError("URL contains invalid whitespace or control characters")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        if parsed.scheme not in ("http", "https") or host is None:
            raise ValueError("HTTP or HTTPS required")
        if parsed.username is not None or parsed.password is not None or "%" in host:
            raise ValueError("Embedded credentials and scoped hosts are unsupported")
        host = host.rstrip(".").encode("idna").decode("ascii")
        if not host:
            raise ValueError("Missing hostname")
    except (ValueError, UnicodeError) as exc:
        raise MediaSourceError(f"Invalid public media URL: {exc}") from exc
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    return parsed.scheme, host, port or (443 if parsed.scheme == "https" else 80), target


def _public_addresses(host: str, port: int) -> list[tuple]:
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise MediaSourceError("Could not resolve the media source hostname") from exc
    if not addresses:
        raise MediaSourceError("Media source hostname returned no addresses")
    for _, _, _, _, address in addresses:
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or ip.is_multicast:
            raise MediaSourceError("Media URLs must resolve only to public Internet addresses")
    return addresses


class _PublicResponse(http.client.HTTPResponse):
    """Retain the read socket even when a Connection: close response detaches it."""

    def __init__(self, sock, *args, **kwargs):
        self._read_socket = sock
        super().__init__(sock, *args, **kwargs)

    def set_read_timeout(self, timeout: float) -> None:
        self._read_socket.settimeout(timeout)


class _PublicConnection(http.client.HTTPConnection):
    """Connect to the already checked numeric address, with no second DNS lookup."""

    response_class = _PublicResponse

    def __init__(self, scheme: str, host: str, port: int, timeout: float, addresses: list[tuple]):
        super().__init__(host, port, timeout=timeout)
        self.scheme = scheme
        self.addresses = addresses

    def connect(self) -> None:
        last_error: OSError | None = None
        deadline = time.monotonic() + (self.timeout if self.timeout is not None else 15.0)
        for family, socktype, proto, _, address in self.addresses:
            _check(None, deadline)
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(max(0.001, deadline - time.monotonic()))
                sock.connect(address)
                if self.scheme == "https":
                    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host)
                self.sock = sock
                return
            except OSError as exc:
                last_error = exc
                sock.close()
        raise last_error or OSError("No public source address could be connected")


def _request(
    url: str,
    options: SourceOptions,
    *,
    cancelled: Cancel | None = None,
    deadline: float | None = None,
) -> tuple[_PublicConnection, _PublicResponse, str]:
    current = url
    deadline = deadline if deadline is not None else time.monotonic() + options.max_seconds
    for redirect in range(6):
        _check(cancelled, deadline)
        scheme, host, port, target = _url_parts(current)
        connection = _PublicConnection(
            scheme,
            host,
            port,
            min(options.timeout_seconds, max(0.001, deadline - time.monotonic())),
            _public_addresses(host, port),
        )
        try:
            connection.request(
                "GET",
                target,
                headers={"Accept-Encoding": "identity", "User-Agent": "Cliste-media/1"},
            )
            response = cast(_PublicResponse, connection.getresponse())
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                response.close()
                connection.close()
                if not location or redirect == 5:
                    raise MediaSourceError("Media URL has an invalid or excessive redirect chain")
                current = urljoin(current, location)
                continue
            if response.status != 200:
                response.close()
                raise MediaSourceError(f"Media source returned HTTP {response.status}")
            return connection, response, current
        except BaseException:
            connection.close()
            raise
    raise MediaSourceError("Media URL has excessive redirects")


def _download(
    url: str,
    path: Path,
    options: SourceOptions,
    cancelled: Cancel | None,
    progress: Progress | None,
    deadline: float,
) -> tuple[str, str, str]:
    _check(cancelled, deadline)
    connection, response, final_url = _request(url, options, cancelled=cancelled, deadline=deadline)
    try:
        encoding = response.getheader("Content-Encoding", "identity").lower()
        if encoding not in ("", "identity"):
            raise MediaSourceError(
                "Encoded HTTP transfer is unsupported; provide a direct media download"
            )
        length = response.getheader("Content-Length")
        if length is not None:
            try:
                expected = int(length)
            except ValueError as exc:
                raise MediaSourceError("Source returned an invalid Content-Length") from exc
            if expected < 0 or expected > options.max_download_bytes:
                raise MediaSourceError("Source exceeds the download byte limit")
        else:
            expected = None
        downloaded = 0
        digest = hashlib.sha256()
        with path.open("wb") as handle:
            while True:
                _check(cancelled, deadline)
                response.set_read_timeout(
                    min(options.timeout_seconds, max(0.001, deadline - time.monotonic()))
                )
                # read(size) can wait through arbitrarily many trickling receives
                # before returning. read1 returns after one buffered/network read,
                # so cancellation and the overall deadline are checked promptly.
                block = response.read1(min(64 * 1024, options.max_download_bytes - downloaded + 1))
                if not block:
                    break
                downloaded += len(block)
                if downloaded > options.max_download_bytes:
                    raise MediaSourceError("Source exceeds the download byte limit")
                handle.write(block)
                digest.update(block)
                _progress(progress, "downloading", download_bytes=downloaded, total_bytes=expected)
        if expected is not None and downloaded != expected:
            raise MediaSourceError("Source download ended before its advertised length")
        return (
            final_url,
            response.getheader("Content-Type", "").split(";", 1)[0].lower(),
            digest.hexdigest(),
        )
    finally:
        response.close()
        connection.close()


def _youtube_url(url: str) -> str:
    _, host, port, _ = _url_parts(url)
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)
    if host not in _YOUTUBE_HOSTS or port not in (80, 443) or "list" in query:
        raise MediaSourceError("Provide one public YouTube video URL, without a playlist")
    parts = parsed.path.strip("/").split("/")
    if host == "youtu.be":
        video = parts[0] if len(parts) == 1 else ""
    elif parsed.path == "/watch":
        values = query.get("v", [])
        video = values[0] if len(values) == 1 else ""
    elif len(parts) == 2 and parts[0] in ("shorts", "embed", "live"):
        video = parts[1]
    else:
        video = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
        raise MediaSourceError("Provide one public YouTube video URL, without a playlist")
    return "https://www.youtube.com/watch?" + urlencode({"v": video})


def _youtube_selection(options: SourceOptions) -> dict[str, object]:
    """Choose an existing bounded rendition, never resize the downloaded frames."""
    scale = min(1.0, math.sqrt(options.max_pixels / (1920 * 1080)))
    long_side = max(1, math.floor(1920 * scale))
    short_side = max(1, math.floor(1080 * scale))
    shared = f"bestvideo*[protocol=https][filesize<=?{options.max_download_bytes}]"
    # yt-dlp derives aspect_ratio from known width/height. Separate orientations
    # avoid preferring a small portrait rendition merely because it fits the
    # landscape rectangle. Unknown dimensions cannot qualify for either branch.
    selector = (
        f"{shared}[aspect_ratio>=1][width<={long_side}][height<={short_side}]/"
        f"{shared}[aspect_ratio<1][width<={short_side}][height<={long_side}]"
    )
    return {
        "policy": "best available single HTTPS video rendition within the stated bounds",
        "max_long_side": long_side,
        "max_short_side": short_side,
        "max_download_bytes": options.max_download_bytes,
        "unknown_filesize": "allowed; actual bytes remain bounded during download",
        "resized": False,
        "format_selector": selector,
    }


def _resolve_youtube(
    url: str,
    directory: Path,
    options: SourceOptions,
    cancelled: Cancel | None,
    progress: Progress | None,
    deadline: float,
) -> str:
    canonical = _youtube_url(url)
    command = _youtube_command()
    if command is None:
        raise MediaSourceError(
            "YouTube import requires the optional yt-dlp package; install Cliste's media extra"
        )
    _progress(progress, "resolving_video")
    arguments = command + [
        "--ignore-config",
        "--no-playlist",
        "--no-cache-dir",
        "--no-write-subs",
        "--no-write-auto-subs",
        "--no-write-info-json",
        "--skip-download",
        "--get-url",
        "--no-warnings",
        "--socket-timeout",
        str(options.timeout_seconds),
        "--retries",
        "0",
        "--format",
        str(_youtube_selection(options)["format_selector"]),
    ]
    if shutil.which("node") is not None:
        arguments.extend(["--js-runtimes", "node"])
    arguments.append(canonical)
    with (
        (directory / "resolver.out").open("w+b") as output,
        (directory / "resolver.err").open("w+b") as errors,
    ):
        process = subprocess.Popen(
            arguments, stdin=subprocess.DEVNULL, stdout=output, stderr=errors
        )
        try:
            while process.poll() is None:
                _check(cancelled, deadline)
                if output.tell() > 64 * 1024 or errors.tell() > 64 * 1024:
                    raise MediaSourceError("YouTube resolver exceeded its output limit")
                time.sleep(0.1)
            _check(cancelled, deadline)
            if process.returncode != 0:
                errors.seek(0)
                messages = errors.read(64 * 1024).decode("utf-8", errors="replace").splitlines()
                failures = [line for line in messages if "ERROR:" in line]
                reason = failures[-1] if failures else "The video resolver failed."
                reason = "".join(char for char in reason if ord(char) >= 32)[:500]
                raise MediaSourceError(
                    f"YouTube could not resolve this video: {reason} "
                    "Authentication and restricted videos are unsupported."
                )
            output.seek(0)
            resolved = output.read(64 * 1024 + 1)
            if len(resolved) > 64 * 1024:
                raise MediaSourceError("YouTube resolver exceeded its output limit")
            urls = resolved.decode("utf-8").strip().splitlines()
            if len(urls) != 1 or _url_parts(urls[0])[0] != "https":
                raise MediaSourceError(
                    "YouTube did not return one directly downloadable HTTPS video"
                )
            return urls[0]
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


def _image_info(encoded: bytes, options: SourceOptions) -> tuple[int, int]:
    if len(encoded) > options.max_item_bytes:
        raise MediaSourceError("Image exceeds the per-image byte limit")
    with Image.open(io.BytesIO(encoded)) as image:
        width, height = image.size
        if width * height > options.max_pixels:
            raise MediaSourceError(
                "Image exceeds the pixel limit; import does not silently resize images"
            )
        if getattr(image, "n_frames", 1) != 1:
            raise MediaSourceError(
                "Animated or multipage images are unsupported; provide a video or individual images"
            )
        # The maintained admission path applies EXIF orientation. Keep observer
        # dimensions aligned with those perceived pixels while preserving bytes.
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            width, height = height, width
    # Reading EXIF can load a PNG and close its stream. Verification requires a
    # newly opened image; don't mistake that Pillow lifecycle for corrupt media.
    with Image.open(io.BytesIO(encoded)) as verified:
        verified.verify()
    return width, height


def _item(
    encoded: bytes, name: str, base: dict[str, object], options: SourceOptions, **metadata: object
) -> SourceItem:
    width, height = _image_info(encoded, options)
    with Image.open(io.BytesIO(encoded)) as image:
        if image.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
            # Match the teaching workspace's image formats without sacrificing
            # dimensions or silently dropping EXIF orientation. Animation was
            # rejected above rather than flattening a multi-frame source.
            metadata["source_image_sha256"] = hashlib.sha256(encoded).hexdigest()
            metadata["source_image_format"] = image.format
            mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
            metadata["admission_conversion"] = f"EXIF-oriented {mode} PNG; no resizing"
            buffer = io.BytesIO()
            ImageOps.exif_transpose(image).convert(mode).save(buffer, format="PNG")
            encoded = buffer.getvalue()
            width, height = _image_info(encoded, options)
            name = str(PurePosixPath(name).with_suffix(".png"))
    return SourceItem(
        encoded,
        name,
        {
            **base,
            **metadata,
            "image_sha256": hashlib.sha256(encoded).hexdigest(),
            "width": width,
            "height": height,
        },
    )


def _archive(
    path: Path,
    base: dict[str, object],
    options: SourceOptions,
    cancelled: Cancel | None,
    deadline: float,
) -> Iterator[SourceItem]:
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > 10_000:
            raise MediaSourceError("ZIP contains more than 10000 members")
        if sum(member.file_size for member in members) > options.max_expanded_bytes:
            raise MediaSourceError("ZIP exceeds the expanded byte limit")
        images = sorted(
            (
                member
                for member in members
                if not member.is_dir()
                and PurePosixPath(member.filename).suffix.lower() in _IMAGE_SUFFIXES
            ),
            key=lambda member: member.filename,
        )
        if not images:
            raise MediaSourceError("ZIP contains no supported images")
        for ordinal, member in enumerate(images[: options.max_items]):
            _check(cancelled, deadline)
            if member.flag_bits & 1:
                raise MediaSourceError("Password-protected ZIP members are unsupported")
            if member.file_size > options.max_item_bytes:
                raise MediaSourceError("ZIP image exceeds the per-image byte limit")
            with archive.open(member) as handle:
                encoded = handle.read(options.max_item_bytes + 1)
            yield _item(
                encoded,
                PurePosixPath(member.filename).name,
                base,
                options,
                ordinal=ordinal,
                archive_member=member.filename,
            )


def _video(
    path: Path,
    base: dict[str, object],
    options: SourceOptions,
    cancelled: Cancel | None,
    deadline: float,
) -> Iterator[SourceItem]:
    stop = options.end_seconds if options.end_seconds is not None else options.start_seconds + 300
    target = options.start_seconds
    ordinal = 0
    # Decode a file handle, not an FFmpeg URL. Disable subordinate protocols and
    # playlist demuxers so downloaded manifests cannot fetch local or remote data.
    decoder_options = {
        "protocol_whitelist": "",
        "format_whitelist": "mov,matroska,webm,avi,mpeg,mpegts,ogg,flv",
    }
    with path.open("rb") as handle, av.open(handle, mode="r", options=decoder_options) as container:
        if not container.streams.video:
            raise MediaSourceError("Source contains no video stream")
        stream = container.streams.video[0]
        origin = (
            float(stream.start_time * stream.time_base)
            if stream.start_time is not None and stream.time_base is not None
            else 0.0
        )
        previous: float | None = None
        for index, frame in enumerate(container.decode(stream)):
            _check(cancelled, deadline)
            if index >= 100_000:
                raise MediaSourceError(
                    "Video exceeded the decoded-frame limit before the requested clip completed"
                )
            if frame.width * frame.height > options.max_pixels:
                raise MediaSourceError(
                    "Video frame exceeds the pixel limit; import does not silently resize frames"
                )
            if frame.time is None:
                raise MediaSourceError(
                    "Video has no usable presentation timestamps for frame sampling"
                )
            timestamp = float(frame.time)
            elapsed = timestamp - origin
            if previous is not None and elapsed < previous - 1e-6:
                raise MediaSourceError("Video presentation timestamps move backward")
            previous = elapsed
            if elapsed >= stop:
                break
            if elapsed + 1e-9 < target:
                continue
            encoded = io.BytesIO()
            frame.to_image().save(encoded, format="PNG")
            yield _item(
                encoded.getvalue(),
                f"frame-{index:08d}.png",
                base,
                options,
                ordinal=ordinal,
                frame_index=index,
                media_time_seconds=timestamp,
                clip_time_seconds=elapsed,
                timestamp_basis="presentation",
            )
            ordinal += 1
            if ordinal >= options.max_items:
                break
            # Sample the next requested boundary, without duplicating a sparse frame.
            target = (
                options.start_seconds
                + (math.floor((elapsed - options.start_seconds) / options.sample_seconds) + 1)
                * options.sample_seconds
            )
    if ordinal == 0:
        raise MediaSourceError("No video frames fall in the requested clip")


def iter_url_images(
    url: str,
    *,
    kind: SourceKind = "auto",
    options: SourceOptions | None = None,
    cancelled: Cancel | None = None,
    progress: Progress | None = None,
) -> Iterator[SourceItem]:
    """Yield native-resolution image bytes and observer metadata from one public URL.

    ``auto`` accepts direct images, image ZIP files and direct videos; it does not crawl
    dataset landing pages. YouTube resolves one public video with optional yt-dlp.
    Downloads and decoding are bounded; cancellation is checked between HTTP blocks
    (a blocking read is bounded by ``timeout_seconds``) and decoded video frames.
    Media timestamps do not replace the learner's encounter clock. No captions, OCR,
    transcripts, archive sidecars, audio or remote credentials enter this iterator.
    """
    bounds = options or SourceOptions()
    deadline = time.monotonic() + bounds.max_seconds
    if kind not in ("auto", "image", "archive", "video", "youtube"):
        raise MediaSourceError("Unsupported media source kind")
    _, host, _, _ = _url_parts(url)
    youtube = kind == "youtube" or (kind == "auto" and host in _YOUTUBE_HOSTS)
    _check(cancelled, deadline)
    try:
        with tempfile.TemporaryDirectory(prefix="cliste-source-") as directory_name:
            directory = Path(directory_name)
            download_url = (
                _resolve_youtube(url, directory, bounds, cancelled, progress, deadline)
                if youtube
                else url
            )
            path = directory / "source"
            final_url, content_type, digest = _download(
                download_url, path, bounds, cancelled, progress, deadline
            )
            _check(cancelled, deadline)
            selected = "video" if youtube else kind
            if selected == "auto":
                suffix = PurePosixPath(urlsplit(final_url).path).suffix.lower()
                if zipfile.is_zipfile(path):
                    selected = "archive"
                elif content_type.startswith("image/") or suffix in _IMAGE_SUFFIXES:
                    selected = "image"
                elif content_type.startswith("video/") or suffix in _VIDEO_SUFFIXES:
                    selected = "video"
                else:
                    try:
                        with Image.open(path):
                            pass
                        selected = "image"
                    except (OSError, UnidentifiedImageError) as exc:
                        raise MediaSourceError(
                            "URL is not a supported direct image, ZIP or video download; use the dataset's media download link"
                        ) from exc
            base: dict[str, object] = {
                "requested_url": url,
                "resolved_url": final_url,
                "source_sha256": digest,
                "source_kind": "youtube" if youtube else selected,
                "download_bytes": path.stat().st_size,
            }
            if youtube:
                base["youtube_rendition"] = _youtube_selection(bounds)
            if selected == "video":
                base.update(
                    {
                        "start_seconds": bounds.start_seconds,
                        "end_seconds": bounds.end_seconds,
                        "effective_end_seconds": (
                            bounds.end_seconds
                            if bounds.end_seconds is not None
                            else bounds.start_seconds + 300
                        ),
                        "sample_seconds": bounds.sample_seconds,
                        "max_items": bounds.max_items,
                    }
                )
            _progress(progress, "reading", download_bytes=path.stat().st_size, items=0)
            if selected == "archive":
                items = _archive(path, base, bounds, cancelled, deadline)
            elif selected == "video":
                items = _video(path, base, bounds, cancelled, deadline)
            else:
                name = PurePosixPath(urlsplit(final_url).path).name or "image"
                if path.stat().st_size > bounds.max_item_bytes:
                    raise MediaSourceError("Image exceeds the per-image byte limit")
                items = iter([_item(path.read_bytes(), name, base, bounds, ordinal=0)])
            count = 0
            try:
                for item in items:
                    _check(cancelled, deadline)
                    yield item
                    count += 1
                    _progress(progress, "reading", items=count)
            finally:
                close = getattr(items, "close", None)
                if close is not None:
                    close()
            _progress(progress, "complete", items=count)
    except (ImportCancelled, MediaSourceError):
        raise
    except (
        OSError,
        ValueError,
        http.client.HTTPException,
        zipfile.BadZipFile,
        av.error.FFmpegError,
        Image.DecompressionBombError,
    ) as exc:
        raise MediaSourceError(f"Could not import media: {exc}") from exc
