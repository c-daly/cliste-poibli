"""Durable file writes and atomic snapshot publication, independent of mind format."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import warnings
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import torch

# Recognize a packed visual home without loading a model or its checkpoint reader.
VISUAL_MARKER = "native-life.json"
VISUAL_SNAPSHOT_KIND = "cliste-native-life-snapshot"
LATEST = "LATEST"
SNAPSHOT_NAME = re.compile(r"\d{8}T\d{12}Z-\d{6,}")


def snapshot_names(
    snapshots: Path,
    required: Sequence[str],
    *,
    name_pattern: re.Pattern[str] | None = None,
    reject_symlinks: bool = False,
) -> list[str]:
    """Discover complete visible snapshot directories; validation is the reader's job."""
    if not snapshots.is_dir():
        return []
    return sorted(
        path.name
        for path in snapshots.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and (name_pattern is None or name_pattern.fullmatch(path.name))
        and (not reject_symlinks or not path.is_symlink())
        and all((path / filename).is_file() for filename in required)
    )


def next_snapshot_name(names: Sequence[str], now: datetime) -> tuple[str, int]:
    """Advance the saved sequence number, including any complete orphan directory."""
    number = max((int(name.rsplit("-", 1)[1]) for name in names), default=0) + 1
    return f"{now:%Y%m%dT%H%M%S%f}Z-{number:06d}", number


def snapshot_order(
    names: Sequence[str], preferred: str | None, *, upper: str | None = None
) -> list[str]:
    """Prefer the current pointer, then search newest-first under the reader's bound.

    The format reader decides when the pointer supplies an upper bound. This
    preserves the different recovery policies for older checkpoint formats.
    """
    order = [preferred] if preferred is not None and preferred in names else []
    order.extend(
        name for name in reversed(names) if name != preferred and (upper is None or name < upper)
    )
    return order


def prune_snapshots(
    snapshots: Path,
    names: Sequence[str],
    keep: int,
    *,
    preserve: str | None = None,
    warning: Callable[[str, OSError], str],
) -> None:
    """Prune complete snapshots after publication, without invalidating a saved result."""
    for old in names[:-keep]:
        if old == preserve:
            continue
        try:
            shutil.rmtree(snapshots / old)
        except OSError as exc:
            warnings.warn(warning(old, exc), UserWarning)


def fsync_file(path: Path, data: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_torch(path: Path, obj: object) -> None:
    """Stream directly to disk rather than retaining a second serialized copy."""
    with path.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())


def digest(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(path: Path | str, value: object, *, replace: bool = True) -> str:
    path = Path(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        checksum = digest(temporary)
        if replace:
            os.replace(temporary, path)
        else:
            # Publish a completed recording only if the name is still unused.
            os.link(temporary, path)
        fsync_dir(path.parent)
        return checksum
    finally:
        temporary.unlink(missing_ok=True)


def publish_snapshot(
    snapshots: Path,
    temporary: Path,
    name: str,
    *,
    write_file: Callable[[Path, bytes], None] = fsync_file,
    sync_dir: Callable[[Path], None] = fsync_dir,
) -> Path:
    """Publish a complete directory, then its pointer; never prune on write failure.

    Before pointer replacement, a failure leaves the previous pointer authoritative. The
    complete renamed directory may remain recoverable; an unfinished pointer file is removed.
    A final directory-fsync failure reports that replacement already happened. Callers retain
    ownership of cleanup for their temporary snapshot directory.
    """
    sync_dir(temporary)
    final = snapshots / name
    os.rename(temporary, final)
    sync_dir(snapshots)
    pointer = snapshots / f"{LATEST}.tmp"
    try:
        write_file(pointer, name.encode())
        os.replace(pointer, snapshots / LATEST)
        try:
            sync_dir(snapshots)
        except OSError as exc:
            raise OSError(f"snapshot {final} published, but directory fsync failed: {exc}") from exc
    finally:
        pointer.unlink(missing_ok=True)
    return final
