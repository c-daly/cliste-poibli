"""Nonblocking process coordination without creating files in a perceptual home."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def home_lock(home: Path | str, *, read_only: bool = False) -> Iterator[None]:
    fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
    try:
        operation = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                "this life is busy in another command; try again after it stops"
            ) from exc
        yield
    finally:
        os.close(fd)
