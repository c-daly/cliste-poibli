"""The observer's log: what the experimenter records about Cliste's life, outside Cliste's mind.
Append-only JSON lines in <home>/observer/log.jsonl. Cliste never reads it."""

from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path


class ObserverLog:
    def __init__(self, home: Path | str) -> None:
        self.path = Path(home) / "observer" / "log.jsonl"

    def append(self, kind: str, **fields: object) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {"kind": kind, "at": datetime.now(timezone.utc).isoformat(), **fields}
        torn = self._torn_tail()
        with open(self.path, "a", encoding="utf-8") as handle:
            if torn:
                handle.write("\n")
            handle.write(json.dumps(event) + "\n")
        return event

    def _torn_tail(self) -> bool:
        """True when the file does not end with a newline: a crash cut the last event short."""
        if not self.path.is_file() or self.path.stat().st_size == 0:
            return False
        with open(self.path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            return not handle.read(1).endswith(b"\n")

    def events(self, kind: str | None = None) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:  # a line torn by a crash; later appends start afresh
                continue
            if kind is None or event["kind"] == kind:
                out.append(event)
        return out

    def moments(self) -> list[dict]:
        return self.events("moment")

    def sources_by_row(self) -> dict[int, dict]:
        """Episode row -> its moment event; a row lived again after a crash takes the later one."""
        return {int(e["row"]): e for e in self.moments()}


def record_saved(home: Path, name: str, kind: str, **fields: object) -> None:
    """A log failure cannot undo a snapshot that has already been published."""
    try:
        ObserverLog(home).append(kind, snapshot=name, **fields)
    except OSError as exc:
        warnings.warn(
            f"snapshot {name} was saved, but the observer log could not be written: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
