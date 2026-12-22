"""Durable, cancellable source intake; learning requires an explicit second action."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from cliste.native import media_sources
from cliste.native.teaching_workspace import MAX_IMAGE_BYTES, MAX_PIXELS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TeachingImports:
    """One worker and one indexed receipt; imported cards belong to the workspace."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.path = Path(workspace.root) / "source-imports.json"
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._active: str | None = None
        self._last_save = 0.0
        self._jobs: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            state = json.loads(self.path.read_text())
            if state.get("schema") != 1 or not isinstance(state.get("jobs"), dict):
                raise ValueError("unsupported source import receipt")
            self._jobs = state["jobs"]
            changed = False
            for identifier, job in self._jobs.items():
                if not isinstance(job, dict) or job.get("id") != identifier:
                    raise ValueError("invalid source import job")
                if job["status"] == "running":
                    self._finish(job, "interrupted", "Worker stopped before completion.")
                    changed = True
            if changed:
                self._save()

    def _save(self):
        """Called under the state lock; temporary files contain only the small index."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, prefix=".imports-", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump({"schema": 1, "jobs": self._jobs}, output, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
            self._last_save = time.monotonic()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def list(self):
        with self._lock:
            available = dict(media_sources.capabilities())
            available["youtube_available"] = available.get("youtube", False)
            return dict(jobs=deepcopy(list(reversed(self._jobs.values()))), capabilities=available)

    def _job(self, identifier):
        if not isinstance(identifier, str) or identifier not in self._jobs:
            raise KeyError("unknown source import")
        return self._jobs[identifier]

    def get(self, identifier):
        with self._lock:
            return deepcopy(self._job(identifier))

    @staticmethod
    def _parameters(body):
        if not isinstance(body, dict):
            raise ValueError("source import requires an object")
        url = body.get("url")
        if not isinstance(url, str) or not url.strip() or len(url) > 8192:
            raise ValueError("provide a source URL")
        parsed = urlsplit(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("source URL must use HTTP or HTTPS")
        kind = body.get("kind", "auto")
        if not isinstance(kind, str) or kind not in {
            "auto",
            "image",
            "archive",
            "video",
            "youtube",
        }:
            raise ValueError("unknown source kind")
        count = body.get("max_items", 24)
        if type(count) is not int or not 1 <= count <= 128:
            raise ValueError("max_items must be an integer from 1 to 128")
        times = {}
        for name, default in (("start_seconds", 0), ("end_seconds", 10), ("every_seconds", 1)):
            value = body.get(name, default)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
            times[name] = float(value)
        if times["end_seconds"] <= times["start_seconds"] or times["every_seconds"] <= 0:
            raise ValueError("end must follow start and the sampling interval must be positive")
        # Apply the source module's bounded duration/resource policy before launching.
        media_sources.SourceOptions(
            max_items=count,
            max_item_bytes=MAX_IMAGE_BYTES,
            max_pixels=MAX_PIXELS,
            start_seconds=times["start_seconds"],
            end_seconds=times["end_seconds"],
            sample_seconds=times["every_seconds"],
        )
        return dict(url=url.strip(), kind=kind, max_items=count, **times)

    def _idle(self):
        if self._active is not None:
            raise ValueError("another source import or remember operation is still running")

    def start(self, body):
        parameters = self._parameters(body)
        with self._lock:
            self._idle()
            identifier = uuid4().hex
            job = dict(
                id=identifier,
                parameters=parameters,
                created=_now(),
                updated=_now(),
                status="pending",
                stage="importing",
                imported=0,
                unique_cards=0,
                cards=[],
                error=None,
                import_status="pending",
                import_error=None,
                remembered=0,
                remembered_by={},
                remembered_cards={},
                attempts=[],
            )
            self._jobs[identifier] = job
            return self._launch(job, "importing")

    def remember(self, identifier, learner_id):
        if not isinstance(learner_id, str) or not learner_id.strip() or len(learner_id) > 128:
            raise ValueError("provide a learner identifier")
        with self._lock:
            self._idle()
            job = self._job(identifier)
            if not job["cards"]:
                raise ValueError("this source has no imported images to remember")
            job["learner_id"] = learner_id
            job["remembered"] = job["remembered_by"].get(learner_id, 0)
            return self._launch(job, "remembering")

    def _launch(self, job, stage):
        job.update(
            status="running", stage=stage, error=None, cancel_requested=False, updated=_now()
        )
        job["progress"] = {}
        job["attempts"].append(dict(stage=stage, learner_id=job.get("learner_id"), started=_now()))
        if stage == "importing":
            job["import_status"] = "running"
        self._cancel = threading.Event()
        self._active = job["id"]
        try:
            self._save()
            result = deepcopy(job)
            self._thread = threading.Thread(
                target=self._run, args=(job["id"], stage, self._cancel), daemon=True
            )
            self._thread.start()
        except (OSError, RuntimeError) as exc:
            # A launch failure has no worker to clear the active slot. Keep the
            # failed attempt visible and let a later request retry after recovery.
            self._active = None
            self._thread = None
            detail = f"Source operation could not start: {exc}"[:1000]
            self._finish(job, "failed", detail)
            try:
                self._save()
            except OSError as receipt_exc:
                job["receipt_error"] = f"Import receipt could not be saved: {receipt_exc}"[:1000]
            raise ValueError(detail) from exc
        return result

    def cancel(self, identifier):
        with self._lock:
            job = self._job(identifier)
            if self._active == identifier and job["status"] == "running":
                self._cancel.set()
                job.update(cancel_requested=True, updated=_now())
                self._save()
            return deepcopy(job)

    def _progress(self, identifier, progress):
        with self._lock:
            self._jobs[identifier].update(progress=deepcopy(progress), updated=_now())
            if time.monotonic() - self._last_save >= 1.0:
                self._save()

    def _import(self, identifier, cancelled):
        parameters = self.get(identifier)["parameters"]
        options = media_sources.SourceOptions(
            max_items=parameters["max_items"],
            max_item_bytes=MAX_IMAGE_BYTES,
            max_pixels=MAX_PIXELS,
            start_seconds=parameters["start_seconds"],
            end_seconds=parameters["end_seconds"],
            sample_seconds=parameters["every_seconds"],
        )
        for item in media_sources.iter_url_images(
            parameters["url"],
            kind=parameters["kind"],
            options=options,
            cancelled=cancelled.is_set,
            progress=lambda value: self._progress(identifier, value),
        ):
            if cancelled.is_set():
                break
            card = self.workspace.add_card(
                item.image_bytes,
                (item.filename or "Imported image")[:160],
                annotation=item.provenance,
            )
            with self._lock:
                job = self._jobs[identifier]
                job["cards"].append(dict(card, provenance=deepcopy(item.provenance)))
                job["imported"] = len(job["cards"])
                job["unique_cards"] = len({row["id"] for row in job["cards"]})
                job["updated"] = _now()
                self._save()

    def _remember(self, identifier, cancelled):
        job = self.get(identifier)
        learner = job["learner_id"]
        done = set(job["remembered_cards"].get(learner, []))
        for card in job["cards"]:
            if cancelled.is_set():
                break
            if card["id"] in done:
                continue
            self.workspace.remember(learner, card["id"])
            done.add(card["id"])
            with self._lock:
                current = self._jobs[identifier]
                current["remembered_cards"][learner] = sorted(done)
                current["remembered_by"][learner] = len(done)
                current.update(remembered=len(done), updated=_now())
                self._save()

    @staticmethod
    def _finish(job, status, error):
        job.update(status=status, error=error, updated=_now())
        if job["stage"] == "importing":
            job.update(import_status=status, import_error=error)
        if job.get("attempts"):
            job["attempts"][-1].update(status=status, ended=_now(), error=error)

    def _run(self, identifier, stage, cancelled):
        error = None
        status = "completed"
        try:
            if stage == "importing":
                self._import(identifier, cancelled)
            else:
                self._remember(identifier, cancelled)
        except media_sources.ImportCancelled as exc:
            status, error = "cancelled", str(exc)[:1000]
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"[:1000]
        if cancelled.is_set():
            status = "cancelled"
        with self._lock:
            job = self._jobs[identifier]
            self._finish(job, status, error)
            self._active = None
            try:
                self._save()
            except OSError as exc:
                detail = f"Import receipt could not be saved: {exc}"[:1000]
                self._finish(job, "failed", detail)
                job["receipt_error"] = detail
