"""Source jobs retain partial work without silently teaching an existing learner."""

from copy import deepcopy
import json
import threading

import pytest

from cliste.life import media_sources
from cliste.life import teaching_imports
from cliste.life.teaching_imports import TeachingImports


class Workspace:
    def __init__(self, root):
        self.root = root
        self.cards = {}
        self.learners = {}
        self.remember_calls = []
        self.fail_card = None
        self.remember_hook = None

    def add_card(self, data, label, annotation=None):
        identifier = data.decode()
        self.cards.setdefault(identifier, dict(id=identifier, label=label, annotation=annotation))
        return dict(id=identifier, label=self.cards[identifier]["label"], url=f"/{identifier}.png")

    def remember(self, learner, card):
        if self.remember_hook:
            self.remember_hook(card)
        if card == self.fail_card:
            raise RuntimeError("encoding failed")
        self.remember_calls.append((learner, card))
        self.learners.setdefault(learner, set()).add(card)
        return {"id": learner, "episodes": len(self.learners[learner])}


def item(identifier):
    return media_sources.SourceItem(identifier.encode(), f"{identifier}.png", {"frame": identifier})


def finished(manager, identifier):
    manager._thread.join(timeout=5)
    assert not manager._thread.is_alive()
    return manager.get(identifier)


@pytest.fixture
def intake(tmp_path, monkeypatch):
    monkeypatch.setattr(
        media_sources,
        "capabilities",
        lambda: dict(image=True, archive=True, video=True, youtube=False),
    )
    workspace = Workspace(tmp_path)
    return workspace, TeachingImports(workspace)


def test_import_is_asynchronous_and_never_teaches(intake, monkeypatch):
    workspace, manager = intake
    entered, release = threading.Event(), threading.Event()

    def images(url, *, kind, options, cancelled, progress):
        assert url == "https://example.org/data.zip" and kind == "archive"
        assert options.max_items == 24 and options.sample_seconds == 1
        assert options.max_item_bytes == 8 * 1024**2 and options.max_pixels == 4 * 1024**2
        progress({"phase": "downloading", "download_bytes": 123})
        entered.set()
        assert release.wait(3)
        yield item("first")
        yield item("second")

    monkeypatch.setattr(media_sources, "iter_url_images", images)
    started = manager.start({"url": "https://example.org/data.zip", "kind": "archive"})
    assert started["status"] == "running" and entered.wait(3)
    assert manager.get(started["id"])["progress"]["download_bytes"] == 123
    with pytest.raises(ValueError, match="still running"):
        manager.start({"url": "https://example.org/other.png"})
    release.set()
    job = finished(manager, started["id"])
    assert job["status"] == "completed" and job["imported"] == 2
    assert workspace.learners == {} and workspace.remember_calls == []
    assert workspace.cards["first"]["annotation"] == {"frame": "first"}
    assert job["cards"][1]["provenance"] == {"frame": "second"}
    assert len(list(workspace.root.iterdir())) == 1
    restored = TeachingImports(workspace)
    assert restored.get(job["id"]) == job
    assert restored.list()["capabilities"]["youtube_available"] is False
    detached = restored.get(job["id"])
    detached["cards"].clear()
    assert len(restored.get(job["id"])["cards"]) == 2


def test_cancel_keeps_partial_cards_and_releases_worker(intake, monkeypatch):
    workspace, manager = intake
    entered, release = threading.Event(), threading.Event()

    def images(*args, cancelled, **kwargs):
        yield item("first")
        entered.set()
        assert release.wait(3)
        assert cancelled()
        raise media_sources.ImportCancelled("Canceled by caller")

    monkeypatch.setattr(media_sources, "iter_url_images", images)
    identifier = manager.start({"url": "https://example.org/video.mp4"})["id"]
    assert entered.wait(3)
    response = manager.cancel(identifier)
    assert response["cancel_requested"] and response["imported"] == 1
    release.set()
    job = finished(manager, identifier)
    assert job["status"] == job["import_status"] == "cancelled"
    assert [row["id"] for row in job["cards"]] == ["first"]
    assert workspace.learners == {}
    manager.remember(identifier, "student")
    job = finished(manager, identifier)
    assert job["status"] == "completed" and job["import_status"] == "cancelled"
    assert job["remembered_by"] == {"student": 1}


def test_failure_remember_resume_and_duplicate_cards(intake, monkeypatch):
    workspace, manager = intake

    def images(*args, **kwargs):
        yield item("first")
        yield item("first")
        yield item("second")
        raise RuntimeError("download broke")

    monkeypatch.setattr(media_sources, "iter_url_images", images)
    identifier = manager.start({"url": "https://example.org/data.zip"})["id"]
    job = finished(manager, identifier)
    assert job["status"] == "failed" and "download broke" in job["error"]
    assert job["imported"] == 3 and job["unique_cards"] == 2
    workspace.fail_card = "second"
    manager.remember(identifier, "student")
    job = finished(manager, identifier)
    assert job["status"] == "failed" and job["remembered"] == 1
    assert job["remembered_by"] == {"student": 1}
    assert "download broke" in job["import_error"]
    workspace.fail_card = None
    manager = TeachingImports(workspace)
    manager.remember(identifier, "student")
    job = finished(manager, identifier)
    assert job["status"] == "completed" and job["remembered"] == 2
    assert workspace.remember_calls == [("student", "first"), ("student", "second")]
    manager.remember(identifier, "student")
    finished(manager, identifier)
    assert len(workspace.remember_calls) == 2
    manager.remember(identifier, "other")
    job = finished(manager, identifier)
    assert job["remembered_by"] == {"student": 2, "other": 2}
    assert len(job["attempts"]) == 5


def test_cancel_remember_records_successful_commit_before_stopping(intake, monkeypatch):
    workspace, manager = intake
    monkeypatch.setattr(
        media_sources, "iter_url_images", lambda *a, **kw: iter([item("a"), item("b")])
    )
    identifier = manager.start({"url": "https://example.org/data.zip"})["id"]
    finished(manager, identifier)
    entered, release = threading.Event(), threading.Event()

    def hook(card):
        entered.set()
        assert release.wait(3)

    workspace.remember_hook = hook
    assert manager.remember(identifier, "student")["status"] == "running"
    assert entered.wait(3)
    manager.cancel(identifier)
    release.set()
    job = finished(manager, identifier)
    assert job["status"] == "cancelled" and job["remembered_by"] == {"student": 1}
    workspace.remember_hook = None
    manager.remember(identifier, "student")
    finished(manager, identifier)
    assert workspace.remember_calls == [("student", "a"), ("student", "b")]


@pytest.mark.parametrize("stage", ["importing", "remembering"])
def test_restart_marks_unfinished_attempt_interrupted_without_losing_partial_state(
    intake, monkeypatch, stage
):
    workspace, manager = intake
    monkeypatch.setattr(media_sources, "iter_url_images", lambda *a, **kw: iter([item("a")]))
    identifier = manager.start({"url": "https://example.org/a.png"})["id"]
    original = finished(manager, identifier)
    state = json.loads(manager.path.read_text())
    job = state["jobs"][identifier]
    job.update(status="running", stage=stage)
    job["attempts"].append({"stage": stage, "started": "earlier"})
    if stage == "remembering":
        job.update(learner_id="student", remembered=1, remembered_by={"student": 1})
        job["remembered_cards"] = {"student": ["a"]}
    manager.path.write_text(json.dumps(state))
    recovered = TeachingImports(workspace).get(identifier)
    assert recovered["status"] == "interrupted"
    assert recovered["cards"] == original["cards"]
    assert recovered["attempts"][-1]["status"] == "interrupted"
    if stage == "remembering":
        assert recovered["remembered_by"] == {"student": 1}
        assert recovered["import_status"] == "completed"


@pytest.mark.parametrize(
    "body",
    [
        None,
        {},
        {"url": "file:///tmp/data"},
        {"url": "https://example.org", "kind": []},
        {"url": "https://example.org", "max_items": True},
        {"url": "https://example.org", "max_items": 129},
        {"url": "https://example.org", "start_seconds": float("nan")},
        {"url": "https://example.org", "end_seconds": 0},
        {"url": "https://example.org", "end_seconds": 301},
        {"url": "https://example.org", "every_seconds": 0},
    ],
)
def test_invalid_request_does_not_create_job(intake, body):
    _, manager = intake
    before = deepcopy(manager.list())
    with pytest.raises(ValueError):
        manager.start(body)
    assert manager.list() == before
    assert not manager.path.exists()


def test_progress_stays_live_without_writing_receipt_for_every_download_block(intake, monkeypatch):
    _, manager = intake
    clock = [10.0]
    monkeypatch.setattr(teaching_imports.time, "monotonic", lambda: clock[0])
    writes = []
    original = manager._save

    def save():
        writes.append(clock[0])
        original()

    def images(*args, progress, **kwargs):
        for count in range(1000):
            progress({"download_bytes": count * 65536})
        assert len(writes) == 1  # Initial running receipt; callbacks update memory only.
        assert manager.list()["jobs"][0]["progress"]["download_bytes"] == 999 * 65536
        clock[0] += 1.1
        progress({"download_bytes": 1000 * 65536})
        assert len(writes) == 2
        yield item("first")

    monkeypatch.setattr(manager, "_save", save)
    monkeypatch.setattr(media_sources, "iter_url_images", images)
    identifier = manager.start({"url": "https://example.org/video.mp4"})["id"]
    assert finished(manager, identifier)["status"] == "completed"
    assert len(writes) == 4  # Launch, throttled progress, card commit and completion.


def test_failed_terminal_receipt_is_visible_and_worker_is_released(intake, monkeypatch):
    _, manager = intake
    original = manager._save

    def save():
        if any(job["status"] == "completed" for job in manager._jobs.values()):
            raise OSError("disk full")
        original()

    monkeypatch.setattr(manager, "_save", save)
    monkeypatch.setattr(media_sources, "iter_url_images", lambda *a, **kw: iter([item("a")]))
    identifier = manager.start({"url": "https://example.org/a.png"})["id"]
    job = finished(manager, identifier)
    assert job["status"] == "failed" and "disk full" in job["receipt_error"]
    assert job["imported"] == 1 and manager._active is None
    durable = json.loads(manager.path.read_text())["jobs"][identifier]
    assert durable["status"] == "running" and durable["imported"] == 1


@pytest.mark.parametrize("failure", ["receipt", "thread"])
def test_failed_launch_releases_worker_slot_and_allows_retry(intake, monkeypatch, failure):
    _, manager = intake
    original_save = manager._save
    original_start = threading.Thread.start

    def fail_save():
        raise OSError("disk full")

    def fail_start(thread):
        raise RuntimeError("cannot start new thread")

    if failure == "receipt":
        monkeypatch.setattr(manager, "_save", fail_save)
    else:
        monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(ValueError, match="could not start"):
        manager.start({"url": "https://example.org/a.png"})
    failed = manager.list()["jobs"][0]
    assert failed["status"] == failed["import_status"] == "failed"
    assert manager._active is None and manager._thread is None
    assert failed["attempts"][-1]["status"] == "failed"
    if failure == "receipt":
        assert "disk full" in failed["receipt_error"]
    else:
        assert json.loads(manager.path.read_text())["jobs"][failed["id"]]["status"] == "failed"

    monkeypatch.setattr(manager, "_save", original_save)
    monkeypatch.setattr(threading.Thread, "start", original_start)
    monkeypatch.setattr(media_sources, "iter_url_images", lambda *a, **kw: iter([item("a")]))
    identifier = manager.start({"url": "https://example.org/a.png"})["id"]
    assert finished(manager, identifier)["status"] == "completed"
