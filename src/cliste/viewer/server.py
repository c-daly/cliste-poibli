"""The viewer: a read-only local web server over Cliste's snapshots and history. It never
writes."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cliste.core import snapshot
from cliste.observer import history
from cliste.observer.log import ObserverLog

STATIC = Path(__file__).parent / "static"
NAME = re.compile(r"(?:[a-z]+|_average)")  # used with fullmatch


def create_app(home: Path) -> FastAPI:
    home = Path(home)
    app = FastAPI(title="cliste viewer")

    def resolve(name: str | None) -> Path:
        available = snapshot.complete_snapshots(home)
        if not available:
            raise HTTPException(404, "no snapshots yet: run `cliste birth` and `cliste live`")
        chosen = name or snapshot.latest_name(home)
        if chosen not in available:
            raise HTTPException(404, f"unknown snapshot {chosen!r}")
        return home / "snapshots" / chosen

    def history_file(name: str) -> Path:
        path = home / "history" / name
        if not path.is_file():
            raise HTTPException(404, f"no {name} in Cliste's history")
        return path

    @app.get("/api/snapshots")
    def snapshots() -> dict:
        return {
            "latest": snapshot.latest_name(home),
            "snapshots": snapshot.complete_snapshots(home),
        }

    @app.get("/api/graph")
    def graph(snapshot: str | None = None) -> dict:  # noqa: A002 (query parameter name)
        path = resolve(snapshot) / "graph.json"
        if not path.is_file():
            raise HTTPException(404, "this snapshot has no graph")
        return json.loads(path.read_text())

    @app.get("/api/atlas")
    def atlas(snapshot: str | None = None) -> FileResponse:  # noqa: A002
        path = resolve(snapshot) / "atlas.png"
        if not path.is_file():
            raise HTTPException(404, "this snapshot has no atlas")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/history")
    def ages() -> dict:
        return {"ages": history.ages(home), "watch": history.read_watch(home)}

    @app.get("/api/keyframe/{age}")
    def keyframe(age: int) -> dict:
        return json.loads(history_file(f"keyframe-{age:08d}.json").read_text())

    @app.get("/api/diff/{age}")
    def diff(age: int) -> dict:
        return json.loads(history_file(f"diff-{age:08d}.json").read_text())

    @app.get("/api/sleep/{age}")
    def sleep_event(age: int) -> dict:
        events = [e for e in ObserverLog(home).events("sleep") if int(e.get("age", -1)) == age]
        if not events:
            raise HTTPException(404, f"no sleep at age {age}")
        return events[-1]

    @app.get("/api/render/{age}/{name}")
    def render(age: int, name: str) -> FileResponse:
        if not NAME.fullmatch(name):
            raise HTTPException(404, "no such render")
        return FileResponse(history_file(f"renders/{age:08d}/{name}.png"), media_type="image/png")

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/life")
    def life() -> FileResponse:
        return FileResponse(STATIC / "life.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
