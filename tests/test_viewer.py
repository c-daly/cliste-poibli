import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cliste.viewer.derived_graph import build
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.life.media import read_annotations as descriptions, annotated_images as list_photos
from cliste.life.runner import Life
from cliste.viewer.server import create_app


@pytest.fixture
def home(tmp_path):
    photos = tmp_path / "f"
    photos.mkdir()
    rng = np.random.default_rng(0)
    for k in range(24):
        value = 220 if k % 2 else 30
        img = np.clip(value + rng.normal(0, 4, (40, 48, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(photos / f"p{k:03d}.png")
        (photos / f"p{k:03d}.txt").write_text("white snow\n" if k % 2 else "dark night\n")
    home = tmp_path / "home"
    life = Life(
        Mind.born(Givens(seed=2, sleep_first=8, sleep_gap_max=8, grid=4)),
        home,
        renders=2,
        graph_builder=build,
    )
    found, _ = list_photos(photos)
    for p in found:
        life.photo(p.image, descriptions(p))
    life.end()
    return home


def listing(path):
    return sorted((p.relative_to(path).as_posix(), p.stat().st_mtime_ns) for p in path.rglob("*"))


def test_snapshots_graph_and_atlas(home):
    client = TestClient(create_app(home))
    info = client.get("/api/snapshots").json()
    assert info["latest"] in info["snapshots"]
    graph = client.get("/api/graph").json()
    assert {"nodes", "edges", "note", "tile", "columns"} <= set(graph)
    r = client.get("/api/atlas")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_history_keyframes_diffs_and_renders(home):
    client = TestClient(create_app(home))
    info = client.get("/api/history").json()
    assert info["ages"] == [8, 16, 24] and info["watch"] == []
    kf = client.get("/api/keyframe/16").json()
    assert {"totals", "units", "groups", "rendered", "fidelity"} <= set(kf)
    assert client.get("/api/diff/16").json()["since"] == 8
    assert client.get("/api/diff/8").status_code == 404
    r = client.get("/api/render/16/_average")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    for bad in (
        "/api/render/16/..%2Fx",
        "/api/render/16/A",
        "/api/render/16/_average%0A",
        "/api/keyframe/99",
    ):
        assert client.get(bad).status_code == 404


def test_unknown_or_traversing_snapshot_names_are_404(home):
    client = TestClient(create_app(home))
    for name in ("../../etc", "nope", ".tmp-x"):
        assert client.get("/api/graph", params={"snapshot": name}).status_code == 404


def test_no_snapshots_yet_is_a_404_with_a_message(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/snapshots").json() == {"latest": None, "snapshots": []}
    r = client.get("/api/graph")
    assert r.status_code == 404 and "no snapshots" in r.json()["detail"]
    assert client.get("/api/history").json()["ages"] == []


def test_the_viewer_never_writes(home):
    before = listing(home)
    client = TestClient(create_app(home))
    for url in (
        "/api/snapshots",
        "/api/graph",
        "/api/atlas",
        "/api/history",
        "/api/keyframe/16",
        "/api/render/16/_average",
        "/",
        "/life",
    ):
        client.get(url)
    assert client.post("/api/graph").status_code == 405
    assert client.delete("/api/snapshots").status_code == 405
    assert listing(home) == before


def test_pages_are_served(home):
    client = TestClient(create_app(home))
    assert "cliste" in client.get("/").text and "life.js" in client.get("/life").text
    for script in ("graph.js", "filters.js"):  # the page imports its filter logic from here
        assert client.get(f"/static/{script}").status_code == 200


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_the_graph_page_filter_logic_passes_its_node_tests():
    root = Path(__file__).parent
    done = subprocess.run(
        ["node", "--test", str(root / "viewer" / "filters.test.mjs")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_sleep_endpoint_returns_that_sleeps_event(tmp_path):
    from cliste.core import snapshot
    from cliste.observer.log import ObserverLog

    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    life = Life(snapshot.load(home), home)
    life.read("thedogandthecat" * 4, "book.txt")
    age = ObserverLog(home).events("sleep")[0]["age"]
    client = TestClient(create_app(home))
    r = client.get(f"/api/sleep/{age}")
    assert r.status_code == 200 and "replay" in r.json()
    assert client.get("/api/sleep/999999").status_code == 404
