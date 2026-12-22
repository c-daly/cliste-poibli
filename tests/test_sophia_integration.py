"""Opt-in cross-repository checks with Sophia's real API and Cliste's native state.

Run in an environment containing both projects. Database availability is not part
of this test: CWM metadata uses a test persistence boundary. Vector state, codec,
memory, comparison, teaching, rendering, and restart all use real Cliste code.
The tiny numerical codec is a wiring fixture, not evidence of visual semantics.
"""

import asyncio
import io
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

sophia_app = pytest.importorskip("sophia.api.app", exc_type=ModuleNotFoundError)
from sophia.ingestion.cliste_adapter import ClisteAdapter  # noqa: E402
from sophia.ingestion.media_service import MediaIngestionService  # noqa: E402
from sophia.storage.media_storage import MediaStorageService  # noqa: E402

from cliste.native.integration import PerceptualMemory  # noqa: E402
from cliste.codecs.vision import NativeModel  # noqa: E402
from cliste.codecs.features import FeatureCodec  # noqa: E402
from cliste.native.teaching_workspace import TeachingWorkspace  # noqa: E402
import test_teaching_workspace as teaching_fixtures  # noqa: E402

codec = teaching_fixtures.codec
execution = teaching_fixtures.execution
image_bytes = teaching_fixtures.image_bytes


class MetadataStore:
    """Test the adapter's CWM handoff without claiming a live Neo4j check."""

    def __init__(self):
        self.states = []

    def persist(self, state):
        self.states.append(state.model_copy(deep=True))
        return state.state_id

    def latest_by_source(self, source):
        return next((row for row in reversed(self.states) if row.data["source"] == source), None)


def client_for(memory, metadata):
    app = sophia_app.create_app()
    adapter = ClisteAdapter(memory, source="cliste-integration-test", persistence=metadata)
    asyncio.run(adapter.restore())
    app.state.cliste_adapter = adapter
    # No lifespan entry: external HCG/maintenance startup is outside this check.
    client = TestClient(app, headers={"Authorization": "Bearer cliste-integration-test"})
    return client


def post(client, operation, body):
    result = client.post(f"/cliste/{operation}", json=body)
    assert result.status_code == 200, result.text
    return result.json()


def perceive(client, data, source):
    result = client.post(
        "/cliste/perceive",
        files={"file": ("image.png", data, "image/png")},
        data={"source_id": source},
    )
    assert result.status_code in (200, 201), result.text
    return result.json()["reference"]


def test_sophia_native_remember_recall_compare_teach_restart(tmp_path, codec, monkeypatch):
    exercise_loop(tmp_path, codec, monkeypatch, image_bytes(1), image_bytes(2))


def test_sophia_trained_codec_smoke(tmp_path, monkeypatch):
    config_path = os.environ.get("CLISTE_SOPHIA_SMOKE_CONFIG")
    if not config_path:
        pytest.skip("set CLISTE_SOPHIA_SMOKE_CONFIG for the explicit trained-codec smoke check")
    config = json.loads(Path(config_path).read_text())
    trained = FeatureCodec(
        NativeModel.load(
            config["checkpoint"],
            expected_sha256=config["sha256"],
            device=config.get("device", "cpu"),
        )
    )
    assert len(config["images"]) == 2
    images = []
    for path in config["images"]:
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((160, 160))
            output = io.BytesIO()
            image.save(output, format="PNG")
            images.append(output.getvalue())
    a, b = images
    exercise_loop(tmp_path, trained, monkeypatch, a, b)


def exercise_loop(tmp_path, visual_codec, monkeypatch, a, b):
    monkeypatch.setenv("SOPHIA_API_TOKEN", "cliste-integration-test")
    root = tmp_path / "learner"
    workspace = TeachingWorkspace(root, visual_codec)
    learner = workspace.create_learner("Sophia connected test")["id"]
    memory = PerceptualMemory(workspace, learner)
    metadata = MetadataStore()
    client = client_for(memory, metadata)

    with Image.open(io.BytesIO(a)) as image:
        query = image.copy()
    query.putpixel((0, 0), (255, 0, 255))
    output = io.BytesIO()
    query.save(output, format="PNG")

    # Exercise the existing media route with real file storage and native
    # perception. Only the external HCG node write is replaced for this check.
    service = MediaIngestionService(
        hcg_client=None,
        storage_service=MediaStorageService(storage_root=tmp_path / "media"),
        cliste_image_callback=client.app.state.cliste_adapter.ingest_image,
    )
    monkeypatch.setattr(service, "_create_media_sample_node", lambda **kwargs: "test-media-node")
    monkeypatch.setattr(sophia_app, "_media_ingestion", service)
    uploaded = client.post(
        "/ingest/media",
        files={"file": ("image.png", a, "image/png")},
        data={"media_type": "image"},
    )
    assert uploaded.status_code == 201, uploaded.text
    outcome = uploaded.json()["cliste"]
    assert outcome["status"] == "succeeded", outcome
    incoming_a = outcome["result"]["reference"]
    incoming_b = perceive(client, b, "camera:b")
    incoming_query = perceive(client, output.getvalue(), "camera:later")
    assert workspace.learner(learner)["episodes"] == 0
    remembered_a = post(client, "remember", {"reference": incoming_a})["reference"]
    remembered_b = post(client, "remember", {"reference": incoming_b})["reference"]
    assert workspace.learner(learner)["episodes"] == 2

    current = client.get("/cliste/state").json()["working"]["current"]
    baseline = post(client, "associate", {"reference": incoming_query})
    assert baseline["matches"][0]["reference"] == remembered_a
    assert client.get("/cliste/state").json()["working"]["current"] == current
    comparison = post(client, "compare", {"left": incoming_query, "right": remembered_a})
    assert comparison["working"]["comparison"] is not None
    taught = post(client, "teach", {"source": incoming_a, "target": remembered_b})
    lesson_id = taught["lessons"][0]["lesson_id"]
    after = post(client, "associate", {"reference": incoming_query})
    assert after["matches"][0]["reference"] == remembered_b

    # Reopen the persistent native state and restore only metadata through CWM.
    reopened_workspace = TeachingWorkspace(root, visual_codec)
    reopened = PerceptualMemory(reopened_workspace, learner)
    restarted = client_for(reopened, metadata)
    assert restarted.get("/cliste/state").json()["working"]["current"] == current
    resumed = post(restarted, "associate", {"reference": incoming_query})
    assert resumed["matches"] == after["matches"]
    post(restarted, "revoke", {"lesson_id": lesson_id})
    revoked = post(restarted, "associate", {"reference": incoming_query})
    assert revoked["matches"][0]["reference"] == remembered_a

    # Remove only submitted originals for the remembered images. Readback and
    # comparison must still work from packed memory; the new query stays available.
    with sqlite3.connect(reopened_workspace.path) as db:
        for ref in (incoming_a, incoming_b):
            db.execute(
                "DELETE FROM blobs WHERE id=(SELECT blob FROM cards WHERE id=?)",
                (ref["card_id"],),
            )
    for reference, original in ((remembered_a, a), (remembered_b, b)):
        exported = restarted.post("/cliste/content", json={"reference": reference})
        assert exported.status_code == 200, exported.text
        with np.load(io.BytesIO(exported.content), allow_pickle=False) as vectors:
            assert vectors["raw"].shape[-1] == visual_codec.dim
            assert np.iscomplexobj(vectors["raw"])
        rendered = restarted.post("/cliste/render", json={"reference": reference})
        assert rendered.status_code == 200, rendered.text
        with Image.open(io.BytesIO(rendered.content)) as image:
            with Image.open(io.BytesIO(original)) as submitted:
                assert image.size == submitted.size
    post(restarted, "compare", {"left": remembered_a, "right": remembered_b})
    assert reopened_workspace.learner(learner)["episodes"] == 2
    client.close()
    restarted.close()
