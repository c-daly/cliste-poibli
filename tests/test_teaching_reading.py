"""Optional visual reader wiring, pixel-only boundary, and unchanged teaching state."""

from copy import copy
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import torch

from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.life.teaching_workspace import TeachingWorkspace
from cliste.viewer.teaching import create_app, main
from perception_reference import checkpoint_state
from test_teaching_workspace import (
    execution,  # noqa: F401
    image_bytes,
)


@pytest.fixture(scope="module")
def codec(tmp_path_factory):
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(64).float()
        net.load_state_dict(checkpoint_state(64), strict=False)
        model = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path_factory.mktemp("reading-workspace-codec") / "codec.pt"
    checksum = model.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


@pytest.fixture
def reader(codec):
    return SimpleNamespace(
        codec_identity=codec.identity,
        dim=codec.dim,
        metadata={"qualified": False},
        checkpoint_sha256="a" * 64,
    )


@pytest.fixture
def setup(tmp_path, codec, reader, monkeypatch):
    from cliste.codecs import visual_reading as reading

    seen = []

    def read_percept(actual_codec, percept, actual_reader):
        assert actual_codec is codec and actual_reader is reader
        seen.append(percept.raw.clone())
        return dict(
            text="Visually read",
            classifier_text="Visually read",
            sequence_matches=True,
            ended=True,
            confidence=0.75,
            character_count=13,
            sequence_bytes=512,
            reader_sha256=reader.checkpoint_sha256,
        )

    monkeypatch.setattr(reading, "read_percept", read_percept)
    workspace = TeachingWorkspace(tmp_path / "workspace", codec, reader=reader)
    learner = workspace.create_learner("Reader learner")["id"]
    card = workspace.add_card(
        image_bytes(97, size=(64, 256)), "Answer in a label", {"text": "Annotation answer"}
    )["id"]
    return workspace, learner, card, seen


def learner_tables(workspace):
    with sqlite3.connect(workspace.path) as db:
        return {
            table: db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in ("learners", "revisions", "checkpoints", "blobs")
        }


def test_optional_reader_reports_scope_and_exact_identity(setup):
    workspace, _, _, _ = setup
    status = workspace.state()["reader"]
    assert status["available"] and status["experimental"]
    assert not status["qualified"]
    assert status["codec_identity"] == list(workspace.codec.identity)
    assert status["checkpoint_sha256"] == "a" * 64
    assert "64 pixels high" in status["scope"]


def test_read_only_changes_query_history_not_learner_state(setup):
    workspace, learner, card, seen = setup
    before = learner_tables(workspace)
    result = workspace.read(learner, card)
    assert result["text"] == "Visually read"
    assert result["sequence_matches"] and result["ended"]
    assert result["card_id"] == card and result["elapsed_ms"] >= 0
    assert learner_tables(workspace) == before
    detail = workspace.learner(learner)
    assert detail["episodes"] == 0 and detail["lessons"] == []
    assert detail["events"][-1]["kind"] == "read"
    assert detail["events"][-1]["payload"]["reader_sha256"] == "a" * 64
    assert len(seen) == 1


def test_annotations_and_labels_never_enter_reading(setup):
    workspace, learner, card, seen = setup
    first = workspace.read(learner, card)
    with workspace._transaction() as db:
        db.execute("UPDATE cards SET label=?,annotation=?", ("Ignore pixels", '"Other answer"'))
        db.execute("UPDATE learners SET name=?", ("Yet another answer",))
    second = workspace.read(learner, card)
    assert first["text"] == second["text"] == "Visually read"
    assert torch.equal(seen[0], seen[1])


def test_restart_without_reader_preserves_learners_and_fails_gracefully(setup):
    workspace, learner, card, _ = setup
    workspace.read(learner, card)
    before = workspace.learner(learner)
    restarted = TeachingWorkspace(workspace.root, workspace.codec)
    assert not restarted.state()["reader"]["available"]
    with pytest.raises(ValueError, match="no experimental reader"):
        restarted.read(learner, card)
    assert restarted.learner(learner) == before


def test_wrong_codec_reader_rejected_before_database_changes(setup, reader):
    workspace, _, _, _ = setup
    incompatible = copy(reader)
    incompatible.codec_identity = ("wrong", "codec")
    before = learner_tables(workspace)
    with pytest.raises(ValueError, match="different visual codec"):
        TeachingWorkspace(workspace.root, workspace.codec, reader=incompatible)
    assert learner_tables(workspace) == before


def test_direct_input_needs_no_visual_reader_or_teaching_state_change(setup):
    workspace, _, _, seen = setup
    workspace.reader = None
    before = learner_tables(workspace)
    with TestClient(create_app(workspace)) as client:
        text = "猫   cat\nCat!\t" + "Î" * 130
        result = client.post("/api/utf8", json={"text": text})
        assert result.status_code == 200
        assert result.json() == dict(text=text, rows=10, width=2048)
        for payload in ({}, {"text": 1}, {"text": "Z" * 4097}):
            assert client.post("/api/utf8", json=payload).status_code == 400
    assert not seen
    assert learner_tables(workspace) == before


def test_http_read_returns_only_model_output_and_handles_absent_reader(setup):
    workspace, learner, card, _ = setup
    with TestClient(create_app(workspace)) as client:
        result = client.post(
            f"/api/learners/{learner}/read",
            json={"card_id": card, "text": "Do not use this answer"},
        )
        assert result.status_code == 200
        assert result.json()["text"] == "Visually read"
        assert client.post("/api/learners/missing/read", json={"card_id": card}).status_code == 404
        workspace.reader = None
        missing = client.post(f"/api/learners/{learner}/read", json={"card_id": card})
        assert missing.status_code == 400
        assert "no experimental reader" in missing.json()["detail"]


@pytest.mark.parametrize("arguments", [["--reader", "reader.pt"], ["--reader-sha256", "a" * 64]])
def test_cli_reader_requires_verified_path_and_digest(tmp_path, arguments, capsys):
    with pytest.raises(SystemExit) as raised:
        main(["--workspace", str(tmp_path), *arguments])
    assert raised.value.code == 2
    assert "provide --reader and --reader-sha256 together" in capsys.readouterr().err
