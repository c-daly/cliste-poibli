"""One learner shared with teaching UI; recalled content never falls back to cards."""

import io
import json
import sqlite3

import numpy as np
from PIL import Image
import pytest
import torch

from cliste.core.tensors import content_digest
from cliste.life.integration import PerceptualMemory, open_perceptual_memory
from cliste.life.teaching import compare_percepts, cue
from cliste.life.teaching_workspace import TeachingWorkspace
from test_teaching_workspace import (  # noqa: F401
    codec,
    database_contents,
    execution,
    image_bytes,
    state_digest,
    workspace,
)

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


@pytest.fixture
def memory(workspace):
    learner = workspace.create_learner("Integration learner")["id"]
    return PerceptualMemory(workspace, learner)


def perceive(memory, seed):
    return memory.perceive(image_bytes(seed), source_id=f"camera-{seed}")["reference"]


def corrupt_cards(workspace, *card_ids):
    with workspace._transaction() as db:
        for card in card_ids:
            db.execute(
                "UPDATE blobs SET data=? WHERE id=(SELECT blob FROM cards WHERE id=?)",
                (b"original pixels unavailable", card),
            )


def test_perception_is_not_admission_or_a_second_working_memory(memory):
    workspace, learner = memory.workspace, memory.learner_id
    before = state_digest(workspace, learner)
    first = memory.perceive(image_bytes(1), "camera-one")
    second = memory.perceive(image_bytes(1), "camera-two")
    assert first["status"] == "perceived" and first["geometry"] == [80, 80]
    assert first["reference"] == second["reference"]
    assert first["reference"]["kind"] == "percept"
    assert state_digest(workspace, learner) == before
    assert memory.state()["learner"]["episodes"] == 0
    assert memory.state()["codec_identity"] == list(workspace.codec.identity)
    assert not memory.associate(first["reference"])["matches"]
    assert state_digest(workspace, learner) == before


def test_export_retained_vectors_is_safe_exact_and_distinct_from_incoming(memory):
    incoming = perceive(memory, 1)
    remembered = memory.remember(incoming)
    retained = remembered["reference"]
    assert retained["kind"] == "memory" and retained["episode"] == 0
    assert "revision_id" not in retained and "card_id" not in retained
    assert retained["content_digest"] != incoming["content_digest"]
    content = memory.content(retained)
    with np.load(io.BytesIO(memory.export_content(retained)), allow_pickle=False) as exported:
        assert set(exported.files) == {"raw", "overview", "dimensions", "manifest"}
        manifest = json.loads(exported["manifest"].tobytes())
        assert manifest["schema"] == 1 and manifest["reference"] == retained
        assert manifest["kind"] == "cliste-native-dense-percept"
        for field in ("raw", "overview", "dimensions"):
            assert np.array_equal(exported[field], getattr(content, field).numpy())
            assert not exported[field].dtype.hasobject
    content.raw.zero_()
    assert content_digest(memory.content(retained).state()) == retained["content_digest"]


def test_retained_compare_recall_render_teach_work_without_source_pixels(memory, codec):
    workspace, learner = memory.workspace, memory.learner_id
    first, second, incoming = (perceive(memory, seed) for seed in (1, 2, 3))
    a = memory.remember(first)["reference"]
    b = memory.remember(second)["reference"]
    source_content, target_content = memory.content(a), memory.content(b)
    expected = compare_percepts(source_content, target_content)
    before = state_digest(workspace, learner)
    original_render = memory.render(a)
    corrupt_cards(workspace, first["card_id"], second["card_id"])
    restarted = PerceptualMemory(TeachingWorkspace(workspace.root, codec), learner)
    assert restarted.render(a) == original_render
    with Image.open(io.BytesIO(original_render)) as image:
        assert image.size == (80, 80)
    compared = restarted.compare(a, b)
    assert compared["left_reference"] == a and compared["right_reference"] == b
    assert compared["strongest_matches"] == expected["strongest_matches"]
    assert compared["left_mean_best"] == expected["left_mean_best"]
    assert restarted.compare(incoming, a)["status"] == "compared"
    assert restarted.associate(a, teaching=False)["matches"][0]["reference"] == a
    assert state_digest(workspace, learner) == before
    with pytest.raises(ValueError, match="image card checksum"):
        restarted.content(first)
    taught = restarted.teach(a, b)
    assert taught["lessons"][0]["source_encoding"] == "retained_memory"
    with workspace._transaction() as db:
        loaded = workspace._load(db, learner)
        mind, teaching, cards = loaded.mind, loaded.teaching, loaded.cards
        lesson_id = taught["lessons"][0]["lesson_id"]
        source_cue, target_cue = teaching.lesson_evidence(lesson_id)
        assert torch.equal(source_cue, cue(source_content))
        assert torch.equal(target_cue, cue(target_content))
        row = teaching.lesson_reference(lesson_id)["row"]
        assert (
            row == 2
            and cards[row] is None
            and mind.memory.occurrence_index(mind.memory.whole_at(row)) == row
        )
    ranked = restarted.associate(a)
    assert any(row["teaching_score"] != 0 for row in ranked["matches"])
    assert all(row["reference"]["kind"] == "memory" for row in ranked["matches"])
    assert all("image_url" not in row for row in ranked["matches"])
    revoked = restarted.revoke(taught["lessons"][0]["lesson_id"])
    assert revoked["status"] == "revoked" and revoked["learner"]["lessons"] == 0


def test_incoming_teaching_preserves_existing_rule_and_ui_state(memory, codec):
    workspace, learner = memory.workspace, memory.learner_id
    first, second = perceive(memory, 1), perceive(memory, 2)
    incoming = memory.content(first)
    taught = memory.teach(first, second, both=True)
    assert len(taught["lessons"]) == 2
    assert all(row["source_encoding"] == "incoming_pixels" for row in taught["lessons"])
    assert workspace.learner(learner)["episodes"] == 2
    assert len(workspace.learner(learner)["lessons"]) == 2
    with workspace._transaction() as db:
        loaded = workspace._load(db, learner)
        mind, teaching = loaded.mind, loaded.teaching
        source_cue, _ = teaching.lesson_evidence(taught["lessons"][0]["lesson_id"])
        assert torch.equal(source_cue, cue(incoming))
        assert mind.size == 4
        expected = content_digest((mind.state(), teaching.state()))
    restarted = TeachingWorkspace(workspace.root, codec)
    with restarted._transaction() as db:
        loaded = restarted._load(db, learner)
        mind, teaching = loaded.mind, loaded.teaching
        assert content_digest((mind.state(), teaching.state())) == expected
    assert memory.state()["learner"]["id"] == learner


def test_memory_reference_survives_revision_pruning_and_replay(memory):
    workspace, learner = memory.workspace, memory.learner_id
    a = memory.remember(perceive(memory, 1))["reference"]
    receipt = memory.state()["learner"]["revision_id"]
    b = memory.remember(perceive(memory, 2))["reference"]
    taught = memory.teach(a, b)
    memory.revoke(taught["lessons"][0]["lesson_id"])
    with sqlite3.connect(workspace.path) as db:
        assert db.execute("SELECT id FROM revisions WHERE id=?", (receipt,)).fetchone() is None
    assert content_digest(memory.content(a).state()) == a["content_digest"]
    # The existing replay path understands the explicit retained source marker.
    replayed = workspace.replay(learner, "Replay")
    assert replayed["episodes"] == 2 and replayed["lessons"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", True),
        ("schema", 2),
        ("kind", []),
        ("kind", "unknown"),
        ("codec_identity", ["a" * 64, "b" * 64]),
        ("content_digest", "a" * 64),
        ("card_id", "bad"),
        ("unexpected", "field"),
    ],
)
def test_invalid_percept_reference_cannot_admit_or_change_learner(memory, field, value):
    reference = perceive(memory, 1)
    reference[field] = value
    before = database_contents(memory.workspace)
    with pytest.raises(ValueError):
        memory.remember(reference)
    assert database_contents(memory.workspace) == before


def test_memory_learner_episode_and_digest_are_checked_before_teaching(memory):
    a = memory.remember(perceive(memory, 1))["reference"]
    b = memory.remember(perceive(memory, 2))["reference"]
    for changed in (
        dict(a, learner_id="another-learner"),
        dict(a, episode=True),
        dict(a, content_digest="b" * 64),
    ):
        before = database_contents(memory.workspace)
        with pytest.raises(ValueError):
            memory.teach(changed, b)
        assert database_contents(memory.workspace) == before
    with pytest.raises(KeyError, match="unknown remembered"):
        memory.content(dict(a, episode=99))


@pytest.mark.parametrize("source_id", [None, "", " " * 2, "x" * 513])
def test_invalid_source_identity_is_rejected_before_upload(memory, source_id):
    before = database_contents(memory.workspace)
    with pytest.raises(ValueError):
        memory.perceive(image_bytes(1), source_id)
    assert database_contents(memory.workspace) == before


def test_factory_requires_existing_learner_and_configures_before_loading(memory, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "cliste.codecs.perception.configure_perceptual_execution", lambda: calls.append("configure")
    )

    def load(*args, **kwargs):
        calls.append("load")
        return memory.workspace.codec.model

    monkeypatch.setattr("cliste.codecs.vision.NativeModel.load", load)
    opened = open_perceptual_memory(memory.workspace.root, "codec.pt", "a" * 64, memory.learner_id)
    assert calls == ["configure", "load"]
    assert opened.learner_id == memory.learner_id
    with pytest.raises(KeyError):
        open_perceptual_memory(memory.workspace.root, "codec.pt", "a" * 64, "missing")
    assert calls == ["configure", "load"]
    with pytest.raises(FileNotFoundError):
        open_perceptual_memory(memory.workspace.root / "absent", "codec.pt", "a" * 64, "missing")
    assert not (memory.workspace.root / "absent").exists()
    with pytest.raises(ValueError, match="identifier"):
        open_perceptual_memory(memory.workspace.root, "codec.pt", "a" * 64, None)
    with memory.workspace._transaction() as db:
        db.execute("UPDATE learners SET head='missing' WHERE id=?", (memory.learner_id,))
    before = database_contents(memory.workspace)
    with pytest.raises(ValueError, match="saved learner state is missing"):
        open_perceptual_memory(memory.workspace.root, "codec.pt", "a" * 64, memory.learner_id)
    assert calls == ["configure", "load"]
    assert database_contents(memory.workspace) == before
