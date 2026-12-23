"""Grounding workspace boundary: actual native descriptors, controlled reader outputs.

The reader fixture isolates wiring and persistence; it does not establish reading
accuracy or semantic generalization, which are measured by the registered run.
"""

from copy import copy
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from cliste.core.tensors import byte_equal, content_digest
from cliste.life.grounding import GroundingMemory
from cliste.codecs.visual_reading import ReadingResult, SequenceCodebook
from cliste.life.teaching_workspace import TeachingWorkspace
from cliste.viewer.teaching import create_app
from test_teaching_workspace import (
    database_contents,
    execution,  # noqa: F401
    image_bytes,
    lidar_scan,
    state_digest,
)
from test_teaching_workspace import codec as workspace_codec  # noqa: F401


@pytest.fixture
def setup(tmp_path, workspace_codec, monkeypatch):  # noqa: F811
    from cliste.codecs import visual_reading as reading

    codec = workspace_codec

    reader = SimpleNamespace(
        codec_identity=codec.identity,
        dim=codec.dim,
        metadata={"qualified": False},
        checkpoint_sha256="a" * 64,
    )
    codebook = SequenceCodebook("abcdefghijklmnopqrstuvwxyz ", codec.dim)
    output = {"text": "striped"}

    def result(actual_codec, percept, actual_reader):
        assert actual_codec is codec and actual_reader is reader
        return ReadingResult(
            sequence=codebook.encode(output["text"]),
            source=percept,
            diagnostics=dict(
                text=output["text"],
                classifier_text=output["text"],
                sequence_matches=True,
                ended=True,
                reader_sha256=reader.checkpoint_sha256,
            ),
        )

    monkeypatch.setattr(reading, "read_vector", result)
    monkeypatch.setattr(reading, "read_percept", lambda *args: result(*args).diagnostics)
    workspace = TeachingWorkspace(tmp_path / "grounding", codec, reader=reader)
    learner = workspace.create_learner("Grounding learner")["id"]
    word = workspace.add_card(
        image_bytes(17, size=(64, 128)), "Label is not a word", {"text": "red"}
    )["id"]
    scene = workspace.add_card(image_bytes(23, size=(100, 160)), "Scene")["id"]
    return workspace, learner, word, scene, output


def teach_pair(setup):
    workspace, learner, word, scene, _ = setup
    reading = workspace.read(learner, word)
    positive = workspace.ground(
        learner, word, scene, [0], positive=True, reading_token=reading["reading_token"]
    )
    negative = workspace.ground(
        learner, word, scene, [5], positive=False, reading_token=reading["reading_token"]
    )
    return positive, negative


def grounding_digest(workspace, learner):
    with workspace._transaction() as db:
        return content_digest(workspace._grounding_state(db, learner))


def test_grounding_uses_reader_vectors_and_preserves_association_state(setup):
    workspace, learner, word, scene, _ = setup
    with workspace._transaction() as db:
        before = workspace._load(db, learner)
        teaching_before = before.teaching.state()
        clock_before = before.mind.context.vector.clone()
    positive, negative = teach_pair(setup)
    saved_state = state_digest(workspace, learner)
    result = workspace.ground_query(learner, word, scene)
    assert result["status"] == "resolved"
    assert result["scores"][0] > result["scores"][5]
    assert state_digest(workspace, learner) == saved_state
    with workspace._transaction() as db:
        after = workspace._load(db, learner)
        assert after.teaching.state() == teaching_before
        assert after.cards == [None, None] and after.mind.size == 2
        assert after.mind.working is None
        assert byte_equal(after.mind.context.vector, clock_before)
        saved = workspace._grounding_state(db, learner)
        grounding = GroundingMemory.from_state(
            saved["memory"], mind=after.mind, identity=workspace.codec.identity
        )
        for index, (event, expected) in enumerate(((positive, 1), (negative, -1))):
            lesson_id = event["lesson"]["lesson_id"]
            _, vectors, signs = grounding.lesson_evidence(lesson_id)
            assert signs.tolist() == [expected] and vectors.shape == (1, workspace.codec.dim)
            assert saved["memory"]["lessons"][index]["evidence"]["row"] == index
    assert workspace.learner(learner)["episodes"] == 0
    assert workspace.learner(learner)["lessons"] == []
    assert result["reading"]["text"] == "striped"
    support = json.loads(result["positive_support"][0]["source_ref"])
    assert support == {"card_id": scene, "region": 0, "box": [0, 0, 64, 64]}
    assert workspace.learner(learner)["grounding_lessons"] == 2


def test_query_leaves_saved_state_unchanged_and_ignores_observer_labels(setup):
    workspace, learner, word, scene, _ = setup
    teach_pair(setup)
    before = database_contents(workspace)
    first = workspace.ground_query(learner, word, scene)
    after = database_contents(workspace)
    for table in before.keys() - {"events"}:
        assert before[table] == after[table]
    with workspace._transaction() as db:
        db.execute("UPDATE cards SET label=?,annotation=?", ("Different meaning", '"green"'))
    second = workspace.ground_query(learner, word, scene)
    assert first["scores"] == second["scores"]
    assert first["reading"] == second["reading"]


def test_ordinary_association_updates_preserve_grounding_state(setup):
    workspace, learner, word, scene, _ = setup
    teach_pair(setup)
    before = grounding_digest(workspace, learner)
    workspace.remember(learner, scene)
    workspace.teach(learner, word, scene)
    lesson = workspace.learner(learner)["lessons"][0]["lesson_id"]
    workspace.revoke(learner, lesson)
    assert grounding_digest(workspace, learner) == before


def test_fork_checkpoint_replay_restart_and_revocation_are_independent(setup):
    workspace, learner, word, scene, _ = setup
    _, negative = teach_pair(setup)
    checkpoint = workspace.checkpoint(learner, "Two sides")
    expected = workspace.ground_query(learner, word, scene)["scores"]
    workspace.ground_revoke(learner, negative["lesson"]["lesson_id"])
    assert workspace.ground_query(learner, word, scene)["status"] == "needs_contrast"
    fork = workspace.fork(learner, "Earlier state", checkpoint_id=checkpoint["id"])["id"]
    assert workspace.ground_query(fork, word, scene)["scores"] == expected
    replay = workspace.replay(fork, "Replay fork")["id"]
    assert workspace.ground_query(replay, word, scene)["scores"] == expected
    assert grounding_digest(workspace, fork) == grounding_digest(workspace, replay)
    reopened = TeachingWorkspace(workspace.root, workspace.codec, reader=workspace.reader)
    assert reopened.ground_query(replay, word, scene)["scores"] == expected
    assert workspace.learner(learner)["grounding_lessons"] == 1


def test_missing_or_changed_reader_cannot_reinterpret_existing_lessons(setup):
    workspace, learner, word, scene, _ = setup
    _, negative = teach_pair(setup)
    before = grounding_digest(workspace, learner)
    missing = TeachingWorkspace(workspace.root, workspace.codec)
    assert not missing.learner(learner)["grounding"]["compatible"]
    with pytest.raises(ValueError, match="no experimental reader"):
        missing.ground_query(learner, word, scene)
    changed = copy(workspace.reader)
    changed.checkpoint_sha256 = "b" * 64
    reopened = TeachingWorkspace(workspace.root, workspace.codec, reader=changed)
    with pytest.raises(ValueError, match="different reader"):
        reopened.ground_query(learner, word, scene)
    reopened.remember(learner, scene)
    assert grounding_digest(workspace, learner) == before
    retained = state_digest(workspace, learner)
    missing.ground_revoke(learner, negative["lesson"]["lesson_id"])
    assert state_digest(workspace, learner) == retained
    assert missing.learner(learner)["grounding_lessons"] == 1


@pytest.mark.parametrize("damage", ["receipt", "polarity", "region", "active"])
def test_restore_checks_grounding_evidence_and_provenance_before_ordinary_writes(setup, damage):
    workspace, learner, _, scene, _ = setup
    teach_pair(setup)
    with workspace._transaction() as db:
        revision = db.execute("SELECT head FROM learners WHERE id=?", (learner,)).fetchone()[0]
        raw = json.loads(
            db.execute("SELECT data FROM revisions WHERE id=?", (revision,)).fetchone()[0]
        )
        grounding = raw["grounding"]
        if damage == "receipt":
            grounding["memory"]["lessons"][0]["evidence"]["digest"] = "0" * 64
        elif damage == "polarity":
            grounding["lessons"][0]["positive"] = False
        elif damage == "region":
            grounding["lessons"][0]["regions"] = [5]
        else:
            grounding["lessons"][0]["active"] = False
        db.execute("UPDATE revisions SET data=? WHERE id=?", (json.dumps(raw), revision))

    before = database_contents(workspace)
    reopened = TeachingWorkspace(workspace.root, workspace.codec)
    with pytest.raises(ValueError, match="evidence|grounding"):
        reopened.remember(learner, scene)
    assert database_contents(reopened) == before


def test_interleaved_grounding_teaching_and_scans_replay_actual_evidence_without_reader(setup):
    workspace, learner, word, scene, _ = setup
    _, negative = teach_pair(setup)
    workspace.remember(learner, scene)
    other = workspace.add_card(image_bytes(24), "Other scene")["id"]
    workspace.teach(learner, scene, other)
    scan = lidar_scan()
    workspace.pair_lidar(learner, other, scan)
    reading = workspace.read(learner, word)
    workspace.ground(
        learner, word, scene, [1], positive=True, reading_token=reading["reading_token"]
    )
    workspace.ground_revoke(learner, negative["lesson"]["lesson_id"])

    expected = state_digest(workspace, learner)
    expected_ground = grounding_digest(workspace, learner)
    with workspace._transaction() as db:
        source = workspace._load(db, learner)
        assert source.cards == [None, None, scene, other, None, None, None]
        assert source.mind.perception.history.read_view().eligible_indices == (2, 3)
        # Only the word card was never admitted as visual experience. Grounding
        # replay must still recover its retained read word vector without pixels.
        db.execute(
            "UPDATE blobs SET data=? WHERE id=(SELECT blob FROM cards WHERE id=?)",
            (b"original word image unavailable", word),
        )

    reopened = TeachingWorkspace(workspace.root, workspace.codec)
    replay = reopened.replay(learner, "Replay interleaved evidence")["id"]
    assert state_digest(reopened, replay) == expected
    assert grounding_digest(reopened, replay) == expected_ground
    assert reopened.query_lidar(replay, scan)["episode"] == 3
    assert not reopened.learner(replay)["grounding"]["compatible"]
    assert reopened.learner(replay)["grounding_lessons"] == 2


def test_missing_unknown_and_one_sided_words_are_explicit(setup):
    workspace, learner, word, scene, output = setup
    assert workspace.ground_query(learner, word, scene)["status"] == "empty"
    reading = workspace.read(learner, word)
    workspace.ground(
        learner, word, scene, [0], positive=True, reading_token=reading["reading_token"]
    )
    assert workspace.ground_query(learner, word, scene)["status"] == "needs_contrast"
    output["text"] = "blue"
    assert workspace.ground_query(learner, word, scene)["status"] == "unknown_word"


@pytest.mark.parametrize(
    "regions,positive",
    [([], True), ([99], True), ([-1], True), ([0, 0], True), ([True], True), ([0], "true")],
)
def test_invalid_selected_regions_or_sign_roll_back(setup, regions, positive):
    workspace, learner, word, scene, _ = setup
    reading = workspace.read(learner, word)
    before = database_contents(workspace)
    with pytest.raises(ValueError):
        workspace.ground(
            learner, word, scene, regions, positive=positive, reading_token=reading["reading_token"]
        )
    assert database_contents(workspace) == before


def test_reading_must_be_checked_and_must_still_match(setup):
    workspace, learner, word, scene, output = setup
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="Read A"):
        workspace.ground(learner, word, scene, [0], positive=True, reading_token=None)
    assert database_contents(workspace) == before
    reading = workspace.read(learner, word)
    output["text"] = "blue"
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="Read A"):
        workspace.ground(
            learner, word, scene, [0], positive=True, reading_token=reading["reading_token"]
        )
    assert database_contents(workspace) == before


def test_http_native_regions_and_grounding_do_not_accept_text_answers(setup):
    workspace, learner, word, scene, _ = setup
    prefix = f"/api/learners/{learner}"
    with TestClient(create_app(workspace)) as client:
        geometry = client.get(f"/api/cards/{scene}/regions").json()
        assert geometry["width"] == 160 and geometry["height"] == 100
        assert geometry["regions"][-1] == dict(index=5, box=[48, 96, 52, 64])
        read = client.post(prefix + "/read", json={"card_id": word}).json()
        response = client.post(
            prefix + "/ground",
            json=dict(
                source=word,
                target=scene,
                regions=[0],
                positive=True,
                reading_token=read["reading_token"],
                text="A hidden label",
            ),
        )
        assert response.status_code == 200
        assert response.json()["lesson"]["reading_text"] == "striped"
        query = client.post(
            prefix + "/ground-query", json=dict(source=word, target=scene, text="A hidden label")
        )
        assert query.status_code == 200 and query.json()["status"] == "needs_contrast"
        assert (
            client.post(
                prefix + "/ground-revoke",
                json=dict(lesson_id=response.json()["lesson"]["lesson_id"]),
            ).status_code
            == 200
        )
        assert client.get("/api/cards/missing/regions").status_code == 404
