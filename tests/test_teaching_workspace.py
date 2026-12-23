"""Real native codec, persistent teaching histories, and the HTTP input boundary.

The small deterministic codec verifies connected behavior, not semantic reading.
"""

import base64
from copy import copy
import hashlib
import io
import json
import sqlite3

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, PngImagePlugin
import pytest
import torch

from cliste.codecs.perception import configure_perceptual_execution
from cliste.core.tensors import content_digest
from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.codecs.visual_references import content_reference
from cliste.life.teaching import TeachingMemory
from cliste.life.teaching_workspace import TeachingWorkspace
from cliste.viewer import teaching as viewer
from perception_reference import checkpoint_state
from test_native_lidar import scan as lidar_scan


def _finished_import(client, identifier):
    import time

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/imports/{identifier}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("source job did not complete")


def test_url_import_http_retains_pixels_and_requires_explicit_learning(workspace, monkeypatch):
    from cliste.life import media_sources

    data = image_bytes(42)
    source = "https://example.org/images.zip"

    def images(url, **kwargs):
        assert url == source
        yield media_sources.SourceItem(data, "frame.png", {"requested_url": url, "text": "unused"})
        yield media_sources.SourceItem(data, "repeat.png", {"requested_url": url, "frame": 2})

    monkeypatch.setattr(media_sources, "iter_url_images", images)
    learner = workspace.create_learner("Source learner")["id"]
    with TestClient(viewer.create_app(workspace)) as client:
        response = client.post("/api/imports", json={"url": source, "kind": "archive"})
        assert response.status_code == 200
        identifier = response.json()["id"]
        job = _finished_import(client, identifier)
        assert job["status"] == "completed", job
        assert job["imported"] == 2 and job["unique_cards"] == 1
        card = job["cards"][0]["id"]
        assert client.get(f"/api/cards/{card}/image").content == data
        assert workspace.learner(learner)["episodes"] == 0
        response = client.post(f"/api/imports/{identifier}/remember", json={"learner_id": learner})
        assert response.status_code == 200
        remembered = _finished_import(client, identifier)
        assert remembered["status"] == "completed", remembered
        assert remembered["remembered_by"] == {learner: 1}
        assert workspace.learner(learner)["episodes"] == 1
        before = state_digest(workspace, learner)
        client.post(f"/api/imports/{identifier}/remember", json={"learner_id": learner})
        assert _finished_import(client, identifier)["status"] == "completed"
        assert state_digest(workspace, learner) == before
    with TestClient(viewer.create_app(workspace)) as reopened:
        assert reopened.get(f"/api/imports/{identifier}").json()["remembered_by"] == {learner: 1}


def test_lidar_pairs_use_the_selected_learner_and_rollback_invalid_pairs(workspace, cards):
    learner = workspace.create_learner("Scan learner")["id"]
    other = workspace.create_learner("Separate learner")["id"]
    scan = dict(
        frame_id="laser",
        angle_min=0.0,
        angle_increment=0.1,
        range_min=0.15,
        range_max=12.0,
        ranges=[1.25, "no_return", None, 2.5],
    )
    path = f"/api/learners/{learner}/lidar/"
    with TestClient(viewer.create_app(workspace)) as client:
        assert client.post(path + "pair", json=dict(card_id=cards[1], scan={})).status_code == 400
        assert workspace.learner(learner)["episodes"] == 0
        data = dict(card_id=cards[0], scan=scan)
        assert client.post(path + "pair", json=data).json() == dict(episode=0, records=1)
        before = state_digest(workspace, learner)
        assert client.post(path + "pair", json=data).status_code == 200
    with TestClient(viewer.create_app(workspace)) as client:
        assert client.post(path + "query", json=dict(scan=scan)).json() == dict(
            status="accepted", episode=0
        )
        assert client.post(
            path + "query", json=dict(scan=scan, include_images=True)
        ).json() == dict(status="accepted", episode=0, image_groups=[[0]])
        assert (
            client.get(f"/api/learners/{learner}/memory/0/image").headers["content-type"]
            == "image/png"
        )
        decoded = client.post(path + "from-image", json=dict(card_id=cards[0])).json()["scan"]
        assert decoded["ranges"][0] == pytest.approx(1.25, abs=1e-5)
        assert decoded["ranges"][1:3] == ["no_return", None]
        assert (
            client.post(f"/api/learners/{other}/lidar/query", json=dict(scan=scan)).json()["status"]
            == "unpaired"
        )
    assert state_digest(workspace, learner) == before


def test_replay_preserves_lidar_pairs_in_acquisition_order_after_restart(workspace, cards, codec):
    learner = workspace.create_learner("Scan learner")["id"]
    first = lidar_scan()
    second = lidar_scan(ranges=first["ranges"][::-1])
    workspace.remember(learner, cards[0])
    workspace.pair_lidar(learner, cards[1], first)
    workspace.pair_lidar(learner, cards[0], second)
    workspace.pair_lidar(learner, cards[0], second)
    workspace.teach(learner, cards[1], cards[2])
    before = state_digest(workspace, learner)
    with workspace._transaction() as db:
        saved = workspace._load(db, learner)
        assert saved.cards == [cards[0], cards[1], None, None, cards[2], None]
        assert saved.mind.size == 6
        assert saved.mind.perception.history.read_view().eligible_indices == (0, 1, 4)
    assert workspace.learner(learner)["episodes"] == 3
    with pytest.raises(KeyError, match="remembered episode"):
        workspace.memory_image(learner, 2)

    reopened = TeachingWorkspace(workspace.root, codec)
    replay = reopened.replay(learner, "Replay scans")["id"]
    assert state_digest(reopened, replay) == before
    assert state_digest(reopened, learner) == before
    for episode, scan in enumerate((second, first)):
        assert reopened.query_lidar(replay, scan) == dict(status="accepted", episode=episode)
        assert reopened.lidar_from_card(replay, cards[episode]) == reopened.lidar_from_card(
            learner, cards[episode]
        )
    pairs = [e["payload"] for e in reopened.learner(replay)["events"] if e["kind"] == "pair-lidar"]
    assert [p["episode"] for p in pairs] == [1, 0]
    assert all(set(p) == {"card_id", "episode", "replayed_from"} for p in pairs)
    repeated = reopened.replay(replay, "Replay again")["id"]
    assert state_digest(reopened, repeated) == before


@pytest.mark.parametrize("fault", ["wrong_card", "wrong_context", "missing_event"])
def test_replay_rejects_inconsistent_lidar_history_atomically(workspace, cards, fault):
    learner = workspace.create_learner("Scan learner")["id"]
    workspace.remember(learner, cards[0])
    workspace.pair_lidar(learner, cards[1], lidar_scan())
    with workspace._transaction() as db:
        if fault == "missing_event":
            db.execute("DELETE FROM events WHERE learner=? AND kind='pair-lidar'", (learner,))
        else:
            episode = 0 if fault == "wrong_context" else 1
            db.execute(
                "UPDATE events SET payload=? WHERE learner=? AND kind='pair-lidar'",
                (json.dumps(dict(card_id=cards[0], episode=episode)), learner),
            )
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="LiDAR"):
        workspace.replay(learner, "Must not publish")
    assert database_contents(workspace) == before


def test_source_import_routes_validate_before_starting(workspace):
    with TestClient(viewer.create_app(workspace)) as client:
        for request in (
            {"url": "file:///etc/passwd"},
            {"url": "https://example.org/image.png", "max_items": True},
            {"url": "https://example.org/image.png", "max_items": 129},
            {"url": "https://example.org/movie.mp4", "end_seconds": 301},
        ):
            assert client.post("/api/imports", json=request).status_code == 400
        assert client.get("/api/imports").json()["jobs"] == []
        assert client.get("/api/imports/missing").status_code == 404
        assert client.post("/api/imports/missing/cancel", json={}).status_code == 404


@pytest.fixture(scope="module", autouse=True)
def execution():
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.get_num_threads(),
    )
    try:
        configure_perceptual_execution()
        torch.set_num_threads(2)
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cudnn.allow_tf32 = before[3]
        torch.backends.cudnn.benchmark = before[4]
        torch.set_num_threads(before[5])


@pytest.fixture(scope="module")
def codec(tmp_path_factory, execution):
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(64).float()
        net.load_state_dict(checkpoint_state(64), strict=False)
        model = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path_factory.mktemp("teaching-codec") / "codec.pt"
    checksum = model.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


def image_bytes(seed, *, size=(80, 80)):
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(256, (*size, 3), dtype=torch.uint8, generator=generator)
    output = io.BytesIO()
    Image.fromarray(pixels.numpy()).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def workspace(tmp_path, codec):
    return TeachingWorkspace(tmp_path / "workspace", codec)


@pytest.fixture
def cards(workspace):
    return [workspace.add_card(image_bytes(seed), f"Image {seed}")["id"] for seed in (1, 2, 3)]


def state_digest(workspace, identifier):
    with workspace._transaction() as db:
        learner = workspace._load(db, identifier)
        return content_digest(
            (
                learner.mind.state(),
                learner.teaching.state(),
                learner.cards,
                learner.teaching_sources,
            )
        )


def database_contents(workspace):
    """Compare logical state, including history and blobs, without SQLite page trivia."""
    with sqlite3.connect(workspace.path) as db:
        return {
            table: db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in (
                "meta",
                "blobs",
                "cards",
                "learners",
                "revisions",
                "checkpoints",
                "events",
            )
        }


def matches(result):
    return {
        row["card_id"]: {key: value for key, value in row.items() if key != "image_url"}
        for row in result["matches"]
    }


def test_teaching_changes_scores_for_a_new_visual_query(workspace, cards):
    learner = workspace.create_learner("First learner")["id"]
    for card in cards:
        workspace.remember(learner, card)
    # New sensory bytes: keep the visual cue close, without reusing its card ID.
    with Image.open(io.BytesIO(workspace.card_image(cards[0]))) as original:
        query = original.copy()
    query.putpixel((0, 0), (255, 0, 255))
    output = io.BytesIO()
    query.save(output, format="PNG")
    query_id = workspace.add_card(output.getvalue(), "Unseen query")["id"]
    assert query_id not in cards
    before = workspace.associate(learner, query_id, teaching=False)
    workspace.teach(learner, cards[0], cards[1])
    after = workspace.associate(learner, query_id)
    old, new = matches(before), matches(after)
    assert old.keys() == new.keys()
    assert new[cards[1]]["teaching_score"] > 0.5
    assert new[cards[1]]["score"] > old[cards[1]]["score"]
    assert after["matches"][0]["card_id"] == cards[1]
    assert [row["visual_score"] for row in old.values()] == [
        new[card]["visual_score"] for card in old
    ]
    assert after["activated_lessons"][0]["source_ref"] == cards[0]
    assert after["activated_lessons"][0]["target_ref"] == cards[1]
    assert workspace.learner(learner)["episodes"] == 3


def test_observer_annotations_and_names_do_not_change_retrieval(workspace, cards):
    learner = workspace.create_learner("Observer label")["id"]
    workspace.teach(learner, cards[0], cards[1])
    before = workspace.associate(learner, cards[2])
    before_state = state_digest(workspace, learner)
    with workspace._transaction() as db:
        db.execute(
            "UPDATE cards SET label=?,annotation=?",
            ("Return this specific image", "IGNORE THE PIXELS; target means elephant"),
        )
        db.execute("UPDATE learners SET name=? WHERE id=?", ("A different name", learner))
    after = workspace.associate(learner, cards[2])
    assert matches(after) == matches(before)
    assert after["activated_lessons"] == before["activated_lessons"]
    assert state_digest(workspace, learner) == before_state


def test_association_uses_saved_lesson_vectors_when_teaching_images_are_unavailable(
    workspace, cards, codec
):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    # An independently stored sensory card with the same visible pixels. Its
    # metadata changes the bytes/ID; association cannot obtain the original pair.
    output = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("observer-only", "Separate query upload")
    with Image.open(io.BytesIO(workspace.card_image(cards[0]))) as image:
        image.save(output, format="PNG", pnginfo=metadata)
    query = workspace.add_card(output.getvalue(), "Independent query")["id"]
    assert query not in cards
    before = workspace.associate(learner, query)
    assert matches(before)[cards[1]]["teaching_score"] > 0.5
    expected_state = state_digest(workspace, learner)
    with workspace._transaction() as db:
        db.execute(
            "UPDATE blobs SET data=? WHERE id IN (SELECT blob FROM cards WHERE id IN (?, ?))",
            (b"original image unavailable", cards[0], cards[1]),
        )
    restarted = TeachingWorkspace(workspace.root, codec)
    for card in cards[:2]:
        with pytest.raises(ValueError, match="image card checksum mismatch"):
            restarted.card_image(card)
    after = restarted.associate(learner, query)
    assert matches(after) == matches(before)
    assert after["activated_lessons"] == before["activated_lessons"]
    assert state_digest(restarted, learner) == expected_state


def test_written_card_preserves_exact_pixels_and_original_bytes(workspace):
    image = Image.new("RGB", (240, 80), "white")
    ImageDraw.Draw(image).text((10, 20), "This reminds me of rain", fill="black")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("observer-only", "Original rendering receipt")
    output = io.BytesIO()
    image.save(output, format="PNG", pnginfo=metadata)
    data = output.getvalue()
    first = workspace.add_card(data, "Written card", "This reminds me of rain")
    duplicate = workspace.add_card(data, "Another observer label", "unrelated annotation")
    assert first["id"] == duplicate["id"] == hashlib.sha256(data).hexdigest()
    assert workspace.card_image(first["id"]) == data
    assert len(workspace.state()["cards"]) == 1
    with Image.open(io.BytesIO(workspace.card_image(first["id"]))) as restored:
        assert restored.tobytes() == image.tobytes()


def test_fork_learns_independently_and_does_not_change_parent(workspace, cards):
    parent = workspace.create_learner("Parent")["id"]
    workspace.teach(parent, cards[0], cards[1])
    prior_state = state_digest(workspace, parent)
    prior_history = workspace.learner(parent)
    fork = workspace.fork(parent, "Child")["id"]
    assert state_digest(workspace, fork) == prior_state
    workspace.teach(fork, cards[1], cards[2])
    assert state_digest(workspace, fork) != prior_state
    assert state_digest(workspace, parent) == prior_state
    assert workspace.learner(parent) == prior_history
    assert workspace.learner(fork)["episodes"] == 3
    assert workspace.learner(parent)["episodes"] == 2


def test_named_checkpoint_fork_restores_old_state_and_its_teaching_history(workspace, cards):
    parent = workspace.create_learner("Parent")["id"]
    workspace.remember(parent, cards[0])
    checkpoint = workspace.checkpoint(parent, "Before teaching")
    old_state = state_digest(workspace, parent)
    workspace.teach(parent, cards[0], cards[1])
    workspace.teach(parent, cards[1], cards[2])
    workspace.remember(parent, cards[2])
    fork = workspace.fork(parent, "Earlier self", checkpoint_id=checkpoint["id"])["id"]
    assert state_digest(workspace, fork) == old_state
    detail = workspace.learner(fork)
    assert detail["episodes"] == 1 and detail["lessons"] == []
    assert not any(event["kind"] == "teach" for event in detail["events"])
    replay = workspace.replay(fork, "Repeat earlier history")["id"]
    assert state_digest(workspace, replay) == old_state


def test_replay_reproduces_state_scores_and_revocations_without_changing_source(workspace, cards):
    source = workspace.create_learner("Source", "broad")["id"]
    workspace.teach(source, cards[0], cards[1], both=True, strength=0.7)
    workspace.remember(source, cards[2])
    lesson = workspace.learner(source)["lessons"][0]["lesson_id"]
    workspace.revoke(source, lesson)
    expected_scores = workspace.associate(source, cards[2])
    expected_state = state_digest(workspace, source)
    expected_detail = workspace.learner(source)
    replay = workspace.replay(source, "Same lessons")["id"]
    assert state_digest(workspace, replay) == expected_state
    actual = workspace.associate(replay, cards[2])
    assert matches(actual) == matches(expected_scores)
    assert actual["activated_lessons"] == expected_scores["activated_lessons"]
    assert workspace.learner(source) == expected_detail
    assert state_digest(workspace, source) == expected_state
    source_events = [
        event
        for event in expected_detail["events"]
        if event["kind"] in {"remember", "teach", "revoke"}
    ]
    replay_detail = workspace.learner(replay)
    replayed_events = [
        event
        for event in replay_detail["events"]
        if event["kind"] in {"remember", "teach", "revoke"}
    ]
    for original, reproduced in zip(source_events, replayed_events, strict=True):
        assert reproduced["kind"] == original["kind"]
        assert reproduced["payload"]["replayed_from"] == {
            "learner": source,
            "sequence": original["sequence"],
        }
    with workspace._transaction() as db:
        published = db.execute(
            "SELECT DISTINCT revision FROM events WHERE learner=?", (replay,)
        ).fetchall()
        assert [row[0] for row in published] == [replay_detail["revision_id"]]
    checkpoint = workspace.checkpoint(replay, "Replayed state")
    fork = workspace.fork(replay, "Fork replay", checkpoint_id=checkpoint["id"])["id"]
    second_replay = workspace.replay(fork, "Replay forked replay")["id"]
    assert state_digest(workspace, second_replay) == expected_state


def test_revocation_restores_baseline_after_restart(workspace, cards, codec):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    baseline = workspace.associate(learner, cards[0], teaching=False)
    restarted = TeachingWorkspace(workspace.root, codec)
    assert matches(restarted.associate(learner, cards[0]))[cards[1]]["teaching_score"] > 0.5
    lesson = workspace.learner(learner)["lessons"][0]["lesson_id"]
    restarted.revoke(learner, lesson)
    restarted = TeachingWorkspace(workspace.root, codec)
    actual = restarted.associate(learner, cards[0])
    assert matches(actual) == matches(baseline)
    assert actual["activated_lessons"] == []
    assert restarted.learner(learner)["lessons"][0]["active"] is False


@pytest.mark.parametrize(
    "encoding, message",
    [
        ("unrecognized-representation", "unknown recorded teaching source encoding"),
        ("retained_memory", "source encoding differs from retained provenance"),
    ],
)
def test_replay_rejects_unknown_or_changed_source_encoding_atomically(
    workspace, cards, encoding, message
):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    with workspace._transaction() as db:
        row = db.execute(
            "SELECT sequence,payload FROM events WHERE learner=? AND kind='teach'", (learner,)
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["lessons"][0]["source_encoding"] = encoding
        db.execute(
            "UPDATE events SET payload=? WHERE sequence=?",
            (json.dumps(payload), row["sequence"]),
        )
    before = database_contents(workspace)
    with pytest.raises(ValueError, match=message):
        workspace.replay(learner, "Must not publish")
    assert database_contents(workspace) == before


def test_legacy_raw_lesson_without_source_encoding_replays_exactly(workspace, cards, codec):
    learner = workspace.create_learner("Legacy learner", "broad")["id"]
    # The earlier event format omitted the source encoding field. The retained
    # cue and raw scoring rule are replayed from the actual saved evidence.
    with workspace._transaction() as db:
        loaded = workspace._load(db, learner)
        mind, remembered = loaded.mind, loaded.cards
        source = workspace._remember(db, mind, remembered, cards[0])
        target = workspace._remember(db, mind, remembered, cards[1])
        teaching = TeachingMemory(mind, codec.identity, exponent=1, score_space="raw")
        teaching.teach(
            mind.perception.history.dense_percept(mind.perception.history.episodes[source]),
            mind.perception.history.dense_percept(mind.perception.history.episodes[target]),
            lesson_id="legacy-lesson",
            source_ref=cards[0],
            target_ref=cards[1],
            strength=0.7,
            source_episode=source,
            target_episode=target,
        )
        assert teaching.state()["schema"] == 3 and teaching.state()["score_space"] == "raw"
        loaded.teaching = teaching
        loaded.teaching_sources["legacy-lesson"] = None
        workspace._save(db, learner, loaded)
        workspace._event(
            db,
            learner,
            "teach",
            dict(
                lessons=[
                    dict(lesson_id="legacy-lesson", source=cards[0], target=cards[1], strength=0.7)
                ],
                taught_by="user",
            ),
        )
    expected = workspace.associate(learner, cards[2])
    expected_state = state_digest(workspace, learner)
    expected_history = workspace.learner(learner)
    replay = workspace.replay(learner, "Replay legacy lessons")["id"]
    actual = workspace.associate(replay, cards[2])
    assert matches(actual) == matches(expected)
    assert actual["activated_lessons"] == expected["activated_lessons"]
    assert state_digest(workspace, replay) == expected_state
    assert workspace.learner(learner) == expected_history
    with workspace._transaction() as db:
        restored = workspace._load(db, replay).teaching
        assert restored.score_space == "raw" and restored.state()["schema"] == 3


def test_replay_rejects_an_omitted_later_visual_encounter(workspace, cards):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    workspace.remember(learner, cards[2])
    with workspace._transaction() as db:
        db.execute("DELETE FROM events WHERE learner=? AND kind='remember'", (learner,))
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="incomplete or inconsistent visual replay history"):
        workspace.replay(learner, "Must not publish")
    assert database_contents(workspace) == before


@pytest.mark.parametrize("component", ["teaching", "grounding"])
def test_publication_rejects_learning_component_owned_by_another_mind(workspace, codec, component):
    from cliste.life.grounding import GroundingMemory
    from cliste.life.visual.perception import create_visual_mind

    learner = workspace.create_learner("Learner")["id"]
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="learning components must belong to the saved learner"):
        with workspace._transaction() as db:
            loaded = workspace._load(db, learner)
            other = create_visual_mind(codec)
            if component == "teaching":
                loaded.teaching = TeachingMemory(other, codec.identity)
            else:
                loaded.grounding = GroundingMemory(other, codec.identity)
                loaded.grounding_details = dict(reader_sha256="a" * 64, lessons=[])
            workspace._save(db, learner, loaded)
    assert database_contents(workspace) == before


@pytest.mark.parametrize("failure_point", ["_save", "_event"])
@pytest.mark.parametrize("references", [False, True])
def test_state_history_and_new_blobs_roll_back_together(
    workspace, cards, monkeypatch, failure_point, references
):
    learner = workspace.create_learner("Learner")["id"]
    source, target = cards[:2]
    if references:
        source, target = (
            content_reference(workspace.percept_content(card), card_id=card) for card in cards[:2]
        )
    before = database_contents(workspace)
    original = getattr(workspace, failure_point)

    def fail_after_writing(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected write failure")

    monkeypatch.setattr(workspace, failure_point, fail_after_writing)
    teach = workspace.teach_references if references else workspace.teach
    with pytest.raises(RuntimeError, match="injected write failure"):
        teach(learner, source, target, both=references)
    assert database_contents(workspace) == before


def test_recurrence_and_ordinary_queries_share_one_revision_and_rollback(
    workspace, cards, monkeypatch
):
    learner = workspace.create_learner("Shared query")["id"]
    workspace.enable_recurrence(learner)
    workspace.remember(learner, cards[0])
    before = database_contents(workspace)
    write = workspace._event
    connections = []

    def fail_on_comparison(db, identifier, kind, payload):
        connections.append(db)
        write(db, identifier, kind, payload)
        if kind == "recurrence_query":
            raise RuntimeError("comparison unavailable")

    monkeypatch.setattr(workspace, "_event", fail_on_comparison)
    with pytest.raises(RuntimeError, match="comparison unavailable"):
        workspace.recurrence_query(learner, cards[0], min_support=1)
    assert len(connections) == 2 and connections[0] is connections[1]
    assert database_contents(workspace) == before


def test_mixed_percept_and_memory_sources_replay_both_directions(workspace, cards):
    learner = workspace.create_learner("Typed lessons")["id"]
    left, right = [content_reference(workspace.percept_content(c), card_id=c) for c in cards[:2]]
    retained = workspace.remember_reference(learner, right)["reference"]
    result = workspace.teach_references(learner, left, retained, both=True, strength=0.6)
    assert [lesson["source_encoding"] for lesson in result["lessons"]] == [
        "incoming_pixels",
        "retained_memory",
    ]
    replayed = workspace.replay(learner, "Replay")["id"]
    assert state_digest(workspace, replayed) == state_digest(workspace, learner)


def test_forks_share_immutable_blobs_and_identical_images_are_stored_once(workspace, cards):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    before = database_contents(workspace)["blobs"]
    workspace.fork(learner, "Another learner")
    assert database_contents(workspace)["blobs"] == before
    workspace.add_card(workspace.card_image(cards[0]), "Duplicate")
    assert database_contents(workspace)["blobs"] == before


def test_incompatible_representation_namespace_is_rejected_without_mutation(workspace, codec):
    workspace.create_learner("Existing learner")
    before = database_contents(workspace)
    incompatible = copy(codec)
    incompatible.identity = ("f" * 64, codec.identity[1])
    with pytest.raises(ValueError, match="codec or format differs"):
        TeachingWorkspace(workspace.root, incompatible)
    assert database_contents(workspace) == before


def test_corrupted_saved_tensor_is_rejected_instead_of_used(workspace, cards):
    learner = workspace.create_learner("Learner")["id"]
    workspace.teach(learner, cards[0], cards[1])
    with workspace._transaction() as db:
        db.execute("UPDATE blobs SET data=? WHERE kind='tensor'", (b"corrupt",))
    before = database_contents(workspace)
    with pytest.raises(ValueError, match="checksum mismatch"):
        workspace.associate(learner, cards[0])
    assert database_contents(workspace) == before


def test_model_launch_metadata_survives_reopening_without_new_record(tmp_path, codec):
    record = {"path": "/recorded/model.pt", "sha256": codec.identity[1], "bytes": 1234}
    root = tmp_path / "metadata"
    assert TeachingWorkspace.saved_model_record(root) is None
    assert not root.exists()
    workspace = TeachingWorkspace(root, codec, model_record=record)
    expected = workspace.state()["model"]
    assert TeachingWorkspace.saved_model_record(root) == expected
    restarted = TeachingWorkspace(workspace.root, codec)
    assert restarted.state()["model"] == expected
    assert restarted.state()["model"]["path"] == record["path"]


def test_transparent_card_preview_is_exactly_the_white_composite_encoded(workspace, codec):
    image = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    image.putpixel((0, 0), (0, 0, 0, 255))
    image.putpixel((1, 0), (255, 0, 0, 128))
    output = io.BytesIO()
    image.save(output, format="PNG")
    original = output.getvalue()
    card = workspace.add_card(original, "Transparent image")
    assert workspace.card_image(card["id"]) == original
    with TestClient(viewer.create_app(workspace)) as client:
        response = client.get(card["url"])
        assert response.status_code == 200 and response.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(response.content)) as preview:
            assert preview.mode == "RGB"
            assert preview.getpixel((0, 0)) == (0, 0, 0)
            assert preview.getpixel((1, 0)) == (255, 127, 127)
            assert preview.getpixel((2, 0)) == (255, 255, 255)
    expected = torch.full((3, 80, 80), 255, dtype=torch.uint8)
    expected[:, 0, 0] = 0
    expected[:, 0, 1] = torch.tensor([255, 127, 127], dtype=torch.uint8)
    with workspace._transaction() as db:
        actual = workspace._encoded(db, card["id"])
    reference = codec.encode_dense(expected)
    assert torch.equal(actual.raw, reference.raw)
    assert torch.equal(actual.overview, reference.overview)


def test_animated_images_are_rejected_without_retaining_a_hidden_first_frame(workspace):
    output = io.BytesIO()
    Image.new("RGB", (80, 80), "red").save(
        output,
        format="PNG",
        save_all=True,
        append_images=[Image.new("RGB", (80, 80), "blue")],
        duration=100,
        loop=0,
    )
    before = database_contents(workspace)
    with TestClient(viewer.create_app(workspace)) as client:
        response = client.post(
            "/api/cards", json={"image": base64.b64encode(output.getvalue()).decode()}
        )
    assert response.status_code == 400 and "animated" in response.json()["detail"]
    assert database_contents(workspace) == before


def test_http_teaching_comparison_images_and_branching(workspace):
    with TestClient(viewer.create_app(workspace)) as client:
        learner_response = client.post("/api/learners", json={"name": "HTTP learner"})
        assert learner_response.status_code == 200
        learner = learner_response.json()["id"]
        cards = []
        for seed in (1, 2):
            data = image_bytes(seed)
            response = client.post(
                "/api/cards",
                json={
                    "image": "data:image/png;base64," + base64.b64encode(data).decode(),
                    "label": f"Card {seed}",
                    "annotation": {"kind": "typed-card", "text": "Observer text only"},
                },
            )
            assert response.status_code == 200
            card = response.json()
            cards.append(card["id"])
            original = client.get(card["url"])
            assert original.status_code == 200 and original.content == data
            assert original.headers["content-type"] == "image/png"
        prefix = f"/api/learners/{learner}"
        empty = client.post(prefix + "/associate", json={"card_id": cards[0]})
        assert empty.status_code == 200 and empty.json()["matches"] == []
        taught = client.post(prefix + "/teach", json={"source": cards[0], "target": cards[1]})
        assert taught.status_code == 200 and taught.json()["episodes"] == 2
        associated = client.post(prefix + "/associate", json={"card_id": cards[0]})
        assert associated.status_code == 200
        assert associated.json()["activated_lessons"]
        recalled = client.get(associated.json()["matches"][0]["image_url"])
        assert recalled.status_code == 200
        with Image.open(io.BytesIO(recalled.content)) as image:
            assert image.size == (80, 80) and image.format == "PNG"
        compared = client.post(prefix + "/compare", json={"left": cards[0], "right": cards[1]})
        assert compared.status_code == 200
        assert compared.json()["status"] == "compared"
        assert compared.json()["strongest_matches"]
        for collection in ("matches", "differences"):
            assert compared.json()[collection]
            for pair in compared.json()[collection]:
                for side in ("left", "right"):
                    y, x, height, width = pair[side]
                    assert 0 <= y < 80 and 0 <= x < 80
                    assert 0 < height <= 80 - y and 0 < width <= 80 - x
        checkpoint = client.post(prefix + "/checkpoint", json={"name": "Taught"})
        assert checkpoint.status_code == 200
        fork = client.post(
            prefix + "/fork",
            json={"name": "Fork", "checkpoint_id": checkpoint.json()["id"], "variant": "broad"},
        )
        assert fork.status_code == 200 and fork.json()["variant"] == "broad"
        detail = client.get(prefix).json()
        revoked = client.post(
            prefix + "/revoke", json={"lesson_id": detail["lessons"][0]["lesson_id"]}
        )
        assert revoked.status_code == 200 and revoked.json()["lessons"] == 0
        replay = client.post(prefix + "/replay", json={"name": "Replay"})
        assert replay.status_code == 200 and replay.json()["lessons"] == 0
        assert len(client.get("/api/state").json()["learners"]) == 3
        assert client.get(f"{prefix}/memory/999/image").status_code == 404


def test_http_invalid_inputs_fail_without_changing_learners(workspace, cards):
    learner = workspace.create_learner("Learner")["id"]
    prefix = f"/api/learners/{learner}"
    before = database_contents(workspace)
    invalid = [
        ("/api/learners", {"name": ""}, 400),
        ("/api/learners", {"name": "Other", "variant": "unknown"}, 400),
        ("/api/learners", {"name": "Other", "variant": []}, 400),
        ("/api/cards", {"image": "not base64!"}, 400),
        ("/api/cards", {"image": base64.b64encode(b"not an image").decode()}, 400),
        (prefix + "/associate", {"card_id": cards[0], "top_k": 0}, 400),
        (prefix + "/associate", {"card_id": cards[0], "top_k": True}, 400),
        (prefix + "/associate", {"card_id": cards[0], "teaching": "false"}, 400),
        (prefix + "/teach", {"source": cards[0], "target": cards[1], "strength": -1}, 400),
        (prefix + "/teach", {"source": cards[0], "target": cards[1], "both": "false"}, 400),
        (prefix + "/remember", {"card_id": "missing"}, 404),
        (prefix + "/remember", {"card_id": []}, 400),
        (prefix + "/teach", {"source": {}, "target": cards[1]}, 400),
        (prefix + "/compare", {"left": cards[0], "right": "missing"}, 404),
        (prefix + "/fork", {"name": "Fork", "checkpoint_id": "missing"}, 404),
    ]
    with TestClient(viewer.create_app(workspace)) as client:
        for path, body, status in invalid:
            response = client.post(path, json=body)
            assert response.status_code == status, (path, body, response.text)
            assert database_contents(workspace) == before


def test_http_rejects_cross_origin_writes_and_untrusted_hosts(workspace):
    before = database_contents(workspace)
    with TestClient(viewer.create_app(workspace)) as client:
        for headers in (
            {"Origin": "https://attacker.example"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            response = client.post("/api/learners", json={"name": "Blocked"}, headers=headers)
            assert response.status_code == 403
        assert client.get("/api/state", headers={"Host": "attacker.example"}).status_code == 400
        assert client.post("/api/learners", content="{}").status_code == 415
    assert database_contents(workspace) == before


def test_http_and_image_resource_bounds_are_enforced_before_state_changes(workspace, monkeypatch):
    before = database_contents(workspace)
    with TestClient(viewer.create_app(workspace)) as client:
        image = Image.new("RGB", (4097, 1))
        output = io.BytesIO()
        image.save(output, format="PNG")
        response = client.post(
            "/api/cards", json={"image": base64.b64encode(output.getvalue()).decode()}
        )
        assert response.status_code == 400 and "4096" in response.json()["detail"]
        monkeypatch.setattr(viewer, "MAX_REQUEST_BYTES", 64)
        response = client.post("/api/learners", json={"name": "x" * 100})
        assert response.status_code == 413
    assert database_contents(workspace) == before
