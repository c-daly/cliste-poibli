"""Optional recurrence uses native acquisition while preserving existing teaching histories."""

# Imported pytest fixtures are intentionally requested by their names in test parameters.
# ruff: noqa: F811

import io

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
import pytest

from cliste.core.tensors import content_digest
from cliste.life.teaching_workspace import TeachingWorkspace
from cliste.viewer.teaching import create_app
from test_teaching_workspace import (
    cards,  # noqa: F401
    codec,  # noqa: F401
    execution,  # noqa: F401
    image_bytes,
    matches,
    state_digest,
    workspace,  # noqa: F401
)


def retained_state(workspace, learner):
    with workspace._transaction() as db:
        loaded = workspace._load(db, learner)
        mind, teaching, cards = loaded.mind, loaded.teaching, loaded.cards
        return dict(
            memory=content_digest(mind.memory.state()),
            bank=content_digest(
                (
                    mind.perception.bank.vectors[: mind.perception.bank.n],
                    mind.perception.bank.slots[: mind.perception.bank.n],
                )
            ),
            teaching=content_digest(teaching.state()),
            cards=cards,
            recurrence=(
                content_digest(mind.perception.recurrence.state())
                if mind.perception.recurrence
                else None
            ),
        )


def test_opt_in_preserves_old_memories_and_teaching_then_acquires_new_occurrences(workspace, cards):
    learner = workspace.create_learner("Existing learner", "broad")["id"]
    workspace.teach(learner, cards[0], cards[1])
    before = retained_state(workspace, learner)
    before_response = matches(workspace.associate(learner, cards[2]))
    enabled = workspace.enable_recurrence(learner)
    assert enabled["variant"] == "broad"
    assert enabled["recurrence"]["enabled"]
    assert enabled["recurrence"]["older_memories"] == 2
    assert enabled["recurrence"]["occurrence_episodes"] == 0
    after = retained_state(workspace, learner)
    assert {key: value for key, value in after.items() if key != "recurrence"} == {
        key: value for key, value in before.items() if key != "recurrence"
    }
    assert matches(workspace.associate(learner, cards[2])) == before_response
    workspace.remember(learner, cards[0])
    assert workspace.learner(learner)["recurrence"]["occurrence_episodes"] == 0
    workspace.remember(learner, cards[2])
    status = workspace.learner(learner)["recurrence"]
    assert status["occurrence_episodes"] == 1
    assert status["older_memories"] == 2
    assert status["patterns"] > 0
    assert status["added_storage_bytes"] > 0


def test_query_is_non_acquiring_and_returns_decoded_memories_with_occurrence_geometry(
    workspace, cards
):
    learner = workspace.create_learner("Acquiring learner")["id"]
    workspace.enable_recurrence(learner)
    workspace.remember(learner, cards[0])
    before = state_digest(workspace, learner)
    result = workspace.recurrence_query(learner, cards[0], min_support=1)
    assert state_digest(workspace, learner) == before
    assert result["ordinary"]["matches"][0]["episode"] == 0
    for method in ("pieces", "arrangements"):
        assert result[method]["matches"], result
        match = result[method]["matches"][0]
        assert match["episode"] == 0 and match["card_id"] == cards[0]
        assert match["width"] == 80 and match["height"] == 80
        assert match["image_url"] == f"/api/learners/{learner}/memory/0/image"
        assert match["evidence"]
        for evidence in match["evidence"]:
            x, y, width, height = evidence["box"]
            assert 0 <= x < x + width <= 80
            assert 0 <= y < y + height <= 80
    with TestClient(create_app(workspace)) as client:
        response = client.post(
            f"/api/learners/{learner}/recurrence/query",
            json={"card_id": cards[0], "min_support": 1},
        )
        assert response.status_code == 200
        assert response.json()["arrangements"] == result["arrangements"]
        response = client.get(result["arrangements"]["matches"][0]["image_url"])
        assert response.status_code == 200 and response.headers["content-type"] == "image/png"
        assert response.content != workspace.card_image(cards[0])
    unsupported = workspace.recurrence_query(learner, cards[0], min_support=2)
    assert unsupported["ordinary"]["matches"]
    assert unsupported["pieces"]["matches"] == []
    assert unsupported["arrangements"]["matches"] == []
    assert state_digest(workspace, learner) == before


def test_pixel_source_audit_does_not_count_image_encoding_metadata_as_new_content(workspace):
    learner = workspace.create_learner("Source audit")["id"]
    workspace.enable_recurrence(learner)
    first = image_bytes(19)
    output = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("observer", "different words, identical pixels")
    with Image.open(io.BytesIO(first)) as image:
        image.save(output, format="PNG", pnginfo=metadata)
    a = workspace.add_card(first, "Source image")["id"]
    b = workspace.add_card(output.getvalue(), "A different label", {"word": "not supplied"})["id"]
    assert a != b
    workspace.remember(learner, a)
    workspace.remember(learner, b)
    status = workspace.learner(learner)["recurrence"]
    assert status["presentations"] == 2
    assert status["distinct_sources"] == 1
    assert status["repeated_presentations"] == 1
    before = workspace.recurrence_query(learner, a)
    with workspace._transaction() as db:
        db.execute("UPDATE cards SET label='Misleading words',annotation='No visual change'")
    after = workspace.recurrence_query(learner, a)
    assert before["pieces"] == after["pieces"]
    assert before["arrangements"] == after["arrangements"]


def test_reopen_fork_and_replay_preserve_optional_state_and_its_actual_acquisition_boundary(
    workspace, cards, codec
):
    learner = workspace.create_learner("Parent", "broad")["id"]
    workspace.remember(learner, cards[0])
    old_point = workspace.checkpoint(learner, "Before acquisition")["id"]
    workspace.enable_recurrence(learner)
    workspace.teach(learner, cards[1], cards[2])
    before = retained_state(workspace, learner)
    reopened = TeachingWorkspace(workspace.root, codec)
    assert retained_state(reopened, learner) == before
    branch = reopened.fork(learner, "With acquired structures")["id"]
    assert retained_state(reopened, branch) == before
    early = reopened.fork(learner, "Earlier state", checkpoint_id=old_point)
    assert not early["recurrence"]["enabled"]
    replay = reopened.replay(learner, "Replay same encounters")
    assert replay["variant"] == "broad"
    assert replay["recurrence"]["older_memories"] == 1
    assert replay["recurrence"]["occurrence_episodes"] == 2
    assert retained_state(reopened, replay["id"]) == before


def test_recurrence_http_rejects_invalid_requests_without_mutating_learner(workspace, cards):
    learner = workspace.create_learner("HTTP learner")["id"]
    prefix = f"/api/learners/{learner}/recurrence"
    with TestClient(create_app(workspace)) as client:
        before = state_digest(workspace, learner)
        assert client.post(f"{prefix}/query", json={"card_id": cards[0]}).status_code == 400
        assert (
            client.post(f"{prefix}/enable", json={"max_arrangements": 1000000}).status_code == 400
        )
        assert state_digest(workspace, learner) == before
        assert client.post(f"{prefix}/enable", json={}).status_code == 200
        before = state_digest(workspace, learner)
        assert client.post(f"{prefix}/enable", json={}).status_code == 400
        for body in (
            {"card_id": cards[0], "min_support": True},
            {"card_id": cards[0], "min_support": 0},
            {"card_id": cards[0], "top_k": True},
            {"card_id": cards[0], "top_k": 7},
        ):
            assert client.post(f"{prefix}/query", json=body).status_code == 400
        assert state_digest(workspace, learner) == before
        with pytest.raises(KeyError):
            workspace.enable_recurrence("missing")


def test_slow_alignment_keeps_ordinary_answers_and_does_not_revise_learning(
    workspace, cards, codec
):
    learner = workspace.create_learner("Slow visual association", "broad")["id"]
    workspace.enable_recurrence(learner)
    workspace.teach(learner, cards[0], cards[1])
    ordinary = workspace.recurrence_query(learner, cards[0], min_support=1)
    retained = retained_state(workspace, learner)
    detail = workspace.learner(learner)
    with TestClient(create_app(workspace)) as client:
        response = client.post(
            f"/api/learners/{learner}/recurrence/alignment",
            json={"card_id": cards[0], "min_support": 1},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        for method in ("ordinary", "pieces", "arrangements"):
            assert result[method] == ordinary[method]
        assert result["alignment"]["query"]["phases"] == 64
        assert result["alignment"]["timing"]["total_seconds"] > 0
        assert result["alignment"]["automatic_selection"] is False
        assert result["alignment"]["teaching_contributions"] is False
        assert result["aligned_pieces"]["matches"]
        for match in result["aligned_pieces"]["matches"]:
            assert len(match["sampling_offset"]) == 2
            assert match["image_url"].endswith(f"/memory/{match['episode']}/image")
            assert client.get(match["image_url"]).status_code == 200
    after = workspace.learner(learner)
    assert after["revision_id"] == detail["revision_id"]
    assert after["lessons"] == detail["lessons"]
    assert retained_state(workspace, learner) == retained
    event = after["events"][-1]
    assert event["kind"] == "recurrence_alignment_query"
    assert "phase_results" not in event["payload"]
    reopened = TeachingWorkspace(workspace.root, codec)
    assert retained_state(reopened, learner) == retained
    assert matches(reopened.associate(learner, cards[0]))[cards[1]]["teaching_score"] > 0


def test_slow_alignment_http_validates_without_querying_or_changing_state(
    workspace, cards, monkeypatch
):
    from cliste.life.visual.perception import VisualPerception

    learner = workspace.create_learner("Slow query validation")["id"]
    route = f"/api/learners/{learner}/recurrence/alignment"
    calls = []
    monkeypatch.setattr(
        VisualPerception, "associate_recurrence_alignment", lambda *a, **k: calls.append(k)
    )
    with TestClient(create_app(workspace)) as client:
        assert client.post(route, json={"card_id": cards[0]}).status_code == 400
        workspace.enable_recurrence(learner)
        before = retained_state(workspace, learner)
        for body in (
            {"card_id": cards[0], "min_support": True},
            {"card_id": cards[0], "min_support": 0},
            {"card_id": cards[0], "top_k": True},
            {"card_id": cards[0], "top_k": 7},
            {"card_id": cards[0], "phases": [[0, 0]]},
            {"card_id": cards[0], "expected_episode": 0},
        ):
            assert client.post(route, json=body).status_code == 400
        assert client.post(route, json={"card_id": "missing"}).status_code == 404
        assert not calls
        assert retained_state(workspace, learner) == before
