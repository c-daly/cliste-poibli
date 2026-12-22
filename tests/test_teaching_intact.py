"""The tab supplies examples, the installed learner returns all qualifying experiences."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from cliste.viewer.teaching import create_app


def test_intact_teaching_is_contextual_and_isolated(tmp_path):
    with TestClient(create_app(SimpleNamespace(root=tmp_path))) as client:

        def recall(history, *cues):
            result = client.post("/api/intact", json=dict(history=history, cues=cues))
            assert result.status_code == 200
            assert result.json()["width"] == 2048
            return sorted(result.json()["matches"])

        examples = [["rain", "猫", "猫"], ["street", "rain"], ["street", "sun"]]
        history = []
        assert recall(history, "rain") == []
        for parts in examples:
            result = client.post("/api/intact", json=dict(history=history, teach=parts))
            assert result.json() == dict(taught=parts, width=2048)
            history.append(result.json()["taught"])
        for rows in (history, history[::-1]):
            assert recall(rows, "rain") == sorted(examples[:2])
            assert recall(rows, "rain", "street") == [examples[1]]
            assert recall(rows, "street", "rain") == [examples[1]]
            assert recall(rows, "sun", "猫") == []
        assert recall([], "rain") == []
        for bad in ([], [" "], [123], ["猫" * 11], ["a"] * 5):
            assert client.post("/api/intact", json=dict(history=[], teach=bad)).status_code == 400
        full = [examples[1]] * 16
        assert recall(full, "rain") == full
        for invalid in (
            dict(history=full, teach=["one more"]),
            dict(history=full + history, cues=["rain"]),
            dict(history=[["x" * 32]], cues=["x"]),
            dict(history=history, teach=["sun"], cues=["sun"]),
        ):
            assert client.post("/api/intact", json=invalid).status_code == 400
    assert not list(tmp_path.iterdir())
