"""Observed-evidence retention and working ownership, independent of visual quality."""

from copy import deepcopy

import pytest
import torch

from cliste.native import persistence, revisable
from cliste.core.tensors import content_digest
from cliste.native.life import NativeLife
from cliste.native.mind import NativeMind
from cliste.core.snapshot_io import digest
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def glimpse(pixels, x):
    mask = torch.zeros_like(pixels, dtype=torch.bool)
    mask[:, :, x : x + 72] = True
    return pixels, mask


def directed(monkeypatch, statuses):
    sequence = iter(statuses)

    def score(mind, vectors, fields, records, fingerprints):
        status, episode = next(sequence)
        return dict(status=status, candidate=0, episode=episode, alignments=[], independent=[])

    monkeypatch.setattr(revisable, "_score", score)


def test_pending_fields_survive_unrelated_intake_restart_without_pixels(codec):
    pixels = picture(1, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.observe(pixels)
    mind.begin_scene_recall()
    first = mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    assert first["total_field_count"] == 1
    saved = mind.scene_recall_state()
    mind.observe(picture(3))
    restored = NativeMind.from_state(codec, mind.state())
    assert content_digest(restored.scene_recall_state()["vectors"]) == content_digest(
        saved["vectors"]
    )
    assert restored.size == 2 and restored.working.episode == 1
    second = restored.observe_scene(*glimpse(pixels, 96), max_fields=1)
    assert second["total_field_count"] == 2
    assert restored.state()["schema"] == 5 and restored.state()["base_schema"] == 2
    evidence = restored.scene_recall_state()
    assert set(evidence) == {
        "namespace",
        "max_fields",
        "input_shape",
        "fields",
        "vectors",
        "hypothesis",
        "observations",
        "owns_working",
        "owned_working_digest",
    }
    assert evidence["vectors"].dtype == torch.complex64 and evidence["vectors"].shape == (
        2,
        codec.dim,
    )
    evidence["vectors"].zero_()
    assert restored.scene_recall_state()["vectors"].norm() > 0
    restored.end_scene_recall()
    assert restored.scene_recall_state() is None and restored.state()["schema"] == 2


def test_repeat_and_overlap_do_not_inflate_evidence_or_confidence(codec):
    pixels = picture(2, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.observe(pixels)
    mind.begin_scene_recall(max_fields=2)
    first = mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    before = mind.scene_recall_state()["vectors"]
    repeated = mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    assert repeated["added_field_count"] == 0 and repeated["ignored_overlap_count"] == 1
    assert not repeated["evidence_changed"] and repeated["reevaluated"]
    assert repeated["top_score"] == first["top_score"] and repeated["margin"] == first["margin"]
    assert torch.equal(before, mind.scene_recall_state()["vectors"])
    mind.observe_scene(*glimpse(pixels, 96), max_fields=1)
    capped = mind.observe_scene(*glimpse(pixels, 192), max_fields=1)
    assert capped["ignored_capacity_count"] == 1 and capped["total_field_count"] == 2


@pytest.mark.parametrize("intervening", ["none", "intake", "query", "hold_release", "edit"])
def test_retraction_only_removes_owned_unheld_work(codec, monkeypatch, intervening):
    pixels = picture(2, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.observe_batch([pixels, picture(3, 72, 264)])
    directed(monkeypatch, [("accepted", 0), ("inconsistent", None)])
    mind.begin_scene_recall()
    first = mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    assert first["working_action"] == "installed" and mind.working.episode == 0
    if intervening == "intake":
        mind.observe(picture(9))
    elif intervening == "query":
        mind.recall_episode(1)
    elif intervening == "hold_release":
        mind.hold()
        mind.release()
    elif intervening == "edit":
        mind.blend_working(1, 0.3)
    before = mind.working
    # Ownership survives legitimate restart, and hold revocation survives too.
    mind = NativeMind.from_state(codec, mind.state())
    preserved = content_digest(mind.working.content.state())
    second = mind.observe_scene(*glimpse(pixels, 96), max_fields=1)
    assert second["previous_status"] == "accepted" and second["status"] == "inconsistent"
    if intervening == "none":
        assert second["working_action"] == "retracted" and mind.working is None
    else:
        assert second["working_action"] == "preserved"
        assert content_digest(mind.working.content.state()) == preserved
        assert mind.working.episode == before.episode


def test_held_work_not_overwritten_by_accepted_hypothesis(codec, monkeypatch):
    pixels = picture(4, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.observe_batch([pixels, picture(5)])
    mind.hold()
    before = mind.working
    mind.begin_scene_recall()
    directed(monkeypatch, [("accepted", 0)])
    result = mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    assert result["status"] == "accepted" and result["working_action"] == "preserved"
    assert mind.working is before and not result["owns_working"]


@pytest.mark.parametrize(
    "bad", ["namespace", "nan", "overlap", "shape", "owner", "fields", "capacity"]
)
def test_malformed_saved_evidence_is_rejected(codec, bad):
    pixels = picture(4, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.observe(pixels)
    mind.begin_scene_recall()
    mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    saved = mind.state()
    context = saved["scene_recall"]
    if bad == "namespace":
        context["namespace"]["identity"][0] = "a" * 64
    elif bad == "nan":
        context["vectors"][0, 0] = float("nan")
    elif bad == "overlap":
        context["fields"].append(deepcopy(context["fields"][0]))
        context["vectors"] = context["vectors"].repeat(2, 1)
    elif bad == "shape":
        context["input_shape"] = [3, 5, 5]
    elif bad == "owner":
        context["owns_working"] = True
        context["owned_working_digest"] = "a" * 64
    elif bad == "fields":
        context["pixels"] = pixels
    else:
        context["max_fields"] = 9
    with pytest.raises(ValueError):
        NativeMind.from_state(codec, saved)


def test_canvas_error_does_not_change_state(codec):
    pixels = picture(4, 72, 264)
    mind = NativeMind(codec, max_patterns=8)
    mind.begin_scene_recall()
    mind.observe_scene(*glimpse(pixels, 0), max_fields=1)
    before = content_digest(mind.state())
    other = picture(5)
    with pytest.raises(ValueError, match="same native canvas"):
        mind.observe_scene(other, torch.ones_like(other), max_fields=1)
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize("operation", ["begin", "observe", "end"])
def test_durable_scene_operation_rolls_back_on_failed_save(tmp_path, codec, monkeypatch, operation):
    path = tmp_path / "codec.pt"
    mind, _, name = persistence.birth(tmp_path / "life", path, digest(path), max_patterns=8)
    pixels = picture(5, 72, 264)
    mind.observe(pixels)
    life = NativeLife(mind, tmp_path / "life")
    life.last_snapshot = persistence.save(life.home, mind)
    if operation != "begin":
        life.begin_scene_recall()
    before = content_digest(mind.state())
    snapshot = life.last_snapshot

    def fail():
        raise RuntimeError("injected save failure")

    monkeypatch.setattr(life, "_save", fail)
    with pytest.raises(RuntimeError, match="injected save"):
        if operation == "begin":
            life.begin_scene_recall()
        elif operation == "end":
            life.end_scene_recall()
        else:
            life.observe_scene(*glimpse(pixels, 0), max_fields=1)
    assert content_digest(mind.state()) == before
    assert (life.home / "snapshots/LATEST").read_text().strip() == snapshot
