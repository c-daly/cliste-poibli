"""Durable accumulated evidence including refusal and publication failures."""

import json

from PIL import Image
import pytest
import torch

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.core.tensors import content_digest
from cliste.life.visual.runtime import NativeLife
from cliste.core.snapshot_io import digest
from test_native_revisable import glimpse
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def setup_life(tmp_path):
    checkpoint = tmp_path / "codec.pt"
    mind, _, _ = persistence.birth(
        tmp_path / "life", checkpoint, digest(checkpoint), max_patterns=8
    )
    pixels = picture(12, 72, 264)
    mind.observe(pixels)
    life = NativeLife(mind, tmp_path / "life")
    life.last_snapshot = persistence.save(life.home, mind)
    return life, pixels


def test_cli_glimpses_survive_separate_commands_and_end_keeps_work(tmp_path, codec, capsys):
    life, pixels = setup_life(tmp_path)
    args = ["--home", str(life.home)]
    begun = cli.main([*args, "begin-scene", "--max-fields", "3"])
    assert begun["status"] == "begun"
    image = tmp_path / "presented.png"
    mask_path = tmp_path / "visibility.png"
    output = tmp_path / "remembered.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(image)
    results = []
    for x in (0, 96):
        mask = glimpse(pixels, x)[1]
        Image.fromarray((mask[0].to(torch.uint8) * 255).numpy()).save(mask_path)
        results.append(
            cli.main(
                [
                    *args,
                    "observe-scene",
                    str(image),
                    str(mask_path),
                    "--max-fields",
                    "1",
                    "--render",
                    str(output),
                ]
            )
        )
    assert [row["total_field_count"] for row in results] == [1, 2]
    assert results[-1]["status"] == "accepted" and output.is_file()
    restored, _, _ = persistence.load(life.home)
    before = content_digest(restored.working.content.state())
    cli.main([*args, "end-scene"])
    restored, _, _ = persistence.load(life.home)
    assert restored.perception.scene_recall_state() is None
    assert content_digest(restored.working.content.state()) == before
    capsys.readouterr()
    status = cli.main([*args, "status"])
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(status))
    assert status["scene_recall"] is None


@pytest.mark.parametrize("failure", ["decode", "write", "save", "post_pointer"])
def test_observation_failure_reconciles_evidence_and_work(tmp_path, codec, monkeypatch, failure):
    life, pixels = setup_life(tmp_path)
    life.begin_scene_recall()
    before = content_digest(life.mind.state())
    previous = life.last_snapshot
    output = tmp_path / "answer.png"
    output.write_bytes(b"previous image")

    def fail(*args, **kwargs):
        if failure == "write":
            args[1].write_bytes(b"partial")
        raise RuntimeError("injected evidence failure")

    if failure == "decode":
        monkeypatch.setattr(life.mind.perception, "render_working", fail)
    elif failure == "write":
        monkeypatch.setattr("cliste.life.visual.runtime.write_image", fail)
    elif failure == "save":
        monkeypatch.setattr(life, "_save", fail)
    else:
        save = life._save

        def saved_then_fail():
            save()
            raise RuntimeError("injected evidence failure")

        monkeypatch.setattr(life, "_save", saved_then_fail)
    with pytest.raises(RuntimeError, match="injected evidence failure"):
        life.observe_scene(*glimpse(pixels, 0), max_fields=1, render=output)
    if failure == "post_pointer":
        assert life.last_snapshot != previous
        assert len(life.mind.perception.scene_recall_state()["fields"]) == 1
        assert life.mind.perception.scene_recall_state()["owns_working"]
        assert content_digest(life.mind.state()) == content_digest(
            persistence.load(life.home)[0].state()
        )
    else:
        assert life.last_snapshot == previous and content_digest(life.mind.state()) == before
    assert output.read_bytes() == b"previous image"
    assert not list(tmp_path.glob(".answer.png.*.png"))


def test_failed_hold_keeps_retraction_ownership(tmp_path, codec, monkeypatch):
    life, pixels = setup_life(tmp_path)
    life.begin_scene_recall()
    life.observe_scene(*glimpse(pixels, 0), max_fields=1)
    before = content_digest(life.mind.state())

    def fail():
        raise RuntimeError("hold save failed")

    monkeypatch.setattr(life, "_save", fail)
    with pytest.raises(RuntimeError, match="hold save failed"):
        life.hold()
    assert content_digest(life.mind.state()) == before
    assert life.mind.perception.scene_recall_state()["owns_working"]
