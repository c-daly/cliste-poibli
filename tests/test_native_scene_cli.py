"""Scene command publication and downstream use; visual quality is tested separately."""

import json

from PIL import Image
import pytest
import torch

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.life.visual.runtime import NativeLife
from cliste.life.visual.perception import VisualPerception
from cliste.core.snapshot_io import digest
from test_native_working_operations import codec, execution, picture  # noqa: F401

# Imported fixtures are deliberately used as parameters.
# ruff: noqa: F811


def populated(tmp_path, codec):
    home = tmp_path / "scene-life"
    checkpoint = tmp_path / "codec.pt"
    mind, _, _ = persistence.birth(home, checkpoint, digest(checkpoint), max_patterns=8)
    mind.observe_batch([picture(i, 160, 240) for i in range(3)], ticks=200)
    mind.recall_episode(2)
    mind.hold()
    name = persistence.save(home, mind)
    life = NativeLife(mind, home)
    life.last_snapshot = name
    return life


def files(tmp_path):
    pixels = picture(19, 160, 240)
    source, mask = tmp_path / "scene.png", tmp_path / "mask.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(source)
    Image.new("L", (240, 160), 255).save(mask)
    return [str(source), str(mask)]


def directed_scene(monkeypatch, *, accepted=True):
    def query(self, pixels, visibility, *, max_fields=4):
        assert pixels.shape == visibility.shape == (3, 160, 240)
        assert max_fields == 3
        if accepted:
            self.mind.recall_episode(0)
        return dict(
            status="accepted" if accepted else "ambiguous",
            candidate=0,
            episode=0 if accepted else None,
            translation=[48, 96],
            components=[0.71, 0.69],
        )

    monkeypatch.setattr(VisualPerception, "query_scene", query)


def test_scene_cli_persists_usable_work_then_temporal_step(tmp_path, codec, monkeypatch, capsys):
    life = populated(tmp_path, codec)
    directed_scene(monkeypatch)
    output = tmp_path / "answer.png"
    result = cli.main(
        [
            "--home",
            str(life.home),
            "query-scene",
            *files(tmp_path),
            "--max-fields",
            "3",
            "--render",
            str(output),
        ]
    )
    assert json.loads(capsys.readouterr().out) == result
    restored, _, name = persistence.load(life.home)
    assert restored.working.episode == 0 and restored.working_held
    assert name == result["snapshot"] and output.is_file()
    assert Image.open(output).size == (240, 160)
    continuation = cli.main(["--home", str(life.home), "step", "later"])
    assert continuation["status"] == "accepted" and continuation["episode"] == 1
    assert persistence.load(life.home)[0].working.episode == 1


def test_scene_cli_refusal_preserves_snapshot_work_and_output(tmp_path, codec, monkeypatch):
    life = populated(tmp_path, codec)
    directed_scene(monkeypatch, accepted=False)
    output = tmp_path / "answer.png"
    output.write_bytes(b"previous answer")
    result = cli.main(
        [
            "--home",
            str(life.home),
            "query-scene",
            *files(tmp_path),
            "--max-fields",
            "3",
            "--render",
            str(output),
        ]
    )
    restored, _, name = persistence.load(life.home)
    assert name == result["snapshot"] == life.last_snapshot
    assert restored.working.episode == 2
    assert output.read_bytes() == b"previous answer"
    assert "render" not in result


@pytest.mark.parametrize("failure", ["decode", "write", "save"])
def test_scene_failure_before_publication_rolls_back(tmp_path, codec, monkeypatch, failure):
    life = populated(tmp_path, codec)
    directed_scene(monkeypatch)
    previous, snapshot = life.mind.working, life.last_snapshot
    output = tmp_path / "answer.png"
    output.write_bytes(b"previous answer")

    def fail(*args, **kwargs):
        if failure == "write":
            args[1].write_bytes(b"partial")
        raise RuntimeError("injected scene failure")

    if failure == "decode":
        monkeypatch.setattr(life.mind.perception, "render_working", fail)
    elif failure == "write":
        monkeypatch.setattr("cliste.life.visual.runtime.write_image", fail)
    else:
        monkeypatch.setattr(life, "_save", fail)
    image = picture(19, 160, 240)
    with pytest.raises(RuntimeError, match="injected scene failure"):
        life.query_scene(
            image, torch.ones_like(image, dtype=torch.bool), max_fields=3, render=output
        )
    assert life.mind.working is previous
    assert (life.home / "snapshots/LATEST").read_text().strip() == snapshot
    assert output.read_bytes() == b"previous answer"
    assert not list(tmp_path.glob(".answer.png.*.png"))


def test_scene_cli_binary_mask_error_precedes_publication(tmp_path, codec):
    life = populated(tmp_path, codec)
    paths = files(tmp_path)
    Image.new("L", (240, 160), 127).save(paths[1])
    with pytest.raises(ValueError, match="black0"):
        cli.main(["--home", str(life.home), "query-scene", *paths])
    assert persistence.load(life.home)[2] == life.last_snapshot
