import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cliste import cli
from cliste.life import fixed_frame_snapshot as perceptual_snapshot
from cliste.life.fixed_frame import fixed_frame
from cliste.life.perceptual import image_tensor
from perception_reference import write_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    write_checkpoint(path)
    return path


@pytest.fixture(autouse=True)
def in_process_cpu_commands(monkeypatch):
    # These argument/error tests share pytest's process with core CUDA tests. The
    # full command sequence below uses fresh processes and the real startup settings.
    monkeypatch.setattr(cli, "_perceptual_device", lambda args: "cpu")


def run(home, *args):
    return cli.main(["--home", str(home), "--device", "cpu", *map(str, args)])


def files(path):
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


def test_preprocessing_matches_declared_crop_box_rgb_and_layout():
    pixels = np.random.default_rng(81).integers(0, 256, (97, 140, 4), dtype=np.uint8)
    source = Image.fromarray(pixels)
    data = io.BytesIO()
    source.save(data, format="PNG")
    expected = np.asarray(
        source.convert("RGB").crop((21, 0, 118, 97)).resize((64, 64), Image.Resampling.BOX)
    )
    actual = image_tensor(data.getvalue())
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    assert torch.equal(actual, torch.from_numpy(expected.copy()).permute(2, 0, 1).float() / 255)


def test_separate_commands_continue_without_sources_or_observer(tmp_path, checkpoint):
    home = tmp_path / "life"
    source = tmp_path / "input.png"
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (73, 81, 3), dtype=np.uint8)).save(
        source
    )

    def process(*args):
        completed = subprocess.run(
            [
                str(Path(sys.executable).with_name("cliste")),
                "--home",
                str(home),
                "--device",
                "cpu",
                *map(str, args),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        )
        assert completed.returncode == 0, completed.stderr

    process("birth", "--perceptual", checkpoint)
    process("see", source, "--ticks", 73)
    previous = perceptual_snapshot.load(home)
    before = previous.state()
    raws_before = fixed_frame(previous).raws()
    source.unlink()
    checkpoint.unlink()
    shutil.rmtree(home / "observer")
    process("recall", "--episode", 0)
    restored = perceptual_snapshot.load(home)
    assert restored.size == 1 and restored.working_origin == "recalled"
    assert restored.state()["memory"]["digest"] == before["memory"]["digest"]
    hashes = files(home)
    process("render", "--out", tmp_path / "render.png")
    assert files(home) == hashes
    assert Image.open(tmp_path / "render.png").size == (64, 64)
    Image.new("RGB", (50, 90), (23, 72, 108)).save(source)
    process("see", source)
    continued = perceptual_snapshot.load(home)
    assert continued.size == 2 and continued.working_origin == "observed"
    assert torch.equal(fixed_frame(continued).raws()[:1], raws_before)
    assert len(perceptual_snapshot.complete_snapshots(home)) == 3


@pytest.mark.parametrize(
    "options",
    [
        ["--grey"],
        ["--grid", "4"],
        ["--word-space"],
        ["--second-fade", "0.2"],
        ["--innate", "elsewhere.pt"],
        ["--keep", "0"],
    ],
)
def test_bad_birth_arguments_leave_no_home(tmp_path, checkpoint, options):
    home = tmp_path / "life"
    assert run(home, "birth", "--perceptual", checkpoint, *options) == 2
    assert not home.exists()


def test_errors_do_not_publish_new_state(tmp_path, checkpoint, capsys):
    home = tmp_path / "life"
    assert run(home, "birth", "--perceptual", checkpoint) == 0
    before = files(home)
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    for args in [
        ("see", bad),
        ("see", tmp_path / "absent"),
        ("recall", "--episode", 0),
        ("render", "--out", tmp_path / "out.png"),
        ("sleep",),
        ("birth", "--perceptual", checkpoint),
    ]:
        assert run(home, *args) != 0
        assert files(home) == before
    assert "core command" in capsys.readouterr().err


def test_saved_action_is_reported_when_observer_log_fails(tmp_path, checkpoint):
    home = tmp_path / "life"
    assert run(home, "birth", "--perceptual", checkpoint) == 0
    shutil.rmtree(home / "observer")
    (home / "observer").write_text("cannot create a log directory here")
    source = tmp_path / "input.png"
    Image.new("RGB", (64, 64)).save(source)
    with pytest.warns(RuntimeWarning, match="was saved"):
        assert run(home, "see", source) == 0
    assert perceptual_snapshot.load(home).size == 1


def test_options_after_command_and_core_home_guard(tmp_path, checkpoint):
    home = tmp_path / "life"
    assert (
        cli.main(["birth", "--perceptual", str(checkpoint), "--home", str(home), "--device", "cpu"])
        == 0
    )
    core = tmp_path / "core"
    assert run(core, "birth", "--grid", 4) == 0
    before = files(core)
    assert run(core, "see", tmp_path / "absent.png") == 2
    assert files(core) == before
    event = json.loads((home / "observer" / "log.jsonl").read_text())
    assert event["kind"] == "perceptual-birth" and event["dim"] == 16
