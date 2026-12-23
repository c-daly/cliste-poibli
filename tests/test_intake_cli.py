import hashlib
import json
import shutil

import pytest
import torch
from PIL import Image

from cliste import cli
from cliste.life import fixed_frame_snapshot as perceptual_snapshot
from cliste.life.fixed_frame import fixed_frame
from cliste.life.lock import home_lock
from cliste.life.perceptual import PerceptualLife
from perception_reference import write_checkpoint


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_perceptual_device", lambda args: "cpu")
    model = tmp_path / "model.pt"
    write_checkpoint(model)
    home = tmp_path / "life"

    def command(*args):
        return cli.main(["--home", str(home), "--device", "cpu", *map(str, args)])

    assert command("birth", "--perceptual", model) == 0
    folder = tmp_path / "photos"
    folder.mkdir()
    for i in range(6):
        Image.new("RGB", (64, 80), (i * 33, 74, 192)).save(folder / f"{i}.png")
    return home, folder, command


def hashes(home):
    return {
        str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in home.rglob("*")
        if p.is_file()
    }


def test_cli_resume_with_missing_observer_and_relocated_source(runtime, tmp_path):
    home, folder, command = runtime
    assert command("ingest", folder, "--max-batches", 1) == 0
    before, cursor, _ = perceptual_snapshot.load_bundle_named(home)
    assert before.size == 4 and cursor.next_ordinal == 4
    shutil.rmtree(home / "observer")
    assert command("pause", "--ticks", 50) == 0
    assert command("recall", "--episode", 0) == 0
    after, continued, _ = perceptual_snapshot.load_bundle_named(home)
    assert continued == cursor
    assert torch.equal(fixed_frame(before).raws(), fixed_frame(after).raws())
    assert torch.equal(before.contexts, after.contexts)
    assert not torch.equal(before.context.vector, after.context.vector)
    saved = hashes(home)
    assert command("render", "--out", tmp_path / "readback.png") == 0
    assert hashes(home) == saved
    moved = tmp_path / "moved"
    folder.rename(moved)
    assert command("ingest", moved, "--resume") == 0
    final, cursor, _ = perceptual_snapshot.load_bundle_named(home)
    assert final.size == 6 and cursor.status == "complete"
    assert torch.equal(fixed_frame(before).raws(), fixed_frame(final).raws()[:4])
    assert len(perceptual_snapshot.complete_snapshots(home)) == 3
    manifest = json.loads(
        (home / "snapshots" / perceptual_snapshot.latest_name(home) / "manifest.json").read_text()
    )
    assert manifest["format"] == 10 and "intake.json" in manifest["sha256"]


def test_busy_life_and_invalid_options_do_not_modify_it(runtime, tmp_path, capsys):
    home, folder, command = runtime
    before = hashes(home)
    with home_lock(home):
        assert command("ingest", folder) == 2
        assert command("render", "--out", tmp_path / "out.png") == 2
    for args in [
        ("ingest", folder, "--resume"),
        ("pause", "--ticks", -1),
        ("ingest", folder, "--every", 2),
        ("ingest", folder, "--batch-size", 0),
    ]:
        assert command(*args) == 2
    assert hashes(home) == before
    assert "busy" in capsys.readouterr().err


def test_mind_only_adapter_cannot_silently_drop_saved_intake(runtime):
    home, folder, command = runtime
    assert command("ingest", folder, "--max-batches", 1) == 0
    before = hashes(home)
    mind = perceptual_snapshot.load(home)
    adapter = PerceptualLife(mind, home)
    with pytest.raises(ValueError, match="preserved"):
        adapter.recall(0)
    assert hashes(home) == before
    _, cursor, _ = perceptual_snapshot.load_bundle_named(home)
    assert cursor.admitted == 4


def test_forced_stop_after_publication_reports_actual_durable_pair(runtime, monkeypatch, capsys):
    home, folder, command = runtime
    original = perceptual_snapshot._fsync_dir
    calls = 0

    def interrupt_after_pointer(path):
        nonlocal calls
        original(path)
        if path == home / "snapshots":
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt

    monkeypatch.setattr(perceptual_snapshot, "_fsync_dir", interrupt_after_pointer)
    assert command("ingest", folder, "--max-batches", 1) == 130
    mind, cursor, name = perceptual_snapshot.load_bundle_named(home)
    assert mind.size == 4 and cursor.next_ordinal == 4
    error = capsys.readouterr().err
    assert name in error and "next source ordinal 4" in error
