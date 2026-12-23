"""Two actual encoder versions, durable producer identities and publication failures."""

from copy import deepcopy
import json
import os
import subprocess
import sys

import pytest
import torch

from cliste.core.intake import IntakeCursor
from cliste.life.visual import persistence
from cliste.codecs.vision import NativeModel
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import content_digest
from cliste.life.visual.runtime import NativeLife
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.core.snapshot_io import digest
from cliste.codecs.codec_versions import make_trial_manifest, PERMISSIONS
from test_native_working_operations import (  # noqa: F401
    acquire_distinct_patterns,
    codec,
    execution,
    picture,
    readout_for,
)


def hashes(home):
    return {str(p.relative_to(home)): digest(p) for p in home.rglob("*") if p.is_file()}


def corrupt_producer(state, episode, checkpoint):
    """Relabel a complete retained encounter, including its embedded digest."""
    history = state["memory"]["history"]
    inner = history["state"]
    root = inner["occurrences"][episode]
    for slot in inner["links"][root]:
        member = inner["typed"][slot]
        member["producer"] = (member["producer"][0], checkpoint)
    history["digest"] = content_digest(inner)


@pytest.fixture
def prepared(codec, tmp_path):  # noqa: F811
    source = tmp_path / "accepted"
    mind, _, _ = persistence.birth(
        source, tmp_path / "codec.pt", codec.identity[1], max_patterns=16
    )
    mind.observe_batch([picture(1), picture(2)])
    acquire_distinct_patterns(mind)
    mind.recall_episode(0)
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    cursor = IntakeCursor(
        source_kind="folder",
        source_sha256="a" * 64,
        next_ordinal=2,
        admitted=2,
        status="paused",
        batch_size=1,
    )
    persistence.save(source, mind, intake=cursor)
    learned = NativeModel.load(
        tmp_path / "codec.pt", expected_sha256=codec.identity[1], component="encoder"
    )
    with torch.no_grad():
        learned._net.local.bias.add_(0.017)
    checkpoint = tmp_path / "candidate.pt"
    checksum = learned.save(checkpoint)
    candidate = FeatureCodec(NativeModel.load(checkpoint, expected_sha256=checksum))
    manifest = make_trial_manifest(
        mind.perception.codec,
        candidate,
        mind.perception.bank.vectors[: mind.perception.bank.n],
        mind.perception.bank.slots[: mind.perception.bank.n],
        protocol_sha256="b" * 64,
    )
    return source, mind, cursor, checkpoint, candidate, manifest


def fork(prepared, tmp_path, *, active="candidate", manifest=None):
    source, _, _, checkpoint, candidate, registered = prepared
    home = tmp_path / "trial"
    mind, cursor, name = persistence.fork_codec_trial(
        source,
        home,
        checkpoint,
        candidate.identity[1],
        registered if manifest is None else manifest,
        active=active,
    )
    life = NativeLife(mind, home, intake=cursor)
    life.last_snapshot = name
    return home, life


def test_trial_fork_preserves_source_and_actual_producers(prepared, tmp_path):
    source, original, cursor, _, candidate, _ = prepared
    before = hashes(source)
    retained = content_digest(original.perception.history.episodes)
    held = content_digest(original.working.content.state())
    home, life = fork(prepared, tmp_path)
    assert hashes(source) == before
    assert sorted(p.name for p in home.glob("*.pt")) == ["candidate-checkpoint.pt", "checkpoint.pt"]
    assert life.mind.perception.identity == original.perception.identity
    assert life.mind.perception.acquisition_codec.identity == candidate.identity
    assert content_digest(life.mind.perception.history.episodes) == retained
    assert content_digest(life.mind.working.content.state()) == held
    life.mind.observe(picture(3))
    assert content_digest(life.mind.perception.history.episodes[:2]) == retained
    assert content_digest(life.mind.working.content.state()) == held
    record = life.mind.perception.history.episodes[-1]
    assert (record["state_sha256"], record["checkpoint_sha256"]) == candidate.identity
    life.intake = None
    life._save()
    loaded, actual_cursor, _ = persistence.load(home)
    assert actual_cursor is None and cursor is not None
    assert content_digest(loaded.state()) == content_digest(life.mind.state())
    assert loaded.perception.active_acquisition == "candidate"
    assert torch.equal(loaded.perception.render_working(), original.perception.render_working())
    assert hashes(source) == before


@pytest.mark.parametrize("active", ["original", "candidate"])
def test_real_process_restart_restores_active_work_and_exact_undo(prepared, tmp_path, active):
    home, life = fork(prepared, tmp_path, active=active)
    expected = content_digest(life.mind.state())
    life.mind.perception.undo_working()
    undone = content_digest(life.mind.working.content.state())
    script = """
import json, sys, torch
from cliste.codecs.perception import configure_perceptual_execution
from cliste.life.visual.persistence import load
from cliste.core.tensors import content_digest
configure_perceptual_execution()
torch.set_num_threads(2)
mind, cursor, name = load(sys.argv[1])
before = content_digest(mind.state())
rendered = content_digest(mind.perception.render_working())
mind.perception.undo_working()
print(json.dumps(dict(before=before, undone=content_digest(mind.working.content.state()),
active=mind.perception.active_acquisition, cursor=cursor.to_dict(), rendered=rendered)))
"""
    process = subprocess.run(
        [sys.executable, "-c", script, str(home)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    result = json.loads(process.stdout)
    assert result["before"] == expected and result["undone"] == undone
    assert result["active"] == active and result["cursor"] == life.intake.to_dict()


def test_candidate_edit_readout_provenance_restart_and_undo(prepared, tmp_path):
    home, life = fork(prepared, tmp_path)
    life.mind.release()
    life.mind.observe(picture(4))
    life.intake = None
    original = content_digest(life.mind.working.content.state())
    retained = content_digest(life.mind.perception.history.episodes)
    life.exchange_features(0, [1, 3], handles=[0, 1])
    changed = content_digest(life.mind.working.content.state())
    assert changed != original
    readout = readout_for(life.mind, tmp_path)
    life.exchange_features(0, [3, 5], readout=readout)
    operation = life.mind.working.provenance["operation"]
    assert operation["readout_producer"] == list(prepared[4].identity)
    assert operation["readout"]["codec"] == list(prepared[1].perception.identity)
    restored, _, _ = persistence.load(home)
    assert content_digest(restored.state()) == content_digest(life.mind.state())
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == changed
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == original
    assert content_digest(restored.perception.history.episodes) == retained
    with pytest.raises(ValueError, match="codec identit"):
        restored.perception.blend_working(0, 0.5)


def test_candidate_readout_without_permission_refuses_without_mutation(prepared, tmp_path):
    manifest = deepcopy(prepared[-1])
    manifest["permissions"] = sorted(PERMISSIONS - {"candidate_readout"})
    _, life = fork(prepared, tmp_path, manifest=manifest)
    life.mind.release()
    life.mind.observe(picture(4))
    readout = readout_for(life.mind, tmp_path)
    before = content_digest(life.mind.state())
    with pytest.raises(ValueError, match="permit"):
        life.mind.perception.exchange_features(0, [3, 5], readout=readout)
    assert content_digest(life.mind.state()) == before


@pytest.mark.parametrize("producer", ["original", "candidate"])
def test_rehashed_constructed_work_cannot_relabel_a_registered_producer(
    prepared, tmp_path, producer
):
    from test_native_working_operations import rehash_working

    _, life = fork(prepared, tmp_path)
    target = prepared[4].identity
    if producer == "candidate":
        life.mind.release()
        life.mind.observe(picture(4))
        life.mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
        target = prepared[1].perception.identity
    state = life.mind.state()
    state["working"]["content"]["state_sha256"] = target[0]
    state["working"]["content"]["checkpoint_sha256"] = target[1]
    rehash_working(state["working"])
    with pytest.raises(ValueError, match="producer"):
        restore_visual_mind(life.mind.perception.codec, state, candidate_codec=prepared[4])


def test_original_fallback_preserves_candidate_records_and_matched_cursor(prepared, tmp_path):
    home, life = fork(prepared, tmp_path)
    life.mind.release()
    life.mind.observe(picture(5))
    life.intake = None
    before = content_digest(life.mind.perception.history.episodes)
    work = content_digest(life.mind.working.content.state())
    life.select_acquisition("original")
    restored, cursor, _ = persistence.load(home)
    assert cursor is None and restored.perception.active_acquisition == "original"
    assert restored.perception.acquisition_codec.identity == prepared[1].perception.identity
    assert content_digest(restored.perception.history.episodes) == before
    assert content_digest(restored.working.content.state()) == work
    assert torch.equal(restored.perception.render_working(), life.mind.perception.render_working())
    restored.observe(picture(6))
    assert (
        restored.perception.history.episodes[-1]["checkpoint_sha256"]
        == prepared[1].perception.identity[1]
    )


@pytest.mark.parametrize("damage", ["checkpoint", "manifest_pair", "third_version"])
def test_changed_or_missing_trial_dependencies_are_refused(prepared, tmp_path, damage):
    home, life = fork(prepared, tmp_path)
    if damage == "checkpoint":
        (home / persistence.CANDIDATE_MODEL).write_bytes(b"not the retained checkpoint")
        with pytest.raises(ValueError, match="checksum"):
            persistence.load(home)
    elif damage == "manifest_pair":
        marker = json.loads((home / persistence.MARKER).read_text())
        marker["candidate"]["codec_state_sha256"] = "e" * 64
        (home / persistence.MARKER).write_text(json.dumps(marker))
        with pytest.raises(ValueError, match="identity"):
            persistence.load(home)
    else:
        with pytest.raises(ValueError, match="two permitted"):
            persistence.fork_codec_trial(
                home, tmp_path / "third", prepared[3], prepared[4].identity[1], prepared[-1]
            )
    assert life.mind.perception.active_acquisition == "candidate"


def test_unknown_producer_and_single_codec_loader_reject_mixed_state(prepared, tmp_path):
    _, life = fork(prepared, tmp_path)
    life.mind.observe(picture(7))
    state = life.mind.state()
    with pytest.raises(ValueError):
        restore_visual_mind(prepared[1].perception.codec, state)
    corrupt_producer(state, -1, "f" * 64)
    with pytest.raises(ValueError):
        restore_visual_mind(prepared[1].perception.codec, state, candidate_codec=prepared[4])


@pytest.mark.parametrize("damage", ["producer", "manifest", "active"])
def test_unsupported_trial_namespace_never_silently_loads_older_snapshot(
    prepared, tmp_path, damage
):
    from cliste.codecs.codec_versions import UnsupportedCodecTrial

    home, life = fork(prepared, tmp_path)
    life.mind.observe(picture(7))
    life.intake = None
    name = life._save()
    directory = home / "snapshots" / name
    state = torch.load(directory / "state.pt", weights_only=True)
    if damage == "producer":
        corrupt_producer(state, -1, "f" * 64)
    elif damage == "manifest":
        state["codec_trial"]["manifest"]["protocol_sha256"] = "f" * 64
    else:
        state["codec_trial"]["active"] = "third"
    torch.save(state, directory / "state.pt")
    receipt = json.loads((directory / "manifest.json").read_text())
    receipt["sha256"]["state.pt"] = digest(directory / "state.pt")
    (directory / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(UnsupportedCodecTrial):
        persistence.load(home)


def test_trial_never_substitutes_an_older_source_snapshot(prepared, tmp_path):
    source = prepared[0]
    name = (source / "snapshots/LATEST").read_text().strip()
    (source / "snapshots" / name / "state.pt").write_bytes(b"damaged committed source")
    before = hashes(source)
    with pytest.warns(UserWarning, match="unreadable"):
        with pytest.raises(ValueError, match="exact committed"):
            fork(prepared, tmp_path)
    assert hashes(source) == before and not (tmp_path / "trial").exists()


def test_corrupt_latest_restores_prior_active_selection_with_cursor(prepared, tmp_path):
    home, life = fork(prepared, tmp_path, active="original")
    old_name = life.last_snapshot
    old_state = content_digest(life.mind.state())
    newest = life.select_acquisition("candidate")
    (home / "snapshots" / newest / "state.pt").write_bytes(b"corrupt")
    with pytest.warns(UserWarning, match="unreadable"):
        restored, cursor, name = persistence.load(home)
    assert name == old_name and cursor == life.intake
    assert restored.perception.active_acquisition == "original"
    assert content_digest(restored.state()) == old_state


@pytest.mark.parametrize("operation", ["switch", "edit"])
@pytest.mark.parametrize("failure", ["before_pointer", "after_pointer"])
def test_publication_failure_distinguishes_rollback_from_committed_state(
    prepared, tmp_path, monkeypatch, operation, failure
):
    home, life = fork(prepared, tmp_path, active="original")
    previous = life.last_snapshot
    state = content_digest(life.mind.state())
    original_write, original_sync = (
        persistence.snapshot_io.fsync_file,
        persistence.snapshot_io.fsync_dir,
    )

    def write(path, data):
        if failure == "before_pointer" and path.name == "LATEST.tmp":
            raise OSError("injected before pointer")
        return original_write(path, data)

    def sync(path):
        if failure == "after_pointer" and path == home / "snapshots":
            if (home / "snapshots/LATEST").read_text().strip() != previous:
                raise OSError("injected after pointer")
        return original_sync(path)

    monkeypatch.setattr(persistence.snapshot_io, "fsync_file", write)
    monkeypatch.setattr(persistence.snapshot_io, "fsync_dir", sync)
    with pytest.raises(OSError, match="injected") as raised:
        if operation == "switch":
            life.select_acquisition("candidate")
        else:
            life.exchange_features(0, [3, 5], handles=[1, 2])
    restored, cursor, name = persistence.load(home)
    assert content_digest(restored.state()) == content_digest(life.mind.state())
    assert cursor == life.intake
    if failure == "before_pointer":
        assert name == previous and content_digest(restored.state()) == state
        assert "rolled back" in " ".join(raised.value.__notes__)
    else:
        assert name != previous and content_digest(restored.state()) != state
        assert "advanced" in " ".join(raised.value.__notes__)


def test_failed_trial_fork_never_changes_source_or_publishes_destination(
    prepared, tmp_path, monkeypatch
):
    before = hashes(prepared[0])
    original = persistence.snapshot_io.fsync_file

    def fail(path, data):
        if path.name == "LATEST.tmp":
            raise OSError("injected trial publication")
        return original(path, data)

    monkeypatch.setattr(persistence.snapshot_io, "fsync_file", fail)
    with pytest.raises(OSError, match="trial publication"):
        fork(prepared, tmp_path)
    assert not (tmp_path / "trial").exists()
    assert hashes(prepared[0]) == before
    assert not list(tmp_path.glob(".trial-*"))


def test_generic_fork_of_trial_keeps_exact_two_checkpoint_dependencies(prepared, tmp_path):
    home, life = fork(prepared, tmp_path)
    copied = tmp_path / "copied"
    mind, cursor, _ = persistence.fork_home(home, copied)
    loaded, restored_cursor, _ = persistence.load(copied)
    assert content_digest(mind.state()) == content_digest(life.mind.state())
    assert content_digest(loaded.state()) == content_digest(life.mind.state())
    assert cursor == restored_cursor == life.intake
    assert sorted(p.name for p in copied.glob("*.pt")) == [
        "candidate-checkpoint.pt",
        "checkpoint.pt",
    ]


def test_cli_trial_fork_switch_and_status(prepared, tmp_path, capsys):
    from cliste.life.visual.cli import main

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(prepared[-1]))
    home = tmp_path / "cli-trial"
    result = main(
        [
            "--home",
            str(prepared[0]),
            "fork-codec-trial",
            str(home),
            str(prepared[3]),
            "--sha256",
            prepared[4].identity[1],
            "--manifest",
            str(manifest),
        ]
    )
    assert result["active_acquisition"] == "candidate"
    result = main(["--home", str(home), "switch-acquisition", "original"])
    assert result["active_acquisition"] == "original"
    status = main(["--home", str(home), "status"])
    assert status["active_acquisition"] == "original" and status["codec_trial"] == prepared[-1]
    capsys.readouterr()
