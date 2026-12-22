"""Engineering checks of retained vectors, home identity and publication recovery.

The small random checkpoint exercises storage contracts; it supplies no perceptual evidence.
"""

import dataclasses
import json
import os
import shutil

import pytest
import torch

from cliste.native import perceptual_snapshot as snapshot
from cliste.core import snapshot as core
from cliste.core import snapshot_io
from cliste.core.givens import Givens
from cliste.codecs.innate import file_sha256
from cliste.core.intake import IntakeCursor
from cliste.core.mind import Mind
from perception_reference import write_checkpoint


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "candidate.pt"
    write_checkpoint(path)
    return path


@pytest.fixture
def life(tmp_path, checkpoint):
    home = tmp_path / "home"
    mind, name = snapshot.birth(home, checkpoint)
    return home, mind, name


def picture(seed=9):
    return torch.rand((3, 64, 64), generator=torch.Generator().manual_seed(seed))


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    else:
        assert a == b


def rewrite_state(path, change):
    state = torch.load(path / snapshot.STATE, weights_only=True)
    change(state)
    torch.save(state, path / snapshot.STATE)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][snapshot.STATE] = file_sha256(path / snapshot.STATE)
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_birth_publishes_self_contained_empty_home(life, checkpoint):
    home, mind, name = life
    assert core.exists(home)
    assert core.home_kind(home) == "perceptual"
    assert snapshot.latest_name(home) == name
    assert file_sha256(home / snapshot.MODEL) == file_sha256(checkpoint)
    assert (home / snapshot.SPEC).read_text() == mind.spec.to_json()
    assert set(p.name for p in (home / "snapshots" / name).iterdir()) == set(snapshot.REQUIRED)
    checkpoint.unlink()
    restored, loaded_name = snapshot.load_named(home)
    assert loaded_name == name and restored.size == 0 and restored.working is None
    assert_same(mind.state(), restored.state())
    assert not list(home.parent.glob(".birth-*"))


def test_exact_round_trip_and_continued_acquisition(life):
    home, mind, _ = life
    mind.observe(picture(), ticks=13)
    mind.observe(picture(10), ticks=0)
    mind.recall_episode(0)
    before = mind.state()
    painted = mind.render_working()
    saved = snapshot.save(mind, home)
    restored, name = snapshot.load_named(home)
    assert name == saved.name and restored.spec == mind.spec
    assert restored.working_origin == "recalled"
    assert_same(before, restored.state())
    assert torch.equal(painted, restored.render_working())
    mind.observe(picture(11), ticks=91)
    restored.observe(picture(11), ticks=91)
    assert_same(mind.state(), restored.state())
    assert torch.equal(before["content"], restored.content.rows[:2])
    assert torch.equal(before["contexts"], restored.contexts.rows[:2])
    assert restored.working_origin == "observed"


def test_snapshot_retains_only_occupied_rows_and_declared_acquired_state(life):
    home, mind, _ = life
    mind.observe(picture())
    mind.content.reserve(1024)
    mind.contexts.reserve(1024)
    saved = snapshot.save(mind, home)
    state = torch.load(saved / snapshot.STATE, weights_only=True)
    assert set(state) == {"content", "contexts", "current_context", "working"}
    assert set(state["working"]) == {"content", "context", "origin", "episode"}
    for tensor in (state["content"], state["contexts"]):
        assert len(tensor) == 1
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    assert state["content"].dtype == torch.complex128
    assert state["contexts"].dtype == torch.complex64
    assert set(p.name for p in saved.iterdir()) == set(snapshot.REQUIRED)
    manifest = json.loads((saved / "manifest.json").read_text())
    assert manifest["format"] == 5 and manifest["kind"] == "perceptual"
    assert manifest["episodes"] == 1
    assert manifest["sha256"] == {
        file: file_sha256(saved / file) for file in (snapshot.SPEC, snapshot.STATE, snapshot.INTAKE)
    }
    assert json.loads((saved / snapshot.INTAKE).read_text()) is None


def test_newest_three_snapshots_retain_all_acquired_episodes(life):
    home, mind, birth_name = life
    names = [birth_name]
    for seed in range(4):
        mind.observe(picture(seed))
        names.append(snapshot.save(mind, home).name)
    assert snapshot.complete_snapshots(home) == names[-3:]
    assert [n.rsplit("-", 1)[1] for n in names] == [f"{i:06d}" for i in range(1, 6)]
    assert snapshot.load(home).size == 4


@pytest.mark.parametrize("keep", [0, -1, True, 1.5])
def test_invalid_retention_cannot_publish(life, keep):
    home, mind, name = life
    with pytest.raises(ValueError, match="keep"):
        snapshot.save(mind, home, keep=keep)
    assert snapshot.complete_snapshots(home) == [name]


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_changed_or_missing_model_never_falls_back(life, damage):
    home, mind, _ = life
    snapshot.save(mind, home)
    model = home / snapshot.MODEL
    if damage == "changed":
        model.write_bytes(b"another model")
    else:
        model.unlink()
    with pytest.raises(snapshot.IncompatibleHome, match="checksum|missing or unreadable"):
        snapshot.load(home)
    with pytest.raises(snapshot.IncompatibleHome, match="checksum|missing or unreadable"):
        snapshot.save(mind, home)


def test_mind_cannot_replace_immutable_home_specification(life):
    home, mind, name = life
    mind.spec = dataclasses.replace(mind.spec, seed=2)
    with pytest.raises(snapshot.IncompatibleHome, match="specification differs"):
        snapshot.save(mind, home)
    assert snapshot.latest_name(home) == name


def test_corrupt_latest_hash_warns_and_restores_earlier_snapshot(life):
    home, mind, first = life
    mind.observe(picture())
    newest = snapshot.save(mind, home)
    (newest / snapshot.STATE).write_bytes(b"truncated state")
    with pytest.warns(UserWarning, match="checksum mismatch"):
        restored, name = snapshot.load_named(home)
    assert name == first and restored.size == 0


def test_snapshot_specification_must_agree_with_home_even_when_hash_is_valid(life):
    home, mind, first = life
    newest = snapshot.save(mind, home)
    (newest / snapshot.SPEC).write_text(dataclasses.replace(mind.spec, seed=8).to_json())
    manifest = json.loads((newest / "manifest.json").read_text())
    manifest["sha256"][snapshot.SPEC] = file_sha256(newest / snapshot.SPEC)
    (newest / "manifest.json").write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="specification differs"):
        _, name = snapshot.load_named(home)
    assert name == first


@pytest.mark.parametrize("damage", ["unknown-version", "missing-field", "missing-file"])
def test_invalid_home_specification_is_incompatible(life, damage):
    home, _, _ = life
    path = home / snapshot.SPEC
    if damage == "missing-file":
        path.unlink()
    else:
        data = json.loads(path.read_text())
        if damage == "unknown-version":
            data["raw_encoding"] = "future-encoding"
        else:
            del data["readout"]
        path.write_text(json.dumps(data))
    with pytest.raises(snapshot.IncompatibleHome, match="specification.*invalid"):
        snapshot.load(home)


@pytest.mark.parametrize(
    "damage",
    [
        "raw-dtype",
        "raw-shape",
        "raw-nan",
        "context-dtype",
        "current-dtype",
        "working-index",
        "working-raw",
        "working-context",
        "origin-zero",
        "origin-missing",
        "extra-state",
        "state-list",
    ],
)
def test_malformed_serialized_state_is_rejected_before_coercion(life, damage):
    home, mind, _ = life
    mind.observe(picture())
    saved = snapshot.save(mind, home, keep=1)

    def change(state):
        if damage == "raw-dtype":
            state["content"] = state["content"].to(torch.complex64)
        elif damage == "raw-shape":
            state["content"] = state["content"][:, :-1]
        elif damage == "raw-nan":
            state["content"][0, 0] = complex(float("nan"), 0)
        elif damage == "context-dtype":
            state["contexts"] = state["contexts"].to(torch.complex128)
        elif damage == "current-dtype":
            state["current_context"] = state["current_context"].to(torch.complex64)
        elif damage == "working-index":
            state["working"]["episode"] = 1
        elif damage == "working-raw":
            state["working"]["content"][0] += 1
        elif damage == "working-context":
            state["working"]["context"][0] += 1
        elif damage == "origin-zero":
            state["working"]["origin"].zero_()
        elif damage == "origin-missing":
            del state["working"]["origin"]
        elif damage == "extra-state":
            state["original_pixels"] = picture()
        elif damage == "state-list":
            state["content"] = state["content"].tolist()

    rewrite_state(saved, change)
    with pytest.warns(UserWarning, match="unreadable"):
        with pytest.raises(core.NoMind, match="none could be read"):
            snapshot.load(home)


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", 4.0),
        ("number", True),
        ("episodes", True),
        ("kind", "core"),
        ("name", "another-snapshot"),
        ("model_sha256", "0" * 64),
        ("sha256", {}),
    ],
)
def test_manifest_metadata_is_strictly_validated(life, field, value):
    home, _, name = life
    path = home / "snapshots" / name / "manifest.json"
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="unreadable"):
        with pytest.raises(core.NoMind, match="none could be read"):
            snapshot.load(home)


@pytest.mark.parametrize("pointer", [b"../elsewhere", b"\xff"])
def test_broken_pointer_warns_and_incomplete_snapshots_are_ignored(life, pointer):
    home, _, name = life
    snaps = home / "snapshots"
    (snaps / snapshot.LATEST).write_bytes(pointer)
    (snaps / ".tmp-20990101T000000000000Z-999999").mkdir()
    (snaps / "20990101T000000000000Z-999999").mkdir()
    assert snapshot.complete_snapshots(home) == [name]
    with pytest.warns(UserWarning, match="pointer.*unreadable"):
        _, loaded = snapshot.load_named(home)
    assert loaded == name


def test_failed_state_write_preserves_previous_snapshot(life, monkeypatch):
    home, mind, name = life

    def fail(*args):
        raise OSError("disk full during tensor write")

    monkeypatch.setattr(snapshot, "_fsync_torch", fail)
    with pytest.raises(OSError, match="disk full"):
        snapshot.save(mind, home)
    assert snapshot.complete_snapshots(home) == [name]
    assert snapshot.load_named(home)[1] == name
    assert not list((home / "snapshots").glob(".tmp-*"))


def test_failed_pointer_publication_keeps_previous_authoritative_snapshot(life, monkeypatch):
    home, mind, name = life
    mind.observe(picture())
    write = snapshot._fsync_file

    def fail_pointer(path, data):
        if path.name == "LATEST.tmp":
            path.write_bytes(b"partial pointer")
            raise OSError("pointer disk full")
        write(path, data)

    monkeypatch.setattr(snapshot, "_fsync_file", fail_pointer)
    with pytest.raises(OSError, match="pointer disk full"):
        snapshot.save(mind, home, keep=1)
    assert (home / "snapshots" / snapshot.LATEST).read_text() == name
    assert len(snapshot.complete_snapshots(home)) == 2  # complete orphan, no pruning
    restored, loaded = snapshot.load_named(home)
    assert loaded == name and restored.size == 0
    assert not (home / "snapshots" / "LATEST.tmp").exists()
    monkeypatch.setattr(snapshot, "_fsync_file", write)
    published = snapshot.save(mind, home, keep=1)
    assert published.name.endswith("000003")
    assert snapshot.complete_snapshots(home) == [published.name]


@pytest.mark.parametrize("failure", ["specification", "home-rename"])
def test_failed_birth_cleans_only_its_staging_directory(tmp_path, checkpoint, monkeypatch, failure):
    home = tmp_path / "home"
    unrelated = tmp_path / ".birth-other-session"
    unrelated.mkdir()
    (unrelated / "keep").write_text("evidence")
    if failure == "specification":

        def fail(*args):
            raise OSError("cannot write specification")

        monkeypatch.setattr(snapshot, "_fsync_file", fail)
    else:
        rename = os.rename

        def fail(source, destination):
            if destination == home:
                raise OSError("cannot publish home")
            return rename(source, destination)

        monkeypatch.setattr(snapshot_io.os, "rename", fail)
    with pytest.raises(OSError, match="cannot"):
        snapshot.birth(home, checkpoint)
    assert not home.exists()
    assert not list(tmp_path.glob(".birth-home-*"))
    assert (unrelated / "keep").read_text() == "evidence"


def test_invalid_checkpoint_cannot_create_a_home(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"places": torch.zeros(64, 16)}, checkpoint)
    home = tmp_path / "home"
    with pytest.raises(ValueError, match="42 keys"):
        snapshot.birth(home, checkpoint)
    assert not home.exists() and not list(tmp_path.glob(".birth-*"))


def test_model_copy_must_match_the_checkpoint_validated_before_birth(
    tmp_path, checkpoint, monkeypatch
):
    home = tmp_path / "home"
    copy = shutil.copyfile

    def changed_copy(source, destination):
        copy(source, destination)
        destination.write_bytes(b"source changed while being copied")

    monkeypatch.setattr(snapshot.shutil, "copyfile", changed_copy)
    with pytest.raises(snapshot.IncompatibleHome, match="copied perceptual model differs"):
        snapshot.birth(home, checkpoint)
    assert not home.exists() and not list(tmp_path.glob(".birth-*"))


def test_parent_fsync_failure_reports_published_home_without_deleting_it(
    tmp_path, checkpoint, monkeypatch
):
    home = tmp_path / "home"
    sync = snapshot._fsync_dir

    def fail_parent(path):
        if path == tmp_path:
            raise OSError("parent fsync failed")
        sync(path)

    monkeypatch.setattr(snapshot, "_fsync_dir", fail_parent)
    with pytest.raises(OSError, match="home published.*parent fsync failed"):
        snapshot.birth(home, checkpoint)
    assert snapshot.load(home).size == 0
    assert not list(tmp_path.glob(".birth-home-*"))


def test_birth_accepts_empty_destination_but_refuses_any_existing_life(tmp_path, checkpoint):
    home = tmp_path / "home"
    home.mkdir()
    snapshot.birth(home, checkpoint)
    before = file_sha256(home / snapshot.MODEL)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        snapshot.birth(home, checkpoint)
    assert file_sha256(home / snapshot.MODEL) == before
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "valuable").write_text("keep")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        snapshot.birth(unrelated, checkpoint)
    assert (unrelated / "valuable").read_text() == "keep"
    link = tmp_path / "link"
    link.symlink_to(home, target_is_directory=True)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        snapshot.birth(link, checkpoint)


def test_core_and_mixed_homes_are_refused(life, tmp_path):
    home, _, _ = life
    core_home = tmp_path / "core"
    old_mind = Mind.born(Givens(seed=2, grid=4))
    core.save(old_mind, core_home)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        snapshot.birth(core_home, home / snapshot.MODEL)
    with pytest.raises(snapshot.IncompatibleHome, match="core mind"):
        snapshot.load(core_home)
    shutil.copyfile(home / snapshot.SPEC, core_home / snapshot.SPEC)
    assert core.home_kind(core_home) == "mixed"
    with pytest.raises(snapshot.IncompatibleHome, match="mixes incompatible checkpoint types"):
        snapshot.load(core_home)
    with pytest.raises(ValueError, match="mixes incompatible checkpoint types"):
        core.load(core_home)


def test_empty_path_reports_missing_perceptual_home(tmp_path):
    assert not core.exists(tmp_path)
    assert core.home_kind(tmp_path) is None
    with pytest.raises(core.NoMind, match="birth --perceptual"):
        snapshot.load(tmp_path)


def cursor_for(mind, **overrides):
    values = {
        "source_kind": "folder",
        "source_sha256": "b" * 64,
        "admitted": mind.size,
        "next_ordinal": mind.size,
        "status": "paused",
    }
    values.update(overrides)
    return IntakeCursor(**values)


def test_cursor_round_trip_is_atomic_with_mind_and_survives_pause_recall(life):
    home, mind, _ = life
    mind.observe_batch(torch.stack([picture(1), picture(2)]))
    cursor = cursor_for(mind)
    saved = snapshot.save(mind, home, intake=cursor)
    restored, loaded_cursor, name = snapshot.load_bundle_named(home)
    assert loaded_cursor == cursor and name == saved.name
    assert_same(restored.state(), mind.state())
    restored.advance(50)
    restored.recall_episode(0)
    snapshot.save(restored, home, intake=loaded_cursor)
    restored, loaded_cursor, _ = snapshot.load_bundle(home)
    assert loaded_cursor == cursor and restored.working_origin == "recalled"
    # Independent intake is allowed between batches of the suspended source.
    restored.observe(picture(3))
    snapshot.save(restored, home, intake=loaded_cursor)
    assert snapshot.load_bundle(home)[1] == cursor


def test_omitted_cursor_cannot_silently_discard_saved_progress(life):
    home, mind, _ = life
    cursor = cursor_for(mind)
    saved = snapshot.save(mind, home, intake=cursor)
    with pytest.raises(ValueError, match="preserved or explicitly cleared"):
        snapshot.save(mind, home)
    assert snapshot.latest_name(home) == saved.name
    snapshot.save(mind, home, intake=None)
    assert snapshot.load_bundle(home)[1] is None
    snapshot.save(mind, home)  # cursor-free compatibility remains usable


def test_format4_home_loads_without_cursor_and_upgrades_on_save(life):
    home, mind, name = life
    directory = home / "snapshots" / name
    (directory / snapshot.INTAKE).unlink()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format"] = 4
    del manifest["sha256"][snapshot.INTAKE]
    manifest_path.write_text(json.dumps(manifest))
    restored, cursor, loaded = snapshot.load_bundle(home)
    assert cursor is None and loaded == name
    assert_same(restored.state(), mind.state())
    saved = snapshot.save(restored, home)
    assert json.loads((saved / "manifest.json").read_text())["format"] == 5
    assert snapshot.load_bundle(home)[1] is None
    assert json.loads(manifest_path.read_text())["format"] == 4


@pytest.mark.parametrize("damage", ["missing", "hash", "unknown", "ahead", "duplicate"])
def test_bad_cursor_falls_back_with_its_matching_mind(life, damage):
    home, mind, _ = life
    mind.observe(picture(1))
    older_cursor = cursor_for(mind)
    older = snapshot.save(mind, home, intake=older_cursor)
    older_state = mind.state()
    mind.observe(picture(2))
    newest = snapshot.save(mind, home, intake=cursor_for(mind))
    path = newest / snapshot.INTAKE
    data = json.loads(path.read_text())
    if damage == "missing":
        path.unlink()
    elif damage == "hash":
        path.write_text("null")
    else:
        if damage == "unknown":
            data["caption"] = "not retained content"
        elif damage == "ahead":
            data["admitted"] = data["next_ordinal"] = 100
        raw = json.dumps(data)
        if damage == "duplicate":
            raw = raw[:-1] + ', "schema": 1}'
        path.write_text(raw)
        manifest_path = newest / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["sha256"][snapshot.INTAKE] = file_sha256(path)
        manifest_path.write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="unreadable"):
        restored, cursor, name = snapshot.load_bundle(home)
    assert name == older.name and cursor == older_cursor
    assert_same(restored.state(), older_state)


@pytest.mark.parametrize("failure", ["cursor", "pointer"])
def test_cursor_publication_failure_preserves_previous_pair(life, monkeypatch, failure):
    home, mind, _ = life
    mind.observe(picture(1))
    original_cursor = cursor_for(mind)
    original = snapshot.save(mind, home, intake=original_cursor)
    before = mind.state()
    mind.observe(picture(2))
    write = snapshot._fsync_file

    def broken(path, data):
        if path.name == (snapshot.INTAKE if failure == "cursor" else "LATEST.tmp"):
            raise OSError("injected paired save failure")
        return write(path, data)

    monkeypatch.setattr(snapshot, "_fsync_file", broken)
    with pytest.raises(OSError, match="paired save"):
        snapshot.save(mind, home, intake=cursor_for(mind), keep=1)
    restored, cursor, name = snapshot.load_bundle(home)
    assert name == original.name and cursor == original_cursor
    assert_same(restored.state(), before)


def test_cursor_ahead_of_mind_is_refused_before_any_snapshot_write(life):
    home, mind, name = life
    with pytest.raises(ValueError, match="episode count"):
        snapshot.save(mind, home, intake=cursor_for(mind, admitted=1, next_ordinal=1))
    assert snapshot.complete_snapshots(home) == [name]
