"""Engineering checks of retained vectors, home identity and publication recovery.

The small random checkpoint exercises storage contracts; it supplies no perceptual evidence.
"""

import dataclasses
import json
import os
import shutil

import pytest
import torch

from cliste.life import fixed_frame_snapshot as snapshot
from cliste.core import Memory, snapshot as core
from cliste.core import snapshot_io
from cliste.core.givens import Givens
from cliste.codecs.innate import file_sha256
from cliste.core.intake import IntakeCursor
from cliste.core.mind import Mind
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember
from cliste.life.fixed_frame import create_perceptual_mind, fixed_frame
from perception_reference import write_checkpoint
from test_perceptual import historical_state, raw_record, rehash_history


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
    assert content_digest(a) == content_digest(b)


def rewrite_state(path, change):
    state = torch.load(path / snapshot.STATE, weights_only=True)
    change(state)
    if "memory" in state:
        rehash_history(state)
    torch.save(state, path / snapshot.STATE)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][snapshot.STATE] = file_sha256(path / snapshot.STATE)
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_birth_publishes_self_contained_empty_home(life, checkpoint):
    home, mind, name = life
    assert core.exists(home)
    assert core.home_kind(home) == "perceptual"
    assert type(mind) is Mind
    assert snapshot.latest_name(home) == name
    assert file_sha256(home / snapshot.MODEL) == file_sha256(checkpoint)
    assert (home / snapshot.SPEC).read_text() == fixed_frame(mind).spec.to_json()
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
    prior_raw, prior_times = fixed_frame(mind).raws(), mind.contexts
    painted = fixed_frame(mind).render_working()
    saved = snapshot.save(mind, home)
    restored, name = snapshot.load_named(home)
    assert name == saved.name and fixed_frame(restored).spec == fixed_frame(mind).spec
    assert restored.working_origin == "recalled"
    assert_same(before, restored.state())
    assert torch.equal(painted, fixed_frame(restored).render_working())
    mind.observe(picture(11), ticks=91)
    restored.observe(picture(11), ticks=91)
    assert_same(mind.state(), restored.state())
    assert torch.equal(prior_raw, fixed_frame(restored).raws()[:2])
    assert torch.equal(prior_times, restored.contexts[:2])
    assert restored.working_origin == "observed"


def test_snapshot_retains_only_occupied_rows_and_declared_acquired_state(life):
    home, mind, _ = life
    mind.observe(picture())
    mind.memory._storage.dense.reserve(1024)
    mind.memory._times.reserve(1024)
    saved = snapshot.save(mind, home)
    state = torch.load(saved / snapshot.STATE, weights_only=True)
    assert set(state) == {"schema", "kind", "spec", "memory", "working", "working_held"}
    assert set(state["working"]) == {
        "content",
        "context",
        "origin",
        "episode",
        "provenance",
        "history",
    }
    history = state["memory"]["state"]
    raw = raw_record(state)["value"]
    assert len(history["typed"]) == len(history["occurrences"]) == 1
    for tensor in (history["vectors"], history["times"]):
        assert len(tensor) == 1
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    assert raw.dtype == torch.complex128 and raw.ndim == 1
    assert raw.untyped_storage().nbytes() == raw.numel() * raw.element_size()
    assert history["times"].dtype == torch.complex64
    assert set(p.name for p in saved.iterdir()) == set(snapshot.REQUIRED)
    manifest = json.loads((saved / "manifest.json").read_text())
    assert manifest["format"] == 10 and manifest["kind"] == "perceptual"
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
    component = fixed_frame(mind)
    alternate = create_perceptual_mind(
        component.vision, dataclasses.replace(component.spec, seed=2)
    )
    with pytest.raises(snapshot.IncompatibleHome, match="specification differs"):
        snapshot.save(alternate, home)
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
    (newest / snapshot.SPEC).write_text(
        dataclasses.replace(fixed_frame(mind).spec, seed=8).to_json()
    )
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
        "raw-producer",
        "raw-representation",
        "context-dtype",
        "current-dtype",
        "working-index",
        "working-raw",
        "working-context",
        "origin-zero",
        "origin-missing",
        "working-held",
        "projection",
        "extra-state",
        "state-list",
    ],
)
def test_malformed_serialized_state_is_rejected_before_coercion(life, damage):
    home, mind, _ = life
    mind.observe(picture())
    saved = snapshot.save(mind, home, keep=1)

    def change(state):
        history = state["memory"]["state"]
        raw = raw_record(state)
        if damage == "raw-dtype":
            raw["value"] = raw["value"].to(torch.complex64)
        elif damage == "raw-shape":
            raw["value"] = raw["value"][:-1]
        elif damage == "raw-nan":
            raw["value"][0] = complex(float("nan"), 0)
        elif damage == "raw-producer":
            raw["producer"] = ("b" * 64,)
        elif damage == "raw-representation":
            raw["representation"] = f"cliste.fixed-frame.patchsum-v1:{'b' * 64}"
        elif damage == "context-dtype":
            history["times"] = history["times"].to(torch.complex128)
        elif damage == "current-dtype":
            history["clock"] = history["clock"].to(torch.complex64)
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
        elif damage == "working-held":
            state["working_held"] = 1
        elif damage == "projection":
            root = history["occurrences"][0]
            history["projections"][root] = root
        elif damage == "extra-state":
            state["original_pixels"] = picture()
        elif damage == "state-list":
            raw["value"] = raw["value"].real.tolist()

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


@pytest.mark.parametrize("format_number", [4, 5])
def test_legacy_home_loads_actual_raw_rows_and_upgrades_on_save(life, format_number):
    home, mind, name = life
    mind.observe(picture(), ticks=12)
    mind.observe(picture(2), ticks=0)
    mind.recall_episode(0)
    cursor = None if format_number == 4 else cursor_for(mind)
    directory = snapshot.save(mind, home, intake=cursor)
    name = directory.name
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format"] = format_number
    prior = historical_state(mind)
    torch.save(prior, directory / snapshot.STATE)
    manifest["sha256"][snapshot.STATE] = file_sha256(directory / snapshot.STATE)
    if format_number == 4:
        (directory / snapshot.INTAKE).unlink()
        del manifest["sha256"][snapshot.INTAKE]
    manifest_path.write_text(json.dumps(manifest))
    restored, loaded_cursor, loaded = snapshot.load_bundle(home)
    assert loaded_cursor == cursor and loaded == name
    assert_same(historical_state(restored), prior)
    saved = snapshot.save(restored, home, intake=cursor)
    assert json.loads((saved / "manifest.json").read_text())["format"] == 10
    assert snapshot.load_bundle(home)[1] == cursor
    assert json.loads(manifest_path.read_text())["format"] == format_number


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


def test_snapshot_manifest_and_cursor_use_same_captured_memory_prefix(life, monkeypatch):
    home, mind, _ = life
    mind.observe(picture(1))
    before = mind.state()
    cursor = cursor_for(mind)
    write = snapshot._fsync_torch

    def append_during_write(path, state):
        assert path.name == snapshot.STATE
        mind.observe(picture(2))
        write(path, state)

    monkeypatch.setattr(snapshot, "_fsync_torch", append_during_write)
    saved = snapshot.save(mind, home, intake=cursor)
    manifest = json.loads((saved / "manifest.json").read_text())
    assert manifest["episodes"] == 1 and mind.size == 2
    restored, loaded_cursor, loaded = snapshot.load_bundle_named(home)
    assert restored.size == 1 and loaded_cursor == cursor and loaded == saved.name
    assert_same(restored.state(), before)


def test_cursor_progress_requires_fixed_frames_in_the_actual_source_suffix(life):
    home, mind, first = life
    dim = mind.givens.dim
    mind.observe(picture(1))
    mind.admit_encoded(torch.ones(dim, dtype=torch.complex64))
    start = mind.size
    mind.admit_encoded(torch.full((dim,), 2 + 1j, dtype=torch.complex64))
    mind.observe(picture(2))
    assert fixed_frame(mind).eligible_indices() == (0, 3)

    # Overall history has two rows after start, but only one actual fixed source frame.
    ahead = cursor_for(mind, start_episode=start, admitted=2, next_ordinal=2)
    with pytest.raises(ValueError, match="intake progress|fixed-frame"):
        snapshot.save(mind, home, intake=ahead)
    assert snapshot.complete_snapshots(home) == [first]

    good = cursor_for(mind, start_episode=start, admitted=1, next_ordinal=1)
    older = snapshot.save(mind, home, intake=good)
    expected = mind.state()
    mind.admit_encoded(torch.full((dim,), 3 + 2j, dtype=torch.complex64))
    newest = snapshot.save(mind, home, intake=good)
    (newest / snapshot.INTAKE).write_text(ahead.to_json())
    manifest_path = newest / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][snapshot.INTAKE] = file_sha256(newest / snapshot.INTAKE)
    manifest_path.write_text(json.dumps(manifest))
    # Even a checksum-valid cursor cannot miscount ordinary encounters as completed source intake.
    with pytest.warns(UserWarning, match="unreadable"):
        restored, cursor, name = snapshot.load_bundle_named(home)
    assert name == older.name and cursor == good
    assert_same(restored.state(), expected)
    restored.observe(picture(3))
    snapshot.save(restored, home, intake=ahead)
    assert snapshot.load_bundle(home)[1] == ahead


def test_operational_fixed_frame_life_shares_memory_with_generic_encounters(tmp_path):
    """Actual 2048-coordinate frozen codec, with repeated and unrelated inputs."""
    checkpoint = tmp_path / "candidate2048.pt"
    write_checkpoint(checkpoint, dim=2048)
    home = tmp_path / "home"
    mind, _ = snapshot.birth(home, checkpoint)
    component = fixed_frame(mind)
    assert type(mind) is Mind and mind.memory.dim == 2048

    # Begin with an independently supplied ordinary state, with no fixed frame.
    ordinary = torch.zeros(2048, dtype=torch.complex64)
    ordinary[0] = 1
    assert mind.admit_encoded(ordinary, ticks=1) == 0
    mind.hold()
    held = mind.working
    images = torch.stack([torch.zeros(3, 64, 64), torch.ones(3, 64, 64), torch.zeros(3, 64, 64)])
    raw = component.vision.encode_raw(images)
    assert raw.dtype == torch.complex128 and raw.shape == (3, 2048)
    assert torch.equal(raw[0], raw[2]) and not torch.equal(raw[0], raw[1])
    assert mind.observe_batch(images, ticks=3) == [1, 2, 3]
    assert mind.working_held and mind.working is held
    assert component.eligible_indices() == (1, 2, 3)
    assert torch.equal(component.raws(), raw)
    with pytest.raises(ValueError):
        component.raw_at(0)
    with pytest.raises(ValueError):
        component.render_working()

    view = mind.memory.read_view()
    cue = VectorMember(raw[0], component.representation, (component.spec.model_sha256,))
    returned = view.lookup([cue])[0]
    # Compare the complete compatible candidate set with direct cosine evidence.
    # The untrained model may assign similar vectors to different images.
    normalized = raw / raw.norm(dim=1, keepdim=True)
    cosine = (normalized @ normalized[0].conj()).real
    expected = [i + 1 for i, value in enumerate(cosine.tolist()) if value >= 1 - 1e-6]
    assert [view.occurrence_index(identity) for identity in returned] == expected
    assert {1, 3}.issubset(expected)
    for row, vector in enumerate(raw, start=1):
        (member,) = view.members(view.whole_at(row))
        assert isinstance(member, VectorMember) and torch.equal(member.decoded(), vector)
        assert torch.equal(view.projection_at(row), vector)

    mind.release()
    first, seen = view.whole_at(0), view.whole_at(1)
    row = mind.admit_encoded([first, seen], ticks=2, projection=first)
    assert row == 4 and component.eligible_indices() == (1, 2, 3)
    related = mind.memory.lookup([seen])[0]
    assert [mind.memory.occurrence_index(item) for item in related] == [1, 4]
    assert torch.equal(mind.memory.parts(mind.memory.whole_at(4)), torch.stack([first, seen]))
    mind.recall_episode(3)
    mind.hold()
    assert torch.equal(component.render_working(), component.vision.paint_raw(raw[2:])[0])
    before = mind.state()

    # Independent Memory is sufficient for exact representation and membership readback.
    memory_path = tmp_path / "memory.pt"
    mind.memory.save(memory_path)
    standalone = Memory.load(memory_path)
    assert_same(standalone.state(), before["memory"])
    for row, vector in enumerate(raw, start=1):
        (member,) = standalone.members(standalone.whole_at(row))
        assert isinstance(member, VectorMember) and torch.equal(member.decoded(), vector)

    snapshot.save(mind, home)
    checkpoint.unlink()
    restored = snapshot.load(home)
    assert restored.working_held and restored.working.episode == 3
    assert_same(before, restored.state())
    assert torch.equal(fixed_frame(restored).raws(), raw)
    assert torch.equal(fixed_frame(restored).render_working(), component.render_working())

    for life in (mind, restored):
        selected = life.replay(1, direction=-1, horizon_ticks=20)
        assert selected["steps_completed"] == 1 and selected["final_episode"] == 2
        assert torch.equal(life.working.content, raw[1])
        life.release()
        assert life.observe(picture(12), ticks=2) == 5
    assert_same(mind.state(), restored.state())
