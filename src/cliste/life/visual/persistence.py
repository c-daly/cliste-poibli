"""Versioned native lives, with atomically matched vector state and intake cursor."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile
import warnings

import torch

from cliste.core.intake import IntakeCursor
from cliste.core.tensors import content_digest
from cliste.core import snapshot_io
from cliste.life.lock import home_lock
from cliste.codecs.vision import NativeModel
from cliste.life.visual.perception import UnsupportedVisualSnapshotSchema, create_visual_mind
from cliste.core.snapshot_io import digest
from cliste.codecs.representation import valid_digest
from cliste.codecs.features import FeatureCodec
from cliste.life.visual.snapshot import (
    components,
    encounter_count,
    restore as restore_visual_mind,
    visual_encounter_count,
)

MARKER = snapshot_io.VISUAL_MARKER
MODEL = "checkpoint.pt"
CANDIDATE_MODEL = "candidate-checkpoint.pt"
KIND = "cliste-native-life-home"
FILES = ("state.pt", "intake.json")
NAME = snapshot_io.SNAPSHOT_NAME
UNSPECIFIED = object()


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()


def _canonical(value):
    return json.loads(_json(value))


def _codec(checkpoint, expected_sha256, device):
    return FeatureCodec(
        NativeModel.load(checkpoint, expected_sha256=expected_sha256, device=device, max_batch=4)
    )


def _marker(home):
    path = home / MARKER
    value = json.loads(path.read_text())
    if (
        not isinstance(value, dict)
        or set(value)
        != {"schema", "kind", "checkpoint_sha256", "codec_state_sha256", "spec"}
        | ({"candidate", "codec_trial"} if value.get("schema") == 3 else set())
        or type(value["schema"]) is not int
        or value["schema"] not in (2, 3)
        or value["kind"] != KIND
        or not valid_digest(value["checkpoint_sha256"])
        or not valid_digest(value["codec_state_sha256"])
        or not isinstance(value["spec"], dict)
    ):
        raise ValueError("unsupported or malformed native-life home")
    if digest(home / MODEL) != value["checkpoint_sha256"]:
        raise ValueError("native-life checkpoint checksum mismatch")
    if value["schema"] == 3:
        candidate = value["candidate"]
        if (
            not isinstance(candidate, dict)
            or set(candidate) != {"checkpoint_sha256", "codec_state_sha256"}
            or any(not valid_digest(v) for v in candidate.values())
            or not isinstance(value["codec_trial"], dict)
        ):
            raise ValueError("invalid native-life candidate dependencies")
        if digest(home / CANDIDATE_MODEL) != candidate["checkpoint_sha256"]:
            raise ValueError("native-life candidate checkpoint checksum mismatch")
    return value


def require_writable(home):
    """Require the current visual home descriptor and immutable model."""
    return _marker(Path(home))


def _names(home):
    return snapshot_io.snapshot_names(
        home / "snapshots",
        (*FILES, "manifest.json"),
        name_pattern=NAME,
        reject_symlinks=True,
    )


def _order(home):
    names = _names(home)
    try:
        preferred = (home / "snapshots" / snapshot_io.LATEST).read_text().strip()
    except (OSError, UnicodeError):
        preferred = None
    # A complete directory after a failed pointer publication is not a committed head.
    upper = preferred if preferred is not None and NAME.fullmatch(preferred) else None
    return snapshot_io.snapshot_order(names, preferred, upper=upper)


def _snapshot(directory, marker, marker_sha256):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        not isinstance(manifest, dict)
        or set(manifest)
        != {"schema", "kind", "name", "created_utc", "episodes", "home_sha256", "sha256"}
        or type(manifest["schema"]) is not int
        or manifest["schema"] != 1
        or manifest["kind"] != snapshot_io.VISUAL_SNAPSHOT_KIND
        or not isinstance(manifest["created_utc"], str)
        or manifest["name"] != directory.name
        or manifest["home_sha256"] != marker_sha256
        or type(manifest["episodes"]) is not int
        or manifest["episodes"] < 0
        or not isinstance(manifest["sha256"], dict)
        or set(manifest["sha256"]) != set(FILES)
    ):
        raise ValueError("invalid native snapshot manifest")
    for name in FILES:
        if digest(directory / name) != manifest["sha256"][name]:
            raise ValueError(f"native snapshot checksum mismatch: {name}")
    state = torch.load(directory / "state.pt", weights_only=True, map_location="cpu")
    raw_cursor = json.loads((directory / "intake.json").read_text())
    cursor = None if raw_cursor is None else IntakeCursor.from_dict(raw_cursor)
    base = components(state)[0]
    if (
        not isinstance(base, dict)
        or _canonical(base.get("spec")) != marker["spec"]
        or tuple(base.get("identity", ()))
        != (marker["codec_state_sha256"], marker["checkpoint_sha256"])
    ):
        raise ValueError("native snapshot specification or codec identity mismatch")
    _trial_state(state, marker)
    if encounter_count(base) != manifest["episodes"]:
        raise ValueError("native snapshot episode count mismatch")
    return state, cursor, manifest["episodes"]


def _trial_state(state, marker):
    from cliste.codecs.codec_versions import UnsupportedCodecTrial

    state = components(state)[0]
    if state.get("schema") == 5:
        if type(state.get("base_schema")) is not int or state["base_schema"] not in (2, 3, 4):
            raise ValueError("invalid native scene base schema")
        state = dict(state, schema=state["base_schema"])
    trial = state.get("codec_trial")
    if marker["schema"] == 3:
        if (
            state.get("schema") != 4
            or not isinstance(trial, dict)
            or set(trial) != {"manifest", "active"}
            or trial["manifest"] != marker["codec_trial"]
            or trial["active"] not in ("original", "candidate")
        ):
            raise UnsupportedCodecTrial("native snapshot trial dependencies mismatch")
    elif trial is not None or state.get("schema") == 4:
        raise UnsupportedCodecTrial("single-codec home cannot persist a codec trial")


def save(home, mind, intake=UNSPECIFIED, keep=3):
    """Publish a whole matched state/cursor. Callers hold the home writer lock.

    Omission is allowed only before a cursor has ever been persisted. Explicit None
    clears the current acquisition plan; ordinary continuation passes its cursor.
    """
    _integer(keep, "keep")
    home = Path(home)
    marker = require_writable(home)
    state = mind.state()
    base = components(state)[0]
    if base.get("schema") not in (2, 3, 4, 5) or type(base.get("working_held")) is not bool:
        raise ValueError("current native home requires versioned working-control state")
    if _canonical(base["spec"]) != marker["spec"] or tuple(base["identity"]) != (
        marker["codec_state_sha256"],
        marker["checkpoint_sha256"],
    ):
        raise ValueError("native mind differs from immutable home specification")
    _trial_state(state, marker)
    count = encounter_count(base)
    if count != mind.size:
        raise ValueError("native snapshot count differs from learner")
    visual_count = visual_encounter_count(base)
    del base
    if intake is UNSPECIFIED:
        for name in _names(home):
            try:
                raw = json.loads((home / "snapshots" / name / "intake.json").read_text())
            except (OSError, ValueError) as error:
                raise ValueError("cannot determine prior cursor; pass intake explicitly") from error
            if raw is not None:
                raise ValueError("saved cursor must be preserved or explicitly cleared")
        intake = None
    if intake is not None:
        if not isinstance(intake, IntakeCursor):
            raise ValueError("intake must be IntakeCursor or None")
        intake.validate_episode_count(visual_count)
    snapshots = home / "snapshots"
    snapshots.mkdir(exist_ok=True)
    name, _ = snapshot_io.next_snapshot_name(_names(home), datetime.now(timezone.utc))
    temporary = snapshots / (".tmp-" + name)
    temporary.mkdir()
    try:
        try:
            snapshot_io.fsync_torch(temporary / "state.pt", state)
        finally:
            # PyTorch's local pickler class can retain serialized storages in a
            # reference cycle. A full exported life can be gigabytes despite
            # involving few Python allocations: do not wait for automatic GC
            # while successive saves retain more copies of the same history.
            del state
            gc.collect()
        snapshot_io.fsync_file(
            temporary / "intake.json", _json(None if intake is None else intake.to_dict())
        )
        manifest = dict(
            schema=1,
            kind=snapshot_io.VISUAL_SNAPSHOT_KIND,
            name=name,
            created_utc=datetime.now(timezone.utc).isoformat(),
            episodes=count,
            home_sha256=digest(home / MARKER),
            sha256={filename: digest(temporary / filename) for filename in FILES},
        )
        snapshot_io.fsync_file(temporary / "manifest.json", _json(manifest))
        snapshot_io.publish_snapshot(
            snapshots,
            temporary,
            name,
            write_file=snapshot_io.fsync_file,
            sync_dir=snapshot_io.fsync_dir,
        )
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    snapshot_io.prune_snapshots(
        snapshots,
        _names(home),
        keep,
        warning=lambda obsolete, error: f"native snapshot {name} saved, but pruning failed: {error}",
    )
    return name


def _empty(home):
    if home.is_symlink() or (home.exists() and (not home.is_dir() or any(home.iterdir()))):
        raise FileExistsError(f"refusing to replace existing native life: {home}")


def write_marker(home, mind):
    """Identify a single-codec life independently of optional checkpoint components."""
    marker = dict(
        schema=2,
        kind=KIND,
        checkpoint_sha256=mind.perception.identity[1],
        codec_state_sha256=mind.perception.identity[0],
        spec=asdict(mind.perception.spec),
    )
    snapshot_io.fsync_file(home / MARKER, _json(marker))
    return marker


def birth(home, checkpoint, expected_sha256, device="cpu", keep=3, **mind_settings):
    """Validate a supplied checkpoint and publish a new home without overwriting data."""
    _integer(keep, "keep")
    home, checkpoint = Path(home).absolute(), Path(checkpoint)
    _empty(home)
    if not valid_digest(expected_sha256) or digest(checkpoint) != expected_sha256:
        raise ValueError("birth checkpoint checksum mismatch")
    home.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".birth-{home.name}-", dir=home.parent))
    try:
        shutil.copyfile(checkpoint, staging / MODEL)
        with (staging / MODEL).open("rb") as handle:
            os.fsync(handle.fileno())
        if digest(staging / MODEL) != expected_sha256:
            raise ValueError("copied checkpoint checksum mismatch")
        codec = _codec(staging / MODEL, expected_sha256, device)
        mind = create_visual_mind(codec, **mind_settings)
        write_marker(staging, mind)
        name = save(staging, mind, intake=None, keep=keep)
        snapshot_io.fsync_dir(staging)
        _empty(home)
        os.rename(staging, home)
        snapshot_io.fsync_dir(home.parent)
        return mind, None, name
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load(home, device="cpu"):
    """Return mind/cursor/name from one intact committed snapshot, newest first."""
    from cliste.codecs.codec_versions import UnsupportedCodecTrial

    home = Path(home)
    marker = _marker(home)
    codec = _codec(home / MODEL, marker["checkpoint_sha256"], device)
    if tuple(codec.identity) != (marker["codec_state_sha256"], marker["checkpoint_sha256"]):
        raise ValueError("loaded native codec identity mismatch")
    candidate = None
    if marker["schema"] == 3:
        dependency = marker["candidate"]
        candidate = _codec(home / CANDIDATE_MODEL, dependency["checkpoint_sha256"], device)
        if tuple(candidate.identity) != (
            dependency["codec_state_sha256"],
            dependency["checkpoint_sha256"],
        ):
            raise ValueError("loaded candidate codec identity mismatch")
    for name in _order(home):
        try:
            state, cursor, count = _snapshot(
                home / "snapshots" / name, marker, digest(home / MARKER)
            )
            mind = restore_visual_mind(codec, state, candidate_codec=candidate)
            if mind.size != count:
                raise ValueError("native snapshot episode count mismatch")
            if cursor is not None:
                cursor.validate_episode_count(
                    len(mind.perception.history.read_view().eligible_indices)
                )
            return mind, cursor, name
        except (UnsupportedVisualSnapshotSchema, UnsupportedCodecTrial):
            raise
        except Exception as error:
            warnings.warn(
                f"native snapshot {name} is unreadable ({error}); trying older", UserWarning
            )
    raise FileNotFoundError(f"no intact native-life snapshot at {home}")


def fork_home(source, destination, device="cpu", keep=3):
    """Atomically publish a descendant from one locked source checkpoint.

    This operation owns its locks. It loads one committed source snapshot and
    preserves its acquired values, working content/control and matched cursor.
    The returned tuple follows birth/load: mind, cursor, destination snapshot name.
    """

    _integer(keep, "keep")
    source, destination = Path(source).resolve(), Path(destination).absolute()
    resolved = destination.resolve()
    if resolved.is_relative_to(source) or source.is_relative_to(resolved):
        raise ValueError("fork requires separate non-nested source and destination homes")
    _empty(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with home_lock(source, read_only=True), home_lock(destination.parent):
        _empty(destination)
        mind, cursor, source_name = load(source, device)
        marker = _marker(source)
        source_snapshot = source / "snapshots" / source_name
        paths = [source / MARKER, source / MODEL, source / "snapshots/LATEST"]
        if marker["schema"] == 3:
            paths.append(source / CANDIDATE_MODEL)
        paths.extend(source_snapshot / name for name in (*FILES, "manifest.json"))
        identities = {
            str(path.relative_to(source)): digest(path) for path in paths if path.is_file()
        }
        expected_state = content_digest(mind.state())
        expected_cursor = None if cursor is None else cursor.to_dict()
        staging = Path(
            tempfile.mkdtemp(prefix=f".fork-{destination.name}-", dir=destination.parent)
        )
        try:
            shutil.copyfile(source / MODEL, staging / MODEL)
            with (staging / MODEL).open("rb") as handle:
                os.fsync(handle.fileno())
            if digest(staging / MODEL) != marker["checkpoint_sha256"]:
                raise ValueError("copied fork checkpoint checksum mismatch")
            target_marker = dict(marker)
            if marker["schema"] == 3:
                _copy_checkpoint(
                    source / CANDIDATE_MODEL,
                    staging / CANDIDATE_MODEL,
                    marker["candidate"]["checkpoint_sha256"],
                )
            snapshot_io.fsync_file(staging / MARKER, _json(target_marker))
            name = save(staging, mind, intake=cursor, keep=keep)
            stored, stored_cursor, count = _snapshot(
                staging / "snapshots" / name, target_marker, digest(staging / MARKER)
            )
            if (
                count != mind.size
                or content_digest(stored) != expected_state
                or (None if stored_cursor is None else stored_cursor.to_dict()) != expected_cursor
            ):
                raise ValueError("fork did not preserve exact learner state and cursor")
            if any(
                digest(source / relative) != expected for relative, expected in identities.items()
            ):
                raise ValueError("source changed while creating native fork")
            snapshot_io.fsync_file(
                staging / "fork.json",
                _json(
                    dict(
                        schema=1,
                        kind="cliste-native-life-fork",
                        source=str(source),
                        source_snapshot=source_name,
                        source_home_schema=marker["schema"],
                        source_sha256=identities,
                        snapshot=name,
                        state_value_sha256=expected_state,
                        cursor=expected_cursor,
                    )
                ),
            )
            snapshot_io.fsync_dir(staging)
            _empty(destination)
            os.rename(staging, destination)
            snapshot_io.fsync_dir(destination.parent)
            return mind, cursor, name
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def _copy_checkpoint(source, destination, expected):
    shutil.copyfile(source, destination)
    with destination.open("rb") as handle:
        os.fsync(handle.fileno())
    if digest(destination) != expected:
        raise ValueError("copied trial checkpoint checksum mismatch")


def fork_codec_trial(
    source,
    destination,
    checkpoint,
    expected_sha256,
    manifest,
    *,
    active="candidate",
    device="cpu",
    keep=3,
):
    """Publish an isolated two-codec trial without rewriting any acquired record.

    The immutable pair and experimental permissions belong to the new home;
    acquisition selection belongs to its matched snapshots. This grants no
    production adoption and cannot add a third version to an existing trial.
    """

    _integer(keep, "keep")
    source, destination = Path(source).resolve(), Path(destination).absolute()
    checkpoint = Path(checkpoint)
    resolved = destination.resolve()
    if resolved.is_relative_to(source) or source.is_relative_to(resolved):
        raise ValueError("trial requires separate non-nested source and destination homes")
    _empty(destination)
    if not valid_digest(expected_sha256) or digest(checkpoint) != expected_sha256:
        raise ValueError("trial checkpoint checksum mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with home_lock(source, read_only=True), home_lock(destination.parent):
        _empty(destination)
        marker = _marker(source)
        if marker["schema"] == 3:
            raise ValueError("a codec trial already retains its two permitted versions")
        mind, cursor, source_name = load(source, device)
        if source_name != (source / "snapshots/LATEST").read_text().strip():
            raise ValueError("trial requires the exact committed source snapshot; fallback refused")
        paths = [source / MARKER, source / MODEL, source / "snapshots/LATEST"]
        paths.extend(
            source / "snapshots" / source_name / name for name in (*FILES, "manifest.json")
        )
        identities = {str(path.relative_to(source)): digest(path) for path in paths}
        candidate = _codec(checkpoint, expected_sha256, device)
        before = content_digest(mind.state())
        mind.perception.enable_codec_trial(candidate, manifest, active=active)
        expected_state = content_digest(mind.state())
        expected_cursor = None if cursor is None else cursor.to_dict()
        trial_marker = dict(
            marker,
            schema=3,
            candidate=dict(
                checkpoint_sha256=expected_sha256, codec_state_sha256=candidate.identity[0]
            ),
            codec_trial=mind.perception.codec_trial_manifest,
        )
        staging = Path(
            tempfile.mkdtemp(prefix=f".trial-{destination.name}-", dir=destination.parent)
        )
        try:
            _copy_checkpoint(source / MODEL, staging / MODEL, marker["checkpoint_sha256"])
            _copy_checkpoint(checkpoint, staging / CANDIDATE_MODEL, expected_sha256)
            snapshot_io.fsync_file(staging / MARKER, _json(trial_marker))
            name = save(staging, mind, intake=cursor, keep=keep)
            stored, restored_cursor, count = _snapshot(
                staging / "snapshots" / name, trial_marker, digest(staging / MARKER)
            )
            if (
                count != mind.size
                or content_digest(stored) != expected_state
                or (None if restored_cursor is None else restored_cursor.to_dict())
                != expected_cursor
            ):
                raise ValueError("trial fork failed exact state and cursor preservation")
            if any(
                digest(source / relative) != checksum for relative, checksum in identities.items()
            ):
                raise ValueError("source changed while creating codec trial")
            snapshot_io.fsync_file(
                staging / "fork.json",
                _json(
                    dict(
                        schema=1,
                        kind="cliste-native-codec-trial-fork",
                        source=str(source),
                        source_snapshot=source_name,
                        source_sha256=identities,
                        source_state_value_sha256=before,
                        state_value_sha256=expected_state,
                        snapshot=name,
                        cursor=expected_cursor,
                        active=active,
                        protocol_sha256=mind.perception.codec_trial_manifest["protocol_sha256"],
                    )
                ),
            )
            snapshot_io.fsync_dir(staging)
            _empty(destination)
            os.rename(staging, destination)
            snapshot_io.fsync_dir(destination.parent)
            return mind, cursor, name
        finally:
            if staging.exists():
                shutil.rmtree(staging)
