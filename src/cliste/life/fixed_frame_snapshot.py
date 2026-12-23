"""Versioned, hashed snapshots of a fixed-frame Mind and its common Memory.

The home owns its frozen model and specification. Individual snapshots contain only the
configured learned state and an identical specification, never input images.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import torch

from cliste.codecs.innate import file_sha256
from cliste.core.intake import IntakeCursor
from cliste.codecs.perception import PatchSumVision
from cliste.core.mind import Mind
from cliste.life.fixed_frame import (
    FIXED_FRAME_KIND,
    FIXED_FRAME_SCHEMA,
    PerceptualSpec,
    checkpoint_fixed_indices,
    create_perceptual_mind,
    fixed_frame,
    restore_perceptual_mind,
)
from cliste.core.snapshot import NoMind, home_kind
from cliste.core.snapshot_io import (
    LATEST as LATEST,
    SNAPSHOT_NAME,
    next_snapshot_name,
    prune_snapshots,
    snapshot_names,
    snapshot_order,
)
from cliste.core.snapshot_io import fsync_dir as _fsync_dir
from cliste.core.snapshot_io import fsync_file as _fsync_file
from cliste.core.snapshot_io import fsync_torch as _fsync_torch
from cliste.core.snapshot_io import publish_snapshot as _publish_snapshot

FORMAT = 10
_LEGACY_FORMATS = (4, 5)
_SUPPORTED_FORMATS = (*_LEGACY_FORMATS, FORMAT)
_LEGACY_STATE_FIELDS = {"content", "contexts", "current_context", "working"}
KIND = "perceptual"
KEEP = 3
MODEL = "perception.pt"
SPEC = "perceptual.json"
STATE = "state.pt"
INTAKE = "intake.json"
REQUIRED_V4 = ("manifest.json", SPEC, STATE)
REQUIRED = (*REQUIRED_V4, INTAKE)


class _Unspecified:
    pass


_UNSPECIFIED = _Unspecified()


class IncompatibleHome(ValueError):
    """The home/model identity is incompatible; trying an older snapshot cannot repair it."""


def _home_spec(home: Path) -> tuple[PerceptualSpec, bytes]:
    kind = home_kind(home)
    if kind is None:
        raise NoMind(f"no perceptual mind at {home}. Run `cliste birth --perceptual` first")
    if kind == "mixed":
        raise IncompatibleHome(f"{home} mixes incompatible checkpoint types")
    if kind != KIND:
        raise IncompatibleHome(f"{home} holds a {kind} mind. A perceptual home is required")
    try:
        raw = (home / SPEC).read_bytes()
        spec = PerceptualSpec.from_json(raw.decode("utf-8"))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise IncompatibleHome(
            f"perceptual specification at {home} is missing or invalid: {exc}"
        ) from exc
    try:
        actual = file_sha256(home / MODEL)
    except OSError as exc:
        raise IncompatibleHome(
            f"perceptual model is missing or unreadable: {home / MODEL}"
        ) from exc
    if actual != spec.model_sha256:
        raise IncompatibleHome(f"perceptual model checksum mismatch at {home / MODEL}")
    return spec, raw


def complete_snapshots(home: Path | str) -> list[str]:
    # Include a cursor-bearing snapshot missing its cursor, so loading reports
    # corruption and falls back as a whole pair rather than accepting vectors alone.
    return snapshot_names(Path(home) / "snapshots", REQUIRED_V4, name_pattern=SNAPSHOT_NAME)


def latest_name(home: Path | str) -> str | None:
    names = complete_snapshots(home)
    try:
        preferred = (Path(home) / "snapshots" / LATEST).read_text().strip()
    except (OSError, UnicodeError):
        preferred = None
    order = snapshot_order(names, preferred)
    return order[0] if order else None


def _keep(keep: int) -> None:
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        raise ValueError(f"keep must be an integer of at least 1, got {keep!r}")


def _prune(snaps: Path, keep: int, newest: str) -> None:
    prune_snapshots(
        snaps,
        complete_snapshots(snaps.parent),
        keep,
        preserve=newest,
        warning=lambda old, exc: f"old perceptual snapshot {old} not removed ({exc})",
    )


def _read_intake(directory: Path, manifest: dict) -> IntakeCursor | None:
    if manifest["format"] == 4:
        return None
    path = directory / INTAKE
    if file_sha256(path) != manifest["sha256"].get(INTAKE):
        raise ValueError("snapshot checksum mismatch: intake.json")
    raw = path.read_text()
    return None if raw.strip() == "null" else IntakeCursor.from_json(raw)


def _unspecified_intake(home: Path) -> None:
    """Old callers may save cursor-free lives, but must never silently lose a cursor."""
    latest = latest_name(home)
    if latest is None:
        return
    directory = home / "snapshots" / latest
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("format") not in _SUPPORTED_FORMATS:
            raise ValueError("unsupported snapshot format")
        cursor = _read_intake(directory, manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("cannot determine saved intake; pass intake explicitly") from exc
    if cursor is not None:
        raise ValueError("saved intake must be preserved or explicitly cleared with intake=None")


def _captured_count(state: dict, spec: PerceptualSpec) -> int:
    """Count occurrences in the same captured state that will be published."""
    if (
        not isinstance(state, dict)
        or type(state.get("schema")) is not int
        or state["schema"] != FIXED_FRAME_SCHEMA
        or state.get("kind") != FIXED_FRAME_KIND
    ):
        raise ValueError("perceptual snapshot requires the common fixed-frame state")
    if state.get("spec") != spec.to_json():
        raise IncompatibleHome("mind specification differs from the immutable home specification")
    memory = state.get("memory")
    inner = memory.get("state") if isinstance(memory, dict) else None
    times = inner.get("times") if isinstance(inner, dict) else None
    if not isinstance(times, torch.Tensor) or times.ndim != 2 or times.shape[1] != spec.time_dim:
        raise ValueError("invalid fixed-frame common history count")
    return len(times)


def validate_intake_count(cursor: IntakeCursor, count: int, fixed_indices: Iterable[int]) -> None:
    """Validate that intake progress has real fixed-frame evidence after its start."""
    cursor.validate_episode_count(count)
    admitted_frames = sum(row >= cursor.start_episode for row in fixed_indices)
    if admitted_frames < cursor.admitted:
        raise ValueError("intake progress disagrees with the saved fixed-frame episode count")


def save(
    mind: Mind,
    home: Path | str,
    keep: int = KEEP,
    *,
    intake: IntakeCursor | None | _Unspecified = _UNSPECIFIED,
) -> Path:
    """Atomically save vectors and acquisition control without replacing innate machinery.

    Omitting intake supports existing cursor-free callers. Once a cursor has been saved,
    callers must explicitly preserve, replace or clear it; accidental omission is refused.
    """
    _keep(keep)
    home = Path(home)
    spec, raw_spec = _home_spec(home)
    component = fixed_frame(mind)
    if spec.to_json() != component.spec.to_json():
        raise IncompatibleHome("mind specification differs from the immutable home specification")
    if component.vision.checkpoint_sha256 != spec.model_sha256 or component.vision.dim != spec.dim:
        raise IncompatibleHome("mind vision differs from the immutable home specification")
    if isinstance(intake, _Unspecified):
        _unspecified_intake(home)
        intake = None
    if intake is not None:
        if not isinstance(intake, IntakeCursor):
            raise ValueError("intake must be an IntakeCursor or None")
    state = mind.state()
    count = _captured_count(state, spec)
    if intake is not None:
        validate_intake_count(intake, count, checkpoint_fixed_indices(state["memory"], spec))
    snaps = home / "snapshots"
    snaps.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc)
    name, number = next_snapshot_name(complete_snapshots(home), now)
    tmp = snaps / f".tmp-{name}"
    tmp.mkdir()
    try:
        _fsync_file(tmp / SPEC, raw_spec)
        _fsync_torch(tmp / STATE, state)
        _fsync_file(tmp / INTAKE, b"null" if intake is None else intake.to_json().encode())
        manifest = {
            "format": FORMAT,
            "kind": KIND,
            "name": name,
            "number": number,
            "created": now.isoformat(),
            "episodes": count,
            "model_sha256": spec.model_sha256,
            "sha256": {filename: file_sha256(tmp / filename) for filename in (SPEC, STATE, INTAKE)},
        }
        _fsync_file(tmp / "manifest.json", json.dumps(manifest, indent=2).encode())
        final = _publish_snapshot(snaps, tmp, name, write_file=_fsync_file, sync_dir=_fsync_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _prune(snaps, keep, name)
    return final


def _empty_destination(home: Path) -> None:
    if home.is_symlink() or (home.exists() and (not home.is_dir() or any(home.iterdir()))):
        raise FileExistsError(
            f"refusing to overwrite existing life or nonempty destination: {home}"
        )


def birth(
    home: Path | str,
    checkpoint: Path | str,
    *,
    seed: int = 1,
    device: torch.device | str = "cpu",
    keep: int = KEEP,
    max_batch: int = 4,
    workspace_mib: float = 256,
) -> tuple[Mind, str]:
    """Validate and stage a whole new home before publishing it by a single rename."""
    _keep(keep)
    home, checkpoint = Path(home).absolute(), Path(checkpoint)
    _empty_destination(home)
    expected = file_sha256(checkpoint)
    vision = PatchSumVision.load(
        checkpoint,
        expected_sha256=expected,
        device=device,
        max_batch=max_batch,
        workspace_mib=workspace_mib,
    )
    mind = create_perceptual_mind(vision, seed=seed)
    home.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".birth-{home.name}-", dir=home.parent))
    try:
        shutil.copyfile(checkpoint, staging / MODEL)
        with (staging / MODEL).open("rb") as handle:
            os.fsync(handle.fileno())
        if file_sha256(staging / MODEL) != expected:
            raise IncompatibleHome(
                "the copied perceptual model differs from the validated checkpoint"
            )
        _fsync_file(staging / SPEC, fixed_frame(mind).spec.to_json().encode())
        snapshot = save(mind, staging, keep)
        _fsync_dir(staging)
        _empty_destination(home)
        os.rename(staging, home)
        try:
            _fsync_dir(home.parent)
        except OSError as exc:
            raise OSError(
                f"perceptual home published at {home}, but parent fsync failed: {exc}"
            ) from exc
        return mind, snapshot.name
    finally:
        # After publication staging no longer exists; never remove the destination home.
        if staging.exists():
            shutil.rmtree(staging)


def _load_one(
    directory: Path,
    vision: PatchSumVision,
    spec: PerceptualSpec,
    raw_spec: bytes,
) -> tuple[Mind, IntakeCursor | None]:
    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError("snapshot manifest must be an object")
    if (
        type(manifest.get("format")) is not int
        or manifest["format"] not in _SUPPORTED_FORMATS
        or manifest.get("kind") != KIND
    ):
        raise ValueError("snapshot is not supported perceptual format 4, 5 or 10")
    if manifest.get("name") != directory.name:
        raise ValueError("snapshot manifest name differs from its directory")
    if type(manifest.get("number")) is not int or manifest["number"] != int(
        directory.name.rsplit("-", 1)[1]
    ):
        raise ValueError("snapshot manifest number differs from its directory")
    if manifest.get("model_sha256") != spec.model_sha256:
        raise ValueError("snapshot model identity differs from its home")
    hashes = manifest.get("sha256")
    expected_files = (SPEC, STATE) if manifest["format"] == 4 else (SPEC, STATE, INTAKE)
    if not isinstance(hashes, dict) or set(hashes) != set(expected_files):
        raise ValueError("snapshot must hash exactly its declared files")
    for filename in expected_files:
        if hashes[filename] != file_sha256(directory / filename):
            raise ValueError(f"snapshot checksum mismatch: {filename}")
    if (directory / SPEC).read_bytes() != raw_spec:
        raise ValueError("snapshot specification differs from its home")
    state = torch.load(directory / STATE, weights_only=True, map_location="cpu")
    if manifest["format"] == FORMAT:
        count = _captured_count(state, spec)
    else:
        if not isinstance(state, dict) or set(state) != _LEGACY_STATE_FIELDS:
            raise ValueError("legacy perceptual snapshot requires the historical raw state")
        content = state["content"]
        if not isinstance(content, torch.Tensor) or content.ndim != 2:
            raise ValueError("invalid historical perceptual episode count")
        count = len(content)
    if type(manifest.get("episodes")) is not int or manifest["episodes"] != count:
        raise ValueError("snapshot episode count differs from its state")
    intake = _read_intake(directory, manifest)
    if intake is not None:
        if manifest["format"] == FORMAT:
            validate_intake_count(intake, count, checkpoint_fixed_indices(state["memory"], spec))
        else:
            intake.validate_episode_count(count)
    mind = restore_perceptual_mind(vision, spec, state)
    if mind.size != count:
        raise ValueError("snapshot episode count differs from restored common memory")
    return mind, intake


def load_bundle_named(
    home: Path | str,
    device: torch.device | str = "cpu",
    *,
    max_batch: int = 4,
    workspace_mib: float = 256,
) -> tuple[Mind, IntakeCursor | None, str]:
    """Load vectors and cursor together; a corrupt snapshot falls back as a complete pair."""
    home = Path(home)
    spec, raw_spec = _home_spec(home)
    vision = PatchSumVision.load(
        home / MODEL,
        expected_sha256=spec.model_sha256,
        device=device,
        max_batch=max_batch,
        workspace_mib=workspace_mib,
    )
    if vision.dim != spec.dim:
        raise IncompatibleHome("perceptual model dimension differs from its home specification")
    names = complete_snapshots(home)
    try:
        preferred = (home / "snapshots" / LATEST).read_text().strip()
    except FileNotFoundError:
        preferred = None
    except (OSError, UnicodeError) as exc:
        warnings.warn(
            f"perceptual snapshot pointer is unreadable ({exc}); trying a complete snapshot",
            UserWarning,
        )
        preferred = None
    if preferred is not None and preferred not in names:
        warnings.warn(
            f"perceptual snapshot pointer {preferred!r} is unreadable; trying a complete snapshot",
            UserWarning,
        )
    order = snapshot_order(names, preferred, upper=preferred if preferred in names else None)
    for name in order:
        try:
            mind, intake = _load_one(home / "snapshots" / name, vision, spec, raw_spec)
            return mind, intake, name
        except Exception as exc:
            warnings.warn(
                f"perceptual snapshot {name} is unreadable ({exc}); trying an earlier one",
                UserWarning,
            )
    if names:
        raise NoMind(
            f"perceptual snapshots at {home} exist but none could be read; see warnings above"
        )
    raise NoMind(f"no complete perceptual snapshot at {home}")


load_bundle = load_bundle_named


def load_named(
    home: Path | str,
    device: torch.device | str = "cpu",
    *,
    max_batch: int = 4,
    workspace_mib: float = 256,
) -> tuple[Mind, str]:
    mind, _, name = load_bundle_named(
        home, device, max_batch=max_batch, workspace_mib=workspace_mib
    )
    return mind, name


def load(
    home: Path | str,
    device: torch.device | str = "cpu",
    *,
    max_batch: int = 4,
    workspace_mib: float = 256,
) -> Mind:
    return load_named(home, device, max_batch=max_batch, workspace_mib=workspace_mib)[0]
