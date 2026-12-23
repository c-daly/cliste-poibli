"""Atomic Mind snapshots.

Format 3 holds flat traces, format 6 holds intact associations, and format 7
adds the ordered encounter identities for structured associations. Format 8
retains typed member storage and explicit encounter projections. Format 9
also preserves immutable predictor banks used by residual members.
Current checkpoints also contain the checked working selection and hold.
Only the newest few snapshots are kept.

A snapshot is written into snapshots/.tmp-<name>, every file fsynced, renamed to
snapshots/<name>, and only then does snapshots/LATEST point at it (via an atomic replace).
After that, all but the newest `keep` complete snapshots are removed. Readers never look at
.tmp- directories. A home holding only iteration-1 or iteration-2 snapshots (formats 1 and 2,
which have no time) is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import warnings
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import torch

from cliste.core.appearances import Appearances
from cliste.core.beliefs import Beliefs
from cliste.core.context import Context, valid_context_vector
from cliste.core.episodes import Episodes
from cliste.core.givens import Atoms, Givens
from cliste.core.memory import (
    ASSOCIATION_FIELDS,
    PREDICTIVE_ASSOCIATION_FIELDS,
    STRUCTURED_ASSOCIATION_FIELDS,
    TYPED_ASSOCIATION_FIELDS,
    Memory,
)
from cliste.core.mind import Mind
from cliste.core.snapshot_io import (
    LATEST as LATEST,
    VISUAL_MARKER,
    VISUAL_SNAPSHOT_KIND,
    next_snapshot_name,
    prune_snapshots,
    snapshot_names,
    snapshot_order,
)
from cliste.core.snapshot_io import fsync_dir as _fsync_dir
from cliste.core.snapshot_io import fsync_file as _fsync_file
from cliste.core.snapshot_io import fsync_torch as _fsync_torch
from cliste.core.snapshot_io import publish_snapshot as _publish_snapshot
from cliste.core.text import Units

FORMAT = 3
ASSOCIATIVE_FORMAT = 6  # 4 and 5 belong to historical fixed-frame perceptual snapshots.
STRUCTURED_FORMAT = 7
TYPED_FORMAT = 8
PREDICTIVE_FORMAT = 9
_ASSOCIATION_FORMATS = {
    ASSOCIATION_FIELDS: ASSOCIATIVE_FORMAT,
    STRUCTURED_ASSOCIATION_FIELDS: STRUCTURED_FORMAT,
    TYPED_ASSOCIATION_FIELDS: TYPED_FORMAT,
    PREDICTIVE_ASSOCIATION_FIELDS: PREDICTIVE_FORMAT,
}
KEEP = 3  # the newest few, so a corrupt newest snapshot can still fall back to an earlier one
FORMAT_2 = (
    "manifest.json",
    "givens.json",
    "appearances.pt",
    "units.pt",
    "episodes.pt",
    "beliefs.pt",
    "rng.pt",
)
REQUIRED = FORMAT_2 + ("context.pt", "working.pt")
FORMAT_1 = ("manifest.json", "givens.json", "vocabulary.pt", "traces.pt", "rng.pt")
GraphBuilder = Callable[[Mind], tuple[dict, bytes]]
_FORMAT_2_REFUSED = (
    "{home} holds an iteration-2 mind (snapshot format 2), which has no time and cannot be "
    "loaded by iteration 3; birth a new mind in another home"
)


class NoMind(FileNotFoundError):
    """No complete snapshot exists at this home."""


_BEFORE_BLOCKS_REFUSED = (
    "{home} holds an iteration-3 mind from before time had its own dimensions in each trace "
    "(no context block per moment), which this version cannot load; birth a new mind in another "
    "home"
)


class OldMind(NoMind):
    """The home holds an iteration-1 mind, which iteration 2 cannot load."""


class InnateChanged(ValueError):
    """The innate vision file differs from Cliste's original; every snapshot would fail alike."""


def home_kind(home: Path | str) -> str | None:
    """Recognize retained format markers even when their newest snapshot is incomplete."""
    home = Path(home)
    kinds: set[str] = set()
    if (home / VISUAL_MARKER).exists() or (home / VISUAL_MARKER).is_symlink():
        kinds.add("visual")
    if any(
        (home / name).exists() or (home / name).is_symlink()
        for name in ("perceptual.json", "perception.pt")
    ):
        kinds.add("perceptual")
    if (home / "innate-vision.pt").exists() or (home / "innate-vision.pt").is_symlink():
        kinds.add("core")
    snaps = home / "snapshots"
    if snaps.is_dir():
        for name in snapshot_names(snaps, ()):
            path = snaps / name
            if (path / "givens.json").exists():
                kinds.add("core")
            if (path / "perceptual.json").exists():
                kinds.add("perceptual")
            try:
                manifest = json.loads((path / "manifest.json").read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict):
                continue
            if manifest.get("kind") == VISUAL_SNAPSHOT_KIND:
                kinds.add("visual")
            if manifest.get("format") in (
                1,
                2,
                FORMAT,
                ASSOCIATIVE_FORMAT,
                STRUCTURED_FORMAT,
                TYPED_FORMAT,
                PREDICTIVE_FORMAT,
            ):
                kinds.add("core")
            if manifest.get("format") in (4, 5, 10) or manifest.get("kind") == "perceptual":
                kinds.add("perceptual")
    return "mixed" if len(kinds) > 1 else next(iter(kinds), None)


def _require_core(home: Path | str) -> None:
    kind = home_kind(home)
    if kind == "mixed":
        raise ValueError(f"{home} mixes incompatible checkpoint types")
    if kind == "visual":
        raise ValueError(f"{home} holds a packed visual mind. Use cliste native")
    if kind == "perceptual":
        raise ValueError(f"{home} holds a perceptual mind. This command requires a core mind")


def save(
    mind: Mind, home: Path | str, graph_builder: GraphBuilder | None = None, keep: int = KEEP
) -> Path:
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    _require_core(home)
    snaps = Path(home) / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    name, number = next_snapshot_name(complete_snapshots(home), now)
    tmp = snaps / f".tmp-{name}"
    tmp.mkdir()
    try:
        final = _write(mind, snaps, tmp, name, number, now, graph_builder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # no half-written directory is left behind
        raise
    _prune(snaps, keep, name)
    return final


def _prune(snaps: Path, keep: int, newest: str) -> None:
    prune_snapshots(
        snaps,
        complete_snapshots(snaps.parent),
        keep,
        preserve=newest,
        warning=lambda old, exc: f"old snapshot {old} not removed ({exc})",
    )


def _association_format(associations: object) -> int:
    if isinstance(associations, dict):
        format_number = _ASSOCIATION_FORMATS.get(frozenset(associations))
        if format_number is not None:
            return format_number
    raise ValueError("invalid episode associations")


def _write(
    mind: Mind,
    snaps: Path,
    tmp: Path,
    name: str,
    number: int,
    now: datetime,
    graph_builder: GraphBuilder | None,
) -> Path:
    # Every state accessor below owns its returned payload. Capture the
    # learner and its shared history once; intake may resume during disk I/O.
    with mind._writer_lock, mind.episodes._capture_lock():
        manifest = {
            "format": FORMAT,
            "name": name,
            "created": now.isoformat(),
            "seed": mind.givens.seed,
            "number": number,
            "appearances": mind.appearances.size,
            "units": mind.units.size,
            "episodes": mind.episodes.size,
        }
        givens = mind.givens.to_json().encode()
        episodes = mind.episodes.state()
        if "associations" in episodes:
            manifest["format"] = _association_format(episodes["associations"])
        clock = mind.context.state()
        if not valid_context_vector(clock["vector"], mind.givens.time_dim, torch.complex128):
            raise ValueError("invalid memory clock")
        parts = {
            "appearances.pt": mind.appearances.state(),
            "units.pt": mind.units.state(),
            "episodes.pt": episodes,
            "working.pt": mind.working_state(),
            "beliefs.pt": mind.beliefs.state(),
            "context.pt": clock,
            "rng.pt": {"state": mind.rng.get_state()},
        }
        built = None
        if graph_builder is not None:
            try:
                built = graph_builder(mind)
            except Exception as exc:
                # A failed derived graph does not prevent saving the memory.
                warnings.warn(f"graph not built for snapshot {name} ({exc})", UserWarning)
    _fsync_file(tmp / "givens.json", givens)
    for filename, values in parts.items():
        _fsync_torch(tmp / filename, values)
    if "associations" in episodes:
        # Bind the ordered occurrences, their members and context rows together.
        with (tmp / "episodes.pt").open("rb") as stream:
            manifest["episodes_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (tmp / "working.pt").open("rb") as stream:
        manifest["working_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    _fsync_file(tmp / "manifest.json", json.dumps(manifest, indent=1).encode())
    if built is not None:
        graph, atlas = built
        _fsync_file(tmp / "graph.json", json.dumps(graph).encode())
        _fsync_file(tmp / "atlas.png", atlas)
    return _publish_snapshot(snaps, tmp, name, write_file=_fsync_file, sync_dir=_fsync_dir)


def _with_files(home: Path | str, files: tuple[str, ...]) -> list[str]:
    return snapshot_names(Path(home) / "snapshots", files)


def complete_snapshots(home: Path | str) -> list[str]:
    return _with_files(home, REQUIRED)


def latest_name(home: Path | str) -> str | None:
    pointer = Path(home) / "snapshots" / LATEST
    names = complete_snapshots(home)
    preferred = pointer.read_text().strip() if pointer.is_file() else None
    order = snapshot_order(names, preferred)
    return order[0] if order else None


def exists(home: Path | str) -> bool:
    return (
        home_kind(home) is not None
        or bool(complete_snapshots(home))
        or bool(_with_files(home, FORMAT_2))
        or bool(_with_files(home, FORMAT_1))
    )


def _load_one(path: Path, device: torch.device | str) -> Mind:
    manifest = json.loads((path / "manifest.json").read_text())
    format_number = manifest.get("format")
    if format_number == 2:
        raise OldMind(_FORMAT_2_REFUSED.format(home=path.parent.parent))
    if type(format_number) is not int or format_number not in (
        FORMAT,
        ASSOCIATIVE_FORMAT,
        STRUCTURED_FORMAT,
        TYPED_FORMAT,
        PREDICTIVE_FORMAT,
    ):
        raise ValueError(f"unsupported snapshot format {format_number!r}")
    raw = (path / "givens.json").read_text()

    def part(name: str) -> dict:
        return torch.load(path / name, weights_only=True)

    indexed = format_number in (
        ASSOCIATIVE_FORMAT,
        STRUCTURED_FORMAT,
        TYPED_FORMAT,
        PREDICTIVE_FORMAT,
    )
    if indexed and "episodes_sha256" not in manifest:
        raise ValueError("missing associative episode checksum")
    if "episodes_sha256" in manifest:
        with (path / "episodes.pt").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["episodes_sha256"]:
                raise ValueError("episode snapshot checksum mismatch")
    episodes = part("episodes.pt")
    if indexed != ("associations" in episodes):
        raise ValueError("episode representation disagrees with the snapshot format")
    if indexed:
        associations = episodes["associations"]
        if _association_format(associations) != format_number:
            raise ValueError("occurrence representation disagrees with the snapshot format")
    if indexed and (
        "times" not in episodes
        or type(manifest.get("episodes")) is not int
        or len(episodes["times"]) != manifest["episodes"]
    ):
        raise ValueError("associative episode count mismatch")
    if "time_weight" in json.loads(raw) or "times" not in episodes:
        raise OldMind(_BEFORE_BLOCKS_REFUSED.format(home=path.parent.parent))
    if "working_sha256" not in manifest:
        raise ValueError("missing working snapshot checksum")
    with (path / "working.pt").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["working_sha256"]:
            raise ValueError("working snapshot checksum mismatch")
    givens = Givens.from_json(raw)
    atoms = Atoms(givens, device)
    innate = None
    if givens.innate_vision is not None:
        from cliste.codecs.innate import Innate

        assert givens.innate_sha256 is not None
        home = path.parent.parent
        vision = home / givens.innate_vision
        try:
            innate = Innate.load(vision, givens.innate_sha256, device)
        except ValueError as exc:
            raise InnateChanged(str(exc)) from exc
        except OSError as exc:  # every snapshot would fail alike: no fallback
            raise InnateChanged(
                f"Cliste's innate vision file is missing or unreadable: {vision}"
            ) from exc

    rng = torch.Generator()
    rng.set_state(part("rng.pt")["state"])
    clock = part("context.pt")["vector"]
    if indexed and not valid_context_vector(clock, givens.time_dim, torch.complex128):
        raise ValueError("invalid associative memory clock")
    memory = Memory._with_context(Context(givens, device, vector=clock))
    mind = Mind(
        givens,
        atoms,
        Appearances.from_state(givens, atoms, part("appearances.pt"), device),
        Units.from_state(givens, atoms, part("units.pt"), device),
        Episodes.from_state(
            givens.dim,
            episodes,
            device,
            givens.time_dim,
            meanings=innate is not None,
            memory=memory,
        ),
        Beliefs.from_state(
            givens.dim,
            atoms.presence,
            part("beliefs.pt"),
            device,
            givens.second_weight,
            givens.belief_baseline,
            givens.distinctiveness_by,
        ),
        rng=rng,
        memory=memory,
        device=device,
        innate=innate,
    )
    mind.restore_working(part("working.pt"))
    return mind


def load_snapshot(home: Path | str, name: str, device: torch.device | str = "cpu") -> Mind:
    """Cliste's mind from exactly this complete snapshot; no fallback to another."""
    _require_core(home)
    if name not in complete_snapshots(home):
        raise NoMind(f"no complete snapshot named {name} at {home}")
    return _load_one(Path(home) / "snapshots" / name, device)


def write_graph(home: Path | str, name: str, graph: dict, atlas: bytes) -> None:
    """Replace graph.json and atlas.png of a complete snapshot, each written to a temporary
    name, fsynced and renamed into place. Nothing else in the snapshot, nor LATEST, is touched."""
    _require_core(home)
    if name not in complete_snapshots(home):
        raise NoMind(f"no complete snapshot named {name} at {home}")
    directory = Path(home) / "snapshots" / name
    for filename, data in (("graph.json", json.dumps(graph).encode()), ("atlas.png", atlas)):
        tmp = directory / f".tmp-{filename}"
        try:
            _fsync_file(tmp, data)
            os.replace(tmp, directory / filename)
        finally:
            tmp.unlink(missing_ok=True)
    _fsync_dir(directory)


def load(home: Path | str, device: torch.device | str = "cpu") -> Mind:
    return load_named(home, device)[0]


def load_named(home: Path | str, device: torch.device | str = "cpu") -> tuple[Mind, str]:
    """Cliste's mind and the name of the snapshot it was read from (an earlier one if the newest
    could not be read)."""
    _require_core(home)
    snaps = Path(home) / "snapshots"
    names = complete_snapshots(home)
    if not names and _with_files(home, FORMAT_1):
        raise OldMind(
            f"{home} holds an iteration-1 mind (snapshot format 1), which iteration 2 cannot "
            "load; birth a new mind in another home"
        )
    if not names and _with_files(home, FORMAT_2 + ("context.pt",)):
        raise NoMind(f"no complete working checkpoint at {home}; birth a new mind in another home")
    if not names and _with_files(home, FORMAT_2):
        raise OldMind(_FORMAT_2_REFUSED.format(home=home))
    pointer = snaps / LATEST
    preferred = pointer.read_text().strip() if pointer.is_file() else None
    for name in snapshot_order(names, preferred):
        try:
            return _load_one(snaps / name, device), name
        except (OldMind, InnateChanged):  # not a corrupt snapshot: say so, no fallback
            raise
        except Exception as exc:  # any unreadable snapshot: warn and try an earlier one
            warnings.warn(
                f"snapshot {name} is unreadable ({exc}); trying an earlier one", UserWarning
            )
    if names:
        raise NoMind(
            f"{len(names)} snapshots at {home} exist but none could be read; see warnings above"
        )
    raise NoMind(f"no mind at {home}; run `cliste birth` first")
