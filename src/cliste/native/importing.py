"""Import a verified state lineage into a separate native home.

This adapter understands the recorded base-plus-suffix transport.
Original state remains read-only. A state export
does not carry an intake cursor, so the new home starts with no resumable intake.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

import torch

from cliste.core import snapshot_io
from cliste.life.lock import home_lock
from cliste.native import persistence
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import content_digest
from cliste.native.mind import NativeMind
from cliste.native.snapshot import restore_snapshot_regions
from cliste.core.snapshot_io import digest
from cliste.codecs.representation import valid_digest


def restore_state(
    codec: FeatureCodec, state_path: Path, suffix_path: Path | None = None
) -> NativeMind:
    """Validate a full state, or its explicitly linked append-only suffix."""
    parent = restore_snapshot_regions(torch.load(state_path, weights_only=True, map_location="cpu"))
    if suffix_path is None:
        return NativeMind.from_state(codec, parent)
    # Validate the parent independently; the suffix must not launder a bad base.
    NativeMind.from_state(codec, parent)
    if "memory" not in parent:
        raise ValueError("the append-only suffix requires an unwrapped native parent")
    delta = torch.load(suffix_path, weights_only=True, map_location="cpu")
    if (
        not isinstance(delta, dict)
        or set(delta) != {"schema", "base_sha256", "base_count", "suffix"}
        or type(delta["schema"]) is not int
        or delta["schema"] != 1
        or type(delta["base_count"]) is not int
        or delta["base_sha256"] != digest(state_path)
        or delta["base_count"] != len(parent["memory"]["episodes"])
        or not isinstance(delta["suffix"], dict)
    ):
        raise ValueError("incompatible native suffix")
    state = dict(delta["suffix"])
    if any(
        content_digest(state.get(key)) != content_digest(parent.get(key))
        for key in ("schema", "kind", "identity", "spec")
    ):
        raise ValueError("native suffix changed the representation namespace")
    memory = state.get("memory")
    if not isinstance(memory, dict) or memory.keys() != parent["memory"].keys():
        raise ValueError("native suffix changed the memory envelope")
    if any(
        content_digest(memory[key]) != content_digest(parent["memory"][key])
        for key in parent["memory"]
        if key != "episodes"
    ):
        raise ValueError("native suffix changed the memory envelope")
    if not isinstance(memory["episodes"], list):
        raise ValueError("native suffix episodes must be a list")
    contexts = state.get("contexts")
    if (
        not isinstance(contexts, torch.Tensor)
        or contexts.ndim != 2
        or contexts.shape[1:] != parent["contexts"].shape[1:]
        or contexts.dtype != parent["contexts"].dtype
        or len(contexts) != len(memory["episodes"])
    ):
        raise ValueError("native suffix contexts do not match its episodes")
    state["memory"] = dict(memory)
    state["memory"]["episodes"] = parent["memory"]["episodes"] + memory["episodes"]
    state["contexts"] = torch.cat((parent["contexts"], contexts))
    if content_digest(parent["bank"]) != content_digest(state.get("bank")):
        raise ValueError("native parent bank changed")
    return NativeMind.from_state(codec, state)


def import_state(
    home: Path,
    checkpoint: Path,
    expected_sha256: str,
    state_path: Path,
    *,
    suffix_path: Path | None = None,
    device: str = "cpu",
    keep: int = 3,
) -> tuple[NativeMind, None, str]:
    """Atomically publish a new home, preserving vectors and lineage receipts."""
    if type(keep) is not int or keep < 1:
        raise ValueError("keep must be a positive integer")
    home, checkpoint, state_path = Path(home).absolute(), Path(checkpoint), Path(state_path)
    suffix_path = None if suffix_path is None else Path(suffix_path)
    if not valid_digest(expected_sha256) or digest(checkpoint) != expected_sha256:
        raise ValueError("import checkpoint checksum mismatch")
    persistence._empty(home)
    sources = {"checkpoint": checkpoint, "state": state_path}
    if suffix_path is not None:
        sources["suffix"] = suffix_path
    identities = {key: digest(path) for key, path in sources.items()}
    home.parent.mkdir(parents=True, exist_ok=True)
    with home_lock(home.parent):
        persistence._empty(home)
        staging = Path(tempfile.mkdtemp(prefix=f".import-{home.name}-", dir=home.parent))
        try:
            shutil.copyfile(checkpoint, staging / persistence.MODEL)
            with (staging / persistence.MODEL).open("rb") as handle:
                os.fsync(handle.fileno())
            codec = persistence._codec(staging / persistence.MODEL, expected_sha256, device)
            mind = restore_state(codec, state_path, suffix_path)
            expected_state = content_digest(mind.state())
            marker = persistence.write_marker(staging, mind)
            name = persistence.save(staging, mind, intake=None, keep=keep)
            stored, cursor, count = persistence._snapshot(
                staging / "snapshots" / name,
                persistence._canonical(marker),
                digest(staging / persistence.MARKER),
            )
            if cursor is not None or count != mind.size or content_digest(stored) != expected_state:
                raise ValueError("import did not preserve the complete native state")
            if any(digest(path) != identities[key] for key, path in sources.items()):
                raise ValueError("source changed while importing native state")
            snapshot_io.fsync_file(
                staging / "import.json",
                persistence._json(
                    dict(
                        schema=1,
                        kind="cliste-native-state-import",
                        sources={
                            key: dict(path=str(path.resolve()), sha256=identities[key])
                            for key, path in sources.items()
                        },
                        snapshot=name,
                        episodes=mind.size,
                        state_value_sha256=expected_state,
                        intake=None,
                        intake_note="State transport contains no resumable intake cursor.",
                    )
                ),
            )
            snapshot_io.fsync_dir(staging)
            persistence._empty(home)
            os.rename(staging, home)
            snapshot_io.fsync_dir(home.parent)
            return mind, None, name
        finally:
            if staging.exists():
                shutil.rmtree(staging)
