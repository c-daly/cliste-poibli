"""Import a verified state lineage into a separate native home.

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
from cliste.life.visual import persistence
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import content_digest
from cliste.core.mind import Mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.core.snapshot_io import digest
from cliste.codecs.representation import valid_digest


def restore_state(codec: FeatureCodec, state_path: Path) -> Mind:
    """Validate and restore a complete current state."""
    return restore_visual_mind(codec, torch.load(state_path, weights_only=True, map_location="cpu"))


def import_state(
    home: Path,
    checkpoint: Path,
    expected_sha256: str,
    state_path: Path,
    *,
    device: str = "cpu",
    keep: int = 3,
) -> tuple[Mind, None, str]:
    """Atomically publish a new home, preserving vectors and lineage receipts."""
    if type(keep) is not int or keep < 1:
        raise ValueError("keep must be a positive integer")
    home, checkpoint, state_path = Path(home).absolute(), Path(checkpoint), Path(state_path)
    if not valid_digest(expected_sha256) or digest(checkpoint) != expected_sha256:
        raise ValueError("import checkpoint checksum mismatch")
    persistence._empty(home)
    sources = {"checkpoint": checkpoint, "state": state_path}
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
            mind = restore_state(codec, state_path)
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
