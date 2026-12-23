"""Filesystem snapshot operations shared by the format-specific readers."""

from datetime import datetime, timezone

import pytest

from cliste.core import snapshot, snapshot_io
from cliste.life import fixed_frame_snapshot as perceptual_snapshot
from cliste.life.visual import persistence


def test_complete_directory_discovery_preserves_each_format_name_and_symlink_policy(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    complete = "20261221T000000000000Z-000001"
    grammar_free = "older-name-000002"
    symlink = "20261221T000000000000Z-000003"
    files = set(snapshot.REQUIRED) | set(perceptual_snapshot.REQUIRED_V4) | set(persistence.FILES)
    for name in (complete, grammar_free, ".tmp-unpublished"):
        directory = snapshots / name
        directory.mkdir()
        for filename in files:
            (directory / filename).touch()
    (snapshots / symlink).symlink_to(snapshots / complete, target_is_directory=True)
    (snapshots / "20261221T000000000000Z-000004").mkdir()  # missing required files

    assert snapshot.complete_snapshots(tmp_path) == [complete, symlink, grammar_free]
    assert perceptual_snapshot.complete_snapshots(tmp_path) == [complete, symlink]
    assert persistence._names(tmp_path) == [complete]


def test_pointer_order_preserves_explicit_recovery_bounds_and_protects_orphans(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    older, incomplete, orphan = [f"20261221T000000000000Z-{number:06d}" for number in (1, 2, 3)]
    for name in (older, orphan):
        directory = snapshots / name
        directory.mkdir()
        for filename in (*persistence.FILES, "manifest.json"):
            (directory / filename).touch()

    names = [older, orphan]
    pointer = snapshots / snapshot_io.LATEST
    pointer.write_text(older)
    assert persistence._order(tmp_path) == [older]
    # A syntactically valid but missing native pointer still bounds recovery.
    pointer.write_text(incomplete)
    assert persistence._order(tmp_path) == [older]
    # Other readers may recover without that bound.
    assert snapshot_io.snapshot_order(names, incomplete) == [orphan, older]
    pointer.write_text("../bad")
    assert persistence._order(tmp_path) == [orphan, older]


def test_next_name_and_pruning_include_complete_orphans_and_can_preserve_published_name(tmp_path):
    names = [f"20261221T000000000000Z-{number:06d}" for number in (1, 2, 3)]
    now = datetime(2026, 12, 21, tzinfo=timezone.utc)
    assert snapshot_io.next_snapshot_name(names, now) == ("20261221T000000000000Z-000004", 4)
    for name in names:
        (tmp_path / name).mkdir()
    snapshot_io.prune_snapshots(
        tmp_path, names, 1, preserve=names[0], warning=lambda name, exc: f"{name}: {exc}"
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == [names[0], names[2]]

    # One failure must warn and leave unrelated directories untouched.
    with pytest.warns(UserWarning, match=names[1]):
        snapshot_io.prune_snapshots(
            tmp_path, names, 1, preserve=names[0], warning=lambda name, exc: f"{name}: {exc}"
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == [names[0], names[2]]
