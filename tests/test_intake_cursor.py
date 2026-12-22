"""The administrative cursor is strict, bounded metadata rather than remembered content."""

from dataclasses import replace
import json

import pytest

from cliste.core.intake import IntakeCursor


def cursor(**kwargs):
    return IntakeCursor(source_kind="video", source_sha256="a" * 64, **kwargs)


def test_round_trip_keeps_declared_metadata_only():
    original = cursor(start_frame=240, stop_frame=816, every=24, next_ordinal=240, device="cuda:0")
    assert IntakeCursor.from_json(original.to_json()) == original
    assert IntakeCursor.from_dict(original.to_dict()) == original
    assert "source_path" not in original.to_dict()
    assert "pixels" not in original.to_dict()
    changed = replace(original, admitted=8, next_ordinal=432, status="paused")
    changed.validate_episode_count(8)
    # Other observations may enter this same life while one intake is paused.
    changed.validate_episode_count(15)
    with pytest.raises(ValueError, match="episode count"):
        changed.validate_episode_count(7)


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": True},
        {"schema": 2},
        {"source_kind": "caption"},
        {"source_sha256": "A" * 64},
        {"source_sha256": "a" * 63},
        {"start_frame": -1},
        {"next_ordinal": 1},
        {"ticks": False},
        {"every": 0},
        {"batch_size": 0},
        {"checkpoint_batches": 0},
        {"stop_frame": 0},
        {"admitted": 0.5},
        {"start_episode": -1},
        {"status": "lost"},
        {"device": "cuda:-1"},
        {"device": "cuda:01"},
        {"device": "mps"},
        {"stop_frame": 2, "admitted": 3, "next_ordinal": 3},
        {"source_kind": "folder", "every": 2},
        {"source_kind": "image", "admitted": 2, "next_ordinal": 2},
    ],
)
def test_bad_cursor_values_are_rejected(changes):
    data = cursor().to_dict()
    data.update(changes)
    with pytest.raises(ValueError):
        IntakeCursor.from_dict(data)


@pytest.mark.parametrize("change", ["missing", "extra", "list", "duplicate"])
def test_saved_cursor_structure_is_strict(change):
    data = cursor().to_dict()
    if change == "missing":
        del data["admitted"]
    elif change == "extra":
        data["caption"] = "not scheduling metadata"
    raw = json.dumps([] if change == "list" else data)
    if change == "duplicate":
        raw = raw[:-1] + ', "schema": 1}'
    with pytest.raises(ValueError):
        IntakeCursor.from_json(raw)


def test_stride_cursor_can_be_after_exclusive_stop():
    saved = cursor(
        start_frame=1, stop_frame=5, every=3, admitted=2, next_ordinal=7, status="complete"
    )
    assert saved.next_ordinal == 7
