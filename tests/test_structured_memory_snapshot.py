"""Versioned Mind persistence for structural groups and chronological encounters."""

import hashlib
import json

import pytest
import torch

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal, content_digest


def vectors():
    generator = torch.Generator().manual_seed(519)
    return torch.randn(5, 2048, generator=generator, dtype=torch.complex64)


def assert_history(left, right):
    assert byte_equal(left.memory.states, right.memory.states)
    assert byte_equal(left.memory.wholes, right.memory.wholes)
    assert byte_equal(left.memory.times, right.memory.times)
    assert byte_equal(left.episodes.bank, right.episodes.bank)
    assert byte_equal(left.context.state()["vector"], right.context.state()["vector"])
    assert content_digest(left.episodes.state()) == content_digest(right.episodes.state())


def test_structured_snapshot_retains_chronology_parts_and_continuation(tmp_path):
    mind = Mind.born(Givens(seed=21, blend_scale=1.0))
    a, b, c, d, e = vectors()
    mind.perceive_state(a)
    first = mind.memory.whole_at(0)
    previous = mind.memory.observe(torch.stack((b, c)), ticks=0)
    earlier = snapshot.save(mind, tmp_path)
    assert json.loads((earlier / "manifest.json").read_text())["format"] == 6
    before_tick = mind.now_tick()

    outer = mind.memory.observe([e, [d, [b, a], d], previous], ticks=3)
    group = mind.memory.parts(outer)[1]
    inner = mind.memory.parts(group)[1]
    assert byte_equal(mind.memory.parts(inner), torch.stack((b, a)))
    assert byte_equal(mind.memory.parts(group), torch.stack((d, inner, d)))
    assert byte_equal(mind.memory.parts(outer), torch.stack((e, group, previous)))
    assert byte_equal(mind.memory.wholes, torch.stack((first, previous, outer)))
    assert mind.episodes.size == len(mind.memory.times) == 3
    assert mind.now_tick() == before_tick + 3

    saved = snapshot.save(mind, tmp_path)
    manifest = json.loads((saved / "manifest.json").read_text())
    episodes = torch.load(saved / "episodes.pt", weights_only=True)
    assert manifest["format"] == 7 and manifest["episodes"] == 3
    assert len(episodes["associations"]["links"]) == 5
    assert len(episodes["associations"]["occurrences"]) == 3
    with (saved / "episodes.pt").open("rb") as stream:
        assert manifest["episodes_sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
    assert snapshot.home_kind(tmp_path) == "core"
    assert snapshot.complete_snapshots(tmp_path) == [earlier.name, saved.name]
    assert snapshot.latest_name(tmp_path) == saved.name

    old = snapshot.load_snapshot(tmp_path, earlier.name)
    assert byte_equal(old.memory.wholes, torch.stack((first, previous)))
    restored, name = snapshot.load_named(tmp_path)
    assert name == saved.name
    assert_history(mind, restored)
    assert byte_equal(restored.memory.parts(inner), torch.stack((b, a)))
    assert byte_equal(restored.memory.lookup([d])[0], outer[None])
    assert byte_equal(restored.memory.parts(outer), torch.stack((e, group, previous)))

    # Reuse a structural group and explicitly refer to an earlier encounter on the
    # same timeline. Saving must retain the RNG and future time of both histories.
    assert byte_equal(
        mind.memory.observe([group, [first, c]], ticks=4),
        restored.memory.observe([group, [first, c]], ticks=4),
    )
    for life in (mind, restored):
        assert life.perceive_state(a) == 4
    assert_history(mind, restored)


@pytest.mark.parametrize(
    "damage",
    [
        "format",
        "format_type",
        "missing_index",
        "downgrade_without_index",
        "checksum",
        "count",
        "count_type",
        "clock",
        "duplicate",
        "orphan",
        "extra_field",
    ],
)
def test_bad_structured_snapshot_falls_back_to_earlier_format(tmp_path, damage):
    mind = Mind.born(Givens(seed=45))
    a, b, c, *_ = vectors()
    mind.perceive_state(a)
    earlier = snapshot.save(mind, tmp_path)
    mind.memory.observe([[b, c], a], ticks=3)
    saved = snapshot.save(mind, tmp_path)
    manifest_path = saved / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format"] == 7
    if damage == "format":
        manifest["format"] = 6
    elif damage == "format_type":
        manifest["format"] = 7.0
    elif damage == "checksum":
        del manifest["episodes_sha256"]
    elif damage == "count":
        manifest["episodes"] += 1
    elif damage == "count_type":
        manifest["episodes"] = float(manifest["episodes"])
    elif damage == "clock":
        torch.save({"vector": torch.zeros(1)}, saved / "context.pt")
    else:
        episodes_path = saved / "episodes.pt"
        episodes = torch.load(episodes_path, weights_only=True)
        associations = episodes["associations"]
        if damage in ("missing_index", "downgrade_without_index"):
            del associations["occurrences"]
            if damage == "downgrade_without_index":
                manifest["format"] = 6
        elif damage == "duplicate":
            first, _ = associations["occurrences"]
            associations["occurrences"] = (first, first)
        elif damage == "orphan":
            # Declare the structural group as the second time slot, leaving the
            # actual encounter as an unreferenced node in the membership DAG.
            first, _ = associations["occurrences"]
            group = next(i for i in associations["links"] if i not in associations["occurrences"])
            associations["occurrences"] = (first, group)
        else:
            associations["unexpected"] = True
        torch.save(episodes, episodes_path)
        # Recompute the external digest so the reader must validate the actual
        # representation rather than relying on a checksum mismatch.
        with episodes_path.open("rb") as stream:
            manifest["episodes_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        snapshot.load_snapshot(tmp_path, saved.name)
    with pytest.warns(UserWarning, match="trying an earlier one"):
        restored, name = snapshot.load_named(tmp_path)
    assert name == earlier.name
    assert_history(restored, snapshot.load_snapshot(tmp_path, earlier.name))


def test_incomplete_structured_manifest_identifies_core_home(tmp_path):
    incomplete = tmp_path / "snapshots" / "20261222T000000000000Z-000001"
    incomplete.mkdir(parents=True)
    (incomplete / "manifest.json").write_text('{"format": 7}')
    assert snapshot.home_kind(tmp_path) == "core"
    assert snapshot.exists(tmp_path)
    assert not snapshot.complete_snapshots(tmp_path)
