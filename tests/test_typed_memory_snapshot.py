"""Typed associations retain their content and actual replay projection after a restart."""

import hashlib
import json

import pytest
import torch

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.packing import quantize
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import PackedVector, VectorMember


def vectors():
    generator = torch.Generator().manual_seed(519)
    return torch.randn(5, 2048, generator=generator, dtype=torch.complex64)


def typed_vectors(bits):
    generator = torch.Generator().manual_seed(520)
    dense = VectorMember(
        value=torch.randn(97, generator=generator, dtype=torch.complex128),
        representation="space",
        producer=("dense",),
    )
    raw = torch.randn(1, 41, generator=generator, dtype=torch.complex64)
    coordinates, scales = quantize(raw, bits)
    packed = VectorMember(
        value=PackedVector(coordinates=coordinates[0], scale=scales[0], bits=bits),
        representation="space",
        producer=("packed",),
    )
    projection = VectorMember(
        value=torch.randn(2048, generator=generator, dtype=torch.complex128),
        representation="space",
        producer=("overview",),
    )
    return dense, packed, projection


def assert_member(actual, expected):
    assert isinstance(actual, VectorMember)
    assert actual.representation == expected.representation
    assert actual.producer == expected.producer
    if isinstance(expected.value, PackedVector):
        assert isinstance(actual.value, PackedVector)
        assert actual.value.bits == expected.value.bits
        assert byte_equal(actual.value.coordinates, expected.value.coordinates)
        assert byte_equal(actual.value.scale.reshape(1), expected.value.scale.reshape(1))
    else:
        assert byte_equal(actual.value, expected.value)


def assert_history(left, right):
    assert byte_equal(left.memory.wholes, right.memory.wholes)
    assert byte_equal(left.memory.times, right.memory.times)
    assert byte_equal(left.episodes.bank, right.episodes.bank)
    assert byte_equal(left.context.state()["vector"], right.context.state()["vector"])
    assert content_digest(left.episodes.state()) == content_digest(right.episodes.state())


@pytest.mark.parametrize("bits", [4, 8])
def test_typed_snapshot_preserves_nested_members_projection_and_continuation(tmp_path, bits):
    mind = Mind.born(Givens(seed=21, blend_scale=1.0))
    a, b, c, d, e = vectors()
    mind.perceive_state(a)
    first = mind.memory.whole_at(0)
    flat = snapshot.save(mind, tmp_path)
    assert json.loads((flat / "manifest.json").read_text())["format"] == 6
    previous = mind.memory.observe([[b, c], d], ticks=0)
    structured = snapshot.save(mind, tmp_path)
    assert json.loads((structured / "manifest.json").read_text())["format"] == 7

    dense, packed, projection = typed_vectors(bits)
    future = mind.context.fork()
    when = future.encounter(projection.value, 3)
    reduced = mind.context.fork()
    reduced.encounter(projection.value.to(torch.complex64), 3)
    assert not byte_equal(future.state()["vector"], reduced.state()["vector"])
    outer = mind.memory.observe(
        [e, [dense, packed], projection, previous], projection=projection, ticks=3
    )
    group = mind.memory.members(outer)[1]
    assert byte_equal(mind.context.state()["vector"], future.state()["vector"])
    assert byte_equal(mind.memory.times[-1], when)
    assert byte_equal(mind.episodes.bank[-1], projection.value.to(torch.complex64))
    assert byte_equal(mind.memory.wholes, torch.stack((first, previous, outer)))

    saved = snapshot.save(mind, tmp_path)
    manifest = json.loads((saved / "manifest.json").read_text())
    episodes = torch.load(saved / "episodes.pt", weights_only=True)
    associations = episodes["associations"]
    assert manifest["format"] == 8 and manifest["episodes"] == 3
    assert set(associations) == {"rng", "vectors", "links", "occurrences", "typed", "projections"}
    assert len(associations["typed"]) == 3
    root = associations["occurrences"][-1]
    assert associations["projections"][root] == associations["links"][root][2]
    with (saved / "episodes.pt").open("rb") as stream:
        assert manifest["episodes_sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
    assert snapshot.home_kind(tmp_path) == "core"
    assert snapshot.complete_snapshots(tmp_path) == [flat.name, structured.name, saved.name]

    restored, name = snapshot.load_named(tmp_path)
    assert name == saved.name
    assert_history(mind, restored)
    actual_e, actual_group, actual_projection, actual_previous = restored.memory.members(outer)
    assert byte_equal(actual_e, e)
    assert byte_equal(actual_group, group)
    assert byte_equal(actual_previous, previous)
    assert_member(actual_projection, projection)
    assert byte_equal(restored.memory.projection(outer), projection.value)
    actual_dense, actual_packed = restored.memory.members(group)
    assert_member(actual_dense, dense)
    assert_member(actual_packed, packed)
    with pytest.raises(ValueError):
        restored.memory.parts(group)
    with pytest.raises(ValueError):
        restored.memory.parts(outer)
    assert byte_equal(restored.memory.lookup([e])[0], outer[None])
    for found in restored.memory.lookup([dense, packed]):
        assert byte_equal(found, outer[None])

    earlier = snapshot.load_snapshot(tmp_path, flat.name)
    assert byte_equal(earlier.memory.wholes, first[None])
    earlier = snapshot.load_snapshot(tmp_path, structured.name)
    assert byte_equal(earlier.memory.wholes, torch.stack((first, previous)))
    previous_group = earlier.memory.parts(previous)[0]
    assert byte_equal(earlier.memory.parts(previous_group), torch.stack((b, c)))

    # The restored life can reuse the typed group and choose the same actual
    # projection. Its newly generated identity and clock must match the original.
    assert byte_equal(
        mind.memory.observe([group, projection, a], projection=projection, ticks=4),
        restored.memory.observe([group, projection, a], projection=projection, ticks=4),
    )
    for life in (mind, restored):
        assert life.perceive_state(a) == 4
    assert_history(mind, restored)


def test_projection_only_snapshot_keeps_explicit_ordinary_member(tmp_path):
    mind = Mind.born(Givens(seed=24, blend_scale=1.0))
    a, b, *_ = vectors()
    whole = mind.memory.observe([a, b], projection=b)
    saved = snapshot.save(mind, tmp_path)
    manifest = json.loads((saved / "manifest.json").read_text())
    associations = torch.load(saved / "episodes.pt", weights_only=True)["associations"]
    assert manifest["format"] == 8
    assert associations["typed"] == {}
    assert associations["occurrences"] == tuple(associations["links"])
    (root,) = associations["occurrences"]
    assert associations["projections"] == {root: associations["links"][root][1]}
    restored, _ = snapshot.load_named(tmp_path)
    assert_history(mind, restored)
    assert byte_equal(restored.memory.parts(whole), torch.stack((a, b)))
    assert byte_equal(restored.episodes.bank[0], b)


def test_packed_projection_snapshot_preserves_retained_scale_and_coordinates(tmp_path):
    mind = Mind.born(Givens(seed=25, blend_scale=1.0))
    a, b, *_ = vectors()
    coordinates, scales = quantize(b[None], 8)
    projection = VectorMember(PackedVector(coordinates[0], scales[0], 8), "space", ("overview",))
    whole = mind.memory.observe([a, projection], projection=projection)
    saved = snapshot.save(mind, tmp_path)
    associations = torch.load(saved / "episodes.pt", weights_only=True)["associations"]
    assert associations["occurrences"] == tuple(associations["links"])
    restored, _ = snapshot.load_named(tmp_path)
    assert_history(mind, restored)
    assert_member(restored.memory.members(whole)[1], projection)
    assert byte_equal(restored.memory.projection(whole), projection.decoded())
    assert byte_equal(restored.episodes.bank[0], projection.decoded())


@pytest.mark.parametrize(
    "damage",
    [
        "format6",
        "format7",
        "format_type",
        "checksum_missing",
        "checksum_mismatch",
        "count",
        "count_type",
        "missing_typed",
        "missing_projections",
        "missing_occurrences",
        "downgrade_without_typed_fields",
        "extra_field",
        "unreachable_projection",
        "wrong_width_projection",
        "missing_actual_projection",
    ],
)
def test_bad_typed_snapshot_falls_back_to_earlier_format(tmp_path, damage):
    mind = Mind.born(Givens(seed=45))
    a, b, c, *_ = vectors()
    mind.perceive_state(a)
    mind.memory.observe([[a, b], c])
    earlier = snapshot.save(mind, tmp_path)
    dense, _, projection = typed_vectors(4)
    mind.memory.observe([dense, projection], projection=projection)
    saved = snapshot.save(mind, tmp_path)
    manifest_path = saved / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format"] == 8
    if damage in ("format6", "format7"):
        manifest["format"] = int(damage[-1])
    elif damage == "format_type":
        manifest["format"] = 8.0
    elif damage == "checksum_missing":
        del manifest["episodes_sha256"]
    elif damage == "checksum_mismatch":
        manifest["episodes_sha256"] = "0" * 64
    elif damage == "count":
        manifest["episodes"] += 1
    elif damage == "count_type":
        manifest["episodes"] = float(manifest["episodes"])
    else:
        episodes_path = saved / "episodes.pt"
        episodes = torch.load(episodes_path, weights_only=True)
        associations = episodes["associations"]
        first, _, root = associations["occurrences"]
        if damage in ("missing_typed", "missing_projections", "missing_occurrences"):
            del associations[damage.removeprefix("missing_")]
        elif damage == "downgrade_without_typed_fields":
            del associations["typed"]
            del associations["projections"]
            manifest["format"] = 7
        elif damage == "extra_field":
            associations["unexpected"] = True
        elif damage == "unreachable_projection":
            associations["projections"][root] = associations["links"][first][0]
        elif damage == "wrong_width_projection":
            associations["projections"][root] = associations["links"][root][0]
        elif damage == "missing_actual_projection":
            del associations["projections"][root]
        torch.save(episodes, episodes_path)
        # Exercise structural validation even when the archive checksum matches.
        with episodes_path.open("rb") as stream:
            manifest["episodes_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        snapshot.load_snapshot(tmp_path, saved.name)
    with pytest.warns(UserWarning, match="trying an earlier one"):
        restored, name = snapshot.load_named(tmp_path)
    assert name == earlier.name
    assert_history(restored, snapshot.load_snapshot(tmp_path, earlier.name))


def test_incomplete_typed_manifest_identifies_core_home(tmp_path):
    incomplete = tmp_path / "snapshots" / "20261222T000000000000Z-000001"
    incomplete.mkdir(parents=True)
    (incomplete / "manifest.json").write_text('{"format": 8}')
    assert snapshot.home_kind(tmp_path) == "core"
    assert snapshot.exists(tmp_path)
    assert not snapshot.complete_snapshots(tmp_path)
