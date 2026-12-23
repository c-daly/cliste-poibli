"""Historical visual encounters retain actual bytes, times and ordinal correspondence."""

import hashlib
import json

import pytest
import torch

from cliste.core import snapshot
from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import PackedVector, ResidualVector, VectorMember
from cliste.life.visual.history import (
    iter_packed_encounters,
    iter_packed_members,
    read_native_encounter,
)
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.codecs.visual_storage import PackedArchive, PackedPerceptCodec
from native_fixtures import assert_state, codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def assert_retained_record(memory, row, source, record):
    whole = memory.whole_at(row)
    members = memory.members(whole)
    assert len(members) == 3 + len(record["packed"])
    assert all(isinstance(member, VectorMember) for member in members)
    assert all(
        member.producer == (record["state_sha256"], record["checkpoint_sha256"])
        for member in members
    )
    assert members[0].representation == members[1].representation
    assert members[2].representation == members[3].representation
    assert members[0].representation != members[2].representation
    assert_state(members[0].value, record["dimensions"][0])
    assert_state(members[1].value, record["dimensions"][1])
    assert_state(members[2].value, record["overview"])
    assert_state(memory.projection(whole), record["overview"])
    dense = source.dense_percept(record)
    assert_state(read_native_encounter(memory, whole).state(), dense.state())
    for i, member in enumerate(members[3:]):
        if source.bits:
            value = member.value
            if len(source.vectors):
                assert isinstance(value, ResidualVector)
                assert_state(value.references, record["references"][i])
                assert_state(value.predictor.vectors, source.vectors)
                assert_state(value.predictor.roles, source.codec.place_codes())
                assert_state(value.predictor.source_indices, source.slots)
                value = value.residual
            assert isinstance(value, PackedVector)
            assert value.bits == source.bits
            assert_state(value.coordinates, record["packed"][i])
            assert_state(value.scale, record["scales"][i])
        else:
            assert_state(member.value, record["packed"][i])
        assert_state(member.decoded(), dense.raw[i])


@pytest.mark.parametrize("blend_scale", [0.0, 1.0])
def test_live_native_history_keeps_recorded_contexts_clock_and_continuation(
    tmp_path, codec, blend_scale
):
    source = create_visual_mind(codec, seed=9, max_patterns=8, blend_scale=blend_scale)
    first, second = picture(seed=1), picture(seed=2)
    source.observe(first, ticks=4, acquire=False)
    source.advance(19)
    source.observe(first, ticks=0, acquire=False)
    source.observe(second, ticks=7, acquire=False)
    source.advance(17)
    before = content_digest(source.state())
    restored_source = restore_visual_mind(codec, source.state())
    assert content_digest(restored_source.state()) == before
    assert restored_source.perception.spec.blend_scale == blend_scale
    assert not byte_equal(source.context.vector, source.contexts[-1])
    packer = PackedPerceptCodec(codec, 8)
    packed = PackedArchive.from_records(packer, source.perception.history.episodes)
    for (_, projection), row in zip(iter_packed_members(packed, [2, 0]), (2, 0), strict=True):
        assert byte_equal(projection.value, packed.record_at(row)["overview"])
    with pytest.raises(ValueError, match="unknown packed encounter"):
        list(iter_packed_members(packed, [-1]))

    memory = Memory.from_state(source.memory.state())
    assert content_digest(source.state()) == before
    assert len(memory) == source.size
    assert byte_equal(memory.times, source.contexts)
    assert byte_equal(memory.context.state()["vector"], source.context.state()["vector"])
    for field in ("base", "beta", "places", "taus", "clock", "now_dims"):
        assert byte_equal(getattr(memory.context, field), getattr(source.context, field))
    assert not byte_equal(memory.whole_at(0), memory.whole_at(1))
    for row, record in enumerate(packed.iter_records()):
        assert_retained_record(memory, row, packer, record)

    checkpoint = tmp_path / "memory.pt"
    memory.save(checkpoint)
    restored = Memory.load(checkpoint)
    assert byte_equal(memory.wholes, restored.wholes)
    assert byte_equal(memory.times, restored.times)
    assert byte_equal(memory.context.state()["vector"], restored.context.state()["vector"])
    for row, record in enumerate(packed.iter_records()):
        assert_retained_record(restored, row, packer, record)

    source.observe(picture(seed=3), ticks=11, acquire=False)
    packed = PackedArchive.from_records(packer, source.perception.history.episodes)
    next_encounter = list(iter_packed_encounters(packed, source.contexts))[-1]
    whole = memory.observe(next_encounter.parts, projection=next_encounter.projection, ticks=11)
    assert byte_equal(
        whole,
        restored.observe(next_encounter.parts, projection=next_encounter.projection, ticks=11),
    )
    assert byte_equal(memory.times, source.contexts)
    assert byte_equal(memory.context.state()["vector"], source.context.state()["vector"])
    assert byte_equal(restored.context.state()["vector"], memory.context.state()["vector"])


@pytest.mark.parametrize("bits", [0, 4, 8])
def test_standalone_packed_history_keeps_exact_regions_and_predictors(tmp_path, codec, bits):
    dense = codec.encode_dense(picture(seed=5))
    assert len(dense.raw) > 1
    if bits:
        angles = torch.rand((3, codec.dim), generator=torch.Generator().manual_seed(105)) * 6 - 3
        bank = torch.polar(torch.ones_like(angles), angles)
        packer = PackedPerceptCodec(codec, bits, bank, torch.tensor([4, 1, 9]))
        references = (torch.arange(64) % 3)[None].repeat(len(dense.raw), 1)
        references[1::2] = -1
    else:
        packer = PackedPerceptCodec(codec, bits)
        references = None
    record = packer.pack_record(dense, references)
    packed = PackedArchive.from_records(packer, [record])
    settings = Givens(dim=codec.dim, time_dim=2048)
    context = Context(settings)
    times = context.encounter(dense.overview, 13)[None]
    context.tick(17)
    current = context.state()["vector"]
    before = content_digest(packed.state())
    ((members, projection),) = tuple(iter_packed_members(packed))
    assert_state(projection.value, dense.overview)
    assert_state(members[0].value, dense.dimensions[0])
    assert_state(members[-1].decoded(), packer.dense_percept(record).raw[-1])
    memory = Memory.from_history(settings, current, iter_packed_encounters(packed, times))
    assert content_digest(packed.state()) == before
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.state()["vector"], current)
    assert_retained_record(memory, 0, packer, record)

    mind = Mind.from_memory(memory)
    earlier = snapshot.save(Mind.born(settings), tmp_path)
    saved = snapshot.save(mind, tmp_path)
    manifest_path = saved / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format"] == (9 if bits else 8)
    restored, name = snapshot.load_named(tmp_path)
    assert name == saved.name
    assert byte_equal(memory.wholes, restored.memory.wholes)
    assert byte_equal(memory.times, restored.memory.times)
    assert byte_equal(memory.context.state()["vector"], restored.context.state()["vector"])
    assert byte_equal(restored.episodes.bank[0], dense.overview.to(torch.complex64))
    assert_retained_record(restored.memory, 0, packer, record)

    if bits:
        episodes_path = saved / "episodes.pt"
        episodes = torch.load(episodes_path, weights_only=True)
        associations = episodes["associations"]
        assert len(associations["predictors"]) == 1
        # A format 8 reader cannot interpret the residual member references.
        original_manifest = manifest.copy()
        manifest["format"] = 8
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            snapshot.load_snapshot(tmp_path, saved.name)
        with pytest.warns(UserWarning, match="trying an earlier one"):
            _, name = snapshot.load_named(tmp_path)
        assert name == earlier.name
        # A checksum-valid format 9 archive still requires its predictor field.
        del associations["predictors"]
        torch.save(episodes, episodes_path)
        with episodes_path.open("rb") as stream:
            original_manifest["episodes_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest_path.write_text(json.dumps(original_manifest))
        with pytest.raises(ValueError):
            snapshot.load_snapshot(tmp_path, saved.name)


def test_packed_iterator_requires_aligned_actual_contexts(codec):
    packer = PackedPerceptCodec(codec, 8)
    packed = PackedArchive.from_records(packer, [packer.pack_record(codec.encode_dense(picture()))])
    for times in (
        torch.empty((0, 2048), dtype=torch.complex64),
        torch.ones((1, 2048), dtype=torch.complex128),
        torch.zeros((1, 2048), dtype=torch.complex64),
    ):
        with pytest.raises(ValueError, match="require one retained"):
            list(iter_packed_encounters(packed, times))


def test_non_cpu_predictor_packing_checks_source_reader_bytes(codec, monkeypatch):
    dense = codec.encode_dense(picture())
    bank = torch.ones((1, codec.dim), dtype=torch.complex64)
    packer = PackedPerceptCodec(codec, 8, bank, torch.tensor([3]))
    record = packer.pack_record(dense, torch.zeros((len(dense.raw), 64), dtype=torch.int64))
    packed = PackedArchive.from_records(packer, [record])
    expected = packer.dense_percept(record)
    calls = []

    def source_read(record):
        calls.append(record)
        return expected

    monkeypatch.setattr(packer, "dense_percept", source_read)
    assert len(list(iter_packed_members(packed))) == 1
    assert not calls

    # Emulate a device reader while keeping this test independent of CUDA.
    monkeypatch.setattr(codec, "device", torch.device("cuda"))
    assert len(list(iter_packed_members(packed))) == 1
    assert len(calls) == 1
    expected.raw[0, 0] += 1
    with pytest.raises(ValueError, match="native predictor reconstruction differs"):
        list(iter_packed_members(packed))
    assert len(calls) == 2


def test_native_readback_validates_source_shape_and_actual_projection(codec):
    source = create_visual_mind(codec)
    source.observe(picture(), acquire=False)
    memory = Memory.from_state(source.memory.state())
    parts = list(memory.members(memory.whole_at(0)))
    mixed = parts.copy()
    region = mixed[-1]
    mixed[-1] = VectorMember(region.value, region.representation, ("0" * 64, "1" * 64))
    whole = memory.observe(mixed, projection=mixed[2])
    with pytest.raises(ValueError, match="producer or member width mismatch"):
        read_native_encounter(memory, whole)
    whole = memory.observe(parts[:-1], projection=parts[2])
    with pytest.raises(ValueError, match="region count mismatch"):
        read_native_encounter(memory, whole)
    whole = memory.observe(parts, projection=parts[0])
    with pytest.raises(ValueError, match="projection differs"):
        read_native_encounter(memory, whole)


def test_incomplete_predictive_manifest_identifies_core_home(tmp_path):
    path = tmp_path / "snapshots" / "20261222T000000000000Z-000001"
    path.mkdir(parents=True)
    (path / "manifest.json").write_text('{"format": 9}')
    assert snapshot.home_kind(tmp_path) == "core"
    assert snapshot.exists(tmp_path)
    assert not snapshot.complete_snapshots(tmp_path)
