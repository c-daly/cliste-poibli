"""Retain native packed-region and predictor readback in the maintained suite."""

import pytest
import torch

from cliste.life.visual import persistence
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.codecs.visual_storage import PackedArchive, PackedPerceptCodec
from cliste.core.packing import dequantize, quantize
from cliste.core.snapshot_io import atomic_save
from native_fixtures import assert_state, codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def test_retained_regions_restore_and_continue(tmp_path, codec):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    first = picture(260, 260)
    second = first.clone()
    second[:, :12, :12] = 0
    mind.observe_batch([first, second, first], acquire=False)
    records = mind.perception.history.episodes
    assert torch.equal(records[0]["packed"], records[2]["packed"])
    assert (records[0]["packed"] == records[1]["packed"]).any()
    assert (records[0]["packed"] != records[1]["packed"]).any()

    original = mind.state()
    name = persistence.save(home, mind)
    stored = torch.load(home / "snapshots" / name / "state.pt", weights_only=True)
    assert_state(restore_visual_mind(mind.perception.codec, stored).state(), original)
    restored, _, restored_name = persistence.load(home)
    assert restored_name == name
    assert_state(restored.state(), original)
    assert_state(restored.perception.history.episodes, records)
    for learner in (restored, mind):
        learner.observe(first, acquire=False)
    assert_state(restored.state(), mind.state())
    persistence.save(home, restored)
    assert_state(persistence.load(home)[0].state(), mind.state())


@pytest.mark.parametrize("bits", [4, 8])
def test_predictor_residual_preserves_the_retained_representation(tmp_path, codec, bits):
    dense = codec.encode_dense(picture(seed=428))
    assert len(dense.raw) > 1
    angles = torch.rand((3, codec.dim), generator=torch.Generator().manual_seed(105)) * 6 - 3
    predictors = torch.polar(torch.ones_like(angles), angles)
    original_bank = predictors.clone()
    packer = PackedPerceptCodec(codec, bits, predictors, torch.tensor([0, 1, 2]))
    predictors.zero_()

    references = (torch.arange(64) % 3)[None].repeat(len(dense.raw), 1)
    references[1::2] = -1
    record = packer.pack_record(dense, references)
    assert_state(packer.vectors, original_bank)

    base = torch.zeros_like(dense.raw)
    base[::2] = (original_bank[references[::2]] * codec.place_codes()[None]).sum(1)
    packed, scales = quantize(dense.raw - base, bits)
    expected = base + dequantize(packed, scales, bits)
    actual = packer.dense_percept(record)
    assert_state(actual.raw, expected)
    assert_state(actual.overview, dense.overview)
    fallback, fallback_scales = quantize(dense.raw[1::2], bits)
    assert_state(actual.raw[1::2], dequantize(fallback, fallback_scales, bits))

    archive = PackedArchive.from_records(packer, [record])
    path = tmp_path / "residual.pt"
    checksum = atomic_save(path, archive.state())
    restored = PackedArchive.load(path, codec, expected_sha256=checksum)
    assert_state(restored.state(), archive.state())
    assert_state(restored.dense_percept_at(0).raw, expected)
    detached = restored.record_at(0)
    detached["packed"].zero_()
    assert_state(restored.state(), archive.state())
    assert not hasattr(packer, "episodes") and not hasattr(packer, "append")
    assert not hasattr(restored, "append") and not hasattr(restored, "save")
