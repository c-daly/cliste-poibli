"""Cue-selected feature operations, geometry and durable source provenance."""

import json

import pytest
import torch

from cliste.life.visual import cued_edit
from cliste.codecs.vision import NativeModel
from cliste.life.visual.cued_edit import (
    ARMS,
    install_cued_edit,
    map_slots,
    proposal_metadata,
    propose_cued_edit,
)
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.snapshot import restore as restore_visual_mind
from native_fixtures import replace_visual_record
from cliste.codecs.visual_operations import select_pairs
from cliste.life.visual.workspace import working_state
from test_native_cooperative import prepared
from test_native_working_operations import (  # noqa: F401
    acquire_distinct_patterns,
    codec,
    execution,
    mind,
    picture,
    readout_for,
    rehash_working,
)

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def mocked_recall(
    monkeypatch, mind, *, episode=0, region=0, offset=(0, 0), phase=(0, 0), status="accepted"
):
    source = mind._working_at(episode, 1).content
    placement = dict(
        candidate_episode=episode,
        region=region,
        offset_slots=list(offset),
        sampling_offset=list(phase),
    )
    decision = dict(
        status=status,
        candidate=episode,
        episode=episode if status == "accepted" else None,
        top_score=0.9,
        margin=0.2,
    )
    value = dict(
        selected_stage="placement",
        stages_executed=["ordinary", "placement"],
        arms={"placement": dict(policies={"baseline": decision}, placement=placement)},
        responses={episode: source} if status == "accepted" else {},
    )
    calls = []

    def search(*args, **kwargs):
        calls.append((args, kwargs))
        return value

    monkeypatch.setattr(cued_edit, "cooperative_search", search)
    return calls


def proposal(monkeypatch, mind, tmp_path, **settings):
    mocked_recall(monkeypatch, mind, **settings)
    tool = readout_for(mind, tmp_path)
    pixels = picture(34)
    return (
        propose_cued_edit(mind, pixels, torch.ones_like(pixels, dtype=torch.bool), readout=tool),
        tool,
    )


@pytest.mark.parametrize("offset", [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
def test_query_to_memory_mapping_preserves_both_signed_axes(offset):
    slots, reason = map_slots([18, 45], dict(offset_slots=list(offset), sampling_offset=[0, 0]))
    assert reason is None
    assert slots.tolist() == [18 + 8 * offset[0] + offset[1], 45 + 8 * offset[0] + offset[1]]


@pytest.mark.parametrize("phase", [(-1, 0), (0, 3), (-4, 3)])
def test_sampling_alignment_is_not_silently_rounded_to_feature_roles(phase):
    assert map_slots([18, 45], dict(offset_slots=[0, 0], sampling_offset=list(phase))) == (
        None,
        "nonzero_sampling_phase",
    )


@pytest.mark.parametrize("slots,offset", [([0, 8], [-1, 0]), ([7, 8], [0, 1]), ([56, 63], [1, 0])])
def test_invalid_role_mapping_never_wraps_rows_or_clips(slots, offset):
    assert map_slots(slots, dict(offset_slots=offset, sampling_offset=[0, 0])) == (
        None,
        "requested_position_outside_recalled_region",
    )


def test_proposal_uses_recalled_bundle_and_identical_algebra_for_all_arms(
    monkeypatch, mind, tmp_path
):
    mind.hold()
    mind.perception.begin_scene_recall()
    before = content_digest(mind.state())
    value, tool = proposal(monkeypatch, mind, tmp_path, offset=(-1, 1))
    assert content_digest(mind.state()) == before
    assert value["status"] == "ready" and value["memory_slots"] == [11, 38]
    assert tuple(value["arms"]) == ARMS
    raw = value["original"].raw[0:1]
    slots = torch.tensor([[11, 38]])
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    codes = mind.perception.codec.model._net.codes()
    mean = bank.to(torch.complex128).mean(0)
    residual = raw.to(torch.complex128) - mean * codes.to(torch.complex128).sum(0)
    expected = residual[:, None] * codes.to(torch.complex128)[slots].conj() + mean
    expected = (expected[:, 0] - expected[:, 1]).to(torch.complex64)[0]
    assert byte_equal(value["arms"]["mean_corrected"]["difference"], expected)
    predicted = tool.predict(raw, slots, mind.perception.codec, bank)
    assert byte_equal(value["arms"]["learned_continuous"]["difference"], predicted[0])
    handles = select_pairs(predicted, slots, codes, bank)["handles"][0]
    assert torch.equal(value["arms"]["learned_patterns"]["handles"], handles)
    for arm in value["arms"].values():
        delta = arm["difference"] * (codes[38] - codes[11])
        target = torch.where(delta.eq(0).all(), raw[0], raw[0] + delta)
        assert byte_equal(arm["content"].raw[0], target)
        assert byte_equal(arm["content"].raw[1:], value["original"].raw[1:])
        assert byte_equal(arm["content"].overview, value["original"].overview)
    metadata = proposal_metadata(value)
    json.dumps(metadata, allow_nan=False)
    assert "search" not in metadata and "_owner" not in metadata
    value["arms"]["learned_continuous"]["content"].raw.zero_()
    value["arms"]["learned_continuous"]["content"].overview.zero_()
    value["arms"]["mean_corrected"]["difference"].zero_()
    assert content_digest(mind.state()) == before
    assert byte_equal(value["arms"]["unchanged"]["content"].raw, value["original"].raw)


@pytest.mark.parametrize(
    "settings,status",
    [
        ({"status": "ambiguous"}, "ambiguous"),
        ({"phase": (0, 3)}, "unsupported_geometry"),
    ],
)
def test_refused_or_unsupported_requests_preserve_held_work(
    monkeypatch, mind, tmp_path, settings, status
):
    mind.hold()
    before = content_digest(mind.state())
    value, _ = proposal(monkeypatch, mind, tmp_path, **settings)
    assert value["status"] == status and value["arms"] == {}
    assert install_cued_edit(mind, value, "learned_continuous")["installed"] is False
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize("slots", [[18, 18], [0, 64], [-1, 18], [1.0, 2.0], [True, False], [1]])
def test_invalid_positions_are_rejected_before_recall(monkeypatch, mind, tmp_path, slots):
    calls = mocked_recall(monkeypatch, mind)
    tool = readout_for(mind, tmp_path)
    with pytest.raises(ValueError, match="two distinct"):
        propose_cued_edit(
            mind, picture(9), torch.ones(3, 80, 80, dtype=torch.bool), slots, readout=tool
        )
    assert calls == []


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_installs_owned_content_and_restarts_without_admission(
    monkeypatch, mind, tmp_path, arm
):
    value, _ = proposal(monkeypatch, mind, tmp_path)
    memory = content_digest(mind.perception.history.state())
    receipt = install_cued_edit(mind, value, arm)
    assert receipt["installed"]
    assert content_digest(mind.working.content.state()) == content_digest(
        value["arms"][arm]["content"].state()
    )
    assert mind.working.episode == value["episode"]
    assert byte_equal(mind.working.context, mind.contexts[value["episode"]])
    restored = restore_visual_mind(mind.perception.codec, mind.state())
    assert content_digest(restored.working.content.state()) == content_digest(
        mind.working.content.state()
    )
    if arm == "unchanged":
        assert restored.working_origin == "recalled" and not restored.working.history
    else:
        assert restored.working_origin == "constructed" and restored.working_held
        restored.perception.undo_working()
        assert content_digest(restored.working.content.state()) == content_digest(
            value["original"].state()
        )
    assert content_digest(mind.perception.history.state()) == memory
    value["arms"][arm]["content"].raw.zero_()
    assert content_digest(restored.perception.history.state()) == memory


def test_install_journal_failure_is_atomic(monkeypatch, mind, tmp_path):
    value, _ = proposal(monkeypatch, mind, tmp_path)
    mind.recall_episode(1)
    mind.release()
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="byte cap"):
        install_cued_edit(mind, value, "learned_continuous", max_history_bytes=1)
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize(
    "damage", ["difference", "handles", "source", "mapping", "content", "population"]
)
def test_mutated_proposals_cannot_be_installed(monkeypatch, mind, tmp_path, damage):
    value, _ = proposal(monkeypatch, mind, tmp_path)
    arm = value["arms"]["learned_patterns"]
    if damage == "difference":
        arm["difference"].add_(1)
    elif damage == "handles":
        arm["handles"][0] = (arm["handles"][0] + 1) % mind.perception.bank.n
    elif damage == "source":
        arm["source_episode"] = 1
    elif damage == "mapping":
        value["memory_slots"][0] += 1
    elif damage == "population":
        value["_memory_size"] += 1
    else:
        arm["content"].raw[0, 0] += 1
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="changed after inference"):
        install_cued_edit(mind, value, "learned_patterns")
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize(
    "damage", ["difference", "source", "slots", "handles", "namespace", "outside"]
)
def test_rehashed_malformed_persistent_operations_are_rejected(monkeypatch, mind, tmp_path, damage):
    value, _ = proposal(monkeypatch, mind, tmp_path)
    install_cued_edit(mind, value, "learned_patterns")
    state = mind.state()
    work = state["working"]
    operation = work["provenance"]["operation"]
    if damage == "difference":
        operation["difference"].add_(1)
        operation["difference_sha256"] = content_digest(operation["difference"])
    elif damage == "source":
        operation["source_episode"] = 1
    elif damage == "slots":
        operation["slots"][0] += 1
    elif damage == "handles":
        operation["handles"][0] = (operation["handles"][0] + 1) % mind.perception.bank.n
    elif damage == "namespace":
        operation["readout"]["codec"][0] = "f" * 64
    else:
        work["content"]["overview"][0] += 1
    rehash_working(work)
    with pytest.raises(ValueError):
        restore_visual_mind(mind.perception.codec, state)


def test_proposal_owner_and_changed_source_are_checked(monkeypatch, mind, tmp_path):
    value, _ = proposal(monkeypatch, mind, tmp_path)
    other = restore_visual_mind(mind.perception.codec, mind.state())
    with pytest.raises(ValueError, match="another mind"):
        install_cued_edit(other, value, "learned_continuous")
    record = mind.perception.history.record_at(0)
    record["scales"].mul_(0.9)
    replace_visual_record(mind, 0, record)
    with pytest.raises(ValueError, match="no longer matches"):
        install_cued_edit(mind, value, "learned_continuous")


@pytest.mark.parametrize("stage", ["ordinary", "placement", "sampling"])
def test_actual_cooperative_route_feeds_operation_without_episode_input(codec, tmp_path, stage):
    value, pixels, visible = prepared(codec, stage)
    acquire_distinct_patterns(value)
    tool = readout_for(value, tmp_path)
    before = content_digest(value.state())
    result = propose_cued_edit(value, pixels, visible, readout=tool)
    assert result["search"]["selected_stage"] == stage
    assert content_digest(value.state()) == before
    if stage == "sampling":
        assert result["status"] == "unsupported_geometry" and result["arms"] == {}
    else:
        assert result["status"] == "ready"
        assert tuple(result["arms"]) == ARMS
        install_cued_edit(value, result, "learned_continuous")
        saved = working_state(value.working)
        assert saved["provenance"]["operation"]["kind"] == "cued_feature_exchange"


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA requires the host execution binding"
)
def test_cuda_proposals_restart_and_enforce_place_code_namespace(codec, tmp_path):
    checkpoint = tmp_path / "gpu-codec.pt"
    checksum = codec.model.save(checkpoint)
    gpu = FeatureCodec(NativeModel.load(checkpoint, expected_sha256=checksum, device="cuda"))
    value, pixels, visible = prepared(gpu, "ordinary")
    phases = torch.rand(64, 64, generator=torch.Generator().manual_seed(13)).to("cuda") * 6.28
    value.perception.bank.admit_ordered(torch.polar(torch.ones_like(phases), phases))
    tool = readout_for(value, tmp_path)
    before = content_digest(value.state())
    result = propose_cued_edit(value, pixels, visible, readout=tool)
    assert result["status"] == "ready" and content_digest(value.state()) == before
    for arm in ARMS:
        install_cued_edit(value, result, arm)
        state = value.state()
        restored = restore_visual_mind(gpu, state)
        assert content_digest(restored.working.content.state()) == content_digest(
            value.working.content.state()
        )
        # This is an existing readout dependency, not relaxed by cued editing:
        # device-specific phase generation can differ for identical weights.
        compatible = (
            content_digest(codec.model._net.codes()) == tool.namespace["place_codes_sha256"]
        )
        if arm == "unchanged" or compatible:
            restore_visual_mind(codec, state)
        else:
            with pytest.raises(ValueError, match="readout or acquired bank changed"):
                restore_visual_mind(codec, state)
