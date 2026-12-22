"""Real changed encoders and strict producer provenance in a bounded trial."""

from copy import deepcopy

import pytest
import torch

from cliste.codecs.vision import NativeModel
from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.native.mind import NativeMind
from cliste.native.storage import PackedLife
from cliste.native.versions import PERMISSIONS, CodecTrial, make_trial_manifest
import test_native_working_operations as fixtures

codec = fixtures.codec
execution = fixtures.execution
picture = fixtures.picture


@pytest.mark.parametrize("bits", [0, 8])
def test_packed_episode_owns_the_observation_and_exports_independent_values(codec, bits):
    memory = PackedLife(codec, bits)
    observation = codec.encode_dense(picture(3))
    memory.append(observation)
    original = content_digest(memory.state())
    observation.overview.zero_()
    observation.dimensions.zero_()
    observation.raw.zero_()
    recalled = memory.dense_percept(memory.episodes[0])
    recalled.overview.zero_()
    recalled.dimensions.zero_()
    recalled.raw.zero_()
    exported = memory.state()
    exported["episodes"][0]["packed"].zero_()
    exported["episodes"].clear()
    assert content_digest(memory.state()) == original


def saved_variant(codec, tmp_path, key="local.bias", *, name="candidate", **settings):
    net = deepcopy(codec.model._net)
    if key is not None:
        with torch.no_grad():
            net.state_dict()[key].add_(0.08)
    model = NativeModel(
        net,
        settings.pop("scale", codec.model.scale),
        settings.pop("source_sha256", codec.model.source_sha256),
        **settings,
    )
    path = tmp_path / f"{name}.pt"
    checksum = model.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


@pytest.fixture
def candidate(codec, tmp_path):
    return saved_variant(codec, tmp_path)


def enable(mind, candidate, **settings):
    manifest = make_trial_manifest(
        mind.codec,
        candidate,
        mind.bank.vectors[: mind.bank.n],
        mind.bank.slots[: mind.bank.n],
        protocol_sha256="a" * 64,
        **settings,
    )
    mind.enable_codec_trial(candidate, manifest)
    return manifest


@pytest.fixture
def trial(codec, candidate):
    mind = NativeMind(codec, max_patterns=16)
    mind.observe_batch([picture(10), picture(11)])
    enable(mind, candidate)
    return mind


def presented():
    return picture(81), torch.ones((3, 80, 80), dtype=torch.bool)


def test_default_refuses_candidate_content_and_acquisition(codec, candidate):
    mind = NativeMind(codec)
    foreign = candidate.encode_dense(picture(3))
    with pytest.raises(ValueError, match="codec mismatch"):
        mind.memory.append(foreign)
    with pytest.raises(ValueError, match="unregistered"):
        mind.codec_for_content(foreign)
    with pytest.raises(ValueError, match="explicit codec trial"):
        mind.select_acquisition("candidate")
    with pytest.raises(ValueError, match="namespace"):
        codec.materialize_dense(foreign)


def test_trial_intake_preserves_prefix_bank_and_actual_producer(trial, candidate):
    before = trial.state()
    old_hash = content_digest(before["memory"]["episodes"])
    bank_hash = content_digest(before["bank"])
    trial.recall_episode(0)
    trial.hold()
    held = content_digest(trial.working.content.state())
    old_render = trial.render_working().clone()
    pixels = picture(34)
    expected = PackedLife(candidate, 8)
    expected.append(candidate.encode_dense(pixels))
    trial.observe(pixels, ticks=173)
    assert content_digest(trial.memory.episodes[:2]) == old_hash
    assert content_digest(trial.state()["bank"]) == bank_hash
    assert content_digest(trial.working.content.state()) == held
    assert byte_equal(old_render, trial.render_working())
    assert content_digest(trial.memory.episodes[2]) == content_digest(expected.episodes[0])
    assert trial.last_observation[0]["new_patterns"] == 0
    trial.release()
    trial.recall_episode(2)
    assert trial.codec_for_content(trial.working.content) is candidate
    assert trial.working.content.state_sha256 == candidate.identity[0]
    assert trial.working.content.checkpoint_sha256 == candidate.identity[1]
    rendered = candidate.model.decode(candidate.materialize_dense(trial.working.content))
    assert byte_equal(trial.render_working(), rendered)


def test_restore_requires_both_versions_and_preserves_active_and_work(trial, candidate):
    trial.observe(picture(5))
    trial.hold()
    saved = trial.state()
    assert saved["schema"] == 4
    assert saved["memory"]["schema"] == 2
    with pytest.raises(ValueError, match="registered candidate"):
        NativeMind.from_state(trial.codec, saved)
    restored = NativeMind.from_state(trial.codec, saved, candidate_codec=candidate)
    assert content_digest(restored.state()) == content_digest(saved)
    assert restored.active_acquisition == "candidate"
    assert restored.acquisition_codec is candidate
    assert byte_equal(restored.render_working(), trial.render_working())
    restored.select_acquisition("original")
    restored.release()
    restored.observe(picture(18))
    assert restored.memory.episodes[-1]["checkpoint_sha256"] == trial.codec.identity[1]
    assert restored.memory.episodes[-2]["checkpoint_sha256"] == candidate.identity[1]
    repeated = NativeMind.from_state(trial.codec, restored.state(), candidate_codec=candidate)
    assert repeated.active_acquisition == "original"
    assert content_digest(repeated.state()) == content_digest(restored.state())


def test_audio_and_codec_trial_are_incompatible_in_both_orders(codec, candidate):
    from test_native_audio import audio_codec

    config = audio_codec().configuration()
    mind = NativeMind(codec, max_patterns=8)
    mind.enable_audio(config)
    original = content_digest(mind.state())
    with pytest.raises(ValueError, match="audio"):
        enable(mind, candidate)
    assert content_digest(mind.state()) == original
    assert content_digest(NativeMind.from_state(codec, mind.state()).state()) == original

    other = NativeMind(codec, max_patterns=8)
    enable(other, candidate)
    with pytest.raises(ValueError, match="audio"):
        other.enable_audio(config)


def test_empty_trial_can_round_trip(codec, candidate):
    mind = NativeMind(codec)
    enable(mind, candidate)
    restored = NativeMind.from_state(codec, mind.state(), candidate_codec=candidate)
    assert restored.size == 0 and restored.working is None


def test_packed_memory_round_trip_requires_explicit_registry(trial, tmp_path):
    trial.observe(picture(5))
    path = tmp_path / "mixed-memory.pt"
    digest = trial.memory.save(path)
    with pytest.raises(ValueError, match="namespace/schema"):
        PackedLife.load(path, trial.codec, expected_sha256=digest)
    restored = PackedLife.load(
        path,
        trial.codec,
        expected_sha256=digest,
        allowed_identities=trial.memory.allowed_identities,
    )
    assert content_digest(restored.state()) == content_digest(trial.memory.state())


@pytest.mark.parametrize("key", ["lift.bias", "context.weight", "places", "trunk.0.1.running_mean"])
def test_pair_refuses_changed_nonencoder_tensors(codec, tmp_path, key):
    bad = saved_variant(codec, tmp_path, key)
    mind = NativeMind(codec)
    with pytest.raises(ValueError, match="only actual encoder"):
        enable(mind, bad)
    assert mind.codec_trial_manifest is None


@pytest.mark.parametrize("field,value", [("scale", 3.0), ("source_sha256", "b" * 64)])
def test_pair_refuses_changed_fixed_metadata(codec, tmp_path, field, value):
    bad = saved_variant(codec, tmp_path, **{field: value})
    with pytest.raises(ValueError, match="fixed convention"):
        enable(NativeMind(codec), bad)


def test_pair_refuses_same_weights_and_mutable_models(codec, tmp_path, candidate):
    same = saved_variant(codec, tmp_path, None)
    with pytest.raises(ValueError, match="only actual encoder|distinct producer"):
        enable(NativeMind(codec), same)
    candidate.model._net.train()
    with pytest.raises(RuntimeError, match="evaluation mode"):
        enable(NativeMind(codec), candidate)


@pytest.mark.parametrize("damage", ["original", "candidate", "protocol", "permission", "bank"])
def test_manifest_tampering_is_refused(trial, candidate, damage):
    manifest = trial.codec_trial_manifest
    if damage in ("original", "candidate"):
        manifest[damage][0] = "b" * 64
    elif damage == "protocol":
        manifest["protocol_sha256"] = "missing"
    elif damage == "permission":
        manifest["permissions"].append("anything_goes")
    else:
        manifest["frozen_bank"]["producer"] = list(candidate.identity)
    with pytest.raises(ValueError):
        CodecTrial(trial.codec, candidate, manifest)


def test_manifest_is_owned_and_third_version_refused(trial, candidate):
    manifest = trial.codec_trial_manifest
    manifest["permissions"].clear()
    assert trial.codec_trial_manifest["permissions"]
    with pytest.raises(ValueError, match="already registered"):
        trial.enable_codec_trial(candidate, manifest)
    with pytest.raises(ValueError, match="original or candidate"):
        trial.select_acquisition("third")


def test_trial_rejects_unregistered_query_codec(trial, tmp_path):
    third = saved_variant(trial.codec, tmp_path, "local.weight", name="third")
    with pytest.raises(ValueError, match="unregistered"):
        trial.search_query(*presented(), diagnostic_codec=third)


@pytest.mark.parametrize("change", ["grad", "configuration", "weights", "training"])
def test_registered_candidate_cannot_be_mutated(trial, candidate, change):
    if change == "grad":
        candidate.model._net.local.bias.requires_grad_(True)
    elif change == "configuration":
        candidate.model.max_batch = 1
    elif change == "training":
        candidate.model._net.train()
    else:
        candidate.model._net.local.bias.add_(0.02)
    with pytest.raises((ValueError, RuntimeError)):
        trial.observe(picture(99))


@pytest.mark.parametrize("cap", [0, 1 << 20])
def test_producer_mutation_invalidates_saved_search_and_cached_content(trial, candidate, cap):
    trial.configure_recall_cache(cap)
    search = trial.search_query(*presented())
    before = trial.working
    record = trial.memory.episodes[0]
    record["state_sha256"], record["checkpoint_sha256"] = candidate.identity
    with pytest.raises(ValueError, match="current retained memory"):
        trial.apply_query(search)
    assert trial.working is before
    trial.search_query(*presented())
    if cap:
        assert trial.recall_cache_info()["invalidations"] == 1


@pytest.mark.parametrize("cap", [0, 1 << 20])
def test_acquisition_switch_invalidates_search_even_if_switched_back(trial, cap):
    trial.configure_recall_cache(cap)
    search = trial.search_query(*presented())
    trial.select_acquisition("original")
    trial.select_acquisition("candidate")
    with pytest.raises(ValueError, match="current retained memory"):
        trial.apply_query(search)
    assert trial.recall_cache_info()["payload_bytes"] == 0


def test_unknown_producer_and_memory_registry_refused(trial, candidate):
    saved = trial.state()
    saved["memory"]["episodes"][0]["state_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="codec mismatch"):
        NativeMind.from_state(trial.codec, saved, candidate_codec=candidate)
    saved = trial.state()
    saved["memory"]["allowed_identities"] = (trial.codec.identity, ("c" * 64, "d" * 64))
    with pytest.raises(ValueError, match="registry"):
        NativeMind.from_state(trial.codec, saved, candidate_codec=candidate)


def test_bank_freeze_also_applies_to_unsaturated_bank(codec, candidate):
    mind = NativeMind(codec, max_patterns=64)
    enable(mind, candidate)
    mind.observe(picture(91))
    assert mind.bank.n == 0
    assert mind.last_observation[0]["new_patterns"] == 0
    assert mind.last_observation[0]["unmatched_features"] > 0


@pytest.mark.parametrize("how", ["vectors", "slots", "count"])
def test_frozen_bank_mutation_refused_on_admission_and_save(trial, how):
    if how == "count":
        trial.bank.n -= 1
    elif how == "slots":
        trial.bank.slots[0] = (trial.bank.slots[0] + 1) % 64
    else:
        trial.bank.vectors[0].neg_()
    with pytest.raises(ValueError, match="frozen original"):
        trial.observe(picture(75))
    with pytest.raises(ValueError, match="frozen original"):
        trial.state()
    with pytest.raises(ValueError, match="frozen original"):
        trial.search_query(*presented())


def test_optional_candidate_readout_permission_does_not_widen_original(codec, candidate):
    mind = NativeMind(codec, max_patterns=16)
    mind.observe(picture(1))
    enable(mind, candidate, permissions=PERMISSIONS - {"candidate_readout"})
    mind.require_trial_permission("candidate_readout", mind.working.content)
    mind.observe(picture(2))
    with pytest.raises(ValueError, match="does not permit"):
        mind.require_trial_permission("candidate_readout", mind.working.content)
    unknown = DensePercept(**deepcopy(mind.working.content.state()))
    unknown.checkpoint_sha256 = "f" * 64
    with pytest.raises(ValueError, match="unregistered"):
        mind.require_trial_permission("candidate_readout", unknown)
