"""Native recurrence invariants; synthetic checks do not establish visual utility."""

from copy import deepcopy
import io

import pytest
import torch

from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.native.mind import NativeMind
from cliste.native.recurrence import (
    NativeRecurrence,
    RecurrenceConfig,
    compose_arrangements,
    relative_roles,
)
from perception_reference import checkpoint_state


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def codec(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(64).float()
        net.load_state_dict(checkpoint_state(64), strict=False)
        model = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path / "codec.pt"
    checksum = model.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


def image(seed=1, height=73, width=97):
    return torch.randint(
        256, (3, height, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
    )


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    else:
        assert left == right


def mind(codec, **config):
    value = NativeMind(codec, max_patterns=96)
    value.enable_recurrence(RecurrenceConfig(max_arrangements=32, max_proposals=12, **config))
    return value


def test_whole_arrangement_distinguishes_exact_permutation():
    angles = torch.rand((1, 4, 1024), generator=torch.Generator().manual_seed(3)) * 6.28
    features = torch.polar(torch.ones_like(angles), angles)
    changed = features[:, [1, 0, 3, 2]]
    roles = relative_roles(1024, 8)[:2, :2].reshape(4, -1)
    assert torch.allclose(features.sum(1), changed.sum(1), atol=1e-6)
    left, right = compose_arrangements(features, roles), compose_arrangements(changed, roles)
    similarity = ((left * right.conj()).real.sum() / left.norm() / right.norm()).item()
    assert similarity < 0.2


def test_optional_acquisition_preserves_native_photo_state(codec):
    ordinary, expanded = NativeMind(codec, max_patterns=96), mind(codec)
    pictures = [image(), image(2)]
    ordinary.observe_batch(pictures)
    expanded.observe_batch(pictures, source_ids=["first", "second"])
    equal(ordinary.state(), expanded.state()["base"])
    assert ordinary.recurrence is None and ordinary.state()["schema"] == 2


def test_overlap_dedup_and_support_once_per_episode(codec):
    value = mind(codec)
    pixels = image()
    value.observe_batch([pixels, pixels], source_ids=["same-source", "same-source"])
    recurrence = value.recurrence
    first = recurrence.occurrences[0]
    assert len(first["pieces"]) == 10 * 13
    assert len(first["pieces"][:, 1:].unique(dim=0)) == 130
    assert len(first["positions"]) <= 12
    assert len(first["positions"].unique(dim=0)) == len(first["positions"])
    assert int(recurrence.support["pieces"].max()) == 2
    assert int(recurrence.support["arrangements"].max()) == 2
    assert recurrence.status()["distinct_sources"] == 1
    assert recurrence.status()["repeated_presentations"] == 1


def test_query_restart_and_immutable_exemplars(codec):
    value = mind(codec, min_support=1)
    pixels = image()
    value.observe(pixels)
    old = value.recurrence.arrangements.vectors[: value.recurrence.arrangements.n].clone()
    count = len(old)
    value.observe(image(2))
    assert torch.equal(old, value.recurrence.arrangements.vectors[:count])
    saved = value.state()
    restored = NativeMind.from_state(codec, saved)
    equal(saved, restored.state())
    equal(value.associate_recurrence(pixels), restored.associate_recurrence(pixels))
    equal(saved, value.state())


def test_frozen_fresh_enrollment_retains_support_but_not_old_occurrences(codec):
    value = mind(codec)
    pixels = image()
    value.observe_batch([pixels, pixels], source_ids=["first", "first"])
    fork = value.fork_recurrence_vocabulary()
    assert fork.size == 0 and fork.recurrence.occurrences == []
    before = fork.recurrence.state()
    local_before = fork.bank.vectors[: fork.bank.n].clone()
    fork.observe(pixels, acquire=False, source_id="evaluation")
    after = fork.recurrence.state()
    equal(before["banks"], after["banks"])
    equal(before["support"], after["support"])
    assert after["acquired_episodes"] == 2
    assert torch.equal(local_before, fork.bank.vectors[: fork.bank.n])
    assert fork.associate_recurrence(pixels)["arrangements"]["scores"][0]["score"] > 0.99
    restored = NativeMind.from_state(codec, fork.state())
    equal(fork.state(), restored.state())
    assert value.size == 2


def test_mask_hidden_pixels_do_not_change_any_operative_query(codec):
    value = mind(codec, min_support=1)
    pixels = image()
    value.observe(pixels)
    mask = torch.zeros(pixels.shape[1:], dtype=torch.bool)
    mask[:, :65] = True
    changed = pixels.clone()
    changed[:, ~mask] = image(99)[:, ~mask]
    first, second = value.associate_recurrence(pixels, mask), value.associate_recurrence(
        changed, mask
    )
    equal(first, second)
    assert 0 < first["query"]["eligible_cells"] < 130
    empty = value.associate_recurrence(pixels, torch.zeros_like(mask))
    assert empty["query"]["eligible_cells"] == 0
    assert empty["query"]["proposals"] == 0
    assert all(
        empty[mode]["status"] == "insufficient_support"
        for mode in ("pieces", "arrangements", "direct")
    )


def test_recurrence_loads_the_real_members_of_legacy_control_checkpoints(codec):
    value = mind(codec)
    pixels = image()
    value.observe(pixels)
    recurrence = value.recurrence
    current = recurrence.state()
    legacy = deepcopy(current)
    legacy["schema"] = 1
    for section in ("banks", "support", "support_base"):
        legacy[section]["disrupted"] = deepcopy(legacy[section]["arrangements"])
    for row in legacy["occurrences"]:
        row["disrupted"] = row["arrangements"].clone()
    restored = NativeRecurrence.from_state(
        codec, recurrence.local_capacity, legacy, episode_count=value.size, local_count=value.bank.n
    )
    equal(current, restored.state())
    assert "disrupted" in legacy["banks"] and legacy["schema"] == 1
    assert not hasattr(restored, "disrupted")


@pytest.mark.parametrize("field", ["identity", "scheme", "support", "positions"])
def test_incompatible_or_corrupt_occurrence_state_rejected(codec, field):
    value = mind(codec)
    value.observe(image())
    state = deepcopy(value.state())
    raw = state["recurrence"]
    if field == "identity":
        raw[field] = ("wrong", "wrong")
    elif field == "scheme":
        raw[field] = "unknown-binding"
    elif field == "support":
        raw[field]["pieces"][0] += 1
    else:
        raw["occurrences"][0]["positions"][0, 0] = -8
    with pytest.raises(ValueError):
        NativeMind.from_state(codec, state)


def test_failed_batch_leaves_memory_bank_context_and_recurrence_unchanged(codec, monkeypatch):
    value = mind(codec)
    value.observe(image())
    before = value.state()
    original = NativeRecurrence.admit
    calls = 0

    def fail_second(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected proposal failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(NativeRecurrence, "admit", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        value.observe_batch([image(2), image(3)])
    equal(before, value.state())


def test_capacity_exhaustion_leaves_unmatched_and_does_not_replace(codec):
    value = NativeMind(codec, max_patterns=1)
    value.enable_recurrence(RecurrenceConfig(max_arrangements=1, max_proposals=12, threshold=1.0))
    value.observe(image())
    first = value.recurrence.arrangements.vectors[:1].clone()
    value.observe(image(3))
    assert torch.equal(first, value.recurrence.arrangements.vectors[:1])
    assert value.recurrence.status()["saturated"]
    assert value.last_observation[0]["recurrence"]["unresolved_arrangements"] > 0


def test_observer_source_identity_cannot_change_learning_or_scores(codec):
    one, two = mind(codec), mind(codec)
    pixels = image()
    one.observe_batch([pixels, pixels], source_ids=["cat", "cat"])
    two.observe_batch([pixels, pixels], source_ids=["dog", "sky"])
    equal(one.recurrence.state()["banks"], two.recurrence.state()["banks"])
    equal(one.recurrence.support, two.recurrence.support)
    equal(one.associate_recurrence(pixels), two.associate_recurrence(pixels))


def test_enabling_after_old_episode_does_not_invent_occurrences(codec):
    value = NativeMind(codec, max_patterns=96)
    value.observe(image())
    value.enable_recurrence(RecurrenceConfig(max_arrangements=8, max_proposals=4))
    value.observe(image(2))
    assert [record["episode"] for record in value.recurrence.occurrences] == [1]
    assert value.recurrence.status()["occurrence_episodes"] == 1
    equal(value.state(), NativeMind.from_state(codec, value.state()).state())


def test_recurrence_uses_existing_atomic_home_snapshots(codec, tmp_path):
    from cliste.native import persistence

    checkpoint = tmp_path / "codec.pt"
    home = tmp_path / "continued-life"
    value, _, _ = persistence.birth(home, checkpoint, codec.identity[1], max_patterns=96)
    value.enable_recurrence(RecurrenceConfig(max_arrangements=8, max_proposals=4))
    value.observe(image(), source_id="first")
    name = persistence.save(home, value, intake=None)
    restored, cursor, restored_name = persistence.load(home)
    assert cursor is None and name == restored_name
    equal(value.state(), restored.state())


def test_vocabulary_fork_can_continue_acquisition_and_restart(codec):
    original = mind(codec)
    original.observe(image())
    fork = original.fork_recurrence_vocabulary()
    fork.observe(image(2), source_id="later")
    assert fork.recurrence.acquired_episodes == 2
    assert fork.recurrence.acquired_base == 1
    equal(fork.state(), NativeMind.from_state(codec, fork.state()).state())


def test_direct_support_cap_is_explicit(codec):
    value = mind(codec, max_direct_regions=1)
    value.observe(image())
    result = value.associate_recurrence(image())
    assert result["query"]["direct_truncated"]
    assert result["query"]["direct_regions"] == 1
    assert result["query"]["direct_cells"] < result["query"]["eligible_cells"]
    uncapped = mind(codec)
    uncapped.observe(image())
    result = uncapped.associate_recurrence(image())
    assert not result["query"]["direct_truncated"]
    assert result["query"]["direct_cells"] == result["query"]["eligible_cells"]


@pytest.mark.parametrize("enabled", [False, True])
def test_borrowed_synchronous_save_query_and_next_admission_parity(codec, enabled):
    value = mind(codec, min_support=1) if enabled else NativeMind(codec, max_patterns=96)
    pixels = image()
    value.observe(pixels, source_id="first")
    expected = value.state()
    borrowed = value.state(copy=False)
    equal(expected, borrowed)
    stream = io.BytesIO()
    torch.save(borrowed, stream)
    del borrowed  # Exclusive borrow ends after the synchronous save completes.
    stream.seek(0)
    restored = NativeMind.from_state(codec, torch.load(stream, weights_only=True))
    owned_restored = NativeMind.from_state(codec, expected)
    equal(expected, restored.state())
    if enabled:
        equal(value.associate_recurrence(pixels), restored.associate_recurrence(pixels))
    for current in (value, restored, owned_restored):
        current.observe(image(2), source_id="second")
    equal(value.state(), restored.state())
    equal(value.state(), owned_restored.state())


def test_borrowed_aliases_are_explicit_and_default_remains_owned(codec):
    value = mind(codec)
    value.observe(image(), source_id="first")
    owned, borrowed = value.state(), value.state(copy=False)
    base, recurrence = borrowed["base"], borrowed["recurrence"]
    assert base["memory"]["episodes"] is value.memory.episodes
    assert base["contexts"].data_ptr() == value.contexts.data_ptr()
    assert recurrence["occurrences"] is value.recurrence.occurrences
    assert (
        recurrence["support"]["pieces"].data_ptr() == value.recurrence.support["pieces"].data_ptr()
    )
    assert base["bank"]["vectors"].data_ptr() != value.bank.vectors.data_ptr()
    for mode in ("arrangements",):
        assert (
            recurrence["banks"][mode]["vectors"].data_ptr()
            != getattr(value.recurrence, mode).vectors.data_ptr()
        )
    assert (
        owned["base"]["memory"]["episodes"][0]["packed"].data_ptr()
        != value.memory.episodes[0]["packed"].data_ptr()
    )
    assert (
        owned["recurrence"]["support"]["pieces"].data_ptr()
        != value.recurrence.support["pieces"].data_ptr()
    )
    del borrowed, base, recurrence
    # Once the borrow has ended, later mutation cannot affect the default snapshot.
    preserved = deepcopy(owned)
    value.memory.episodes[0]["packed"].zero_()
    value.recurrence.support["pieces"].add_(1)
    value.recurrence.occurrences[0]["source_id"] = "changed observer record"
    equal(owned, preserved)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_borrowed_banks_serialize_only_active_prefix(codec, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA binding unavailable")
    if device == "cuda":
        codec = FeatureCodec(
            NativeModel.load(
                tmp_path / "codec.pt", expected_sha256=codec.identity[1], device=device
            )
        )
    value = NativeMind(codec, max_patterns=4096)
    value.enable_recurrence(RecurrenceConfig(max_arrangements=1024, max_proposals=4))
    value.observe(image(height=64, width=64))
    borrowed = value.state(copy=False)
    banks = [borrowed["base"]["bank"], *borrowed["recurrence"]["banks"].values()]
    assert value.bank.n < value.spec.max_patterns
    assert value.recurrence.arrangements.n < value.recurrence.config.max_arrangements
    for bank in banks:
        for tensor in bank.values():
            assert tensor.device.type == "cpu"
            assert tensor.storage_offset() == 0
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    stream = io.BytesIO()
    torch.save(borrowed, stream)
    assert len(stream.getvalue()) < 500_000  # Spare local bank alone exceeds two MB.
    stream.seek(0)
    equal(borrowed, torch.load(stream, weights_only=True))


def test_standalone_recurrence_borrow_and_copy_policy(codec):
    value = mind(codec)
    value.observe(image())
    owned = value.recurrence.state()
    borrowed = value.recurrence.state(copy=False)
    equal(owned, borrowed)
    assert borrowed["occurrences"] is value.recurrence.occurrences
    assert owned["occurrences"] is not value.recurrence.occurrences
    for export in (value.state, value.recurrence.state):
        with pytest.raises(ValueError, match="boolean"):
            export(copy=0)
