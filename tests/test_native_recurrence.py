"""Native recurrence invariants; synthetic checks do not establish visual utility."""

from copy import deepcopy
import io

import pytest
import torch

from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.recurrence import (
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
    value = create_visual_mind(codec, max_patterns=96)
    value.perception.enable_recurrence(
        RecurrenceConfig(max_arrangements=32, max_proposals=12, **config)
    )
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
    ordinary, expanded = create_visual_mind(codec, max_patterns=96), mind(codec)
    pictures = [image(), image(2)]
    ordinary.observe_batch(pictures)
    expanded.observe_batch(pictures, source_ids=["first", "second"])
    equal(ordinary.state(), expanded.state()["base"])
    assert ordinary.perception.recurrence is None and ordinary.state()["schema"] == 2


def test_overlap_dedup_and_support_once_per_episode(codec):
    value = mind(codec)
    pixels = image()
    value.observe_batch([pixels, pixels], source_ids=["same-source", "same-source"])
    recurrence = value.perception.recurrence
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
    old = value.perception.recurrence.arrangements.vectors[
        : value.perception.recurrence.arrangements.n
    ].clone()
    count = len(old)
    value.observe(image(2))
    assert torch.equal(old, value.perception.recurrence.arrangements.vectors[:count])
    saved = value.state()
    restored = restore_visual_mind(codec, saved)
    equal(saved, restored.state())
    equal(
        value.perception.associate_recurrence(pixels),
        restored.perception.associate_recurrence(pixels),
    )
    equal(saved, value.state())


def test_frozen_fresh_enrollment_retains_support_but_not_old_occurrences(codec):
    value = mind(codec)
    pixels = image()
    value.observe_batch([pixels, pixels], source_ids=["first", "first"])
    fork = value.perception.fork_recurrence_vocabulary()
    assert fork.size == 0 and fork.perception.recurrence.occurrences == []
    before = fork.perception.recurrence.state()
    local_before = fork.perception.bank.vectors[: fork.perception.bank.n].clone()
    fork.observe(pixels, acquire=False, source_id="evaluation")
    after = fork.perception.recurrence.state()
    equal(before["banks"], after["banks"])
    equal(before["support"], after["support"])
    assert after["acquired_episodes"] == 2
    assert torch.equal(local_before, fork.perception.bank.vectors[: fork.perception.bank.n])
    assert fork.perception.associate_recurrence(pixels)["arrangements"]["scores"][0]["score"] > 0.99
    restored = restore_visual_mind(codec, fork.state())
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
    first, second = value.perception.associate_recurrence(
        pixels, mask
    ), value.perception.associate_recurrence(changed, mask)
    equal(first, second)
    assert 0 < first["query"]["eligible_cells"] < 130
    empty = value.perception.associate_recurrence(pixels, torch.zeros_like(mask))
    assert empty["query"]["eligible_cells"] == 0
    assert empty["query"]["proposals"] == 0
    assert all(
        empty[mode]["status"] == "insufficient_support"
        for mode in ("pieces", "arrangements", "direct")
    )


@pytest.mark.parametrize("schema", [1, 2])
def test_recurrence_rejects_old_checkpoints_without_member_receipts(codec, schema):
    value = mind(codec)
    pixels = image()
    value.observe(pixels)
    recurrence = value.perception.recurrence
    current = recurrence.state()
    legacy = deepcopy(current)
    legacy["schema"] = schema
    if schema == 1:
        for section in ("banks", "support", "support_base"):
            legacy[section]["disrupted"] = deepcopy(legacy[section]["arrangements"])
    for row in legacy["occurrences"]:
        row.pop("member_digest")
        if schema == 1:
            row["disrupted"] = row["arrangements"].clone()
    with pytest.raises(ValueError, match="schema"):
        NativeRecurrence._from_state(
            codec,
            recurrence.local_capacity,
            legacy,
            history=value.memory,
            episode_count=value.size,
            local_count=value.perception.bank.n,
        )


def test_recurrence_restore_rejects_swapped_visual_history_at_same_ordinals(codec):
    original, other = mind(codec), mind(codec)
    original.observe(image(1))
    other.observe(image(2))
    assert original.size == other.size == 1
    assert torch.equal(original.memory.whole_at(0), other.memory.whole_at(0))

    original_state, swapped = original.state(), other.state()
    assert (
        original_state["recurrence"]["occurrences"][0]["member_digest"]
        != swapped["recurrence"]["occurrences"][0]["member_digest"]
    )
    # The original learned local and recurrence banks agree with their own
    # assignments, but the target contains a different retained visual record.
    swapped["recurrence"] = original_state["recurrence"]
    swapped["base"]["bank"] = original_state["base"]["bank"]
    with pytest.raises(ValueError, match="recurrence evidence differs"):
        restore_visual_mind(codec, swapped)


def test_recurrence_rejects_detached_component_and_stale_or_foreign_prefix(codec):
    value, other = mind(codec), mind(codec)
    pixels = image()
    value.observe(pixels)
    other.observe(image(2))
    detached = value.perception.recurrence
    old_history = value.perception.history.read_view()
    value.observe(image(3))
    active = value.perception.recurrence
    assert detached is not active
    with pytest.raises(ValueError, match="detached"):
        detached.query(value, pixels)
    with pytest.raises(ValueError, match="detached"):
        active.encode_query(other, pixels)
    handles, similarities = torch.empty(0, dtype=torch.long), torch.empty(0)
    for invalid_history in (old_history, other.perception.history.read_view()):
        with pytest.raises(ValueError, match="retained memory changed"):
            active._rank("pieces", handles, similarities, value, 1, 1, history=invalid_history)


def test_exposed_occurrence_assignments_cannot_invalidate_cached_postings(codec):
    value = mind(codec, min_support=1)
    pixels = image()
    value.observe(pixels)
    before = value.perception.associate_recurrence(pixels)
    recurrence = value.perception.recurrence
    exposed = recurrence.occurrences
    exposed[0]["pieces"][:, 0].fill_(-1)
    exposed[0]["arrangements"].fill_(-1)
    equal(before, value.perception.associate_recurrence(pixels))


def test_recurrence_alignment_refuses_component_replaced_during_search(codec):
    from cliste.life.visual.recurrence_alignment import associate_pieces_aligned

    value = mind(codec, min_support=1)
    pixels = image()
    value.observe(pixels)

    def replace_on_progress(update):
        if update["completed_phases"] == 0:
            value.observe(image(2))

    with pytest.raises(ValueError, match="detached|retained memory changed"):
        associate_pieces_aligned(value, pixels, phases=((0, 0),), progress=replace_on_progress)


@pytest.mark.parametrize(
    "field", ["identity", "scheme", "support", "positions", "dimensions", "digest"]
)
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
    elif field == "positions":
        raw["occurrences"][0]["positions"][0, 0] = -8
    elif field == "dimensions":
        raw["occurrences"][0]["dimensions"] = (100, 100)
    else:
        raw["occurrences"][0]["member_digest"] = "0" * 64
    with pytest.raises(ValueError):
        restore_visual_mind(codec, state)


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
    value = create_visual_mind(codec, max_patterns=1)
    value.perception.enable_recurrence(
        RecurrenceConfig(max_arrangements=1, max_proposals=12, threshold=1.0)
    )
    value.observe(image())
    first = value.perception.recurrence.arrangements.vectors[:1].clone()
    value.observe(image(3))
    assert torch.equal(first, value.perception.recurrence.arrangements.vectors[:1])
    assert value.perception.recurrence.status()["saturated"]
    assert value.perception.last_observation[0]["recurrence"]["unresolved_arrangements"] > 0


def test_observer_source_identity_cannot_change_learning_or_scores(codec):
    one, two = mind(codec), mind(codec)
    pixels = image()
    one.observe_batch([pixels, pixels], source_ids=["cat", "cat"])
    two.observe_batch([pixels, pixels], source_ids=["dog", "sky"])
    equal(one.perception.recurrence.state()["banks"], two.perception.recurrence.state()["banks"])
    equal(one.perception.recurrence.support, two.perception.recurrence.support)
    equal(one.perception.associate_recurrence(pixels), two.perception.associate_recurrence(pixels))


def test_enabling_after_old_episode_does_not_invent_occurrences(codec):
    value = create_visual_mind(codec, max_patterns=96)
    value.observe(image())
    value.perception.enable_recurrence(RecurrenceConfig(max_arrangements=8, max_proposals=4))
    value.observe(image(2))
    assert [record["episode"] for record in value.perception.recurrence.occurrences] == [1]
    assert value.perception.recurrence.status()["occurrence_episodes"] == 1
    equal(value.state(), restore_visual_mind(codec, value.state()).state())


def test_recurrence_uses_existing_atomic_home_snapshots(codec, tmp_path):
    from cliste.life.visual import persistence

    checkpoint = tmp_path / "codec.pt"
    home = tmp_path / "continued-life"
    value, _, _ = persistence.birth(home, checkpoint, codec.identity[1], max_patterns=96)
    value.perception.enable_recurrence(RecurrenceConfig(max_arrangements=8, max_proposals=4))
    value.observe(image(), source_id="first")
    name = persistence.save(home, value, intake=None)
    restored, cursor, restored_name = persistence.load(home)
    assert cursor is None and name == restored_name
    equal(value.state(), restored.state())


def test_vocabulary_fork_can_continue_acquisition_and_restart(codec):
    original = mind(codec)
    original.observe(image())
    fork = original.perception.fork_recurrence_vocabulary()
    fork.observe(image(2), source_id="later")
    assert fork.perception.recurrence.acquired_episodes == 2
    assert fork.perception.recurrence.acquired_base == 1
    equal(fork.state(), restore_visual_mind(codec, fork.state()).state())


def test_direct_support_cap_is_explicit(codec):
    value = mind(codec, max_direct_regions=1)
    value.observe(image())
    result = value.perception.associate_recurrence(image())
    assert result["query"]["direct_truncated"]
    assert result["query"]["direct_regions"] == 1
    assert result["query"]["direct_cells"] < result["query"]["eligible_cells"]
    uncapped = mind(codec)
    uncapped.observe(image())
    result = uncapped.perception.associate_recurrence(image())
    assert not result["query"]["direct_truncated"]
    assert result["query"]["direct_cells"] == result["query"]["eligible_cells"]


@pytest.mark.parametrize("enabled", [False, True])
def test_borrowed_synchronous_save_query_and_next_admission_parity(codec, enabled):
    value = mind(codec, min_support=1) if enabled else create_visual_mind(codec, max_patterns=96)
    pixels = image()
    value.observe(pixels, source_id="first")
    expected = value.state()
    borrowed = value.state(copy=False)
    equal(expected, borrowed)
    stream = io.BytesIO()
    torch.save(borrowed, stream)
    del borrowed  # Exclusive borrow ends after the synchronous save completes.
    stream.seek(0)
    restored = restore_visual_mind(codec, torch.load(stream, weights_only=True))
    owned_restored = restore_visual_mind(codec, expected)
    equal(expected, restored.state())
    if enabled:
        equal(
            value.perception.associate_recurrence(pixels),
            restored.perception.associate_recurrence(pixels),
        )
    for current in (value, restored, owned_restored):
        current.observe(image(2), source_id="second")
    equal(value.state(), restored.state())
    equal(value.state(), owned_restored.state())


def test_borrowed_aliases_are_explicit_and_default_remains_owned(codec):
    value = mind(codec)
    value.observe(image(), source_id="first")
    owned, borrowed = value.state(), value.state(copy=False)
    base, recurrence = borrowed["base"], borrowed["recurrence"]
    history = value.memory.state()
    equal(base["memory"]["history"], history)
    base["memory"]["history"]["state"]["times"].zero_()
    equal(value.memory.state(), history)
    assert recurrence["occurrences"] is value.perception.recurrence._occurrences
    assert (
        recurrence["support"]["pieces"].data_ptr()
        == value.perception.recurrence.support["pieces"].data_ptr()
    )
    assert base["bank"]["vectors"].data_ptr() != value.perception.bank.vectors.data_ptr()
    for mode in ("arrangements",):
        assert (
            recurrence["banks"][mode]["vectors"].data_ptr()
            != getattr(value.perception.recurrence, mode).vectors.data_ptr()
        )
    equal(owned["base"]["memory"]["history"], history)
    assert (
        owned["recurrence"]["support"]["pieces"].data_ptr()
        != value.perception.recurrence.support["pieces"].data_ptr()
    )
    del borrowed, base, recurrence
    # Once the borrow has ended, later mutation cannot affect the default snapshot.
    preserved = deepcopy(owned)
    value.perception.history.episodes[0]["packed"].zero_()
    equal(value.memory.state(), history)
    value.perception.recurrence.support["pieces"].add_(1)
    value.perception.recurrence._occurrences[0]["source_id"] = "changed observer record"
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
    value = create_visual_mind(codec, max_patterns=4096)
    value.perception.enable_recurrence(RecurrenceConfig(max_arrangements=1024, max_proposals=4))
    value.observe(image(height=64, width=64))
    borrowed = value.state(copy=False)
    banks = [borrowed["base"]["bank"], *borrowed["recurrence"]["banks"].values()]
    assert value.perception.bank.n < value.perception.spec.max_patterns
    assert (
        value.perception.recurrence.arrangements.n
        < value.perception.recurrence.config.max_arrangements
    )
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
    owned = value.perception.recurrence.state()
    borrowed = value.perception.recurrence.state(copy=False)
    equal(owned, borrowed)
    assert borrowed["occurrences"] is value.perception.recurrence._occurrences
    assert owned["occurrences"] is not value.perception.recurrence._occurrences
    for export in (value.state, value.perception.recurrence.state):
        with pytest.raises(ValueError, match="boolean"):
            export(copy=0)
