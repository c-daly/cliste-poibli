"""Reusable exemplar admission, independent staging and exact continuation."""

import pytest
import torch

from cliste.core.patterns import PatternBank, VocabularyConfig
from cliste.core.tensors import byte_equal, content_digest


def examples() -> torch.Tensor:
    return torch.tensor(
        [[1, 1, 1, 1], [-1, -1, -1, -1], [1, -1, 1, -1], [1, 1, -1, -1]],
        dtype=torch.complex64,
    )


@pytest.mark.parametrize("restricted", [False, True])
def test_ordered_admission_uses_generic_sampling_roles(restricted):
    bank = PatternBank(
        4,
        VocabularyConfig(max_entries=8, threshold=0.99, position_restricted=restricted),
    )
    features = examples()[[0, 1, 0, 1, 2]]
    absent, before = bank.admit_ordered(features, acquire=False)
    assert absent.tolist() == [-1] * 5 and before == bank.n == 0
    handles, before = bank.admit_ordered(features)
    expected = [0, 1, 2, 3, 4] if restricted else [0, 1, 0, 1, 2]
    assert before == 0 and handles.tolist() == expected
    assert bank.slots[: bank.n].tolist() == ([0, 1, 2, 3, 4] if restricted else [0, 1, 4])
    state = content_digest(bank.state())
    replay, before = bank.admit_ordered(features)
    assert replay.tolist() == expected and before == bank.n
    assert content_digest(bank.state()) == state
    empty, before = bank.admit_ordered(features[:0])
    assert empty.dtype == torch.int64 and not len(empty) and before == bank.n

    with pytest.raises(ValueError, match="bounded admission"):
        bank.admit_ordered(features[0].expand(1025, 4))
    assert content_digest(bank.state()) == state


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_fork_and_checkpoint_continue_causally_with_independent_exemplars(device):
    config = VocabularyConfig(max_entries=5, threshold=0.99, position_restricted=True)
    original = PatternBank(4, config, device)
    seeds = examples()[:2]
    assert original.admit(seeds, torch.tensor([0, 2]))[0].tolist() == [0, 1]
    saved = original.state()
    assert saved["vectors"].device.type == saved["slots"].device.type == "cpu"
    assert saved["vectors"].untyped_storage().nbytes() == 2 * 4 * 8
    assert saved["slots"].untyped_storage().nbytes() == 2 * 8
    before = content_digest(saved)
    borrowed = original.state(copy=False)
    assert borrowed["vectors"].data_ptr() == original.vectors.data_ptr()
    assert borrowed["slots"].data_ptr() == original.slots.data_ptr()
    assert borrowed["vectors"].device == original.vectors.device

    fork = original.fork()
    loaded = PatternBank.from_state(4, config, saved, device, role_count=4, unit_phasors=True)
    for bank in (fork, loaded):
        assert bank.device == original.device and bank.config == config
        assert bank.n == 2 and bank.vectors.data_ptr() != original.vectors.data_ptr()
        assert content_digest(bank.state()) == before
    copied = PatternBank(4, config)
    copied.copy_from(original)
    assert copied.device.type == "cpu" and content_digest(copied.state()) == before

    saved["vectors"].zero_()
    saved["slots"].fill_(3)
    assert content_digest(loaded.state()) == content_digest(original.state()) == before

    continuation = examples()[[0, 2, 2, 1, 3]]
    roles = torch.tensor([0, 1, 1, 3, 1])
    for bank in (fork, loaded):
        handles, start = bank.admit(continuation, roles)
        assert handles.tolist() == [0, 2, 2, 3, 4] and start == 2
        assert byte_equal(bank.state()["vectors"][:2], seeds)
    assert content_digest(fork.state()) == content_digest(loaded.state())
    assert content_digest(original.state()) == before
    first, first_scores = fork.match(continuation, roles)
    second, second_scores = loaded.match(continuation, roles)
    assert torch.equal(first, second) and byte_equal(first_scores, second_scores)


def test_restore_accepts_arbitrary_roles_and_optional_precision_policy():
    config = VocabularyConfig(max_entries=3, position_restricted=True)
    state = dict(vectors=2 * examples()[:2], slots=torch.tensor([-1, 123]))
    bank = PatternBank.from_state(4, config, state)
    handles, _ = bank.match(state["vectors"], state["slots"])
    assert handles.tolist() == [0, 1]
    assert content_digest(bank.state()) == content_digest(state)
    with pytest.raises(ValueError, match="declared roles"):
        PatternBank.from_state(4, config, state, role_count=2)
    with pytest.raises(ValueError, match="unit phasors"):
        PatternBank.from_state(4, config, state, unit_phasors=True)
    empty = PatternBank(4, config)
    restored = PatternBank.from_state(4, config, empty.state(), role_count=5, unit_phasors=True)
    assert restored.n == 0 and restored.state()["vectors"].shape == (0, 4)


@pytest.mark.parametrize("operation", ["restore", "copy_from"])
def test_restore_into_existing_capacity_and_reject_populated_destination(operation):
    config = VocabularyConfig(max_entries=5)
    source = PatternBank(4, config)
    source.admit_ordered(examples()[:2])
    state = source.state()
    expected = content_digest(state)
    destination = PatternBank(4, config)
    vectors_id, slots_id = destination.vectors.data_ptr(), destination.slots.data_ptr()

    def populate():
        if operation == "restore":
            destination.restore(state, role_count=4, unit_phasors=True)
        else:
            destination.copy_from(source)

    populate()
    assert destination.n == 2
    assert destination.vectors.data_ptr() == vectors_id
    assert destination.slots.data_ptr() == slots_id
    assert content_digest(destination.state()) == expected

    state["vectors"].zero_()
    source.vectors[: source.n].zero_()
    with pytest.raises(ValueError, match="must be empty"):
        populate()
    assert destination.n == 2 and content_digest(destination.state()) == expected


@pytest.mark.parametrize(
    "dim,config",
    [(8, VocabularyConfig(max_entries=5)), (4, VocabularyConfig(max_entries=6))],
)
def test_copy_from_requires_matching_settings(dim, config):
    source = PatternBank(4, VocabularyConfig(max_entries=5))
    source.admit_ordered(examples()[:2])
    destination = PatternBank(dim, config)
    with pytest.raises(ValueError, match="incompatible pattern bank settings"):
        destination.copy_from(source)
    assert destination.n == 0


@pytest.mark.parametrize("operation", ["restore", "copy_from"])
def test_failed_slot_copy_leaves_empty_destination_and_can_retry(operation, monkeypatch):
    config = VocabularyConfig(max_entries=5)
    source = PatternBank(4, config)
    source.admit_ordered(examples()[:2])
    state = source.state()
    destination = PatternBank(4, config)
    empty = content_digest(destination.state())
    real_copy = torch.Tensor.copy_
    writes = []

    def fail_slots(tensor, value, *args, **kwargs):
        if tensor.data_ptr() == destination.slots.data_ptr():
            raise RuntimeError("injected slot copy failure")
        if tensor.data_ptr() == destination.vectors.data_ptr():
            writes.append("vectors")
        return real_copy(tensor, value, *args, **kwargs)

    def populate():
        if operation == "restore":
            destination.restore(state, role_count=4, unit_phasors=True)
        else:
            destination.copy_from(source)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", fail_slots)
        with pytest.raises(RuntimeError, match="slot copy failure"):
            populate()
    assert writes == ["vectors"]
    assert destination.n == 0 and content_digest(destination.state()) == empty
    populate()
    assert destination.n == 2
    assert content_digest(destination.state()) == content_digest(state)


def test_from_state_validates_before_constructing_bank(monkeypatch):
    def fail_allocation(*args, **kwargs):
        raise AssertionError("invalid checkpoint reached allocation")

    monkeypatch.setattr(PatternBank, "__init__", fail_allocation)
    with pytest.raises(ValueError, match="pattern bank fields"):
        PatternBank.from_state(4, VocabularyConfig(), {})


@pytest.mark.parametrize(
    "damage",
    [
        "fields",
        "shape",
        "width",
        "capacity",
        "dtype",
        "nonfinite",
        "slots_shape",
        "slots_dtype",
        "slots_low",
        "slots_high",
        "nonunit",
    ],
)
def test_restore_rejects_malformed_checkpoint(damage):
    config = VocabularyConfig(max_entries=3)
    state = dict(vectors=examples()[:2].clone(), slots=torch.tensor([0, 1]))
    if damage == "fields":
        state["unexpected"] = torch.tensor(0)
    elif damage == "shape":
        state["vectors"] = state["vectors"].flatten()
    elif damage == "width":
        state["vectors"] = state["vectors"][:, :2]
    elif damage == "capacity":
        state["vectors"], state["slots"] = examples(), torch.arange(4)
    elif damage == "dtype":
        state["vectors"] = state["vectors"].to(torch.complex128)
    elif damage == "nonfinite":
        state["vectors"][0, 0] = complex(float("nan"), 0)
    elif damage == "slots_shape":
        state["slots"] = state["slots"][:, None]
    elif damage == "slots_dtype":
        state["slots"] = state["slots"].to(torch.float32)
    elif damage == "slots_low":
        state["slots"][0] = -1
    elif damage == "slots_high":
        state["slots"][0] = 3
    else:
        state["vectors"][0, 0] *= 2
    with pytest.raises(ValueError):
        PatternBank.from_state(4, config, state, role_count=3, unit_phasors=True)
    destination = PatternBank(4, config)
    destination.vectors.fill_(17 + 2j)
    destination.slots.fill_(91)
    vectors_before, slots_before = destination.vectors.clone(), destination.slots.clone()
    with pytest.raises(ValueError):
        destination.restore(state, role_count=3, unit_phasors=True)
    assert destination.n == 0
    assert byte_equal(destination.vectors, vectors_before)
    assert byte_equal(destination.slots, slots_before)
