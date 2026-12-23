"""Causal batch and pause contracts with a deterministic, non-scientific test sensor."""

import pytest
import torch

from cliste.core import mind as mind_module
from cliste.core.context import Context
from cliste.core.rows import Rows
from cliste.life.fixed_frame import fixed_frame
from test_perceptual import (
    assert_state_equal,
    image,
    mind_on,
    protected_bank_pointers,
    retained_raw_pointers,
)


def images(count=4):
    return torch.stack([image(index) for index in range(count)])


@pytest.mark.parametrize("ticks", [0, 23, 200])
def test_batched_encoding_preserves_exact_sequential_context_arithmetic(ticks):
    batched, sequential = mind_on(), mind_on()
    for mind in (batched, sequential):
        mind.observe(image(90), ticks=31)
    before_raw = fixed_frame(batched).raws()
    before_contexts = batched.contexts
    incoming = images()
    assert batched.observe_batch(incoming, ticks=ticks) == [1, 2, 3, 4]
    for item in incoming:
        sequential.observe(item, ticks=ticks)
    assert_state_equal(batched.state(), sequential.state())
    assert fixed_frame(batched).vision.encodings == 2
    assert fixed_frame(sequential).vision.encodings == 5
    assert torch.equal(fixed_frame(batched).raws()[:1], before_raw)
    assert torch.equal(batched.contexts[:1], before_contexts)


def test_preencoded_batch_and_empty_batch_contracts():
    batched, direct = mind_on(), mind_on()
    raw = fixed_frame(batched).vision.encode_raw(images())
    component = fixed_frame(direct)
    assert component.observe_encoded_batch(raw, ticks=8) == [0, 1, 2, 3]
    batched.observe_batch(images(), ticks=8)
    assert_state_equal(direct.state(), batched.state())
    before = direct.state()
    assert direct.observe_batch(torch.empty(0, 3, 64, 64)) == []
    assert component.observe_encoded_batch(torch.empty(0, 17, dtype=torch.complex128)) == []
    assert_state_equal(direct.state(), before)
    assert component.vision.encodings == 0


@pytest.mark.parametrize(
    "raws",
    [
        torch.zeros(2, 17, dtype=torch.complex64),
        torch.zeros(2, 16, dtype=torch.complex128),
        torch.full((2, 17), float("nan"), dtype=torch.complex128),
    ],
)
def test_invalid_preencoded_batch_never_changes_memory_or_working(raws):
    mind = mind_on()
    mind.observe(image())
    mind.hold()
    before = mind.state()
    with pytest.raises(ValueError):
        fixed_frame(mind).observe_encoded_batch(raws, ticks=3)
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize("failure", ["encode", "nan", "blend", "result", "reserve", "copy"])
def test_failed_batch_never_admits_a_prefix(monkeypatch, failure):
    mind = mind_on(blend_scale=1.0 if failure == "blend" else 0.0)
    component = fixed_frame(mind)
    mind.observe_batch(images())
    before = mind.state()

    def fail(*args, **kwargs):
        raise RuntimeError("injected batch failure")

    if failure == "encode":
        monkeypatch.setattr(component.vision, "encode_raw", fail)
    elif failure == "nan":
        encode = component.vision.encode_raw

        def bad(items):
            result = encode(items)
            result[-1, 0] = complex(float("nan"), 0)
            return result

        monkeypatch.setattr(component.vision, "encode_raw", bad)
    elif failure == "blend":
        blend, calls = Context.blend, 0

        def later(context, raw):
            nonlocal calls
            calls += 1
            if calls == 3:
                fail()
            return blend(context, raw)

        monkeypatch.setattr(Context, "blend", later)
    elif failure == "reserve":
        monkeypatch.setattr(mind.memory._times, "reserve", fail)
    elif failure == "result":
        # Even the Python return container must allocate before logical publication.
        monkeypatch.setattr(mind_module, "list", fail, raising=False)
    else:
        original = Rows.stage
        calls = 0

        def stage_or_fail(column, rows, count=None):
            nonlocal calls
            result = original(column, rows, count)
            if column.dim == component.spec.time_dim:
                calls += 1
            if calls == 3:
                fail()
            return result

        monkeypatch.setattr(Rows, "stage", stage_or_fail)
    with pytest.raises((RuntimeError, ValueError)):
        mind.observe_batch(images(), ticks=27)
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize("invalid", [-1, True, 0.25])
def test_invalid_advance_and_batch_ticks_leave_state_untouched(invalid):
    mind = mind_on()
    before = mind.state()
    with pytest.raises(ValueError, match="ticks"):
        mind.advance(invalid)
    with pytest.raises(ValueError, match="ticks"):
        mind.observe_batch(images(), ticks=invalid)
    assert fixed_frame(mind).vision.encodings == 0
    assert_state_equal(mind.state(), before)


def test_pause_changes_only_current_context_and_preserves_recalled_work():
    mind = mind_on()
    mind.observe_batch(images())
    mind.recall_episode(1)
    before = mind.state()
    reference = mind.context.fork()
    reference.tick(57)
    mind.advance(57)
    after = mind.state()
    prior_history = before["memory"]["state"]
    history = after["memory"]["state"]
    assert torch.equal(history["clock"], reference.state()["vector"])
    assert not torch.equal(history["clock"], prior_history["clock"])
    assert_state_equal(
        {key: value for key, value in history.items() if key != "clock"},
        {key: value for key, value in prior_history.items() if key != "clock"},
    )
    assert_state_equal(after["working"], before["working"])
    assert mind.working_origin == "recalled"
    mind.advance(0)
    assert_state_equal(mind.state(), after)


def test_batch_never_clones_acquired_banks(monkeypatch):
    mind = mind_on()
    mind.observe_batch(images())
    protected = protected_bank_pointers(mind)
    prior = retained_raw_pointers(mind)
    clone = torch.Tensor.clone

    def reject_bank(tensor, *args, **kwargs):
        assert tensor.data_ptr() not in protected
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", reject_bank)
    mind.observe_batch(images())
    assert retained_raw_pointers(mind) == prior
