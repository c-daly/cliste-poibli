"""Causal batch and pause contracts with a deterministic, non-scientific test sensor."""

import pytest
import torch

from cliste.native import perceptual
from cliste.core.context import Context
from test_perceptual import assert_state_equal, image, mind_on


def images(count=4):
    return torch.stack([image(index) for index in range(count)])


@pytest.mark.parametrize("ticks", [0, 23, 200])
def test_batched_encoding_preserves_exact_sequential_context_arithmetic(ticks):
    batched, sequential = mind_on(), mind_on()
    for mind in (batched, sequential):
        mind.observe(image(90), ticks=31)
    before = batched.state()
    incoming = images()
    assert batched.observe_batch(incoming, ticks=ticks) == [1, 2, 3, 4]
    for item in incoming:
        sequential.observe(item, ticks=ticks)
    assert_state_equal(batched.state(), sequential.state())
    assert batched.vision.encodings == 2
    assert sequential.vision.encodings == 5
    assert torch.equal(batched.content.rows[:1], before["content"])
    assert torch.equal(batched.contexts.rows[:1], before["contexts"])


def test_preencoded_batch_and_empty_batch_contracts():
    batched, direct = mind_on(), mind_on()
    raw = batched.vision.encode_raw(images())
    assert direct.observe_encoded_batch(raw, ticks=8) == [0, 1, 2, 3]
    batched.observe_batch(images(), ticks=8)
    assert_state_equal(direct.state(), batched.state())
    before = direct.state()
    assert direct.observe_batch(torch.empty(0, 3, 64, 64)) == []
    assert direct.observe_encoded_batch(torch.empty(0, 17, dtype=torch.complex128)) == []
    assert_state_equal(direct.state(), before)
    assert direct.vision.encodings == 0


@pytest.mark.parametrize("failure", ["encode", "nan", "blend", "result", "reserve", "copy"])
def test_failed_batch_never_admits_a_prefix(monkeypatch, failure):
    mind = mind_on()
    mind.observe_batch(images())
    before = mind.state()

    def fail(*args, **kwargs):
        raise RuntimeError("injected batch failure")

    if failure == "encode":
        monkeypatch.setattr(mind.vision, "encode_raw", fail)
    elif failure == "nan":
        encode = mind.vision.encode_raw

        def bad(items):
            result = encode(items)
            result[-1, 0] = complex(float("nan"), 0)
            return result

        monkeypatch.setattr(mind.vision, "encode_raw", bad)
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
        monkeypatch.setattr(mind.contexts, "reserve", fail)
    elif failure == "result":
        # Even the Python return container must allocate before logical publication.
        monkeypatch.setattr(perceptual, "list", fail, raising=False)
    else:
        pointer = mind.contexts.buf[mind.size].data_ptr()
        original = torch.Tensor.copy_

        def copy_or_fail(tensor, *args, **kwargs):
            if tensor.data_ptr() == pointer:
                fail()
            return original(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", copy_or_fail)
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
    assert mind.vision.encodings == 0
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
    assert torch.equal(after["current_context"], reference.state()["vector"])
    assert not torch.equal(after["current_context"], before["current_context"])
    for name in ("content", "contexts", "working"):
        assert_state_equal({name: after[name]}, {name: before[name]})
    assert mind.working_origin == "recalled"
    mind.advance(0)
    assert_state_equal(mind.state(), after)


def test_batch_never_clones_acquired_banks(monkeypatch):
    mind = mind_on()
    mind.observe_batch(images())
    protected = {mind.content.buf.data_ptr(), mind.contexts.buf.data_ptr()}
    clone = torch.Tensor.clone

    def reject_bank(tensor, *args, **kwargs):
        assert not (tensor.ndim == 2 and tensor.data_ptr() in protected)
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", reject_bank)
    mind.observe_batch(images())
