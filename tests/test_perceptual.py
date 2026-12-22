"""Engineering checks for the persistent state contract, using a deterministic test sensor.

The test sensor is not a perceptual candidate or evidence of reconstruction quality.
"""

from dataclasses import replace
import json

import pytest
import torch

from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.native.perceptual import PerceptualMind, PerceptualSpec, origin_codes, origin_label


class Sensor:
    dim = 17
    checkpoint_sha256 = "a" * 64

    def __init__(self, device="cpu"):
        self.device = torch.empty(0, device=device).device
        self.encodings = 0

    def encode_raw(self, images):
        self.encodings += 1
        pixels = images.flatten(1)[:, : self.dim].to(self.device, torch.float64)
        return torch.complex(1 + pixels, 0.5 - pixels)

    def paint_raw(self, raw):
        return raw[:, :3].real.sigmoid().to(torch.float32)[:, :, None, None].expand(-1, -1, 64, 64)


def mind_on(device="cpu"):
    sensor = Sensor(device)
    # Independent, small time and content dimensions exercise their separate contracts.
    spec = PerceptualSpec(sensor.checkpoint_sha256, sensor.dim, time_dim=32, seed=7)
    return PerceptualMind(sensor, spec)


def image(number=0):
    return torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(number))


def assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        if isinstance(value, dict):
            assert_state_equal(value, expected[key])
        elif isinstance(value, torch.Tensor):
            assert value.dtype == expected[key].dtype
            assert torch.equal(value.cpu(), expected[key].cpu()), key
        else:
            assert value == expected[key], key


def test_birth_has_declared_defaults_and_empty_working_state():
    mind = PerceptualMind.born(Sensor())
    assert mind.size == 0 and mind.working is None and mind.working_origin is None
    assert mind.content.rows.shape == (0, 17)
    assert mind.content.rows.dtype == torch.complex128
    assert mind.contexts.rows.shape == (0, 2048)
    assert mind.contexts.rows.dtype == torch.complex64
    assert mind.context.state()["vector"].dtype == torch.complex128
    assert mind.spec.tick_ms == 10 and mind.spec.photo_ticks == 200
    with pytest.raises(ValueError, match="no working content"):
        mind.render_working()
    with pytest.raises(ValueError, match="no episode 0"):
        mind.recall_episode(0)


def test_observation_preserves_tick_attach_blend_order_and_raw_magnitude():
    mind = mind_on()
    reference = Context(Givens(seed=7, dim=17, time_dim=32, bands=mind.spec.bands), mind.device)
    incoming = image()
    raw = Sensor().encode_raw(incoming[None])[0]
    reference.tick(23)
    encounter = reference.vector
    reference.blend(raw)
    assert mind.observe(incoming, ticks=23) == 0
    assert torch.equal(mind.content.rows[0], raw)
    assert not torch.allclose(raw.abs(), torch.ones_like(raw.abs()))
    assert torch.equal(mind.contexts.rows[0], encounter)
    assert torch.equal(mind.context.state()["vector"], reference.state()["vector"])
    assert not torch.equal(mind.context.vector, encounter)
    assert mind.working.episode == 0 and mind.working_origin == "observed"
    assert torch.equal(mind.working.origin, mind.origin_codes[0])
    assert mind.working.content.data_ptr() != mind.content.rows[0].data_ptr()
    assert mind.working.context.data_ptr() != mind.contexts.rows[0].data_ptr()
    before = mind.context.state()["vector"]
    mind.observe(image(1), ticks=0)
    assert torch.equal(mind.contexts.rows[1], before.to(torch.complex64))


def test_recall_only_changes_working_state_and_render_reads_only_working():
    mind = mind_on()
    mind.observe(image(0))
    first_readout = mind.render_working().clone()
    mind.observe(image(1))
    before = mind.state()
    mind.recall_episode(0)
    after = mind.state()
    assert_state_equal(
        {k: v for k, v in after.items() if k != "working"},
        {k: v for k, v in before.items() if k != "working"},
    )
    assert mind.working_origin == "recalled" and mind.working.episode == 0
    assert torch.equal(mind.render_working(), first_readout)
    assert_state_equal(mind.state(), after)
    # Changing storage after recall cannot change the independently copied working image.
    mind.content.rows[0].zero_()
    assert torch.equal(mind.render_working(), first_readout)


def test_continuation_is_exact_after_state_restore_and_preserves_old_rows():
    continued = mind_on()
    for i in range(3):
        continued.observe(image(i), ticks=i * 103)
    continued.recall_episode(0)
    saved = continued.state()
    resumed = PerceptualMind.from_state(Sensor(), continued.spec, saved)
    assert_state_equal(resumed.state(), saved)
    assert resumed.working_origin == "recalled"
    for i in range(3, 6):
        continued.observe(image(i), ticks=i * 103)
        resumed.observe(image(i), ticks=i * 103)
    assert_state_equal(resumed.state(), continued.state())
    assert torch.equal(resumed.content.rows[:3], saved["content"])
    assert torch.equal(resumed.contexts.rows[:3], saved["contexts"])


def test_state_is_compact_detached_and_not_an_alias_of_the_mind():
    mind = mind_on()
    mind.observe(image())
    state = mind.state()
    assert set(state) == {"content", "contexts", "current_context", "working"}
    assert set(state["working"]) == {"content", "context", "origin", "episode"}
    for tensor in (state["content"], state["contexts"], *list(state["working"].values())[:3]):
        assert tensor.device.type == "cpu" and not tensor.requires_grad
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    restored = PerceptualMind.from_state(Sensor(), mind.spec, state)
    before = mind.state()
    state["content"].zero_()
    state["working"]["origin"].zero_()
    assert_state_equal(mind.state(), before)
    assert_state_equal(restored.state(), before)


@pytest.mark.parametrize("index", [-1, 1, 1.5, True])
def test_invalid_recall_does_not_change_state(index):
    mind = mind_on()
    mind.observe(image())
    before = mind.state()
    with pytest.raises(ValueError):
        mind.recall_episode(index)
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize("ticks", [-1, 0.5, True])
def test_invalid_ticks_never_reach_sensor_or_change_state(ticks):
    mind = mind_on()
    before = mind.state()
    with pytest.raises(ValueError, match="ticks"):
        mind.observe(image(), ticks=ticks)
    assert mind.vision.encodings == 0
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize(
    "invalid",
    [
        torch.zeros(3, 64, 64, dtype=torch.float64),
        torch.zeros(1, 3, 64, 64),
        torch.full((3, 64, 64), float("nan")),
        torch.full((3, 64, 64), -0.1),
        torch.full((3, 64, 64), 1.1),
    ],
)
def test_invalid_image_never_reaches_sensor_or_changes_state(invalid):
    mind = mind_on()
    before = mind.state()
    with pytest.raises(ValueError):
        mind.observe(invalid)
    assert mind.vision.encodings == 0
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize("failure", ["encoding", "bad_encoding", "reserve", "append"])
def test_observation_failure_preserves_logical_state_even_after_partial_write(monkeypatch, failure):
    mind = mind_on()
    # Fill capacity so reserve fails only after the first bank has grown.
    for i in range(64):
        mind.observe(image(i), ticks=1)
    before = mind.state()
    encoded = mind.vision.encodings

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    if failure == "encoding":
        monkeypatch.setattr(mind.vision, "encode_raw", fail)
    elif failure == "bad_encoding":
        monkeypatch.setattr(
            mind.vision,
            "encode_raw",
            lambda _: torch.zeros(1, mind.spec.dim, dtype=torch.complex64),
        )
    elif failure == "reserve":
        monkeypatch.setattr(mind.contexts, "reserve", fail)
    else:
        # Reserve first, then fail the second bank copy after content was already written.
        mind.content.reserve(65)
        mind.contexts.reserve(65)
        target = mind.contexts.buf[64].data_ptr()
        original = torch.Tensor.copy_

        def copy_or_fail(tensor, *args, **kwargs):
            if tensor.data_ptr() == target:
                fail()
            return original(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", copy_or_fail)
    with pytest.raises((RuntimeError, ValueError)):
        mind.observe(image(100), ticks=987)
    assert_state_equal(mind.state(), before)
    if failure in ("reserve", "append"):
        assert mind.vision.encodings == encoded + 1
        assert len(mind.content.buf) > 64


def test_observation_does_not_clone_the_episode_banks(monkeypatch):
    mind = mind_on()
    mind.observe(image())
    protected = {mind.content.buf.data_ptr(), mind.contexts.buf.data_ptr()}
    original = torch.Tensor.clone

    def reject_bank_clone(tensor, *args, **kwargs):
        assert not (tensor.ndim == 2 and tensor.data_ptr() in protected), "episode bank copied"
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", reject_bank_clone)
    mind.observe(image(1))
    assert mind.size == 2


@pytest.mark.parametrize(
    "case",
    [
        "raw_dtype",
        "context_dtype",
        "current_dtype",
        "wrong_shape",
        "nonfinite",
        "missing_working_field",
        "wrong_working_dtype",
        "wrong_working_context",
        "wrong_working_content",
        "bad_episode",
        "zero_origin",
        "ambiguous_origin",
        "unknown_field",
        "unequal_banks",
    ],
)
def test_restore_rejects_corrupt_state_before_coercing_rows(case):
    mind = mind_on()
    mind.observe(image())
    state = mind.state()
    if case == "raw_dtype":
        state["content"] = state["content"].to(torch.complex64)
    elif case == "context_dtype":
        state["contexts"] = state["contexts"].to(torch.complex128)
    elif case == "current_dtype":
        state["current_context"] = state["current_context"].to(torch.complex64)
    elif case == "wrong_shape":
        state["content"] = state["content"][:, :-1]
    elif case == "nonfinite":
        state["content"][0, 0] = float("nan")
    elif case == "missing_working_field":
        del state["working"]["origin"]
    elif case == "wrong_working_dtype":
        state["working"]["content"] = state["working"]["content"].to(torch.complex64)
    elif case == "wrong_working_context":
        state["working"]["context"][0] += 1
    elif case == "wrong_working_content":
        state["working"]["content"][0] += 1
    elif case == "bad_episode":
        state["working"]["episode"] = 1
    elif case == "zero_origin":
        state["working"]["origin"].zero_()
    elif case == "ambiguous_origin":
        state["working"]["origin"] = mind.origin_codes.sum(0)
    elif case == "unknown_field":
        state["source_path"] = "a source image cannot be retained state"
    else:
        state["contexts"] = state["contexts"][:0]
    with pytest.raises(ValueError):
        PerceptualMind.from_state(Sensor(), mind.spec, state)


def test_origin_is_seeded_separately_and_label_is_derived_from_vector():
    spec = mind_on().spec
    codes = origin_codes(spec)
    assert codes.dtype == torch.complex64 and codes.shape == (2, 2048)
    assert torch.equal(codes, origin_codes(spec))
    assert not torch.equal(codes, origin_codes(replace(spec, seed=8)))
    assert origin_label(codes[0], codes) == "observed"
    assert origin_label(codes[1], codes) == "recalled"
    with pytest.raises(ValueError):
        origin_label(torch.zeros_like(codes[0]), codes)


def test_spec_roundtrip_and_representation_identity_checks():
    mind = mind_on()
    assert PerceptualSpec.from_json(mind.spec.to_json()) == mind.spec
    with pytest.raises(ValueError, match="different representations"):
        PerceptualMind(Sensor(), replace(mind.spec, dim=18))
    with pytest.raises(ValueError, match="different representations"):
        PerceptualMind(Sensor(), replace(mind.spec, model_sha256="b" * 64))
    raw = json.loads(mind.spec.to_json())
    raw["readout"] = "phase-before-cast"
    with pytest.raises(ValueError, match="unsupported readout"):
        PerceptualSpec.from_json(json.dumps(raw))
    with pytest.raises(ValueError, match="duplicate"):
        PerceptualSpec.from_json('{"dim": 17, "dim": 18}')


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable in this execution binding"
)
def test_state_continues_and_origin_roundtrips_on_cuda():
    mind = mind_on("cuda")
    mind.observe(image(), ticks=200)
    mind.recall_episode(0)
    state = mind.state()
    restored = PerceptualMind.from_state(Sensor("cuda"), mind.spec, state)
    assert_state_equal(restored.state(), state)
    assert restored.working_origin == "recalled"
    mind.observe(image(1), ticks=357)
    restored.observe(image(1), ticks=357)
    assert_state_equal(restored.state(), mind.state())
    assert torch.equal(restored.render_working(), mind.render_working())
