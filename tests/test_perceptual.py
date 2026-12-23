"""Engineering checks for the persistent state contract, using a deterministic test sensor.

The test sensor is not a perceptual candidate or evidence of reconstruction quality.
"""

from dataclasses import replace
import json

import pytest
import torch

from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.rows import Rows
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember
from cliste.life.fixed_frame import (
    PerceptualSpec,
    create_perceptual_mind,
    fixed_frame,
    origin_codes,
    origin_label,
    restore_perceptual_mind,
)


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


def mind_on(device="cpu", *, blend_scale=0.0):
    sensor = Sensor(device)
    # Independent, small time and content dimensions exercise their separate contracts.
    spec = PerceptualSpec(
        sensor.checkpoint_sha256, sensor.dim, time_dim=32, seed=7, blend_scale=blend_scale
    )
    return create_perceptual_mind(sensor, spec)


def image(number=0):
    return torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(number))


def assert_state_equal(actual, expected):
    assert content_digest(actual) == content_digest(expected)


def raw_record(state, row=0):
    history = state["memory"]["state"]
    root = history["occurrences"][row]
    slot = history["projections"][root]
    assert slot in history["links"][root]
    return history["typed"][slot]


def rehash_history(state):
    memory = state["memory"]
    memory["digest"] = content_digest(memory["state"])


def historical_state(mind):
    work = mind.working
    return dict(
        content=fixed_frame(mind).raws().cpu(),
        contexts=mind.contexts,
        current_context=mind.context.state()["vector"],
        working=(
            None
            if work is None
            else dict(
                content=work.content.cpu().clone(),
                context=work.context.cpu().clone(),
                origin=work.origin.cpu().clone(),
                episode=work.episode,
            )
        ),
    )


def protected_bank_pointers(mind):
    memory = mind.memory
    return {
        memory._storage.dense.buf.data_ptr(),
        memory._times.buf.data_ptr(),
    }


def retained_raw_pointers(mind):
    return {slot: member.value.data_ptr() for slot, member in mind.memory._storage.typed.items()}


def test_birth_has_declared_defaults_and_empty_working_state():
    mind = create_perceptual_mind(Sensor())
    component = fixed_frame(mind)
    assert type(mind) is Mind
    assert mind.size == 0 and mind.working is None and mind.working_origin is None
    assert component.raws().shape == (0, 17)
    assert component.raws().dtype == torch.complex128
    assert mind.contexts.shape == (0, 2048)
    assert mind.contexts.dtype == torch.complex64
    assert mind.context.state()["vector"].dtype == torch.complex128
    assert component.spec.tick_ms == 10 and component.spec.photo_ticks == 200
    assert component.spec.blend_scale == 0.0
    with pytest.raises(ValueError, match="no working content"):
        component.render_working()
    with pytest.raises(ValueError, match="episode"):
        mind.recall_episode(0)


def test_observation_preserves_tick_attach_blend_order_and_raw_magnitude():
    mind = mind_on(blend_scale=1.0)
    component = fixed_frame(mind)
    reference = Context(
        Givens(seed=7, dim=17, time_dim=32, bands=component.spec.bands, blend_scale=1.0),
        mind.device,
    )
    incoming = image()
    raw = Sensor().encode_raw(incoming[None])[0]
    reference.tick(23)
    encounter = reference.vector
    reference.blend(raw)
    assert mind.observe(incoming, ticks=23) == 0
    whole = mind.memory.whole_at(0)
    (member,) = mind.memory.members(whole)
    assert isinstance(member, VectorMember)
    assert member.representation == component.representation
    assert member.producer == (component.spec.model_sha256,)
    assert member.value.dtype == torch.complex128 and torch.equal(member.value, raw)
    assert torch.equal(component.raw_at(0), raw)
    assert torch.equal(mind.memory.projection_at(0), raw)
    assert not torch.allclose(raw.abs(), torch.ones_like(raw.abs()))
    assert torch.equal(mind.time_at(0), encounter)
    assert torch.equal(mind.context.state()["vector"], reference.state()["vector"])
    assert not torch.equal(mind.context.vector, encounter)
    assert mind.working.episode == 0 and mind.working_origin == "observed"
    assert torch.equal(mind.working.origin, mind.origin_codes[0])
    member.value.zero_()
    mind.contexts.zero_()
    assert torch.equal(mind.working.content, raw)
    assert torch.equal(mind.working.context, encounter)
    assert torch.equal(component.raw_at(0), raw)
    before = mind.context.state()["vector"]
    mind.observe(image(1), ticks=0)
    assert torch.equal(mind.time_at(1), before.to(torch.complex64))


def test_recall_only_changes_working_state_and_render_reads_only_working():
    mind = mind_on()
    component = fixed_frame(mind)
    mind.observe(image(0))
    first_readout = component.render_working().clone()
    mind.observe(image(1))
    before = mind.state()
    mind.recall_episode(0)
    after = mind.state()
    assert_state_equal(
        {k: v for k, v in after.items() if k != "working"},
        {k: v for k, v in before.items() if k != "working"},
    )
    assert mind.working_origin == "recalled" and mind.working.episode == 0
    assert torch.equal(component.render_working(), first_readout)
    assert_state_equal(mind.state(), after)
    # Detached raw exports cannot change the retained or selected image.
    component.raw_at(0).zero_()
    component.raws().zero_()
    assert torch.equal(component.render_working(), first_readout)
    assert_state_equal(mind.state(), after)


def test_continuation_is_exact_after_state_restore_and_preserves_old_rows():
    continued = mind_on()
    for i in range(3):
        continued.observe(image(i), ticks=i * 103)
    continued.recall_episode(0)
    saved = continued.state()
    raw, contexts = fixed_frame(continued).raws(), continued.contexts
    resumed = restore_perceptual_mind(Sensor(), fixed_frame(continued).spec, saved)
    assert_state_equal(resumed.state(), saved)
    assert resumed.working_origin == "recalled"
    for i in range(3, 6):
        continued.observe(image(i), ticks=i * 103)
        resumed.observe(image(i), ticks=i * 103)
    assert_state_equal(resumed.state(), continued.state())
    assert torch.equal(fixed_frame(resumed).raws()[:3], raw)
    assert torch.equal(resumed.contexts[:3], contexts)


def test_state_is_compact_detached_and_not_an_alias_of_the_mind():
    mind = mind_on()
    mind.observe(image())
    state = mind.state()
    assert set(state) == {"schema", "kind", "spec", "memory", "working", "working_held"}
    assert state["kind"] == "cliste-fixed-frame" and state["schema"] == 1
    assert set(state["working"]) == {
        "content",
        "context",
        "origin",
        "episode",
        "provenance",
        "history",
    }
    history = state["memory"]["state"]
    raw = raw_record(state)["value"]
    assert raw.dtype == torch.complex128 and raw.shape == (17,)
    assert history["times"].shape == (1, 32)
    assert len(history["typed"]) == len(history["vectors"]) == 1
    for tensor in (
        raw,
        history["times"],
        history["vectors"],
        state["working"]["content"],
        state["working"]["context"],
        state["working"]["origin"],
    ):
        assert tensor.device.type == "cpu" and not tensor.requires_grad
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    restored = restore_perceptual_mind(Sensor(), fixed_frame(mind).spec, state)
    before = mind.state()
    raw.zero_()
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
    assert fixed_frame(mind).vision.encodings == 0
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
    assert fixed_frame(mind).vision.encodings == 0
    assert_state_equal(mind.state(), before)


@pytest.mark.parametrize("failure", ["encoding", "bad_encoding", "reserve", "append"])
def test_observation_failure_preserves_logical_state_even_after_partial_write(monkeypatch, failure):
    mind = mind_on()
    component = fixed_frame(mind)
    # Fill capacity so reserve fails only after the first bank has grown.
    for i in range(64):
        mind.observe(image(i), ticks=1)
    before = mind.state()
    encoded = component.vision.encodings
    content_capacity = len(mind.memory._storage.dense.buf)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    if failure == "encoding":
        monkeypatch.setattr(component.vision, "encode_raw", fail)
    elif failure == "bad_encoding":
        monkeypatch.setattr(
            component.vision,
            "encode_raw",
            lambda _: torch.zeros(1, component.spec.dim, dtype=torch.complex64),
        )
    elif failure == "reserve":
        monkeypatch.setattr(mind.memory._times, "reserve", fail)
    else:
        # Fail only after staging the actual time row. Membership and encoded
        # raw state have already been prepared in the same Memory transaction.
        original = Rows.stage

        def stage_or_fail(column, rows, count=None):
            result = original(column, rows, count)
            if column.dim == component.spec.time_dim:
                fail()
            return result

        monkeypatch.setattr(Rows, "stage", stage_or_fail)
    with pytest.raises((RuntimeError, ValueError)):
        mind.observe(image(100), ticks=987)
    assert_state_equal(mind.state(), before)
    if failure in ("reserve", "append"):
        assert component.vision.encodings == encoded + 1
        assert len(mind.memory._storage.dense.buf) == content_capacity


def test_observation_does_not_clone_the_episode_banks(monkeypatch):
    mind = mind_on()
    mind.observe(image())
    protected = protected_bank_pointers(mind)
    prior = retained_raw_pointers(mind)
    original = torch.Tensor.clone

    def reject_bank_clone(tensor, *args, **kwargs):
        assert tensor.data_ptr() not in protected, "retained Memory bank copied"
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", reject_bank_clone)
    mind.observe(image(1))
    assert mind.size == 2
    assert all(retained_raw_pointers(mind)[slot] == pointer for slot, pointer in prior.items())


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
    # Explicit recalled fixed-frame work requires the original complex128 raw.
    # Generic observed projections use the common complex64 working interface.
    mind.recall_episode(0)
    state = mind.state()
    history = state["memory"]["state"]
    raw = raw_record(state)
    if case == "raw_dtype":
        raw["value"] = raw["value"].to(torch.complex64)
    elif case == "context_dtype":
        history["times"] = history["times"].to(torch.complex128)
    elif case == "current_dtype":
        history["clock"] = history["clock"].to(torch.complex64)
    elif case == "wrong_shape":
        raw["value"] = raw["value"][:-1]
    elif case == "nonfinite":
        raw["value"][0] = float("nan")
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
        history["times"] = history["times"][:0]
    rehash_history(state)
    with pytest.raises(ValueError):
        restore_perceptual_mind(Sensor(), fixed_frame(mind).spec, state)


@pytest.mark.parametrize("damage", ["raw_dtype", "clock_dtype", "working_receipt"])
def test_legacy_raw_reader_rejects_invalid_precision_and_selected_evidence(damage):
    mind = mind_on(blend_scale=1.0)
    mind.observe(image(), ticks=3)
    mind.advance(8)
    mind.recall_episode(0)
    old = historical_state(mind)
    spec = fixed_frame(mind).spec
    restored = restore_perceptual_mind(Sensor(), spec, old)
    assert_state_equal(historical_state(restored), old)
    if damage == "raw_dtype":
        old["content"] = old["content"].to(torch.complex64)
    elif damage == "clock_dtype":
        old["current_context"] = old["current_context"].to(torch.complex64)
    else:
        old["working"]["content"][0] += 1
    with pytest.raises(ValueError):
        restore_perceptual_mind(Sensor(), spec, old)


def test_restore_rejects_working_evidence_from_another_same_seed_life():
    mind, other = mind_on(), mind_on()
    mind.observe(image(1), ticks=5)
    other.observe(image(2), ticks=5)
    state = mind.state()
    state["memory"] = other.memory.state()
    with pytest.raises(ValueError, match="working"):
        restore_perceptual_mind(Sensor(), fixed_frame(mind).spec, state)


def test_fixed_frame_reader_refuses_another_same_spec_memory_owner():
    mind, other = mind_on(), mind_on()
    mind.observe(image(1))
    other.observe(image(2))
    component = fixed_frame(mind)
    mind.memory = other.memory
    with pytest.raises(ValueError, match="detached|different"):
        component.raw_at(0)
    with pytest.raises(ValueError, match="detached|different"):
        mind.observe(image(3))
    assert other.size == 1


def test_generic_admission_of_actual_fixed_member_recovers_full_precision_by_recall():
    mind = mind_on()
    component = fixed_frame(mind)
    raw = component.vision.encode_raw(image()[None])[0]
    member = VectorMember(raw, component.representation, (component.spec.model_sha256,))
    assert mind.admit_encoded([member], ticks=2, projection=member) == 0
    assert component.eligible_indices() == (0,)
    assert torch.equal(component.raw_at(0), raw)
    assert mind.working.content.dtype == torch.complex64
    assert torch.equal(mind.working.content, raw.to(torch.complex64))
    with pytest.raises(ValueError, match="fixed-frame observation"):
        component.render_working()
    saved = mind.state()
    restored = restore_perceptual_mind(Sensor(), component.spec, saved)
    assert_state_equal(restored.state(), saved)
    restored.recall_episode(0)
    assert restored.working.content.dtype == torch.complex128
    assert torch.equal(restored.working.content, raw)
    assert torch.equal(
        fixed_frame(restored).render_working(), component.vision.paint_raw(raw[None])[0]
    )


def test_origin_is_seeded_separately_and_label_is_derived_from_vector():
    spec = fixed_frame(mind_on()).spec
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
    spec = fixed_frame(mind).spec
    assert PerceptualSpec.from_json(spec.to_json()) == spec
    with pytest.raises(ValueError, match="different representations"):
        create_perceptual_mind(Sensor(), replace(spec, dim=18))
    with pytest.raises(ValueError, match="different representations"):
        create_perceptual_mind(Sensor(), replace(spec, model_sha256="b" * 64))
    raw = json.loads(spec.to_json())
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
    restored = restore_perceptual_mind(Sensor("cuda"), fixed_frame(mind).spec, state)
    assert_state_equal(restored.state(), state)
    assert restored.working_origin == "recalled"
    mind.observe(image(1), ticks=357)
    restored.observe(image(1), ticks=357)
    assert_state_equal(restored.state(), mind.state())
    assert torch.equal(fixed_frame(restored).render_working(), fixed_frame(mind).render_working())
