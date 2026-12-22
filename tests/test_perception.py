import hashlib
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from cliste.codecs.perception import PatchSumVision, configure_perceptual_execution
from perception_reference import bound_locals, checkpoint_state, encode, paint, write_checkpoint


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "patchsum.pt"
    return path, write_checkpoint(path)


@pytest.fixture
def vision(checkpoint):
    path, digest = checkpoint
    return PatchSumVision.load(path, expected_sha256=digest)


def pictures(count=3):
    return torch.rand((count, 3, 64, 64), generator=torch.Generator().manual_seed(47))


def test_original_state_keys_and_metadata(vision, checkpoint):
    assert vision.dim == 16
    assert vision.device == torch.device("cpu")
    assert vision.checkpoint_sha256 == checkpoint[1]
    assert vision.max_batch == 4 and vision.workspace_mib == 256
    actual, expected = vision.state_dict(), checkpoint_state()
    assert len(actual) == 42 and actual.keys() == expected.keys()
    assert all(torch.equal(actual[name], value) for name, value in expected.items())


def test_independent_reference_encoder_and_painter(vision):
    images = pictures()
    state = checkpoint_state()
    raw = vision.encode_raw(images)
    torch.testing.assert_close(raw, encode(images, state), rtol=0, atol=0)
    rendered = vision.paint_raw(raw)
    torch.testing.assert_close(rendered, paint(raw, state), rtol=1e-6, atol=1e-7)
    assert raw.dtype == torch.complex128 and raw.shape == (3, 16)
    assert rendered.dtype == torch.float32 and rendered.shape == images.shape
    assert (rendered >= 0).all() and (rendered <= 1).all()


def test_sum_is_float32_before_retention_not_high_precision_reduction(vision):
    bound = bound_locals(pictures(1), checkpoint_state())
    raw = vision.encode_raw(pictures(1))
    assert torch.equal(raw, bound.sum(1).to(torch.complex128))
    assert torch.equal(raw, raw.to(torch.complex64).to(torch.complex128))
    assert not torch.equal(raw, bound.to(torch.complex128).sum(1))
    assert not torch.allclose(raw.abs(), torch.ones_like(raw.abs()))


def test_readout_casts_before_normalizing_and_preserves_zero(vision):
    raw = torch.tensor(
        [[0, 1e-14 + 2e-14j, 1.2345678912 + 9.876543212j, -0.7123456789 + 0.234567899j] * 4],
        dtype=torch.complex128,
    )
    before = raw.clone()
    expected = raw.to(torch.complex64)
    expected = expected / expected.abs().clamp_min(1e-12)
    with patch.object(vision._net, "paint", wraps=vision._net.paint) as paint_phase:
        vision.paint_raw(raw.requires_grad_())
    paint_phase.assert_called_once()
    (phase,) = paint_phase.call_args.args
    assert phase.dtype == torch.complex64 and not phase.requires_grad
    assert torch.equal(phase, expected) and phase[0, 0] == 0
    assert not torch.equal(phase, (raw / raw.abs().clamp_min(1e-12)).to(torch.complex64))
    assert torch.equal(raw, before)
    assert torch.isfinite(vision.paint_raw(torch.zeros_like(raw))).all()


def test_frozen_parameters_buffers_inputs_and_no_gradients(vision):
    images = pictures().requires_grad_()
    original = images.detach().clone()
    state = vision.state_dict()
    raw = vision.encode_raw(images)
    stored = raw.clone()
    image = vision.paint_raw(raw)
    assert not raw.requires_grad and not image.requires_grad
    assert torch.equal(images, original) and torch.equal(raw, stored)
    assert all(torch.equal(value, vision.state_dict()[name]) for name, value in state.items())
    assert not any(p.requires_grad for p in vision._net.parameters())
    assert not any(module.training for module in vision._net.modules())
    state["places"].zero_()
    assert torch.count_nonzero(vision.state_dict()["places"]) > 0


def test_caller_autocast_cannot_change_neural_precision(vision):
    images = pictures(1)
    expected_raw = vision.encode_raw(images)
    expected_image = vision.paint_raw(expected_raw)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        raw = vision.encode_raw(images)
        image = vision.paint_raw(raw)
    assert torch.equal(raw, expected_raw)
    assert torch.equal(image, expected_image)


def test_loading_preserves_rng_and_execution_settings(checkpoint):
    before_rng = torch.get_rng_state().clone()
    settings = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
    PatchSumVision.load(checkpoint[0], expected_sha256=checkpoint[1])
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert settings == (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def test_empty_batches_have_exact_contract(vision):
    raw = vision.encode_raw(torch.empty(0, 3, 64, 64))
    assert raw.shape == (0, 16) and raw.dtype == torch.complex128
    image = vision.paint_raw(raw)
    assert image.shape == (0, 3, 64, 64) and image.dtype == torch.float32
    assert raw.device == image.device == vision.device


def test_workspace_reduces_chunks_without_reducing_dimension(checkpoint, monkeypatch):
    # D16 costs 65536 bytes/example, so this budget fits exactly two examples.
    vision = PatchSumVision.load(checkpoint[0], expected_sha256=checkpoint[1], workspace_mib=0.125)
    assert vision.effective_batch_size == 2
    assert vision.estimated_workspace_bytes_per_sample == 65536
    encoded_chunks, painted_chunks = [], []
    encode_impl, paint_impl = vision._net.encode_raw, vision._net.paint

    def record_encode(chunk):
        encoded_chunks.append(len(chunk))
        return encode_impl(chunk)

    def record_paint(chunk):
        painted_chunks.append(len(chunk))
        return paint_impl(chunk)

    monkeypatch.setattr(vision._net, "encode_raw", record_encode)
    monkeypatch.setattr(vision._net, "paint", record_paint)
    images = pictures(5)
    raw = vision.encode_raw(images)
    rendered = vision.paint_raw(raw)
    assert encoded_chunks == painted_chunks == [2, 2, 1]
    assert raw.shape == (5, 16)
    state = checkpoint_state()
    torch.testing.assert_close(raw, encode(images, state), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(rendered, paint(raw, state), rtol=1e-5, atol=1e-6)


def test_insufficient_workspace_is_explicit_before_model_computation(checkpoint, monkeypatch):
    vision = PatchSumVision.load(checkpoint[0], expected_sha256=checkpoint[1], workspace_mib=0.01)

    def forbidden(*args):
        pytest.fail("model must not run above the declared workspace estimate")

    monkeypatch.setattr(vision._net, "encode_raw", forbidden)
    monkeypatch.setattr(vision._net, "paint", forbidden)
    for operation, data in (
        (vision.encode_raw, pictures(1)),
        (vision.paint_raw, torch.zeros(1, 16, dtype=torch.complex128)),
    ):
        with pytest.raises(ValueError, match="65536 bytes; budget is 10485 bytes"):
            operation(data)
    assert vision.encode_raw(torch.empty(0, 3, 64, 64)).shape == (0, 16)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(3, 64, 64),
        torch.zeros(1, 64, 64, 3),
        torch.zeros(1, 3, 64, 64, dtype=torch.float64),
        torch.zeros(1, 3, 32, 32),
        None,
    ],
)
def test_malformed_images_rejected(vision, bad):
    with pytest.raises(ValueError, match="expected"):
        vision.encode_raw(bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.001, 1.001])
def test_invalid_pixels_rejected(vision, value):
    images = pictures(1)
    images[0, 1, 2, 3] = value
    with pytest.raises(ValueError):
        vision.encode_raw(images)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(16, dtype=torch.complex128),
        torch.zeros(1, 17, dtype=torch.complex128),
        torch.zeros(1, 16, dtype=torch.complex64),
        torch.full((1, 16), complex("nan"), dtype=torch.complex128),
        torch.full((1, 16), 1e300, dtype=torch.complex128),
    ],
)
def test_malformed_raw_rejected_before_rendering(vision, bad):
    with patch.object(vision._net, "paint") as paint_phase:
        with pytest.raises(ValueError):
            vision.paint_raw(bad)
    paint_phase.assert_not_called()


@pytest.mark.parametrize(
    "mutation",
    [
        "extra",
        "missing",
        "shape",
        "dtype",
        "nonfinite",
        "negative_variance",
        "counter_dtype",
        "zero_dimension",
    ],
)
def test_malformed_checkpoints_rejected(tmp_path, mutation):
    state = checkpoint_state()
    if mutation == "extra":
        state["extra"] = torch.zeros(1)
    elif mutation == "missing":
        del state["lift.bias"]
    elif mutation == "shape":
        state["ups.2.weight"] = torch.zeros(64, 1, 4, 4)
    elif mutation == "dtype":
        state["local.bias"] = state["local.bias"].double()
    elif mutation == "nonfinite":
        state["places"][0, 0] = float("nan")
    elif mutation == "negative_variance":
        state["ups.0.1.running_var"][0] = -1
    elif mutation == "counter_dtype":
        state["trunk.0.1.num_batches_tracked"] = torch.tensor(1.0)
    else:
        state["places"] = torch.empty(64, 0)
    path = tmp_path / "bad.pt"
    torch.save(state, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        PatchSumVision.load(path, expected_sha256=digest)


def test_hash_verified_before_deserializing(tmp_path, monkeypatch):
    path = tmp_path / "not-a-checkpoint.pt"
    path.write_bytes(b"not a model")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("must hash first"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        PatchSumVision.load(path, expected_sha256="0" * 64)


@pytest.mark.parametrize(
    "options",
    [
        {"max_batch": 0},
        {"max_batch": 5},
        {"max_batch": True},
        {"workspace_mib": 0},
        {"workspace_mib": float("inf")},
        {"workspace_mib": True},
    ],
)
def test_invalid_batch_policy_rejected(checkpoint, options):
    with pytest.raises(ValueError):
        PatchSumVision.load(checkpoint[0], expected_sha256=checkpoint[1], **options)


def test_opt_in_execution_configuration_has_no_import_side_effects():
    code = """
import os
import torch
torch.use_deterministic_algorithms(False)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
from cliste.codecs.perception import configure_perceptual_execution
assert not torch.are_deterministic_algorithms_enabled()
assert torch.backends.cuda.matmul.allow_tf32
assert torch.backends.cudnn.allow_tf32
assert torch.backends.cudnn.benchmark
assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
configure_perceptual_execution()
configure_perceptual_execution()
assert torch.are_deterministic_algorithms_enabled()
assert not torch.backends.cuda.matmul.allow_tf32
assert not torch.backends.cudnn.allow_tf32
assert not torch.backends.cudnn.benchmark
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_late_cuda_configuration_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="before CUDA"):
        configure_perceptual_execution()
