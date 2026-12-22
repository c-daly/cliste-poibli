import hashlib
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from cliste.codecs.perception import PatchSumVision
from cliste.codecs.perception_training import DecoderRefinement
from perception_reference import paint, write_checkpoint


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def vision(tmp_path):
    path = tmp_path / "source.pt"
    digest = write_checkpoint(path)
    return PatchSumVision.load(path, expected_sha256=digest)


def pictures(count=4):
    return torch.rand((count, 3, 64, 64), generator=torch.Generator().manual_seed(97))


def vectors(vision, count=4):
    return vision.encode_raw(pictures(count))


def test_raw_forward_matches_production_and_independent_reference_with_gradients(vision):
    training = DecoderRefinement.from_vision(vision)
    raw = vectors(vision)
    expected = vision.paint_raw(raw)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = training.reconstruct(raw)
    assert actual.dtype == torch.float32
    assert actual.requires_grad
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual, paint(raw, vision.state_dict()), rtol=0, atol=1e-7)
    report = training.integrity()
    assert report["valid"]
    assert report["state_count"] == 42
    assert report["trainable_count"] == 12
    assert report["fixed_count"] == 30
    assert report["changed_trainable"] == report["changed_fixed"] == []
    assert "places" in report["fixed_names"]
    assert all(name.startswith(("lift.", "ups.")) for name in training.trainable_names)
    assert all(
        name in training.fixed_names
        for name in training.state_dict()
        if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
    )


def test_gradient_updates_only_decoder_and_preserves_encoder_vectors_and_source(vision):
    images = pictures()
    raw = vision.encode_raw(images)
    source_state = vision.state_dict()
    source_render = vision.paint_raw(raw)
    training = DecoderRefinement.from_vision(vision)
    attached_raw = raw.clone().requires_grad_(True)
    optimizer = torch.optim.AdamW(training.parameters(), lr=1e-3, weight_decay=0)
    F.mse_loss(training.reconstruct(attached_raw), images).backward()
    assert attached_raw.grad is None
    for name, parameter in training._net.named_parameters():
        if name in training.trainable_names:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0
        else:
            assert not parameter.requires_grad
            assert parameter.grad is None
    optimizer.step()
    report = training.integrity()
    assert report["valid"] and report["changed_fixed"] == []
    assert set(report["changed_trainable"]) == set(training.trainable_names)
    with torch.no_grad():
        assert torch.equal(raw, training._net.encode_raw(images))
    assert all(
        torch.equal(value, vision.state_dict()[name]) for name, value in source_state.items()
    )
    assert torch.equal(source_render, vision.paint_raw(raw))
    assert not torch.equal(source_render, training.reconstruct(raw))
    copied_state = training.state_dict()
    copied_state["places"].zero_()
    assert training.integrity()["valid"]


def test_decoder_reads_supplied_vectors_and_handles_exact_zero(vision):
    training = DecoderRefinement.from_vision(vision)
    raw = torch.randn(
        (4, vision.dim), dtype=torch.complex128, generator=torch.Generator().manual_seed(6)
    )
    before = raw.clone()
    actual = training.reconstruct(raw)
    cyclic = training.reconstruct(raw.roll(1, 0))
    zero = training.reconstruct(torch.zeros_like(raw))
    assert torch.equal(before, raw)
    assert torch.isfinite(zero).all()
    assert torch.equal(zero, vision.paint_raw(torch.zeros_like(raw)))
    assert not torch.equal(actual, zero)
    assert not torch.equal(actual, cyclic)
    torch.testing.assert_close(cyclic, actual.roll(1, 0), rtol=0, atol=1e-7)


def test_weighted_microbatches_match_whole_batch_gradients_and_update(vision):
    whole, accumulated = [DecoderRefinement.from_vision(vision) for _ in range(2)]
    images = pictures()
    raw = vision.encode_raw(images)
    F.mse_loss(whole.reconstruct(raw), images).backward()
    for first, last in ((0, 1), (1, 4)):
        loss = F.mse_loss(accumulated.reconstruct(raw[first:last]), images[first:last])
        (loss * ((last - first) / len(raw))).backward()
    for (_, one), (_, two) in zip(whole.named_parameters(), accumulated.named_parameters()):
        torch.testing.assert_close(one.grad, two.grad, rtol=2e-4, atol=2e-9)
    for model in (whole, accumulated):
        torch.optim.SGD(model.parameters(), lr=0.1).step()
    for name, value in whole.state_dict().items():
        torch.testing.assert_close(value, accumulated.state_dict()[name], rtol=1e-6, atol=1e-8)
    assert whole.integrity()["valid"] and accumulated.integrity()["valid"]


def test_five_zero_rate_updates_preserve_every_state_tensor_and_pixel(vision):
    training = DecoderRefinement.from_vision(vision)
    images = pictures()
    raw = vision.encode_raw(images)
    before = training.reconstruct(raw).detach()
    optimizer = torch.optim.AdamW(training.parameters(), lr=0, weight_decay=0)
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(training.reconstruct(raw), images).backward()
        optimizer.step()
    report = training.integrity()
    assert report["valid"]
    assert report["changed_trainable"] == report["changed_fixed"] == []
    assert torch.equal(before, training.reconstruct(raw))


def test_export_reloads_as_production_decoder_without_changing_encoder(vision, tmp_path):
    training = DecoderRefinement.from_vision(vision)
    images = pictures()
    raw = vision.encode_raw(images)
    optimizer = torch.optim.AdamW(training.parameters(), lr=1e-3, weight_decay=0)
    F.mse_loss(training.reconstruct(raw), images).backward()
    optimizer.step()
    path = tmp_path / "candidate.pt"
    digest = training.save(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    restored = PatchSumVision.load(path, expected_sha256=digest)
    assert torch.equal(restored.encode_raw(images), raw)
    assert torch.equal(restored.paint_raw(raw), training.reconstruct(raw))
    assert all(
        torch.equal(value, restored.state_dict()[name])
        for name, value in training.state_dict().items()
    )
    assert not list(tmp_path.glob(".candidate.pt-*"))


@pytest.mark.parametrize(
    "kind",
    ["encoder", "place", "encoder_buffer", "decoder_buffer", "mode", "gradient", "nonfinite"],
)
def test_integrity_exposes_boundary_violations_and_refuses_export(vision, tmp_path, kind):
    training = DecoderRefinement.from_vision(vision)
    with torch.no_grad():
        if kind == "encoder":
            training._net.local.weight.add_(0.01)
        elif kind == "place":
            training._net.places.add_(0.01)
        elif kind == "encoder_buffer":
            training._net.trunk[0][1].running_mean.add_(1)
        elif kind == "decoder_buffer":
            training._net.ups[0][1].running_mean.add_(1)
        elif kind == "mode":
            training._net.ups[0][1].train()
        elif kind == "gradient":
            training._net.places.requires_grad_(True)
            assert "places" not in dict(training.named_parameters())
        else:
            training._net.lift.bias[0] = float("nan")
    assert not training.integrity()["valid"]
    with pytest.raises(RuntimeError, match="violates decoder-only"):
        training.save(tmp_path / "invalid.pt")
    assert not (tmp_path / "invalid.pt").exists()
    if kind == "mode":
        with pytest.raises(RuntimeError, match="evaluation mode"):
            training.reconstruct(vectors(vision, 1))


@pytest.mark.parametrize("count", [0, 5])
def test_microbatch_bound_rejects_empty_or_oversized_graph(vision, count):
    training = DecoderRefinement.from_vision(vision)
    raw = torch.zeros((count, vision.dim), dtype=torch.complex128)
    with pytest.raises(ValueError, match="microbatch"):
        training.reconstruct(raw)


@pytest.mark.parametrize("kind", ["shape", "dtype", "real", "nan", "infinity", "cast_overflow"])
def test_invalid_vector_or_precision_conversion_fails_before_training(vision, kind):
    training = DecoderRefinement.from_vision(vision)
    raw = vectors(vision, 1)
    if kind == "shape":
        raw = raw[:, :-1]
    elif kind == "dtype":
        raw = raw.to(torch.complex64)
    elif kind == "real":
        raw = raw.real
    else:
        raw[0, 0] = {"nan": float("nan"), "infinity": float("inf"), "cast_overflow": 1e300}[kind]
    with pytest.raises(ValueError):
        training.reconstruct(raw)
    assert training.integrity()["valid"]


def test_cuda_synthetic_decoder_training_matches_production_and_preserves_vectors(vision, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution")
    # Isolate deterministic CUDA setup from the rest of the repository's tests.
    code = """
from pathlib import Path
import sys
import torch
from cliste.codecs.perception import PatchSumVision, configure_perceptual_execution
from cliste.codecs.perception_training import DecoderRefinement
configure_perceptual_execution()
torch.set_num_threads(2)
source, digest, output = sys.argv[1:]
vision = PatchSumVision.load(source, expected_sha256=digest, device="cuda")
images = torch.rand((4, 3, 64, 64), generator=torch.Generator().manual_seed(83)).cuda()
raw = vision.encode_raw(images)
cached = raw.cpu()
training = DecoderRefinement.from_vision(vision)
with torch.autocast(device_type="cuda", dtype=torch.float16):
    actual = training.reconstruct(cached)
assert torch.equal(actual, vision.paint_raw(raw))
optimizer = torch.optim.AdamW(training.parameters(), lr=1e-3, weight_decay=0)
(actual - images).square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in training.parameters())
optimizer.step()
report = training.integrity()
assert report["valid"] and report["fixed_count"] == 30 and len(report["changed_trainable"]) == 12
candidate = Path(output)
new_digest = training.save(candidate)
loaded = PatchSumVision.load(candidate, expected_sha256=new_digest, device="cuda")
assert torch.equal(loaded.encode_raw(images), raw)
assert torch.equal(loaded.paint_raw(raw), training.reconstruct(cached))
print("Synthetic CUDA decoder parity, all gradients, frozen state and reload passed")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tmp_path / "source.pt"),
            vision.checkpoint_sha256,
            str(tmp_path / "cuda-candidate.pt"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
