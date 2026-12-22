import hashlib

import pytest
import torch
import torch.nn.functional as F

from cliste.codecs.perception import PatchSumVision
from cliste.codecs.perception_training import EncoderRefinement
from perception_reference import write_checkpoint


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
    return torch.rand((count, 3, 64, 64), generator=torch.Generator().manual_seed(83))


def test_exact_production_forward_and_precision_with_live_gradients(vision):
    training = EncoderRefinement.from_vision(vision)
    images = pictures()
    expected = vision.paint_raw(vision.encode_raw(images))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = training.reconstruct(images)
    assert actual.requires_grad
    assert torch.equal(actual, expected)
    report = training.integrity()
    assert report["valid"]
    assert report["state_count"] == 42
    assert report["trainable_count"] == 14
    assert report["fixed_count"] == 28
    assert report["changed_fixed"] == report["changed_trainable"] == []


def test_gradients_cross_frozen_decoder_and_updates_change_only_encoder(vision):
    before = vision.state_dict()
    images = pictures()
    original_render = vision.paint_raw(vision.encode_raw(images))
    training = EncoderRefinement.from_vision(vision)
    optimizer = torch.optim.AdamW(training.parameters(), lr=1e-3, weight_decay=0)
    F.mse_loss(training.reconstruct(images), images).backward()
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
    assert all(torch.equal(value, vision.state_dict()[name]) for name, value in before.items())
    assert torch.equal(original_render, vision.paint_raw(vision.encode_raw(images)))
    assert not torch.equal(original_render, training.reconstruct(images))
    exported = training.state_dict()
    exported["places"].zero_()
    assert training.integrity()["valid"]


def test_weighted_uneven_microbatches_match_whole_batch_gradients_and_update(vision):
    whole, accumulated = [EncoderRefinement.from_vision(vision) for _ in range(2)]
    images = pictures()
    F.mse_loss(whole.reconstruct(images), images).backward()
    for batch in (images[:1], images[1:]):
        (F.mse_loss(accumulated.reconstruct(batch), batch) * (len(batch) / len(images))).backward()
    for (_, first), (_, second) in zip(whole.named_parameters(), accumulated.named_parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=2e-4, atol=2e-9)
    for model in (whole, accumulated):
        torch.optim.SGD(model.parameters(), lr=0.1).step()
    for name, value in whole.state_dict().items():
        torch.testing.assert_close(value, accumulated.state_dict()[name], rtol=1e-6, atol=1e-8)
    assert whole.integrity()["valid"] and accumulated.integrity()["valid"]


def test_zero_rate_control_preserves_all_tensors_and_reconstructions(vision):
    training = EncoderRefinement.from_vision(vision)
    images = pictures()
    before = training.reconstruct(images).detach()
    optimizer = torch.optim.AdamW(training.parameters(), lr=0, weight_decay=0)
    F.mse_loss(training.reconstruct(images), images).backward()
    optimizer.step()
    assert training.integrity()["changed_trainable"] == []
    assert training.integrity()["valid"]
    assert torch.equal(before, training.reconstruct(images))


def test_export_reloads_through_frozen_production_interface(vision, tmp_path):
    training = EncoderRefinement.from_vision(vision)
    images = pictures()
    optimizer = torch.optim.AdamW(training.parameters(), lr=1e-3, weight_decay=0)
    F.mse_loss(training.reconstruct(images), images).backward()
    optimizer.step()
    path = tmp_path / "candidate.pt"
    digest = training.save(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    restored = PatchSumVision.load(path, expected_sha256=digest)
    actual = restored.paint_raw(restored.encode_raw(images))
    assert torch.equal(actual, training.reconstruct(images))
    assert all(
        torch.equal(value, restored.state_dict()[name])
        for name, value in training.state_dict().items()
    )
    assert not list(tmp_path.glob(".candidate.pt-*"))


@pytest.mark.parametrize("kind", ["decoder", "buffer", "place", "mode", "gradient", "nonfinite"])
def test_integrity_exposes_violations_and_refuses_export(vision, tmp_path, kind):
    training = EncoderRefinement.from_vision(vision)
    with torch.no_grad():
        if kind == "decoder":
            training._net.lift.weight.add_(0.01)
        elif kind == "buffer":
            training._net.trunk[0][1].running_mean.add_(1)
        elif kind == "place":
            training._net.places.add_(0.01)
        elif kind == "mode":
            training._net.trunk[0][1].train()
        elif kind == "gradient":
            training._net.lift.weight.requires_grad_(True)
        else:
            training._net.local.bias[0] = float("nan")
    assert not training.integrity()["valid"]
    with pytest.raises(RuntimeError, match="violates encoder-only"):
        training.save(tmp_path / "invalid.pt")
    assert not (tmp_path / "invalid.pt").exists()
    if kind == "mode":
        with pytest.raises(RuntimeError, match="evaluation mode"):
            training.reconstruct(pictures(1))


@pytest.mark.parametrize("count", [0, 5])
def test_microbatch_ceiling_rejects_empty_or_unbounded_graph(vision, count):
    training = EncoderRefinement.from_vision(vision)
    with pytest.raises(ValueError, match="microbatch"):
        training.reconstruct(pictures(count))


@pytest.mark.parametrize("kind", ["shape", "dtype", "range", "nonfinite"])
def test_invalid_images_fail_before_training(vision, kind):
    training = EncoderRefinement.from_vision(vision)
    images = pictures(1)
    if kind == "shape":
        images = images[:, :, :32]
    elif kind == "dtype":
        images = images.double()
    elif kind == "range":
        images[0, 0, 0, 0] = 1.01
    else:
        images[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        training.reconstruct(images)
    assert training.integrity()["valid"]
