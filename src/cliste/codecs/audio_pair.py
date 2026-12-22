"""A frozen half-second acoustic encoder with its matched waveform decoder.

The 2026-12-15 inquiry supplied the projection loader, network and refinement.
The caller provides calibration and compatible assets. The one-second channel
projection in channels.py uses different coordinates and cannot be decoded here.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from cliste.codecs.audio import AudioCodec, acoustic_frames
from cliste.codecs._acoustic_inverse import Inverse, StableInverse, StableRenderer


def contents(x: torch.Tensor) -> str:
    return sha256(memoryview(x.detach().contiguous().cpu().numpy()).cast("B")).hexdigest()


def network() -> nn.Module:
    """Predict a local adjustment to the two unbinding estimates, one frame at a time."""
    model = nn.Sequential(
        nn.Conv1d(80, 80, 3, padding=1),
        nn.GELU(),
        nn.Conv1d(80, 80, 3, padding=1),
        nn.GELU(),
        nn.Conv1d(80, 40, 1),
    )
    last = model[-1]
    assert isinstance(last, nn.Conv1d) and last.bias is not None
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return model


def estimate(model: nn.Module, starts: torch.Tensor) -> torch.Tensor:
    return starts[:, :, :40] + model(starts.transpose(1, 2)).transpose(1, 2)


def inputs(inverse: Inverse, events: torch.Tensor) -> torch.Tensor:
    return torch.cat(inverse.starts(events), dim=-1)


def read_fit(path: Path, inverse: Inverse) -> nn.Module:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["encoder"] != contents(inverse.P) or data["basis"] != contents(inverse.c):
        raise ValueError("output model and acoustic projection or basis differ")
    with torch.random.fork_rng(devices=[]):
        model = network()
    model.load_state_dict(data["state"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite audio decoder weights")
    return model.to(inverse.P.device).eval()


def predict(inverse: Inverse, model: nn.Module, z: torch.Tensor) -> torch.Tensor:
    x = estimate(model, inputs(inverse, z))
    quiet = (z - inverse.quiet).abs().amax(-1) < 1e-5
    return torch.where(quiet[:, None, None], inverse.lo, x.clamp(inverse.lo, inverse.hi))


def fit_error(inverse: Inverse, spectra: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    x = inverse.ear.standardize(spectra)
    return (inverse.forward(x) - z).abs().square().mean(-1)


def refine(inverse: Inverse, z: torch.Tensor, first: torch.Tensor, est: torch.Tensor):
    """Select between the previous solution and a refinement using only the same sound vector."""
    before = fit_error(inverse, first, z)
    candidate = first.clone()
    # A small residual or exact silence already satisfies the original inverse.
    active = before > 2e-6
    if active.any():
        attempt = inverse.refine(z[active], est[active], 120)
        candidate[active] = attempt * inverse.std + inverse.mean
    after = fit_error(inverse, candidate, z)
    take = after < before
    return torch.where(take[:, None, None], candidate, first), take, before, after


class AudioPair:
    """Read and write PCM16 events using the calibration and weights of one representation."""

    def __init__(
        self,
        configuration: dict,
        *,
        centers: Path,
        decoder: Path,
        projection: Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if configuration.get("schema") != 1:
            raise ValueError("the decoder requires the original acoustic frame encoder")
        ear = AudioCodec.from_configuration(configuration, device)
        if projection is not None:
            data = torch.load(projection, map_location="cpu", weights_only=True)
            weights = data["projection"]
            if data["original"] != ear.identity or data["projection_sha256"] != contents(weights):
                raise ValueError("incompatible or damaged acoustic projection")
            if (
                weights.shape != ear.projection.shape
                or weights.dtype != ear.projection.dtype
                or not weights.isfinite().all()
            ):
                raise ValueError("bad fitted projection")
            ear.projection = weights.to(device)
        basis = torch.load(centers, map_location="cpu", weights_only=True)
        if (
            not isinstance(basis, torch.Tensor)
            or basis.ndim != 2
            or not len(basis)
            or basis.shape[1] != ear.spec.mels
            or basis.dtype != torch.float32
            or not basis.isfinite().all()
        ):
            raise ValueError("invalid acoustic centers")
        self._inverse = StableInverse(ear, basis)
        self._model = read_fit(decoder, self._inverse)
        self._renderer = StableRenderer(ear)
        self._ear = ear

    @torch.no_grad()
    def encode(self, samples: torch.Tensor) -> torch.Tensor:
        """Encode each row of 8,000 mono PCM16 samples at 16 kHz independently."""
        if (
            samples.ndim != 2
            or not len(samples)
            or samples.shape[1] != self._ear.spec.samples
            or samples.dtype != torch.int16
        ):
            raise ValueError("expected half-second PCM16 events")
        spectra = torch.stack(
            [acoustic_frames(x.float() / 32768, self._ear.spec) for x in samples.cpu()]
        )
        return torch.cat([self._ear.encode_features(block) for block in spectra.split(8)])

    @torch.no_grad()
    def decode(self, events: torch.Tensor) -> torch.Tensor:
        """Reconstruct PCM16 from acoustic vectors alone. Phase and discarded samples are estimates."""
        if (
            events.ndim != 2
            or not len(events)
            or events.shape[1] != self._ear.spec.dim
            or events.dtype != torch.complex64
            or not torch.isfinite(events).all()
        ):
            raise ValueError("expected acoustic event vectors")
        out = []
        for batch in events.split(12):
            z = batch.to(self._ear.device)
            _, initial = self._inverse.recover(z)
            baseline = self._inverse.improve(z, initial)
            estimate = predict(self._inverse, self._model, z)
            features, *_ = refine(self._inverse, z, baseline, estimate)
            if not torch.isfinite(features).all():
                raise FloatingPointError("non-finite recovery")
            pcm, peak = self._renderer.pcm(features)
            if not torch.isfinite(peak).all():
                raise FloatingPointError("non-finite render")
            out.append(pcm.cpu())
        return torch.cat(out)
