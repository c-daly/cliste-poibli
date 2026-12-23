"""Calibrated VSA encoding of sound events, independent of recording or retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np
import torch

from cliste.core.givens import Givens
from cliste.core.vsa import bind, bundle, coordinate_key


@dataclass(frozen=True)
class AudioSpec:
    dim: int = Givens.dim
    seed: int = 2401
    sample_rate: int = 16000
    frame: int = 400
    hop: int = 160
    mels: int = 40
    samples: int = 8000
    # Historical calibrated configuration fields remain part of encoder identity.
    # Common Memory admission has no acoustic record cap, and direct acoustic
    # retrieval uses the score and margin thresholds over actual raw members.
    max_records: int = 128
    score_threshold: float = 0.35
    margin_threshold: float = 0.03
    context_threshold: float = 0.70
    context_margin: float = 0.02

    def __post_init__(self):
        for name in (
            "dim",
            "seed",
            "sample_rate",
            "frame",
            "hop",
            "mels",
            "samples",
            "max_records",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("audio integer settings must be positive")
        if not 64 <= self.dim <= 65536 or self.max_records > 4096:
            raise ValueError("audio dimensions or record capacity exceed supported bounds")
        if (self.sample_rate, self.frame, self.hop, self.mels, self.samples) != (
            16000,
            400,
            160,
            40,
            8000,
        ):
            raise ValueError("unsupported acoustic geometry")
        for name in ("score_threshold", "margin_threshold", "context_threshold", "context_margin"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid audio threshold")

    @property
    def frames(self):
        return 1 + (self.samples - self.frame) // self.hop


def _wave(value):
    value = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if value.ndim != 1 or not torch.isfinite(value).all() or value.numel() > 16000 * 120:
        raise ValueError("expected bounded finite mono audio at 16 kHz")
    if value.numel() and float(value.abs().max()) > 8:
        raise ValueError("audio amplitude exceeds the declared float sensor range")
    return value


def read_wave(path):
    """Bounded explicit input; no automatic resampling or hidden normalization."""
    if Path(path).stat().st_size > 65536:
        raise ValueError("audio query WAV exceeds 64 KiB")
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (
            1,
            2,
            16000,
        ) or stream.getnframes() not in (8000, 24000):
            raise ValueError("expected 0.5 or 1.5 seconds of 16 kHz mono PCM16 WAV")
        return (
            torch.from_numpy(
                np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").copy()
            ).float()
            / 32768
        )


def mel_bank(spec):
    mel = torch.linspace(0, 2595 * math.log10(1 + spec.sample_rate / 1400), spec.mels + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    bins = torch.floor((spec.frame + 1) * hz / spec.sample_rate)
    frequencies = torch.arange(spec.frame // 2 + 1)[None]
    lower = (frequencies - bins[:-2, None]) / (bins[1:-1] - bins[:-2]).clamp_min(1)[:, None]
    upper = (bins[2:, None] - frequencies) / (bins[2:] - bins[1:-1]).clamp_min(1)[:, None]
    return torch.minimum(lower, upper).clamp_min(0)


FRONTENDS = ("logmel", "relative_logmel", "pcen")


def mel_power(samples: torch.Tensor, spec: AudioSpec) -> torch.Tensor:
    """Mel energy from complete frames, without a fitted front end."""
    if len(samples) < spec.frame:
        return torch.empty((0, spec.mels))
    windows = samples.unfold(0, spec.frame, spec.hop) * torch.hann_window(spec.frame)
    return torch.fft.rfft(windows).abs().square() @ mel_bank(spec).T


class AudioStream:
    """One causal sample clock and restartable filter state for all front ends.

    The frame loop is the actual IIR dependency, shared by batch and streaming
    processing. Frequency bins are tensor operations. No whole-clip refitting.
    PCEN constants follow the illustrative setting in Wang et al., ICASSP 2017.
    """

    def __init__(self, spec: AudioSpec | None = None, *, frontend: str = "logmel") -> None:
        if frontend not in FRONTENDS:
            raise ValueError("unknown acoustic front end")
        self.frontend = frontend
        self.spec = spec or AudioSpec()
        self.pending = torch.empty(0)
        self.smooth: torch.Tensor | None = None
        self.samples_received = 0
        self.frames_emitted = 0

    def push(self, samples) -> torch.Tensor:
        samples = _wave(samples)
        joined = torch.cat((self.pending, samples))
        energy = mel_power(joined, self.spec)
        self.pending = joined[len(energy) * self.spec.hop :].clone()
        self.samples_received += len(samples)
        self.frames_emitted += len(energy)
        if self.frontend == "logmel":
            return torch.log(energy + 1e-6)
        if self.frontend == "relative_logmel":
            # A spectral shape channel. Overall level is encoded separately.
            return torch.log1p(10 * energy / energy.mean(-1, keepdim=True).clamp_min(1e-8))
        if not len(energy):
            return energy
        smoothed = torch.empty_like(energy)
        for i, frame in enumerate(energy):
            if self.smooth is None:
                self.smooth = frame.clone()
            else:
                self.smooth = self.smooth * 0.975 + frame * 0.025
            smoothed[i] = self.smooth
        return (energy / (1e-6 + smoothed).pow(0.98) + 2).sqrt() - 2**0.5

    def state(self) -> dict:
        return dict(
            schema=1,
            frontend=self.frontend,
            spec=asdict(self.spec),
            pending=self.pending.clone(),
            smooth=None if self.smooth is None else self.smooth.clone(),
            samples_received=self.samples_received,
            frames_emitted=self.frames_emitted,
        )

    @classmethod
    def from_state(cls, state) -> AudioStream:
        if (
            not isinstance(state, dict)
            or set(state)
            != {
                "schema",
                "frontend",
                "spec",
                "pending",
                "smooth",
                "samples_received",
                "frames_emitted",
            }
            or state["schema"] != 1
        ):
            raise ValueError("invalid acoustic stream state")
        stream = cls(AudioSpec(**state["spec"]), frontend=state["frontend"])
        pending = _wave(state["pending"])
        received, emitted = state["samples_received"], state["frames_emitted"]
        if (
            len(pending) >= stream.spec.frame
            or type(received) is not int
            or received < 0
            or type(emitted) is not int
            or emitted < 0
            or received != emitted * stream.spec.hop + len(pending)
        ):
            raise ValueError("inconsistent acoustic sample clock")
        smooth = state["smooth"]
        if smooth is not None and (
            not isinstance(smooth, torch.Tensor)
            or smooth.shape != (stream.spec.mels,)
            or smooth.dtype != torch.float32
            or not torch.isfinite(smooth).all()
            or bool((smooth < 0).any())
            or stream.frontend != "pcen"
        ):
            raise ValueError("invalid PCEN filter state")
        if stream.frontend == "pcen" and (smooth is None) != (emitted == 0):
            raise ValueError("missing PCEN history")
        stream.pending = pending.clone()
        stream.smooth = None if smooth is None else smooth.cpu().clone()
        stream.samples_received, stream.frames_emitted = received, emitted
        return stream


def acoustic_frames(wave, spec=None):
    """Read complete log-Mel frames through the common causal stream."""
    return AudioStream(spec).push(wave)


def _rms_unit(vector):
    return vector / vector.abs().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)


class _CalibratedAudioCodec:
    """The fixed calibration and content mapping shared by acoustic codecs."""

    def __init__(self, spec, mean, std, length2, device="cpu"):
        self.spec = spec
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).cpu().clone()
        self.std = torch.as_tensor(std, dtype=torch.float32).cpu().clone()
        self.length2 = float(length2)
        if (
            self.mean.shape != (spec.mels,)
            or self.std.shape != self.mean.shape
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or bool((self.std < 0.1).any())
            or not math.isfinite(self.length2)
            or self.length2 <= 0
        ):
            raise ValueError("invalid fixed audio calibration")

    @staticmethod
    def _fit_calibration(
        features: torch.Tensor, spec: AudioSpec
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        if len(features) < 100:
            raise ValueError("calibration requires at least 100 complete acoustic frames")
        mean, std = features.mean(0), features.std(0, unbiased=False).clamp_min(0.1)
        z = (features - mean) / std
        pairs = torch.randint(
            len(z), (2, 4096), generator=torch.Generator().manual_seed(spec.seed + 1)
        )
        length2 = float((z[pairs[0]] - z[pairs[1]]).square().sum(-1).median() / 6)
        if length2 <= 1e-6:
            raise ValueError("calibration has insufficient acoustic variation")
        return mean, std, length2

    def _content_basis(self, width: int, mapping: str) -> torch.Generator:
        g = torch.Generator().manual_seed(self.spec.seed)
        mels = self.spec.mels
        real = torch.randn(mels, width, generator=g)
        if mapping == "phase":
            projection = real / math.sqrt(self.length2)
        else:
            projection = torch.complex(real, torch.randn(mels, width, generator=g)) / math.sqrt(
                2 * mels
            )
        self.projection = projection.to(self.device)
        frequency = ((torch.rand(1, width, generator=g) * 2 - 1) * math.pi / 4).to(self.device)
        self.positions = coordinate_key(
            torch.arange(self.spec.frames, device=self.device, dtype=torch.float64)[:, None],
            frequency,
        )
        return g

    def standardize(self, features: torch.Tensor) -> torch.Tensor:
        return (features.to(self.device) - self.mean.to(self.device)) / self.std.to(self.device)

    def _encode_content(self, features: torch.Tensor, mapping: str) -> torch.Tensor:
        if (
            features.shape[-2:] != (self.spec.frames, self.spec.mels)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("audio event has incompatible acoustic frame geometry")
        z = self.standardize(features)
        if mapping == "phase":
            phase = z @ self.projection
            frames = torch.polar(torch.ones_like(phase), phase)
        else:
            frames = z.to(torch.complex64) @ self.projection
        return _rms_unit(bundle(bind(frames, self.positions)))


class AudioCodec(_CalibratedAudioCodec):
    def __init__(self, spec, mean, std, length2, device="cpu"):
        super().__init__(spec, mean, std, length2, device)
        self._content_basis(spec.dim, "phase")
        self.identity = hashlib.sha256(
            json.dumps(self.configuration(), sort_keys=True).encode()
        ).hexdigest()

    @classmethod
    def calibrate(cls, wave, spec=None, device="cpu"):
        spec = spec or AudioSpec()
        mean, std, length2 = cls._fit_calibration(acoustic_frames(wave, spec), spec)
        return cls(spec, mean, std, length2, device)

    def configuration(self):
        return dict(
            schema=1,
            spec=asdict(self.spec),
            mean=self.mean.tolist(),
            std=self.std.tolist(),
            length2=self.length2,
        )

    @classmethod
    def from_configuration(cls, config, device="cpu"):
        if isinstance(config, dict) and config.get("schema") == 2:
            from cliste.codecs.audio_candidates import RobustAudioCodec

            return RobustAudioCodec.from_configuration(config, device)
        if (
            not isinstance(config, dict)
            or set(config) != {"schema", "spec", "mean", "std", "length2"}
            or config["schema"] != 1
        ):
            raise ValueError("unsupported audio encoder configuration")
        return cls(
            AudioSpec(**config["spec"]), config["mean"], config["std"], config["length2"], device
        )

    @torch.no_grad()
    def encode_features(self, features):
        return self._encode_content(features, "phase").cpu()

    def encode(self, samples):
        wave = _wave(samples)
        if len(wave) != self.spec.samples:
            raise ValueError("this encoder requires exactly 8000 samples (0.5 s)")
        return self.encode_features(acoustic_frames(wave, self.spec))
