"""Versioned acoustic/VSA candidates; the existing native memory algebra is reused."""

from dataclasses import asdict
import hashlib
import json

import torch

from cliste.core.vsa import coordinate_key
from cliste.core.similarity import cosine
from cliste.codecs.audio import AudioSpec, AudioStream, FRONTENDS, _CalibratedAudioCodec, _wave


class RobustAudioCodec(_CalibratedAudioCodec):
    """Fixed calibration, two content mappings, and a recoverable level block.

    A 1.5-second cue supplies one second of preceding acoustic context and one
    half-second event. A half-second cue is also accepted, with explicit cold
    adaptation. Only event features enter the VSA; PCEN may use the preceding
    context. Parameters never refit to a query or an evaluation recording.
    """

    def __init__(self, spec, frontend, mapping, mean, std, length2, device="cpu"):
        if frontend not in FRONTENDS or mapping not in ("phase", "linear"):
            raise ValueError("unknown acoustic/VSA candidate")
        super().__init__(spec, mean, std, length2, device)
        self.frontend, self.mapping = frontend, mapping
        self.level_dimensions = max(16, spec.dim // 64)
        content_dim = spec.dim - self.level_dimensions
        g = self._content_basis(content_dim, mapping)
        self.level_frequencies = (
            (torch.rand(1, self.level_dimensions, generator=g) * 2 - 1) * 0.5
        ).to(self.device)
        self.identity = hashlib.sha256(
            json.dumps(self.configuration(), sort_keys=True).encode()
        ).hexdigest()

    @classmethod
    def calibrate(cls, wave, frontend, mapping, spec=None, device="cpu"):
        spec = spec or AudioSpec()
        features = AudioStream(spec, frontend=frontend).push(wave)
        mean, std, length2 = cls._fit_calibration(features, spec)
        return cls(spec, frontend, mapping, mean, std, length2, device)

    def configuration(self):
        return dict(
            schema=2,
            spec=asdict(self.spec),
            frontend=self.frontend,
            mapping=self.mapping,
            mean=self.mean.tolist(),
            std=self.std.tolist(),
            length2=self.length2,
        )

    @classmethod
    def from_configuration(cls, config, device="cpu"):
        if (
            not isinstance(config, dict)
            or set(config) != {"schema", "spec", "frontend", "mapping", "mean", "std", "length2"}
            or config["schema"] != 2
        ):
            raise ValueError("unsupported robust audio configuration")
        return cls(
            AudioSpec(**config["spec"]),
            config["frontend"],
            config["mapping"],
            config["mean"],
            config["std"],
            config["length2"],
            device,
        )

    def event_features(self, samples):
        wave = _wave(samples)
        if len(wave) not in (8000, 24000):
            raise ValueError("expected 0.5 s event, optionally preceded by 1 s acoustic context")
        return AudioStream(self.spec, frontend=self.frontend).push(wave)[-self.spec.frames :]

    @staticmethod
    def level(samples):
        return 20 * _wave(samples)[-8000:].square().mean().sqrt().clamp_min(1e-5).log10()

    @torch.no_grad()
    def encode_features(self, features, level_db=-30.0):
        content = self._encode_content(features, self.mapping)
        level = torch.as_tensor(level_db, dtype=torch.float64, device=self.device)
        level = level.expand(content.shape[:-1]).unsqueeze(-1)
        if not torch.isfinite(level).all():
            raise ValueError("nonfinite acoustic level")
        level_vector = coordinate_key(level, self.level_frequencies)
        return torch.cat((content, level_vector), -1).cpu()

    def encode(self, samples):
        return self.encode_features(self.event_features(samples), self.level(samples))

    def decode_level(self, vector):
        values = torch.arange(-100, 18.01, 0.25, dtype=torch.float64, device=self.device)
        keys = coordinate_key(values[:, None], self.level_frequencies).cpu()
        query = vector[..., -self.level_dimensions :].cpu()
        return values.cpu()[cosine(query.reshape(-1, self.level_dimensions), keys).argmax(-1)]
