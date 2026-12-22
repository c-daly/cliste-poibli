"""Audio candidate invariants protect continuing memory and meaningful comparison."""

from dataclasses import replace
import hashlib
import json
import math

import pytest
import torch

from cliste.codecs.audio import AudioCodec, AudioSpec, AudioStream, acoustic_frames, mel_bank
from cliste.native.audio import AudioMemory
from cliste.core.similarity import cosine
from cliste.core.vsa import coordinate_key
from cliste.codecs.audio_candidates import RobustAudioCodec
from cliste.native.mind import NativeMind
from test_native_audio import sound
from native_fixtures import codec, execution, picture, assert_state  # noqa: F401

# ruff: noqa: F811


@pytest.mark.parametrize("frontend", ["logmel", "relative_logmel", "pcen"])
def test_acoustic_chunks_and_restart(frontend):
    wave = sound(3, 24019)
    expected = AudioStream(frontend=frontend).push(wave)
    stream = AudioStream(frontend=frontend)
    actual = []
    for i in range(0, len(wave), 777):
        actual.append(stream.push(wave[i : i + 777]))
        stream = AudioStream.from_state(stream.state())
    torch.testing.assert_close(torch.cat(actual), expected, atol=3e-6, rtol=3e-6)
    if frontend == "logmel":
        torch.testing.assert_close(expected, acoustic_frames(wave), atol=0, rtol=0)
    state = stream.state()
    state["samples_received"] += 1
    with pytest.raises(ValueError, match="clock"):
        AudioStream.from_state(state)


def test_shared_logmel_calibration_and_legacy_vector_are_unchanged():
    spec = AudioSpec(dim=256)
    calibration = sound(2, 24000)
    query = sound(3)

    # Reference the original schema-1 arithmetic independently of the stream.
    def reference_features(wave):
        windows = wave.unfold(0, spec.frame, spec.hop) * torch.hann_window(spec.frame)
        power = torch.fft.rfft(windows).abs().square()
        return torch.log(power @ mel_bank(spec).T + 1e-6)

    features = reference_features(calibration)
    mean, std = features.mean(0), features.std(0, unbiased=False).clamp_min(0.1)
    z = (features - mean) / std
    pairs = torch.randint(len(z), (2, 4096), generator=torch.Generator().manual_seed(spec.seed + 1))
    length2 = float((z[pairs[0]] - z[pairs[1]]).square().sum(-1).median() / 6)
    generator = torch.Generator().manual_seed(spec.seed)
    projection = torch.randn(spec.mels, spec.dim, generator=generator) / math.sqrt(length2)
    frequency = (torch.rand(1, spec.dim, generator=generator) * 2 - 1) * math.pi / 4
    positions = coordinate_key(torch.arange(spec.frames, dtype=torch.float64)[:, None], frequency)
    phase = ((reference_features(query) - mean) / std) @ projection
    expected = (torch.polar(torch.ones_like(phase), phase) * positions).sum(0)
    expected = expected / expected.abs().square().mean().sqrt().clamp_min(1e-12)

    legacy = AudioCodec.calibrate(calibration, spec)
    robust = RobustAudioCodec.calibrate(calibration, "logmel", "phase", spec)
    for encoder in (legacy, robust):
        assert torch.equal(encoder.mean, mean)
        assert torch.equal(encoder.std, std)
        assert encoder.length2 == length2
        configuration = encoder.configuration()
        expected_identity = hashlib.sha256(
            json.dumps(configuration, sort_keys=True).encode()
        ).hexdigest()
        assert encoder.identity == expected_identity
        restored = AudioCodec.from_configuration(configuration)
        assert restored.identity == expected_identity
        assert torch.equal(restored.encode(query), encoder.encode(query))
    assert legacy.configuration()["schema"] == 1 and robust.configuration()["schema"] == 2
    assert torch.equal(acoustic_frames(query), reference_features(query))
    assert torch.equal(legacy.encode(query), expected)


@pytest.mark.parametrize("mapping", ["phase", "linear"])
def test_gain_stable_content_keeps_recoverable_level(mapping):
    calibration = torch.cat([sound(i) for i in range(1, 6)])
    encoder = RobustAudioCodec.calibrate(
        calibration, "relative_logmel", mapping, AudioSpec(dim=4096)
    )
    wave = sound(9, 24000)
    original, quiet = encoder.encode(wave), encoder.encode(wave * 0.25)
    batch = encoder.encode_features(
        torch.stack([encoder.event_features(wave), encoder.event_features(wave * 0.25)]),
        torch.stack([encoder.level(wave), encoder.level(wave * 0.25)]),
    )
    torch.testing.assert_close(batch, torch.stack([original, quiet]), atol=3e-6, rtol=3e-6)
    n = encoder.level_dimensions
    assert float(cosine(original[None, :-n], quiet[None, :-n])[0, 0]) > 0.999
    assert abs(float(encoder.decode_level(original)[0]) - float(encoder.level(wave))) <= 0.25
    assert abs(float(encoder.decode_level(quiet)[0]) - float(encoder.level(wave * 0.25))) <= 0.25
    loaded = AudioCodec.from_configuration(encoder.configuration())
    assert loaded.identity == encoder.identity
    torch.testing.assert_close(loaded.encode(wave), original, atol=0, rtol=0)
    assert (
        encoder.identity
        != RobustAudioCodec.from_configuration(
            dict(encoder.configuration(), mapping="linear" if mapping == "phase" else "phase")
        ).identity
    )


def test_batched_context_recall_matches_scalar_and_legacy(codec):
    mind = NativeMind(codec, max_patterns=8)
    for i in range(4):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    calibration = torch.cat([sound(i) for i in range(1, 6)])
    for encoder in (
        AudioCodec.calibrate(calibration, AudioSpec(dim=2048)),
        RobustAudioCodec.calibrate(calibration, "relative_logmel", "linear", AudioSpec(dim=2048)),
    ):
        memory = AudioMemory(encoder)
        vectors = torch.stack([encoder.encode(sound(i + 10)) for i in range(4)])
        for i in (2, 0, 3, 1):
            memory.append(vectors[i], mind.contexts[i])
        queries = torch.cat((vectors, vectors * 0.8, torch.randn(2, 2048, dtype=torch.complex64)))
        batch = memory.query_many(queries, mind.contexts, batch_size=3)
        for q, b in zip(queries, batch):
            scalar = memory.query(q, mind.contexts)
            for k in ("status", "episode", "candidate", "audio_row"):
                assert b[k] == scalar[k]
            for k in ("score", "margin", "context_score", "context_margin"):
                assert b[k] == pytest.approx(scalar[k], abs=1e-6)


def test_versioned_native_audio_restart_preserves_visual_state(codec):
    mind = NativeMind(codec, max_patterns=8)
    for i in range(3):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    original = mind.state()
    encoder = RobustAudioCodec.calibrate(
        torch.cat([sound(i) for i in range(1, 6)]), "pcen", "linear", replace(AudioSpec(), dim=4096)
    )
    mind.enable_audio(encoder.configuration())
    for i in (2, 0, 1):
        mind.remember_audio(sound(i + 10, 24000), i)
    loaded = NativeMind.from_state(codec, mind.state())
    assert loaded.audio.codec.identity == encoder.identity
    for i in range(3):
        assert loaded.recall_audio(sound(i + 10, 24000))["episode"] == i
    assert_state(original["memory"], loaded.state()["base"]["memory"])
