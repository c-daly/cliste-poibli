"""Acoustic continuity and actual native-memory access, with small numerical codecs."""

from copy import deepcopy
import wave

import pytest
import torch

from cliste.codecs.audio import AudioCodec, AudioSpec, AudioStream, acoustic_frames
from cliste.native.audio import AudioMemory
from cliste.native.mind import NativeMind
from native_fixtures import codec, execution, picture, assert_state  # noqa: F401

# Imported fixtures are intentionally used by name.
# ruff: noqa: F811


def sound(seed, length=8000):
    g = torch.Generator().manual_seed(seed)
    wave = torch.randn(length, generator=g) * 0.03
    t = torch.arange(length) / 16000
    return wave + 0.2 * torch.sin(2 * torch.pi * (170 + seed * 90) * t)


def audio_codec():
    return AudioCodec.calibrate(torch.cat([sound(i) for i in range(1, 6)]), AudioSpec(dim=2048))


def test_stream_chunk_boundaries_and_context_do_not_recalibrate():
    wave = sound(20, 19003)
    expected = acoustic_frames(wave)
    for size in (1, 159, 400, 1777, 19003):
        stream = AudioStream()
        actual = torch.cat([stream.push(wave[i : i + size]) for i in range(0, len(wave), size)])
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        assert len(stream.pending) < stream.spec.frame
    encoder = audio_codec()
    before = encoder.configuration()
    query = sound(10)
    prefix = sound(21, 2560)
    frames = acoustic_frames(torch.cat((prefix, query)))
    torch.testing.assert_close(encoder.encode(query), encoder.encode_features(frames[16:64]))
    assert encoder.configuration() == before


def test_audio_rows_connect_by_context_and_survive_native_restart(codec):
    mind = NativeMind(codec, max_patterns=8)
    for i in range(3):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    original = mind.state()
    encoder = audio_codec()
    mind.enable_audio(encoder.configuration())
    # Deliberately choose a different insertion order from visual storage.
    for episode in (2, 0, 1):
        mind.remember_audio(sound(episode + 10), episode)
    original_audio = mind.audio.rows.clone()
    restarted = NativeMind.from_state(codec, mind.state())
    for episode in range(3):
        result = restarted.recall_audio(sound(episode + 10), install=True)
        assert result["status"] == "accepted", result
        assert result["episode"] == episode
        assert restarted.working.episode == episode
        expected = mind.memory.dense_percept(mind.memory.episodes[episode])
        assert_state(restarted.working.content.state(), expected.state())
    assert_state(original["memory"], restarted.state()["base"]["memory"])
    torch.testing.assert_close(original_audio, restarted.audio.rows, rtol=0, atol=0)
    restarted.audio.rows = restarted.audio.rows.flip(0)
    assert restarted.recall_audio(sound(10))["episode"] == 0


def test_changed_pairing_changes_response_and_duplicate_sound_is_ambiguous(codec):
    mind = NativeMind(codec, max_patterns=8)
    for i in range(3):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    mind.enable_audio(audio_codec().configuration())
    mind.remember_audio(sound(10), 2)
    assert mind.recall_audio(sound(10))["episode"] == 2
    mind.remember_audio(sound(10), 0)
    assert mind.recall_audio(sound(10))["status"] == "ambiguous"
    before = mind.state()
    with pytest.raises(ValueError):
        mind.remember_audio(sound(11, 8001), 0)
    assert_state(before, mind.state())


def test_silence_is_content_and_bad_calibration_or_state_is_rejected():
    encoder = audio_codec()
    assert torch.isfinite(encoder.encode(torch.zeros(8000))).all()
    with pytest.raises(ValueError, match="variation"):
        AudioCodec.calibrate(torch.zeros(32000))
    memory = AudioMemory(encoder)
    state = memory.state()
    state["identity"] = "0" * 64
    with pytest.raises(ValueError, match="identity"):
        AudioMemory.from_state(state)
    with pytest.raises(ValueError):
        encoder.encode(torch.full((8000,), float("nan")))


def test_disabled_audio_preserves_legacy_state_and_encoder_cannot_change(codec):
    mind = NativeMind(codec, max_patterns=8)
    original = mind.state()
    assert original["schema"] == 2
    assert_state(original, NativeMind.from_state(codec, original).state())
    with pytest.raises(ValueError, match="not enabled"):
        mind.recall_audio(sound(1))
    mind.enable_audio(audio_codec().configuration())
    with pytest.raises(ValueError, match="already enabled"):
        mind.enable_audio(audio_codec().configuration())
    state = deepcopy(mind.state())
    state["base"] = deepcopy(state)
    with pytest.raises(ValueError, match="base"):
        NativeMind.from_state(codec, state)


def test_audio_native_home_save_reload_and_cli(codec, tmp_path, capsys):
    from cliste.native import persistence, cli

    home = tmp_path / "audio-home"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.enable_recurrence()
    for i in range(2):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    mind.enable_audio(audio_codec().configuration())
    mind.remember_audio(sound(10), 1)
    persistence.save(home, mind, intake=None)
    loaded, _, _ = persistence.load(home)
    assert loaded.recurrence is not None and loaded.audio is not None
    assert loaded.recall_audio(sound(10))["episode"] == 1
    wav = tmp_path / "query.wav"
    with wave.open(str(wav), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes((sound(10).clamp(-1, 1).numpy() * 32767).round().astype("<i2").tobytes())
    output = tmp_path / "readback.png"
    result = cli.main(["--home", str(home), "query-audio", str(wav), "--render", str(output)])
    assert result["episode"] == 1 and output.is_file()
    result = cli.main(["--home", str(home), "status"])
    assert result["audio"]["records"] == 1
