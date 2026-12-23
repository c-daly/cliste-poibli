"""Acoustic continuity and actual native-memory access, with small numerical codecs."""

from copy import deepcopy
import wave

import pytest
import torch

from cliste.codecs.audio import AudioCodec, AudioSpec, AudioStream, acoustic_frames
from cliste.core.tensors import byte_equal
from cliste.core.vector_storage import VectorMember
from cliste.life.acoustic_memory import AudioMemory
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from native_fixtures import codec, execution, picture, assert_state  # noqa: F401
from test_native_history_read import codec2048  # noqa: F401

# Imported fixtures are intentionally used by name.
# ruff: noqa: F811


def sound(seed, length=8000):
    g = torch.Generator().manual_seed(seed)
    wave = torch.randn(length, generator=g) * 0.03
    t = torch.arange(length) / 16000
    return wave + 0.2 * torch.sin(2 * torch.pi * (170 + seed * 90) * t)


def audio_codec():
    spec = AudioSpec()
    assert spec.dim == 2048
    return AudioCodec.calibrate(torch.cat([sound(i) for i in range(1, 6)]), spec)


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


def test_audio_whole_references_resolve_identical_clocks_after_restart(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    for i in range(3):
        mind.observe(picture(64, 64, i), ticks=0, acquire=False)
    assert byte_equal(mind.time_at(0), mind.time_at(1))
    assert byte_equal(mind.time_at(1), mind.time_at(2))
    targets = [mind.memory.whole_at(i) for i in range(3)]
    encoder = audio_codec()
    mind.perception.enable_audio(encoder.configuration())
    # Deliberately choose a different insertion order from visual storage.
    for row, episode in enumerate((2, 0, 1), start=3):
        receipt = mind.perception.remember_audio(sound(episode + 10), episode)
        assert receipt == dict(status="remembered", audio_row=row, records=row - 2)
    state = mind.state()
    assert set(state["audio"]) == {"schema", "encoder", "identity"}
    assert state["audio"]["schema"] == 2
    restarted = restore_visual_mind(codec, state)
    assert restarted.size == 6
    assert len(restarted.perception.audio) == 3
    assert_state(mind.memory.state(), restarted.memory.state())
    for episode in range(3):
        result = restarted.perception.recall_audio(sound(episode + 10), install=True)
        assert result["status"] == "accepted", result
        assert result["episode"] == episode
        assert restarted.working.episode == episode
        expected = mind.perception.history.dense_percept(mind.perception.history.episodes[episode])
        assert_state(restarted.working.content.state(), expected.state())
        row = result["audio_row"]
        member, target = restarted.memory.members(restarted.memory.whole_at(row))
        assert byte_equal(target, targets[episode])
        raw = encoder.encode(sound(episode + 10))
        assert byte_equal(member.decoded(), raw)
        values = restarted.perception.audio.sounds_at(episode)
        assert len(values) == 1 and byte_equal(values[0], raw)
        values[0].zero_()
        assert byte_equal(restarted.perception.audio.sounds_at(row)[0], raw)

    # Reorder observations and preserve the explicit target attached to each member.
    reordered = create_visual_mind(codec, max_patterns=8)
    for i in range(3):
        reordered.observe(picture(64, 64, i), ticks=0, acquire=False)
    reordered.perception.enable_audio(encoder.configuration())
    for episode in (1, 0, 2):
        reordered.perception.remember_audio(sound(episode + 10), episode)
    for episode in range(3):
        assert reordered.perception.recall_audio(sound(episode + 10))["episode"] == episode


def test_changed_pairing_changes_response_and_duplicate_sound_is_ambiguous(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    for i in range(3):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    mind.perception.enable_audio(audio_codec().configuration())
    mind.perception.remember_audio(sound(10), 2)
    assert mind.perception.recall_audio(sound(10))["episode"] == 2
    mind.perception.remember_audio(sound(10), 0)
    assert mind.perception.recall_audio(sound(10))["status"] == "ambiguous"
    before = mind.state()
    with pytest.raises(ValueError):
        mind.perception.remember_audio(sound(11, 8001), 0)
    assert_state(before, mind.state())


def test_paired_audio_reader_uses_actual_visual_ordinals_in_mixed_history(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    first = mind.observe(picture(seed=1), ticks=400, acquire=False)
    unrelated = mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64), ticks=0)
    second = mind.observe(picture(seed=2), ticks=400, acquire=False)
    trailing = mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64) * 1j, ticks=0)
    mind.perception.enable_audio(audio_codec().configuration())
    mind.perception.remember_audio(sound(10), second)
    mind.perception.remember_audio(sound(11), first)
    with pytest.raises(ValueError, match="visual encounter"):
        mind.perception.remember_audio(sound(12), unrelated)
    restored = restore_visual_mind(codec, mind.state())
    for learner in (mind, restored):
        for sample, episode in ((sound(10), second), (sound(11), first)):
            result = learner.perception.recall_audio(sample, install=True)
            assert result["status"] == "accepted" and result["episode"] == episode
            assert result["scores"][unrelated] is None
            assert result["scores"][trailing] is None
            assert result["scores"][episode] is None
            assert result["scores"][result["audio_row"]] > 0.999
            assert learner.working.episode == episode


def test_paired_audio_sequence_replays_actual_visual_path_across_other_encounters(codec):
    from cliste.codecs.audio_candidates import RobustAudioCodec
    from cliste.life.audio_sequence import PRELUDE

    encoder = RobustAudioCodec.calibrate(
        torch.cat([sound(i) for i in range(1, 7)]),
        "relative_logmel",
        "phase",
        AudioSpec(dim=2048),
    )
    mind = create_visual_mind(codec, max_patterns=8)
    mind.perception.enable_audio(encoder.configuration())
    sounds = [sound(20 + i) for i in range(4)]
    episodes = []
    for index, sample in enumerate(sounds):
        mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64), ticks=0)
        episode = mind.observe(picture(seed=index), ticks=50, acquire=False)
        mind.perception.remember_audio(sample, episode)
        episodes.append(episode)
    mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64) * 1j, ticks=0)
    query = torch.cat((torch.zeros(PRELUDE), *sounds))
    restored = restore_visual_mind(codec, mind.state())
    result = restored.perception.recall_audio_sequence(query, install=True)
    assert result["status"] == "accepted", result
    assert result["path"] == episodes and result["episode"] == episodes[-1]
    assert restored.working.episode == episodes[-1]
    assert [update["status"] for update in result["updates"][:3]] == ["uncertain"] * 3
    assert all(update["candidate"] in episodes for update in result["updates"])


def test_silence_is_content_and_bad_calibration_or_state_is_rejected(codec):
    encoder = audio_codec()
    assert torch.isfinite(encoder.encode(torch.zeros(8000))).all()
    with pytest.raises(ValueError, match="variation"):
        AudioCodec.calibrate(torch.zeros(32000))
    mind = create_visual_mind(codec, max_patterns=8)
    memory = AudioMemory(encoder, mind.memory)
    state = memory.state()
    state["identity"] = "0" * 64
    with pytest.raises(ValueError, match="identity"):
        AudioMemory.from_state(state, mind)
    with pytest.raises(ValueError):
        encoder.encode(torch.full((8000,), float("nan")))


def test_standalone_audio_preserves_raw_content_and_shared_working_state(codec2048):
    mind = create_visual_mind(codec2048, max_patterns=8)
    encoder = audio_codec()
    mind.perception.enable_audio(encoder.configuration())
    codec = mind.perception.audio.codec
    samples = sound(16)
    raw = codec.encode(samples)
    receipt = mind.perception.observe_audio(samples, ticks=45)
    assert receipt == dict(status="remembered", episode=0, audio_row=0, records=1)
    (member,) = mind.memory.members(mind.memory.whole_at(0))
    assert byte_equal(member.decoded(), raw)
    assert byte_equal(mind.working.content, raw)
    assert mind.working.episode == 0
    assert mind.now_tick() == 45
    mind.hold()
    second = mind.perception.observe_audio(sound(17), ticks=5)["episode"]
    assert second == 1 and mind.working.episode == 0 and mind.now_tick() == 50
    visual = mind.observe(picture(seed=12), ticks=0, acquire=False)
    assert visual == 2
    mind.perception.remember_audio(sound(19), visual)
    restored = restore_visual_mind(codec2048, mind.state())
    assert restored.working_held and restored.working.episode == 0
    assert restored.size == 4
    assert restored.perception.recall_audio(samples, install=True)["episode"] == 0
    assert byte_equal(restored.working.content, raw)
    assert restored.perception.recall_audio(sound(19), install=True)["episode"] == visual
    assert restored.working.episode == visual
    assert len(restored.perception.audio.sounds_at(visual)) == 1


def test_corrupt_or_foreign_audio_checkpoint_is_refused(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.observe(picture(), acquire=False)
    mind.perception.enable_audio(audio_codec().configuration())
    mind.perception.remember_audio(sound(19), visual)
    clean = mind.state()
    member, target = mind.memory.members(mind.memory.whole_at(1))
    bad = VectorMember(torch.zeros_like(member.decoded()), member.representation, member.producer)
    mind.memory.observe([bad, target], projection=target)
    with pytest.raises(ValueError, match="auditory content norm"):
        mind.perception.audio.sounds_at(visual)
    with pytest.raises(ValueError, match="auditory content norm"):
        mind.state()
    restored = restore_visual_mind(codec, clean)
    second = restore_visual_mind(codec, clean)
    second.perception.audio = restored.perception.audio
    with pytest.raises(ValueError, match="history"):
        second.state()


def test_audio_query_uses_owned_captured_prefix_and_fixed_encoder(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    first, second = mind.observe_batch([picture(seed=1), picture(seed=2)], ticks=0)
    mind.perception.enable_audio(audio_codec().configuration())
    mind.perception.remember_audio(sound(10), first)
    audio = mind.perception.audio
    captured = mind.memory.read_view()
    mind.perception.remember_audio(sound(11), second)
    assert audio.query(audio.encode(sound(10)), view=captured)["episode"] == first
    assert audio.query(audio.encode(sound(11)), view=captured)["episode"] is None
    assert audio.query(audio.encode(sound(11)))["episode"] == second
    foreign = restore_visual_mind(codec, mind.state())
    with pytest.raises(ValueError, match="different learner history"):
        audio.records(foreign.memory.read_view())

    query = audio.encode(sound(10))
    audio.codec.mean.add_(1)
    with pytest.raises(ValueError, match="encoder identity"):
        audio.query(query)
    with pytest.raises(ValueError, match="encoder identity"):
        mind.state()
    foreign.perception.audio.codec.projection.add_(1)
    with pytest.raises(ValueError, match="encoder basis changed"):
        foreign.perception.audio.encode(sound(10))
    altered = audio_codec()
    altered.projection.zero_()
    with pytest.raises(ValueError, match="basis differs from its configuration"):
        AudioMemory(altered, foreign.memory)
    alias = AudioMemory(audio_codec(), foreign.memory)
    alias.codec.projection.data.zero_()
    with pytest.raises(ValueError, match="encoder basis changed"):
        alias.state()


def test_all_paired_sound_occurrences_are_retained_without_capacity_or_false_links(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.observe(picture(), acquire=False)
    encoder = AudioCodec.calibrate(
        torch.cat([sound(i) for i in range(1, 6)]), AudioSpec(max_records=1)
    )
    mind.perception.enable_audio(encoder.configuration())
    for i in range(3):
        mind.perception.remember_audio(sound(i + 10), visual)
    audio = mind.perception.audio
    assert len(audio) == 3
    assert len(audio.sounds_at(visual)) == 3
    # A distinct ordinary constituent is valid evidence but does not claim a timed whole link.
    member = audio.member(encoder.encode(sound(19)))
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    mixed = mind.memory.observe([member, ordinary], projection=ordinary)
    restored = restore_visual_mind(codec, mind.state())
    assert len(restored.perception.audio) == 3
    assert not restored.perception.audio.sounds_at(restored.memory.occurrence_index(mixed))
    assert byte_equal(restored.memory.members(mixed)[0].decoded(), member.decoded())


def test_disabled_audio_preserves_legacy_state_and_encoder_cannot_change(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    original = mind.state()
    assert original["schema"] == 2
    assert_state(original, restore_visual_mind(codec, original).state())
    with pytest.raises(ValueError, match="not enabled"):
        mind.perception.recall_audio(sound(1))
    mind.perception.enable_audio(audio_codec().configuration())
    with pytest.raises(ValueError, match="already enabled"):
        mind.perception.enable_audio(audio_codec().configuration())
    state = deepcopy(mind.state())
    state["base"] = deepcopy(state)
    with pytest.raises(ValueError, match="base"):
        restore_visual_mind(codec, state)


def test_audio_native_home_save_reload_and_cli(codec, tmp_path, capsys):
    from cliste.life.visual import persistence
    from cliste.life.visual import cli

    home = tmp_path / "audio-home"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.perception.enable_recurrence()
    for i in range(2):
        mind.observe(picture(64, 64, i), ticks=400, acquire=False)
    mind.perception.enable_audio(audio_codec().configuration())
    mind.perception.remember_audio(sound(10), 1)
    persistence.save(home, mind, intake=None)
    loaded, _, _ = persistence.load(home)
    assert loaded.perception.recurrence is not None and loaded.perception.audio is not None
    assert loaded.perception.recall_audio(sound(10))["episode"] == 1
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
