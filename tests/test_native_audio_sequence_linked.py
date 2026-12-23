"""Acoustic sequence selection uses actual linked and independent common encounters."""

import pytest
import torch

from cliste.codecs.audio import AudioSpec
from cliste.codecs.audio_candidates import RobustAudioCodec
from cliste.core.memory import Memory
from cliste.life.acoustic_memory import AudioMemory
from cliste.life.audio_sequence import (
    AudioSequenceIndex,
    AudioSequenceStream,
    PRELUDE,
    SequencePolicy,
    decide,
)
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.perception import create_visual_mind
from native_fixtures import codec, execution, picture, assert_state  # noqa: F401
from test_native_audio import audio_codec, sound
from test_native_history_read import codec2048  # noqa: F401

# ruff: noqa: F811


def encoder():
    return RobustAudioCodec.calibrate(
        torch.cat([sound(i) for i in range(1, 7)]),
        "relative_logmel",
        "phase",
        AudioSpec(dim=2048),
    )


def linked_fixture(codec, vectors, *, swap=False, duplicate=False, unlinked=False):
    history = Memory(dim=2048)
    audio = AudioMemory(codec, history)
    # Retained visit times differ while every later acoustic admission shares a
    # single clock. The actual stored links must supply the visit path.
    targets = []
    for i in range(len(vectors)):
        target = history.observe(vectors[i].conj(), ticks=1000 if i % 4 == 0 else 50)
        targets.append(target)
        history.observe(vectors[i].conj() * 1j, ticks=0)
    for i in reversed(range(len(vectors))):
        member = audio.member(vectors[i])
        target = targets[(i + 4) % 8 if swap else i]
        parts = [member] if unlinked else [member, target]
        history.observe(parts, ticks=0, projection=member)
    if duplicate:
        member = audio.member(vectors[1])
        history.observe([member, targets[1]], ticks=0, projection=member)
    return audio


def test_sequence_uses_actual_reference_times_and_orders_independent_evidence():
    g = torch.Generator().manual_seed(555)
    vectors = torch.polar(torch.ones(8, 2048), torch.rand(8, 2048, generator=g) * 6.28)
    codec = encoder()
    queries = vectors.reshape(2, 1, 4, -1).expand(-1, 3, -1, -1)
    audio = linked_fixture(codec, vectors)
    index = AudioSequenceIndex(audio)
    results = [decide(row, SequencePolicy()) for row in index.measure(queries)]
    assert [row["path"] for row in results] == [[0, 2, 4, 6], [8, 10, 12, 14]]
    assert [row["episode"] for row in results] == [6, 14]
    assert [row["acoustic_path"] for row in results] == [[23, 22, 21, 20], [19, 18, 17, 16]]
    assert all(row["score"] > 0.99 for row in results)

    # Keep the wave vectors, admission order and clock values, changing only
    # the supplied prior-encounter references.
    exchanged = AudioSequenceIndex(linked_fixture(codec, vectors, swap=True))
    assert [decide(row, SequencePolicy())["episode"] for row in exchanged.measure(queries)] == [
        14,
        6,
    ]

    # Without earlier references, the actual acoustic occurrences share one
    # time. They cannot provide four distinct half-second observations.
    without_links = AudioSequenceIndex(linked_fixture(codec, vectors, unlinked=True))
    assert all(
        decide(row, SequencePolicy())["episode"] is None for row in without_links.measure(queries)
    )

    duplicate_time = AudioSequenceIndex(linked_fixture(codec, vectors, duplicate=True))
    result = [decide(row, SequencePolicy()) for row in duplicate_time.measure(queries)]
    assert [row["episode"] for row in result] == [None, 14]

    ordered = queries[:1]
    single = index.measure(ordered, alignment=False)[0]
    assert index.measure(ordered)[0] == single
    scrambled = ordered[:, :, [0, 2, 1, 3]]
    repeated = ordered[:, :, :1].expand(-1, -1, 4, -1)
    assert decide(index.measure(scrambled)[0], SequencePolicy())["episode"] is None
    assert decide(index.measure(repeated)[0], SequencePolicy())["episode"] is None
    assert decide(index.measure(scrambled, ordered=False)[0], SequencePolicy())["episode"] == 6


def test_sequence_index_has_no_permanent_record_cap():
    # Use the real 2048-coordinate acoustic representation with an independent
    # small clock block to exercise more than the previous 512-record query cap.
    from cliste.core.context import Context
    from cliste.core.givens import Givens

    history = Memory._with_context(Context(Givens(time_dim=64)))
    audio = AudioMemory(encoder(), history)
    member = audio.member(audio.codec.encode(sound(81)))
    history.observe_many([[member]] * 513, ticks=0, projections=[member] * 513)
    index = AudioSequenceIndex(audio)
    assert len(index.records) == 513
    assert not len(index.paths)


def test_sequence_paths_and_ranking_cross_clock_and_query_chunks():
    from cliste.core.context import Context
    from cliste.core.givens import Givens

    history = Memory._with_context(Context(Givens(time_dim=64)))
    audio = AudioMemory(encoder(), history)
    vectors = torch.eye(260, 2048).to(torch.complex64)
    members = [audio.member(vector) for vector in vectors]
    history.observe_many([[member] for member in members], ticks=50, projections=members)
    index = AudioSequenceIndex(audio)
    assert len(index.paths) == 257
    # Both queries cross different chunk boundaries and must retain their
    # competition from the other candidate endpoints.
    paths = [[126, 127, 128, 129], [254, 255, 256, 257]]
    queries = vectors[torch.tensor(paths)].unsqueeze(1).expand(-1, 3, -1, -1)
    results = [decide(row, SequencePolicy()) for row in index.measure(queries)]
    assert [row["path"] for row in results] == paths
    assert [row["episode"] for row in results] == [129, 257]
    assert [row["margin"] for row in results] == [1.0, 1.0]


def test_sequence_rejects_invalid_direct_acoustic_claim():
    from cliste.core.vector_storage import VectorMember

    history = Memory(dim=2048)
    audio = AudioMemory(encoder(), history)
    zero = VectorMember(
        torch.zeros(2048, dtype=torch.complex64), audio.representation, audio.producer
    )
    history.observe([zero], projection=zero)
    with pytest.raises(ValueError, match="auditory content norm"):
        AudioSequenceIndex(audio)


def test_real_independent_sequence_with_mixed_encounters_survives_stream_and_home_restart(
    codec2048,
):
    mind = create_visual_mind(codec2048, max_patterns=8)
    mind.perception.enable_audio(encoder().configuration())
    samples = [sound(20 + i) for i in range(4)]
    episodes = []
    for i, wave in enumerate(samples):
        mind.admit_encoded(torch.ones(mind.memory.dim, dtype=torch.complex64), ticks=0)
        mind.observe(picture(seed=i), ticks=0, acquire=False)
        episode = mind.perception.observe_audio(wave, ticks=50)["episode"]
        episodes.append(episode)
    wave = torch.cat((torch.zeros(PRELUDE), *samples))
    initial = mind.state()
    index = AudioSequenceIndex(mind.perception.audio)
    direct = AudioSequenceStream(index).push(wave)
    assert [row["status"] for row in direct[:3]] == ["uncertain"] * 3
    assert direct[-1]["episode"] == episodes[-1]
    assert direct[-1]["path"] == direct[-1]["acoustic_path"] == episodes

    # A new memory owner after a checkpoint still has the same bound evidence
    # and clock parameters, so the temporary stream can resume exactly.
    stream = AudioSequenceStream(index)
    replayed = stream.push(wave[:15000])
    restored = restore_visual_mind(codec2048, initial)
    restored_index = AudioSequenceIndex(restored.perception.audio)
    stream = AudioSequenceStream.from_state(restored_index, stream.state())
    replayed.extend(stream.push(wave[15000:]))
    assert direct == replayed
    assert_state(initial, mind.state())
    assert_state(initial, restored.state())

    result = restored.perception.recall_audio_sequence(wave, install=True)
    assert result["episode"] == episodes[-1]
    assert restored.working.episode == episodes[-1]
    assert torch.equal(
        restored.working.content, restored.perception.audio.codec.encode(samples[-1])
    )

    restored.admit_encoded(torch.ones(restored.memory.dim, dtype=torch.complex64), ticks=0)
    with pytest.raises(ValueError, match="incompatible"):
        AudioSequenceStream.from_state(
            AudioSequenceIndex(restored.perception.audio), stream.state()
        )


@pytest.mark.parametrize("change", ["history", "configuration"])
def test_sequence_empty_capture_uncertain_and_stale_install_refused(codec, monkeypatch, change):
    mind = create_visual_mind(codec, max_patterns=8)
    mind.perception.enable_audio(encoder().configuration())
    samples = [sound(20 + i) for i in range(4)]
    wave = torch.cat((torch.zeros(PRELUDE), *samples))
    empty = mind.perception.recall_audio_sequence(wave)
    assert empty["episode"] is None and empty["status"] == "uncertain"
    assert all(row["candidate"] is None for row in empty["updates"])

    for i, sample in enumerate(samples):
        episode = mind.observe(picture(seed=i), ticks=50, acquire=False)
        mind.perception.remember_audio(sample, episode)
    last = mind.working
    original = AudioSequenceIndex.measure

    def append_during_measure(self, *args, **kwargs):
        measured = original(self, *args, **kwargs)
        # An external common-history admission can occur without acquiring the
        # visual Mind lock. Never install a selection from the stale view.
        if change == "history":
            mind.memory.observe(torch.ones(mind.memory.dim, dtype=torch.complex64), ticks=0)
        else:
            mind.perception.audio = AudioMemory(audio_codec(), mind.memory)
        return measured

    monkeypatch.setattr(AudioSequenceIndex, "measure", append_during_measure)
    reason = "retained memory changed" if change == "history" else "audio configuration changed"
    with pytest.raises(ValueError, match=reason):
        mind.perception.recall_audio_sequence(wave, install=True)
    assert mind.working is last
