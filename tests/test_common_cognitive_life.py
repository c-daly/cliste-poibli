"""Connected admission, evidence and recall in one mixed 2048-wide life."""

import pytest
import torch

from cliste.codecs.lidar import decode_scan, encode_scan
from cliste.codecs.text import read_utf8, utf8_vectors
from cliste.core.tensors import byte_equal, content_digest
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.perception import create_visual_mind
from cliste.sensorimotor import SensorimotorLoop
from native_fixtures import execution, picture  # noqa: F401
from test_native_audio import audio_codec, sound
from test_native_history_read import codec2048  # noqa: F401
from test_native_lidar import scan


@pytest.mark.parametrize("first", ["sound", "text", "movement", "scan"])
@pytest.mark.parametrize("exchange", [False, True])
def test_mixed_life_recovers_externally_supplied_relations(
    tmp_path, codec2048, first, exchange  # noqa: F811
):
    mind = create_visual_mind(codec2048, max_patterns=8)
    mind.perception.enable_audio(audio_codec().configuration())
    loop = SensorimotorLoop(mind)
    samples = [sound(1), sound(4)]
    words = ["bóthar", "grian"]
    scans = [scan(), scan(ranges=[2.5, 3.5, 12.0, "no_return", "too_close", None, 8.0, 0.5])]
    motions = [(0.0, 0.0), (0.11, 0.11)]
    tracks = [(0.22, 0.22), (-0.22, -0.22)]
    effects = [(0.05, 0.0), (-0.05, 0.0)]
    origin = (0.0, 0.0)
    frames = [picture(seed=31), picture(seed=43)]
    ticks = 3

    admissions = {
        "sound": lambda i: mind.perception.observe_audio(samples[i], ticks=ticks)["episode"],
        "text": lambda i: mind.admit_encoded(utf8_vectors(words[i]), ticks=ticks),
        "movement": lambda i: loop.track_motion.remember(
            motions[i], tracks[i], origin, effects[i], ticks=ticks
        ),
        "scan": lambda i: mind.perception.observe_scan(scans[i], ticks=ticks)["episode"],
    }
    independent = {}
    for name in (first, *(key for key in admissions if key != first)):
        rows = []
        for i in range(2):
            row = admissions[name](i)
            rows.append(row)
            if row == 0:
                mind.recall_episode(row)
                mind.hold()
                held = mind.working
            assert mind.working is held
        independent[name] = rows
        assert not mind.perception.history.read_view().eligible_indices
    assert mind.size == 8 and mind.now_tick() == 8 * ticks

    # The environment supplies the relationship between earlier encounters and a
    # subsequent sight. Swap that relationship without changing any source cues.
    memory = mind.memory
    visual = []
    relations = []
    expected_members = []
    for i, frame in enumerate(frames):
        image = mind.observe(frame, ticks=ticks, acquire=False)
        visual.append(image)
        j = 1 - i if exchange else i
        rows = [image, *(independent[name][j] for name in admissions)]
        parts = [memory.whole_at(row) for row in rows]
        relations.append(mind.admit_encoded(parts, ticks=ticks, projection=parts[0]))
        expected_members.append(rows)
        assert mind.working is held

    missing = loop.track_motion.remember(motions[0], tracks[0], origin, ticks=ticks)
    zero = loop.track_motion.remember(motions[0], tracks[0], origin, origin, ticks=ticks)
    assert mind.working is held

    def lookup_rows(memory, question):
        # Resolve actual returned whole identities. Only the assertions below know
        # the expected ordinals.
        return [memory.occurrence_index(whole) for whole in memory.lookup([question])[0]]

    def related_occurrences(memory, row):
        # The source may also be recalled as its own answer. It is not evidence
        # of a relationship. A distinct returned occurrence must support it.
        return [other for other in lookup_rows(memory, memory.whole_at(row)) if other != row]

    def check_relations(life, *, repeated=None):
        reader = SensorimotorLoop(life)
        memory = life.memory
        perception = life.perception
        audio, lidar = perception.audio, perception.lidar
        assert memory.dim == life.givens.dim == 2048
        assert perception.history.history is audio.history is lidar.history is memory
        assert reader.track_motion.history is memory
        assert tuple(perception.history.read_view().eligible_indices) == tuple(visual)

        for i in range(2):
            sample_cue = audio.member(audio.encode(samples[i]))
            heard = lookup_rows(memory, [sample_cue])
            heard_expected = [independent["sound"][i]]
            if i == 0 and repeated is not None:
                heard_expected.append(repeated)
            assert heard == heard_expected
            for row in heard:
                (actual,) = audio.sounds_at(row)
                torch.testing.assert_close(actual, sample_cue.decoded())

            written = lookup_rows(memory, utf8_vectors(words[i]))
            assert written == [independent["text"][i]]
            assert read_utf8(memory.parts(memory.whole_at(written[0]))) == words[i]

            sensed = perception.query_lidar(scans[i])["episode"]
            assert sensed == independent["scan"][i]
            geometry, vector, _ = encode_scan(scans[i], memory.dim)
            actual = lidar.from_episode(sensed)["scan"]
            expected = decode_scan(geometry, vector)
            assert actual == expected

            evidence = reader.track_motion.evidence(motions[i], tracks[i], effects[i])
            assert evidence["successes"] == [independent["movement"][i]]
            if i == 0:
                assert evidence["attempts"] == [independent["movement"][i], zero]
                assert evidence["matched_attempts"] == [independent["movement"][i], missing, zero]
            else:
                assert evidence["attempts"] == evidence["matched_attempts"] == evidence["successes"]

            # Resolve the relation through each independently supplied cue. The
            # repeated sound contributes an extra candidate, not an invented link.
            relation = relations[1 - i if exchange else i]
            for row in [*heard, *written, sensed, *evidence["successes"]]:
                assert related_occurrences(memory, row) == ([] if row == repeated else [relation])

            # Reverse direction starts with a real image cue; no source or answer
            # identity is a query input. Open the returned relation's actual parts.
            seen = reader.image_episodes(frames[i])
            assert seen == [visual[i]]
            (found,) = related_occurrences(memory, seen[0])
            assert found == relations[i]
            rows = [memory.occurrence_index(part) for part in memory.parts(memory.whole_at(found))]
            assert rows == expected_members[i]
            j = 1 - i if exchange else i
            _, a, t, m, s = rows
            (acoustic,) = audio.sounds_at(a)
            torch.testing.assert_close(acoustic, audio.encode(samples[j]))
            assert read_utf8(memory.parts(memory.whole_at(t))) == words[j]
            assert lidar.from_episode(s)["scan"] == decode_scan(*encode_scan(scans[j], 2048)[:2])
            captured = memory.read_view()
            record = next(
                record for record in reader.track_motion.records(captured) if record.index == m
            )
            torch.testing.assert_close(
                record.effect(captured),
                reader.track_motion.motor.translation(
                    torch.tensor(effects[j], dtype=torch.float64)
                ),
            )

        records = {record.index: record for record in reader.track_motion.records()}
        view = memory.read_view()
        assert records[missing].effect(view) is None
        assert byte_equal(
            records[zero].effect(view),
            reader.track_motion.motor.translation(torch.zeros(2, dtype=torch.float64)),
        )
        assert lookup_rows(memory, utf8_vectors("unseen")) == []
        assert reader.image_episodes(picture(seed=92)) == []

    check_relations(mind)
    repeated = mind.perception.observe_audio(samples[0], ticks=ticks)["episode"]
    assert mind.working is held
    # An equally supported acoustic candidate must not force a choice. This is
    # a check of evidence handling rather than a score of the mind's decisions.
    ambiguous = mind.perception.recall_audio(samples[0], install=True)
    assert ambiguous["status"] == "ambiguous" and ambiguous["episode"] is None
    assert mind.working is held
    check_relations(mind, repeated=repeated)

    mind.recall_episode(repeated)
    replay = mind.replay(1, direction=-1, horizon_ticks=20)
    assert replay["steps_completed"] == 1 and replay["final_episode"] == zero
    assert mind.working.episode == zero and mind.working_held
    assert mind.now_tick() == ticks * mind.size == ticks * 15

    path = tmp_path / "mixed-life.pt"
    loop.save(path)
    restored = restore_visual_mind(codec2048, torch.load(path, weights_only=True))
    assert restored.working.episode == zero and restored.working_held
    assert restored.now_tick() == mind.now_tick() and restored.size == mind.size
    assert content_digest(restored.memory.state()) == content_digest(mind.memory.state())
    for row in range(mind.size):
        assert byte_equal(restored.memory.whole_at(row), memory.whole_at(row))
        assert byte_equal(restored.time_at(row), mind.time_at(row))
    check_relations(restored, repeated=repeated)
