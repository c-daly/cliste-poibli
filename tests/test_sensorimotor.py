"""Exercise the connection between actual sensory episodes and a recalled motor goal."""

import json
import wave

import pytest
import torch

from cliste.life.visual.snapshot import components, restore as restore_visual_mind
from cliste.life.visual.perception import create_visual_mind
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal
from cliste.sensorimotor import SensorimotorLoop
from test_native_audio import audio_codec, sound
from test_native_history_read import codec2048  # noqa: F401
from test_native_lidar import scan
from native_fixtures import codec, execution, picture  # noqa: F401


@pytest.fixture
def assets(tmp_path, codec2048):  # noqa: F811
    dest = tmp_path / "assets"
    dest.mkdir()
    identity = codec2048.model.save(dest / "vision.pt")
    (dest / "codecs.json").write_text(
        json.dumps(
            dict(
                audio=audio_codec().configuration(),
                vision_sha256=identity,
                max_patterns=8,
            )
        )
    )
    (dest / "moves.json").write_text(
        json.dumps(
            [
                [0.15, 0, 0, 0.11, 0, 0, 0.05, 0],
                [0, 0, 0.11, 0.22, 0, 0, 0.05, 0],
                [0, 0, -0.22, -0.22, 0, 0, -0.05, 0],
            ]
        )
    )
    return dest


def test_sensory_cue_recalls_effect_and_reselects_for_current_motion(tmp_path, assets):
    loop = SensorimotorLoop.open(assets)
    assert type(loop.mind) is Mind
    frame = picture()
    first = loop.mind.observe(frame, ticks=50)
    second = loop.mind.observe(frame, ticks=50)
    loop.remember_sound(first, sound(1))
    loop.remember_sound(second, sound(4))
    loop.mind.perception.remember_lidar(scan(), first)
    move_first = loop.remember_move(first, (0, 0), torch.tensor([0.11, 0.22]), (0.05, 0))
    move_second = loop.remember_move(second, (0, 0), (-0.22, -0.22), (-0.05, 0))
    with pytest.raises(ValueError, match="already"):
        loop.remember_move(first, (0, 0), (0, 0), (0, 0))
    # Attaching a different controller must leave earlier experiences available.
    reader = SensorimotorLoop(loop.mind)
    assert reader.movement((0, 0), episode=first)["tracks"] == [0.11, 0.22]
    assert len(reader.sounds_at(second)) == 1
    reader.save(tmp_path / "life.pt")
    loop = SensorimotorLoop.open(assets, saved=tmp_path / "life.pt")
    assert type(loop.mind) is Mind
    checkpoint = loop.mind.state()
    restored = restore_visual_mind(loop.mind.perception.codec, checkpoint)
    assert not {"audio_rows", "records", "outcomes", "mind"} & checkpoint.keys()
    typed = components(checkpoint)[0]["memory"]["history"]["state"]["typed"]
    acoustic = [
        entry
        for entry in typed.values()
        if loop.mind.perception.audio.codec.identity in entry["producer"]
    ]
    assert len(acoustic) == 2
    for entry in acoustic:
        entry["value"].zero_()
    # The actual retained movement rows are independent of the saved payload.
    for record in loop.track_motion.records():
        if record.index in (move_first, move_second):
            target = first if record.index == move_first else second
            assert record.target == target and record.observed
    for entry in typed.values():
        if entry["representation"].startswith("cliste.track."):
            entry["value"].zero_()
    for learner in (loop.mind, restored):
        reader = SensorimotorLoop(learner)
        assert reader.movement((0, 0), episode=first)["tracks"] == [0.11, 0.22]
        assert len(reader.sounds_at(second)) == 1
    assert loop.image_episodes(frame) == [first, second]
    assert loop.image_episodes(picture(seed=9)) == []
    assert loop.mind.perception.lidar_from_image(frame)["status"] == "ambiguous"
    from_scan = loop.mind.perception.query_lidar(scan())["episode"]
    from_sound = loop.mind.perception.recall_audio(sound(4), install=True)["episode"]
    assert (from_scan, from_sound) == (first, second)
    assert loop.mind.perception.render_working().shape == frame.shape
    for episode, sample in ((first, sound(1)), (second, sound(4))):
        (recalled,) = loop.sounds_at(episode)
        torch.testing.assert_close(recalled, loop.mind.perception.audio.codec.encode(sample))
    assert loop.movement((0, 0), episode=from_scan)["tracks"] == [0.11, 0.22]
    assert loop.movement((0.15, 0), episode=from_scan)["tracks"] == [0.0, 0.11]
    assert loop.movement((0, 0), episode=from_sound)["tracks"] == [-0.22, -0.22]
    assert loop.movement((0, 0), displacement=(1, 0)) is None


@pytest.mark.parametrize("exchange_sounds", [False, True])
def test_continuing_life_uses_sensory_recall_and_new_motor_feedback(
    tmp_path, codec2048, exchange_sounds  # noqa: F811
):
    """Exercise the supplied recall/action/feedback chain with a toy environment."""
    mind = create_visual_mind(codec2048, max_patterns=8)
    mind.perception.enable_audio(audio_codec().configuration())
    loop = SensorimotorLoop(mind)
    assert mind.givens.dim == 2048

    # The environment receives only current motion and the commanded speeds.
    # Its simple dynamics are independent of memory and the acoustic cue.
    def execute(motion, tracks):
        speed = sum(tracks) / 2
        return (0.3 * (motion[0] + speed), 0), (speed, 0)

    frame = picture(seed=31)
    sounds = [sound(1), sound(4)]
    if exchange_sounds:
        sounds.reverse()
    associations = []
    for sample, speed in zip(sounds, (0.22, -0.22), strict=True):
        tracks = (speed, speed)
        displacement, _ = execute((0, 0), tracks)
        episode = mind.observe(frame, ticks=50, acquire=False)
        loop.remember_sound(episode, sample)
        loop.remember_move(episode, (0, 0), tracks, displacement)
        associations.append((sample, episode, displacement))

    path = tmp_path / "continuing-life.pt"
    loop.save(path)
    loop = SensorimotorLoop(restore_visual_mind(codec2048, torch.load(path, weights_only=True)))
    mind = loop.mind
    assert mind.perception.audio_from_image(frame)["status"] == "ambiguous"

    for sample, expected_episode, expected_effect in associations:
        heard = mind.perception.recall_audio(sample, install=True)
        assert heard["status"] == "accepted"
        assert heard["episode"] == expected_episode == mind.working.episode
        assert mind.perception.render_working().shape == frame.shape

        action = loop.movement((0, 0), episode=mind.working.episode)
        assert action is not None
        measured, next_motion = execute((0, 0), action["tracks"])
        assert measured == pytest.approx(expected_effect)

        # The new observation is retained even while the recalled goal is held.
        mind.hold()
        feedback = mind.observe(picture(seed=41), ticks=13, acquire=False)
        feedback_move = loop.remember_move(feedback, (0, 0), action["tracks"], measured)
        assert mind.working.episode == expected_episode
        assert mind.size > feedback
        assert loop.movement(next_motion, episode=mind.working.episode) is None

        # A supplied practice action from the new motion produces new evidence.
        # The same sound can subsequently elicit a different applicable action.
        practice_tracks = (0.0, 0.0)
        practiced, _ = execute(next_motion, practice_tracks)
        result = mind.observe(picture(seed=42), ticks=17, acquire=False)
        loop.remember_move(result, next_motion, practice_tracks, practiced)
        mind.release()
        mind.perception.recall_audio(sample, install=True)
        learned = loop.movement(next_motion, episode=mind.working.episode)
        assert learned is not None and learned["tracks"] != action["tracks"]
        repeated, _ = execute(next_motion, learned["tracks"])
        assert repeated == pytest.approx(expected_effect)

        # Clock-only replay detects two evidence rows at the actual feedback
        # time. The exact earlier whole link still identifies the movement.
        mind.recall_episode(result)
        replay = mind.replay(1, direction=-1, horizon_ticks=20)
        assert replay["stop_reason"] == "ambiguous" and replay["steps_completed"] == 0
        assert set(replay["trace"][0]["ambiguous_candidates"]) == {feedback, feedback_move}
        assert mind.working.episode == result
        assert byte_equal(mind.time_at(feedback), mind.time_at(feedback_move))
        assert loop.movement(next_motion, episode=expected_episode)["tracks"] == learned["tracks"]

        # Admit the new execution as an independent measured encounter at the
        # next instant, then follow the actual unique clock step back to it.
        applied = loop.track_motion.remember(
            next_motion, learned["tracks"], (0, 0), repeated, ticks=7
        )
        mind.observe(picture(seed=43), ticks=11, acquire=False)
        replay = mind.replay(1, direction=-1, horizon_ticks=20)
        assert replay["final_episode"] == applied and replay["steps_completed"] == 1
        loop.save(path)
        loop = SensorimotorLoop(restore_visual_mind(codec2048, torch.load(path, weights_only=True)))
        mind = loop.mind
        assert mind.working.episode == applied
        heard = mind.perception.recall_audio(sample, install=True)
        assert heard["status"] == "accepted" and heard["episode"] == expected_episode
        resumed = loop.movement(next_motion, episode=mind.working.episode)
        assert resumed["tracks"] == learned["tracks"]


def test_recalled_action_retains_failed_and_missing_feedback_in_the_same_life(
    tmp_path, codec2048  # noqa: F811
):
    mind = create_visual_mind(codec2048, max_patterns=8)
    mind.perception.enable_audio(audio_codec().configuration())
    loop = SensorimotorLoop(mind)
    original = mind.observe(picture(seed=81), ticks=50, acquire=False)
    sample = sound(2)
    loop.remember_sound(original, sample)
    motion, desired = (0, 0), (0.05, 0)
    success = loop.remember_move(original, motion, (0.22, 0.22), desired)

    heard = mind.perception.recall_audio(sample, install=True)
    assert heard["status"] == "accepted" and mind.working.episode == original
    chosen = loop.movement(motion, episode=heard["episode"])
    assert chosen is not None
    tracks = chosen["tracks"]

    # Simulate a missing measurement and a later measured jam independently.
    # Both commands were made; only the second produced an observed effect.
    mind.hold()
    missing = mind.observe(picture(seed=82), ticks=50, acquire=False)
    unobserved_attempt = loop.remember_move(missing, motion, tracks, None)
    failure = mind.observe(picture(seed=83), ticks=50, acquire=False)
    jammed_attempt = loop.remember_move(failure, motion, tracks, (0.0, 0.0))
    assert mind.working.episode == original
    assert loop.movement(motion, episode=missing) is None
    evidence = loop.track_motion.evidence(motion, tracks, desired)
    assert evidence == {
        "attempts": [success, jammed_attempt],
        "successes": [success],
        "matched_attempts": [success, unobserved_attempt, jammed_attempt],
    }

    path = tmp_path / "feedback.pt"
    loop.save(path)
    reopened = SensorimotorLoop(restore_visual_mind(codec2048, torch.load(path, weights_only=True)))
    assert reopened.mind.working_held and reopened.mind.working.episode == original
    assert reopened.track_motion.evidence(motion, tracks, desired) == evidence
    read = reopened.mind.memory.read_view()
    records = {record.index: record for record in reopened.track_motion.records(read)}
    assert records[unobserved_attempt].effect(read) is None
    assert byte_equal(
        records[jammed_attempt].effect(read), reopened.motor.translation(torch.zeros(2))
    )
    assert reopened.mind.perception.recall_audio(sample)["episode"] == original


def test_teaching_evidence_shares_the_continuing_sensorimotor_life(
    tmp_path, codec2048  # noqa: F811
):
    from cliste.life.grounding import GroundingMemory, RegionDescriptor
    from cliste.life.teaching import TeachingMemory, cue

    mind = create_visual_mind(codec2048, max_patterns=8)
    mind.perception.enable_audio(audio_codec().configuration())
    loop = SensorimotorLoop(mind)
    sample = sound(3)
    source = mind.observe(picture(seed=91), ticks=50, acquire=False)
    loop.remember_sound(source, sample)
    movement = loop.remember_move(source, (0, 0), (0.22, 0.22), (0.05, 0))
    target = mind.observe(picture(seed=92), ticks=50, acquire=False)
    history = mind.perception.history.read_view()
    left, right = (history.dense_percept_at(row) for row in (source, target))
    base = mind.perception.associate_vectors(
        left.raw, codec_identity=codec2048.identity, aggregation="mean"
    )
    baseline = torch.tensor([base.episode_scores[row]["score"] for row in (source, target)])
    teaching = TeachingMemory(mind, codec2048.identity)
    grounding = GroundingMemory(mind, codec2048.identity)
    before = teaching.score(left, [left, right], baseline)
    mind.perception.recall_audio(sample, install=True)
    mind.hold()
    held = mind.working

    teaching.teach(
        left,
        right,
        lesson_id="relation",
        source_ref="first",
        target_ref="second",
        source_episode=source,
        target_episode=target,
    )
    # A supplied encoded word-form cue and independently encoded visual regions
    # exercise signed feedback on the same learner without a semantic claim.
    word_form = cue(left)
    descriptor = RegionDescriptor(codec2048)
    examples = torch.stack((descriptor.encode(right)[0], descriptor.encode(left)[0]))
    grounding.teach(word_form, examples, torch.tensor([1, -1]), lesson_id="contrast")
    assert mind.working is held and mind.working_held
    taught = teaching.score(left, [left, right], baseline)
    assert (
        taught["activated_lessons"]
        and taught["teaching_contributions"] != before["teaching_contributions"]
    )
    grounded = grounding.query(word_form, examples)
    assert grounded["status"] == "resolved"
    selected = loop.movement((0, 0), episode=mind.working.episode)
    assert selected["occurrence"] == movement and selected["tracks"] == [0.22, 0.22]

    checkpoint = tmp_path / "taught-life.pt"
    torch.save(
        dict(mind=mind.state(), teaching=teaching.state(), grounding=grounding.state()), checkpoint
    )
    saved = torch.load(checkpoint, weights_only=True)
    reopened = restore_visual_mind(codec2048, saved["mind"])
    teach_again = TeachingMemory.from_state(
        saved["teaching"], mind=reopened, identity=codec2048.identity
    )
    ground_again = GroundingMemory.from_state(
        saved["grounding"], mind=reopened, identity=codec2048.identity
    )
    assert teach_again.score(left, [left, right], baseline) == taught
    assert ground_again.query(word_form, examples) == grounded
    reader = SensorimotorLoop(reopened)
    assert reopened.working_held and reopened.working.episode == source
    assert reader.movement((0, 0), episode=source) == selected
    assert reopened.perception.recall_audio(sample)["episode"] == source

    size = reopened.size
    teach_again.revoke("relation")
    ground_again.revoke("contrast")
    assert reopened.size == size
    assert (
        teach_again.score(left, [left, right], baseline)["teaching_contributions"]
        == before["teaching_contributions"]
    )
    assert ground_again.query(word_form, examples)["status"] == "needs_contrast"
    assert byte_equal(teach_again.lesson_evidence("relation")[0], cue(left))
    assert ground_again.lesson_evidence("contrast")[2].tolist() == [1, -1]


def test_cli_admits_independent_sound_and_exports_actual_linked_readback(
    codec2048, tmp_path  # noqa: F811
):
    from cliste.codecs.audio import read_wave
    from cliste.life.visual import cli
    from cliste.life.visual import persistence

    checkpoint = tmp_path / "codec.pt"
    identity = codec2048.model.save(checkpoint)
    home = tmp_path / "life"
    persistence.birth(home, checkpoint, identity, max_patterns=8)
    configuration = tmp_path / "audio.json"
    encoder = audio_codec()
    configuration.write_text(json.dumps(encoder.configuration()))
    invoke = ["--home", str(home)]
    cli.main([*invoke, "enable-audio", str(configuration)])

    def write_wav(path, sample):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(
                (sample.clamp(-1, 1).numpy() * 32767).round().astype("<i2").tobytes()
            )

    first_wave = tmp_path / "first.wav"
    write_wav(first_wave, sound(10))
    admitted = cli.main([*invoke, "observe-audio", str(first_wave), "--ticks", "13"])
    assert admitted["episode"] == admitted["audio_row"] == 0 and admitted["records"] == 1
    result = cli.main(
        [*invoke, "query-audio", str(first_wave), "--render", str(tmp_path / "missing.png")]
    )
    assert result["status"] == "accepted" and result["episode"] == 0 and result["render"] is None
    assert not (tmp_path / "missing.png").exists()
    mind, _, _ = persistence.load(home)
    assert mind.now_tick() == 13 and mind.working.episode == 0
    assert byte_equal(mind.working.content, encoder.encode(read_wave(first_wave)))

    frame = picture(seed=7)
    episode = mind.observe(frame, ticks=5, acquire=False)
    other = mind.observe(picture(seed=8), ticks=0, acquire=False)
    persistence.save(home, mind)
    second_wave = tmp_path / "second.wav"
    write_wav(second_wave, sound(11))
    paired = cli.main([*invoke, "remember-audio", str(second_wave), str(episode)])
    assert paired["audio_row"] == 3
    output = tmp_path / "sound.pt"
    readback = cli.main([*invoke, "audio-from-episode", str(episode), str(output)])
    assert readback["status"] == "accepted" and readback["records"] == 1
    actual = torch.load(output, weights_only=True)
    expected = encoder.encode(read_wave(second_wave))
    assert actual["encoder_identity"] == encoder.identity
    assert byte_equal(actual["vectors"][0], expected)
    reopened, _, _ = persistence.load(home)
    assert reopened.size == 4
    assert reopened.perception.audio_from_image(picture(seed=8))["status"] == "unpaired"
    assert reopened.perception.audio_from_image(frame)["episode"] == episode
    assert byte_equal(reopened.perception.audio_from_image(frame)["sounds"][0], expected)
    assert reopened.perception.sounds_at(other) == []
    reopened.observe(frame, ticks=0, acquire=False)
    result = reopened.perception.audio_from_image(frame)
    assert result["status"] == "ambiguous" and result["candidates"] == [episode, 4]


def test_native_home_keeps_controller_links(tmp_path, codec):  # noqa: F811
    from cliste.core.tensors import content_digest
    from cliste.life.visual import persistence
    from cliste.life.visual.importing import import_state

    home = tmp_path / "home"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.perception.enable_audio(audio_codec().configuration())
    first, second = mind.observe_batch([picture(), picture()])
    before = content_digest(mind.state())
    controller = SensorimotorLoop(mind)
    assert content_digest(mind.state()) == before
    controller.remember_sound(second, sound(4))
    controller.remember_sound(first, sound(1))
    controller.remember_move(first, (0, 0), (0.11, 0.22), (0.05, 0))
    before_save = content_digest(mind.state())
    name = persistence.save(home, mind)
    restored, _, actual = persistence.load(home)
    assert name == actual
    assert type(restored) is Mind
    assert content_digest(restored.state()) == before_save
    portable = tmp_path / "portable.pt"
    controller.save(portable)
    imported = tmp_path / "imported"
    import_state(imported, tmp_path / "codec.pt", codec.identity[1], portable)
    recovered, _, _ = persistence.load(imported)
    assert content_digest(recovered.state()) == before_save
    reader = SensorimotorLoop(recovered)
    assert reader.movement((0, 0), episode=first)["tracks"] == [0.11, 0.22]
    assert reader.movement((0, 0), episode=second) is None
    torch.testing.assert_close(
        reader.sounds_at(first)[0], restored.perception.audio.codec.encode(sound(1))
    )
    torch.testing.assert_close(
        reader.sounds_at(second)[0], restored.perception.audio.codec.encode(sound(4))
    )


def test_future_inner_schema_never_falls_back_to_an_older_home(tmp_path, assets):
    from cliste.life.visual import persistence
    from cliste.life.visual.perception import UnsupportedVisualSnapshotSchema
    from cliste.core.snapshot_io import digest

    home = tmp_path / "home"
    loop = SensorimotorLoop.open(assets)
    persistence.birth(
        home, assets / "vision.pt", loop.mind.perception.codec.identity[1], max_patterns=8
    )
    name = persistence.save(home, loop.mind)
    directory = home / "snapshots" / name
    state = loop.mind.state()
    state = dict(schema=99, kind=state["kind"])
    torch.save(state, directory / "state.pt")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["sha256"]["state.pt"] = digest(directory / "state.pt")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(UnsupportedVisualSnapshotSchema):
        persistence.load(home)
