"""Exercise the connection between actual sensory episodes and a recalled motor goal."""

import json

import pytest
import torch

from cliste.native.mind import NativeMind
from cliste.sensorimotor import SensorimotorLoop
from test_native_audio import audio_codec, sound
from test_native_lidar import scan
from native_fixtures import codec, execution, picture  # noqa: F401


@pytest.fixture
def assets(tmp_path, codec):  # noqa: F811
    dest = tmp_path / "assets"
    dest.mkdir()
    (tmp_path / "codec.pt").rename(dest / "vision.pt")
    (dest / "codecs.json").write_text(
        json.dumps(
            dict(
                audio=audio_codec().configuration(),
                vision_sha256=codec.identity[1],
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
    assert type(loop.mind) is NativeMind
    frame = picture()
    first = loop.mind.observe(frame, ticks=50)
    second = loop.mind.observe(frame, ticks=50)
    loop.remember_sound(first, sound(1))
    loop.remember_sound(second, sound(4))
    loop.mind.remember_lidar(scan(), first)
    loop.remember_move(first, (0, 0), torch.tensor([0.11, 0.22]), (0.05, 0))
    loop.remember_move(second, (0, 0), (-0.22, -0.22), (-0.05, 0))
    with pytest.raises(ValueError, match="already"):
        loop.remember_move(first, (0, 0), (0, 0), (0, 0))
    # Attaching a different controller must leave earlier experiences available.
    reader = SensorimotorLoop(loop.mind)
    assert reader.movement((0, 0), episode=first)["tracks"] == [0.11, 0.22]
    assert len(reader.sounds_at(second)) == 1
    reader.save(tmp_path / "life.pt")
    loop = SensorimotorLoop.open(assets, saved=tmp_path / "life.pt")
    assert type(loop.mind) is NativeMind
    checkpoint = loop.mind.state()
    restored = NativeMind.from_state(loop.mind.codec, checkpoint)
    checkpoint["records"].zero_()
    checkpoint["outcomes"][first].zero_()
    checkpoint["audio_rows"][second].clear()
    for learner in (loop.mind, restored):
        reader = SensorimotorLoop(learner)
        assert reader.movement((0, 0), episode=first)["tracks"] == [0.11, 0.22]
        assert len(reader.sounds_at(second)) == 1
    assert loop.image_episodes(frame) == [first, second]
    assert loop.image_episodes(picture(seed=9)) == []
    assert loop.mind.lidar_from_image(frame)["status"] == "ambiguous"
    from_scan = loop.mind.query_lidar(scan())["episode"]
    from_sound = loop.mind.recall_audio(sound(4), install=True)["episode"]
    assert (from_scan, from_sound) == (first, second)
    assert loop.mind.render_working().shape == frame.shape
    for episode, sample in ((first, sound(1)), (second, sound(4))):
        (recalled,) = loop.sounds_at(episode)
        torch.testing.assert_close(recalled, loop.mind.audio.codec.encode(sample))
    assert loop.movement((0, 0), episode=from_scan)["tracks"] == [0.11, 0.22]
    assert loop.movement((0.15, 0), episode=from_scan)["tracks"] == [0.0, 0.11]
    assert loop.movement((0, 0), episode=from_sound)["tracks"] == [-0.22, -0.22]
    assert loop.movement((0, 0), displacement=(1, 0)) is None


def test_native_home_keeps_controller_links(tmp_path, codec):  # noqa: F811
    from cliste.core.tensors import content_digest
    from cliste.native import persistence
    from cliste.native.importing import import_state

    home = tmp_path / "home"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.enable_audio(audio_codec().configuration())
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
    assert type(restored) is NativeMind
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
    torch.testing.assert_close(reader.sounds_at(first)[0], restored.audio.codec.encode(sound(1)))
    torch.testing.assert_close(reader.sounds_at(second)[0], restored.audio.codec.encode(sound(4)))


def test_future_inner_schema_never_falls_back_to_an_older_home(tmp_path, assets):
    from cliste.native import persistence
    from cliste.native.mind import UnsupportedNativeMindSchema
    from cliste.core.snapshot_io import digest

    home = tmp_path / "home"
    loop = SensorimotorLoop.open(assets)
    persistence.birth(home, assets / "vision.pt", loop.mind.codec.identity[1], max_patterns=8)
    name = persistence.save(home, loop.mind)
    directory = home / "snapshots" / name
    state = loop.mind.state()
    state["mind"] = dict(schema=99, kind=state["mind"]["kind"])
    torch.save(state, directory / "state.pt")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["sha256"]["state.pt"] = digest(directory / "state.pt")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(UnsupportedNativeMindSchema):
        persistence.load(home)
