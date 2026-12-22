"""No sensor registry, visual prerequisite, or externally supplied answer during recall."""

import pytest
import torch

from cliste.boundary import offered
from cliste.codecs.audio import AudioCodec, AudioSpec
from cliste.codecs.frames import patches
from cliste.codecs.lidar import decode_scan, encode_scan
from cliste.codecs.patches import Encoder
from cliste.codecs.text import read_utf8, utf8_vectors
from cliste.codecs.track_pairs import TrackPairs
from cliste.codecs.tracks import TRACKS, spatial_frequencies
from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vsa import bundle


@pytest.mark.parametrize("reverse", [False, True])
def test_sound_alone_then_scan_movement_text_and_image_share_one_history(tmp_path, reverse):
    gen = torch.Generator().manual_seed(613)
    ear = AudioCodec(AudioSpec(dim=2048), torch.zeros(40), torch.ones(40), 1.0)
    samples = torch.randint(-32000, 32000, (2, 16000), dtype=torch.int16, generator=gen)
    sounds = []
    for sample in samples:
        halves = torch.stack([ear.encode(part.float() / 32768) for part in sample.split(8000)])
        sounds.append(torch.cat((bundle(halves)[None], halves)))
    sound, other = sounds
    scan = dict(
        frame_id="scan",
        angle_min=-1.2,
        angle_increment=0.1,
        range_min=0.01,
        range_max=16.0,
        ranges=[1.25, "too_close", None, "no_return", 3.75],
    )
    geometry, beam, _ = encode_scan(scan, 2048)
    motor = TrackPairs(spatial_frequencies())
    menu = motor.command(torch.tensor(TRACKS))
    first, second = menu[1], menu[-2]
    text = utf8_vectors("bóthar")
    grid = Givens(grid=2, patch=4, channels=3)
    pixels = torch.rand((1, grid.side, grid.side, 3), generator=gen)
    picture = Encoder(grid).encode(
        patches(pixels, grid.grid, grid.patch)[0], torch.arange(grid.sensors)
    )

    memory = Memory()
    solo = memory.observe(sound, ticks=100)
    assert byte_equal(memory.lookup([sound[0]])[0], solo[None])
    consider = [torch.vstack((sound, beam, first, text)), torch.vstack((other, second, beam))]
    if reverse:
        consider = [event.flip(0) for event in reversed(consider)]
    recorded = [memory.observe(event, ticks=3) for event in consider]
    left, right = recorded[::-1] if reverse else recorded
    image = memory.observe(torch.vstack((picture, sound)), ticks=40)

    mind = Mind.from_memory(memory)
    snapshot.save(mind, tmp_path)
    restored = snapshot.load(tmp_path)
    assert restored.now_tick() == 146
    assert len(restored.memory) == restored.episodes.size == 4
    for life in (mind, restored):
        m = life.memory
        related, selected, back, seen, missing = m.lookup(
            [
                sound[1:],
                torch.vstack((beam, sound[0])),
                second,
                picture[0],
                torch.vstack((other[0], first)),
            ]
        )
        assert sorted(map(content_digest, related)) == sorted(
            map(content_digest, [solo, left, image])
        )
        assert byte_equal(selected, left[None])
        assert byte_equal(back, right[None])
        assert byte_equal(seen, image[None])
        assert not len(missing)
        assert byte_equal(m.parts(seen[0])[-3:], sound)
        candidates = m.parts(selected[0])
        assert byte_equal(offered(candidates, menu.flip(0)), first[None])
        # Only the receiving codecs know the layout and calibration for readback.
        if reverse:
            candidates = candidates.flip(0)
        assert read_utf8(candidates[-1:]) == "bóthar"
        ranges = decode_scan(geometry, candidates[3])["ranges"]
        assert ranges[1:-1] == scan["ranges"][1:-1]
        assert ranges[0] == pytest.approx(1.25, abs=1e-5)
        assert ranges[-1] == pytest.approx(3.75, abs=1e-5)
        assert byte_equal(m.parts(solo), sound)
        assert len(m) == 4
