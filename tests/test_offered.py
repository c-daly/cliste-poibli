"""Check offered outputs separately from the encounters supporting them."""

import pytest
import torch

from cliste.boundary import offered
from cliste.core import Memory
from cliste.core.tensors import byte_equal
from cliste.codecs.track_pairs import TrackPairs
from cliste.codecs.tracks import TRACKS, spatial_frequencies


@pytest.mark.parametrize("speed", [-0.22, 0.22])
def test_two_recordings_of_one_setting_support_one_output(speed):
    codec = TrackPairs(spatial_frequencies())
    pair = torch.tensor([speed, speed], dtype=torch.float64)
    collected = codec.action(pair)
    recorded = collected / collected.norm()
    assert byte_equal(codec.command(pair), recorded)
    assert recorded.shape == collected.shape == (2048,)
    for first, second in ((recorded, collected), (collected, recorded)):
        memory = Memory()
        a = memory.observe(first)
        b = memory.observe(second)
        hits = memory.recall(first, experiences=True, minimum=1 - 1e-6)
        assert len(hits) == 2
        members = torch.cat([memory.parts(w) for w in hits])
        for menu in (first[None], second[None]):
            assert byte_equal(offered(members, menu), menu)
        assert byte_equal(memory.parts(a), first[None])
        assert byte_equal(memory.parts(b), second[None])


def test_only_available_supported_controls_are_returned_intact():
    codec = TrackPairs(spatial_frequencies())
    pairs = torch.tensor(TRACKS, dtype=torch.float64)
    raw = codec.action(pairs)
    menu = codec.command(pairs)
    assert byte_equal(menu, raw / raw.norm(dim=1, keepdim=True))
    supported = raw[[1, 3, 3]]
    for options, expected in ((menu, menu[[1, 3]]), (menu.flip(0), menu[[3, 1]])):
        result = offered(supported, options)
        assert byte_equal(result, expected)
        assert offered(raw[:0], options).shape == (0, 2048)
        assert offered(supported, options[:0]).shape == (0, 2048)
        assert offered(supported, menu[4:]).shape == (0, 2048)
        assert byte_equal(offered(supported.flip(0), options), result)
    with pytest.raises(ValueError):
        offered(raw, menu[:, :-1])


def test_an_unoffered_setting_cannot_borrow_a_nearby_option():
    codec = TrackPairs(spatial_frequencies())
    pairs = torch.tensor([[0.22, 0.22], [0.219999, 0.219999]], dtype=torch.float64)
    raw, menu = codec.action(pairs), codec.command(pairs)
    assert not byte_equal(menu[0], menu[1])
    assert byte_equal(offered(raw[:1], menu), menu[:1])
    assert offered(raw[:1], menu[1:]).shape == (0, 2048)
