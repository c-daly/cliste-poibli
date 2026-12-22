import dataclasses
import json
import math

import pytest
import torch

from cliste.core.givens import (
    BASELINES,
    DISTINCTIVENESS_BY,
    OPPONENT,
    REPLAY_SCORES,
    Atoms,
    Givens,
    amount_of,
    project_out,
    turn,
)
from cliste.codecs.patches import Encoder


def similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b.conj()).real.mean())


def test_same_seed_same_encoding():
    g = Givens(seed=3)
    pix, sensors = torch.rand(5, 16), torch.arange(5)
    assert torch.equal(Encoder(g).encode(pix, sensors), Encoder(g).encode(pix, sensors))


def test_different_seed_different_encoding():
    pix, sensors = torch.rand(5, 16), torch.arange(5)
    a = Encoder(Givens(seed=1)).encode(pix, sensors)
    b = Encoder(Givens(seed=2)).encode(pix, sensors)
    assert not torch.allclose(a, b)


def test_codes_are_unit_phasors_of_the_right_shape():
    codes = Encoder(Givens()).encode(torch.rand(7, 16), torch.arange(7))
    assert codes.shape == (7, 2048) and codes.dtype == torch.complex64
    assert torch.allclose(codes.abs(), torch.ones(7, 2048), atol=1e-5)


def test_same_patch_on_two_sensors_is_near_orthogonal():
    enc = Encoder(Givens())
    pix = torch.rand(1, 16).repeat(2, 1)
    codes = enc.encode(pix, torch.tensor([0, 1]))
    assert abs(similarity(codes[0], codes[1])) < 0.1


def test_similar_patches_similar_codes_and_different_patches_not():
    enc = Encoder(Givens())
    base = torch.full((1, 16), 0.5)
    s = torch.tensor([4])
    near = similarity(enc.encode(base, s)[0], enc.encode(base + 0.02, s)[0])
    far = similarity(enc.encode(torch.zeros(1, 16), s)[0], enc.encode(torch.ones(1, 16), s)[0])
    assert near > 0.9 and abs(far) < 0.2


def test_unbind_removes_the_sensor():
    enc = Encoder(Givens())
    pix = torch.rand(1, 16).repeat(2, 1)
    codes = enc.encode(pix, torch.tensor([3, 9]))
    forms = enc.unbind(codes, torch.tensor([3, 9]))
    assert similarity(forms[0], forms[1]) > 0.999


def test_givens_json_round_trip_and_derived_sizes():
    g = Givens(seed=7)
    assert Givens.from_json(g.to_json()) == g
    assert (g.sensors, g.side, g.features) == (256, 64, 16)


def test_givens_record_the_crop_and_resize():
    g = Givens()
    assert (g.crop, g.resize) == ("centre-square", "area")
    assert json.loads(g.to_json())["crop"] == "centre-square"
    assert json.loads(g.to_json())["resize"] == "area"


def test_older_givens_json_without_crop_and_resize_still_loads():
    old = json.loads(Givens(seed=4).to_json())
    del old["crop"], old["resize"]
    loaded = Givens.from_json(json.dumps(old))
    assert loaded == Givens(seed=4)


def test_unknown_encoder_is_refused():
    with pytest.raises(ValueError, match="unknown encoder"):
        Encoder(Givens(encoder="learned-v9"))


RGB_V1 = dict(
    channels=3, length2=6.0
)  # colour eyes before opponent eyes, as older minds record them


def test_new_colour_minds_get_opponent_eyes():
    g = Givens.colour(seed=5)
    assert (g.channels, g.features, g.encoder) == (3, 48, OPPONENT)
    assert (g.colour_weight, g.length2) == (0.1, 2.0)
    assert Givens.from_json(g.to_json()) == g
    assert Givens().channels == 1 and Givens().features == 16 and Givens().colour_weight is None


def test_existing_colour_minds_keep_their_eyes_exactly():
    saved = json.loads(Givens(seed=5, **RGB_V1).to_json())
    del saved["colour_weight"]  # written before the field existed
    loaded = Givens.from_json(json.dumps(saved))
    assert loaded.encoder == "rff-phasor-v1" and loaded.colour_weight is None
    gen = torch.Generator().manual_seed(5)
    expected = torch.randn(48, 2048, generator=gen) / math.sqrt(6.0)
    assert torch.equal(Encoder(loaded).weights, expected)


def test_with_no_colour_weight_only_brightness_is_seen():
    enc = Encoder(dataclasses.replace(Givens.colour(seed=5), colour_weight=0.0))
    red = torch.tensor([0.9, 0.3, 0.3]).repeat(16)  # both have brightness 0.5 in every pixel
    green = torch.tensor([0.3, 0.9, 0.3]).repeat(16)
    codes = enc.encode(torch.stack([red, green]), torch.tensor([4, 4]))
    assert torch.allclose(codes[0], codes[1], atol=1e-5)


def test_opponent_eyes_see_hue_coarsely_and_brightness_as_grey_eyes_do():
    s = torch.tensor([4, 4])

    def sim(enc, a, b):
        codes = enc.encode(torch.stack([a, b]), s)
        return similarity(codes[0], codes[1])

    opponent, rgb, grey = (
        Encoder(Givens.colour(seed=5)),
        Encoder(Givens(seed=5, **RGB_V1)),
        Encoder(Givens(seed=5)),
    )
    reddish = torch.tensor([0.6, 0.4, 0.5]).repeat(16)  # same brightness, different hue
    greenish = torch.tensor([0.4, 0.6, 0.5]).repeat(16)
    assert sim(opponent, reddish, greenish) > sim(rgb, reddish, greenish) + 0.2
    dim, bright = torch.full((48,), 0.4), torch.full((48,), 0.6)
    grey_dim, grey_bright = torch.full((16,), 0.4), torch.full((16,), 0.6)
    assert abs(sim(opponent, dim, bright) - sim(grey, grey_dim, grey_bright)) < 0.1


def test_colour_weight_must_suit_the_eyes():
    with pytest.raises(ValueError, match="colour_weight"):
        dataclasses.replace(Givens.colour(), colour_weight=-0.1)
    with pytest.raises(ValueError, match="colour eyes"):
        Givens(encoder=OPPONENT, colour_weight=0.1)  # greyscale eyes
    with pytest.raises(ValueError, match="colour_weight"):
        Givens(channels=3, encoder=OPPONENT)
    with pytest.raises(ValueError, match="colour_weight"):
        Givens(channels=3, length2=6.0, colour_weight=0.1)  # today's encoder takes none


def test_colour_codes_are_unit_phasors():
    codes = Encoder(Givens.colour()).encode(torch.rand(4, 48), torch.arange(4))
    assert codes.shape == (4, 2048)
    assert torch.allclose(codes.abs(), torch.ones(4, 2048), atol=1e-5)


def test_atoms_are_deterministic_and_leave_the_vision_encoding_alone():
    g = Givens(seed=3)
    a, b = Atoms(g), Atoms(g)
    for name in ("letters", "position", "place", "text", "presence"):
        assert torch.equal(getattr(a, name), getattr(b, name))
    assert a.letters.shape == (26, 2048) and a.position.shape == (2048,)
    pix, s = torch.rand(5, 16), torch.arange(5)
    before = Encoder(g).encode(pix, s)
    Atoms(g)
    assert torch.equal(Encoder(g).encode(pix, s), before)


def test_turning_composes_and_distinct_turns_are_near_orthogonal():
    base = Atoms(Givens()).position
    ones = torch.ones(2048, dtype=torch.complex64)
    assert torch.allclose(turn(base, 0), ones)
    assert torch.allclose(turn(base, 3) * turn(base, -3), ones, atol=1e-5)
    many = turn(base, torch.arange(1, 6))
    assert many.shape == (5, 2048)
    cos = (many @ many.conj().T).real / 2048
    assert float((cos - torch.eye(5)).abs().max()) < 0.1


def test_presence_is_read_from_the_vector_within_one_percent():
    atoms = Atoms(Givens())
    gen = torch.Generator().manual_seed(0)
    total = torch.zeros(2048, dtype=torch.complex64)
    for _ in range(10):
        phase = torch.rand(1000, 2048, generator=gen) * 2 * math.pi
        total += torch.polar(torch.ones_like(phase), phase).sum(0) + 1000 * atoms.presence
    assert abs(float(amount_of(total, atoms.presence)) - 10_000) < 100
    assert abs(float(amount_of(project_out(total, atoms.presence), atoms.presence))) < 1.0


def test_recall_givens_have_defaults_and_round_trip():
    g = Givens(seed=4)
    assert (g.reach, g.recall_sharpness) == (2, 30.0)
    saved = json.loads(g.to_json())
    assert saved["reach"] == 2 and saved["recall_sharpness"] == 30.0
    assert Givens.from_json(g.to_json()) == g


def test_older_givens_json_without_recall_givens_still_loads():
    old = json.loads(Givens(seed=4).to_json())
    del old["reach"], old["recall_sharpness"]
    assert Givens.from_json(json.dumps(old)) == Givens(seed=4)


def test_nonsense_recall_givens_are_refused():
    with pytest.raises(ValueError, match="reach"):
        Givens(reach=-1)
    with pytest.raises(ValueError, match="recall_sharpness"):
        Givens(recall_sharpness=0.0)


def test_default_bands_split_d_as_the_spec_says():
    g = Givens()
    assert g.bands[0] == (1, 1034)
    assert [t for t, _ in g.bands[1:]] == [
        3,
        10,
        30,
        100,
        300,
        1_000,
        3_000,
        10_000,
        30_000,
        100_000,
        300_000,
        1_000_000,
        3_000_000,
    ]
    assert all(d == 78 for _, d in g.bands[1:]) and sum(d for _, d in g.bands) == 2048


def test_bands_scale_with_a_smaller_time_dim_and_survive_json():
    g = Givens(time_dim=256)
    assert sum(d for _, d in g.bands) == 256 and g.bands[0][0] == 1
    assert Givens(dim=256).time_dim == 2048  # Cliste's context has its own size
    again = Givens.from_json(g.to_json())
    assert again == g and isinstance(again.bands[0], tuple)


def test_bands_that_do_not_fill_d_are_refused():
    with pytest.raises(ValueError, match="add up"):
        Givens(bands=((1, 1000), (100, 1000)))
    with pytest.raises(ValueError, match="pure clock"):
        Givens(blend_from=1)


def test_new_givens_default_to_iteration_3():
    g = Givens()
    assert g.innate_vision is None and g.innate_sha256 is None
    assert g.word_space is False and g.space_ticks == 10


def test_innate_needs_colour_64_square_and_2048():
    ok = dict(innate_vision="innate-vision.pt", innate_sha256="a" * 64)
    colour = Givens.colour(seed=1)
    dataclasses.replace(colour, **ok)  # colour, 16 x 4 = 64, 2048: accepted
    with pytest.raises(ValueError, match="colour"):
        Givens(**ok)  # greyscale eyes
    with pytest.raises(ValueError, match="64"):
        dataclasses.replace(colour, **ok, grid=8)
    with pytest.raises(ValueError, match="2048"):
        dataclasses.replace(colour, **ok, dim=1024, time_dim=1024, bands=None)
    with pytest.raises(ValueError, match="sha256"):
        dataclasses.replace(colour, innate_vision="x.pt")


def test_word_space_givens_round_trip_through_json():
    g = Givens(word_space=True, space_ticks=12)
    assert Givens.from_json(g.to_json()) == g


def test_space_atom_leaves_the_other_atoms_unchanged():
    a = Atoms(Givens(seed=3))
    b = Atoms(Givens(seed=3, word_space=True))
    assert torch.equal(a.letters, b.letters) and torch.equal(a.text, b.text)
    assert torch.equal(a.presence, b.presence)
    assert torch.allclose(a.space.abs(), torch.ones_like(a.space.abs()))
    assert (a.space * a.letters.conj()).real.mean(1).abs().max() < 0.1  # unlike any letter


def test_the_dials_default_to_todays_behaviour():
    g = Givens()
    assert (g.belief_baseline, g.distinctiveness_by, g.replay_score) == (
        "every_scene",
        "significance",
        "signals",
    )
    assert (BASELINES[0], DISTINCTIVENESS_BY[0], REPLAY_SCORES[0]) == (
        "every_scene",
        "significance",
        "signals",
    )


def test_givens_written_before_the_dials_load_with_the_defaults():
    raw = json.loads(Givens().to_json())
    for key in ("belief_baseline", "distinctiveness_by", "replay_score"):
        del raw[key]
    g = Givens.from_json(json.dumps(raw))
    assert g == Givens()


@pytest.mark.parametrize("field", ["belief_baseline", "distinctiveness_by", "replay_score"])
def test_an_unknown_dial_value_is_refused(field):
    with pytest.raises(ValueError, match=field):
        Givens(**{field: "nonsense"})


@pytest.mark.parametrize("fade", [0.0, -0.5, 1.5])
def test_a_second_hand_fade_outside_zero_to_one_is_refused(fade):
    with pytest.raises(ValueError, match="second_fade"):
        Givens(second_fade=fade)


def test_the_dials_round_trip_through_json():
    g = Givens(
        belief_baseline="word_occasions", distinctiveness_by="size", replay_score="information_gain"
    )
    assert Givens.from_json(g.to_json()) == g


def test_the_brought_base_dial_defaults_to_subtracting_once():
    from cliste.core.givens import BROUGHT_BASES

    assert Givens().brought_base == BROUGHT_BASES[0] == "once"


def test_givens_written_before_the_brought_base_load_with_once():
    raw = json.loads(Givens().to_json())
    del raw["brought_base"]
    assert Givens.from_json(json.dumps(raw)) == Givens()


def test_an_unknown_brought_base_is_refused():
    with pytest.raises(ValueError, match="brought_base"):
        Givens(brought_base="nonsense")


def test_the_brought_base_round_trips_through_json():
    g = Givens(brought_base="scaled")
    assert Givens.from_json(g.to_json()) == g
