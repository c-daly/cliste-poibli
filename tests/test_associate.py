import dataclasses

import pytest
import torch

from cliste.core.associate import (
    NothingToRecall,
    associate,
    associate_text,
    near_squares,
    neighbourhood_answers,
)
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.sleep import sleep
from cliste.core.text import letters_of


@pytest.fixture
def watched(planted):
    m = Mind.born(Givens(seed=2))
    for f in planted[0][:120]:
        m.perceive_frame(f)
    return m


def test_a_cue_recalls_what_went_with_it(watched, planted):
    frames, _, _, patterns = planted
    for pattern, partner in (("A", "B"), ("C", "D")):
        x = frames[130].clone()
        x[0] = patterns[pattern]
        r = associate(watched, torch.tensor([0]), x[[0]], targets=torch.tensor([1]))
        assert float((r.pixels[0].cpu() - patterns[partner]).abs().mean()) < 0.1
        assert r.recalled and all(0 <= row < 120 for row, _ in r.recalled)


def photo(value, gen):
    return (value + 0.02 * torch.randn(256, 16, generator=gen)).clamp(0, 1)


# Bright and dark captions use the same letters in different orders, so only Cliste's units can
# tell them apart. Assertions use Cliste's own segmentation (whatever units sleep made), not
# presumed spellings.
# Episodes keep the units Cliste read them in; a cue in later units reaches early
# (letter-level) memories only through shared letters.
@pytest.fixture
def lived_photos():
    m, gen = Mind.born(Givens(seed=2)), torch.Generator().manual_seed(0)
    for _ in range(60):
        m.perceive_photo(photo(0.85, gen), ["snow", "snow now"])
        m.perceive_photo(photo(0.15, gen), ["owns", "owns won"])
    sleep(m)
    for _ in range(40):  # Cliste continues: these memories are read with the new units
        m.perceive_photo(photo(0.85, gen), ["snow", "snow now"])
        m.perceive_photo(photo(0.15, gen), ["owns", "owns won"])
    return m, gen


def units_of(m, texts):
    return {s for t in texts for s in m.units.spellings(m.units.read(letters_of(t)))}


def test_words_bring_their_pictures_to_mind(lived_photos):
    m, _ = lived_photos
    bright_r = associate_text(m, "snow now", targets=torch.arange(32))
    dark_r = associate_text(m, "owns won", targets=torch.arange(32))
    assert float(bright_r.pixels.mean()) - float(dark_r.pixels.mean()) >= 0.3
    assert bright_r.read  # the units Cliste read the cue as


def test_a_picture_brings_its_words_to_mind(lived_photos):
    m, gen = lived_photos
    bright_only = units_of(m, ["snow", "snow now"]) - units_of(m, ["owns", "owns won"])
    dark_only = units_of(m, ["owns", "owns won"]) - units_of(m, ["snow", "snow now"])
    assert bright_only and dark_only  # the classes differ in Cliste's units
    cue = torch.arange(64)
    r = associate(m, cue, photo(0.85, gen)[cue], targets=torch.arange(64, 256))
    names = [n for n, _ in r.units]
    assert any(n in bright_only for n in names[:5]), (names, bright_only, dark_only)
    assert not any(n in dark_only for n in names[:5])


def test_a_cue_cliste_cannot_read_or_an_empty_mind_is_a_clear_error(lived_photos):
    m, _ = lived_photos
    with pytest.raises(ValueError, match="no letters"):
        associate_text(m, "123 !!")
    empty = Mind.born(Givens(seed=2))
    with pytest.raises(NothingToRecall):
        associate_text(empty, "snow")
    with pytest.raises(NothingToRecall):
        associate(empty, torch.tensor([0]), torch.zeros(1, 16))


SMALL = Givens(seed=2, grid=4)  # a 4x4 retina keeps decoding cheap


def halves(left, right, gen):
    """A 4x4-sensor frame: sensors in columns 0-1 at `left`, columns 2-3 at `right`."""
    x = torch.empty(16, 16)
    for s in range(16):
        x[s] = left if s % 4 < 2 else right
    return (x + 0.02 * torch.randn(16, 16, generator=gen)).clamp(0, 1)


def two_scenes_mind(givens):
    m, gen = Mind.born(givens), torch.Generator().manual_seed(0)
    for _ in range(20):
        m.perceive_frame(halves(0.9, 0.1, gen))  # scene A: bright left, dark right
        m.perceive_frame(halves(0.1, 0.9, gen))  # scene B: dark left, bright right
    return m, gen


@pytest.fixture
def two_scenes():
    return two_scenes_mind(dataclasses.replace(SMALL, reach=1))


CUE = torch.tensor([0, 4, 8, 12, 7, 11])  # all of column 0, and column 3 in rows 1 and 2
RIGHT = torch.tensor([2, 3, 6, 10, 14, 15])  # the hidden squares in columns 2-3


def test_a_scene_never_seen_is_composed_from_pieces_of_different_memories(two_scenes):
    m, gen = two_scenes
    x = halves(0.9, 0.9, gen)  # bright on both sides: neither memory as a whole
    local = associate(m, CUE, x[CUE], targets=RIGHT, units=False)
    whole = associate(m, CUE, x[CUE], targets=RIGHT, units=False, whole=True)
    # every right-half hidden square has only right-half shown squares within reach 1, so it
    # recalls scene B there; one whole-scene blend matches scene A (four shown squares to two)
    assert float(local.pixels.mean()) > 0.7
    assert float(whole.pixels.mean()) < 0.3


def test_with_reach_over_the_whole_eye_neighbourhood_recall_is_whole_scene_recall():
    m, gen = two_scenes_mind(dataclasses.replace(SMALL, reach=3, recall_sharpness=100.0))
    x = halves(0.9, 0.9, gen)
    local = associate(m, CUE, x[CUE], units=False)
    whole = associate(m, CUE, x[CUE], units=False, whole=True)
    assert torch.equal(local.looks, whole.looks)
    assert torch.allclose(local.pixels, whole.pixels, atol=1e-5)


def test_a_hidden_square_with_no_shown_square_in_reach_uses_the_whole_cue(two_scenes):
    m, _ = two_scenes  # reach 1
    # target 1 (row 0, col 1) is next to shown square 0 but two columns from shown square 3;
    # target 15 (row 3, col 3) is near neither, so it uses both
    near = near_squares(m, torch.tensor([0, 3]), torch.tensor([1, 15]))
    assert near.tolist() == [[True, False], [True, True]]


def test_a_picture_cue_recalls_the_same_moments_and_words_either_way(lived_photos):
    m, gen = lived_photos
    cue, targets = torch.arange(64), torch.arange(64, 256)
    x = photo(0.85, gen)
    local = associate(m, cue, x[cue], targets=targets)
    whole = associate(m, cue, x[cue], targets=targets, whole=True)
    assert local.recalled and local.recalled == whole.recalled
    assert local.units and local.units == whole.units


def test_neighbourhood_answers_do_not_depend_on_the_chunk(two_scenes):
    m, gen = two_scenes
    x = halves(0.9, 0.9, gen)
    codes = m.encoder.encode(x[CUE], CUE)
    targets = torch.tensor([1, 2, 3, 5, 6, 9, 10, 13, 14, 15])
    near = near_squares(m, CUE, targets)
    a = neighbourhood_answers(m.episodes.bank, codes, near, 30.0, chunk=3)
    b = neighbourhood_answers(m.episodes.bank, codes, near, 30.0)
    assert a.shape == (10, m.givens.dim)
    assert torch.allclose(a, b, atol=1e-5)


def test_a_cue_covering_every_sensor_leaves_nothing_to_answer(two_scenes):
    m, gen = two_scenes
    x = halves(0.9, 0.1, gen)
    r = associate(m, torch.arange(16), x, units=False)
    assert r.pixels.shape == (0, 16) and r.looks.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_neighbourhood_recall_runs_on_the_gpu():
    m = Mind.born(dataclasses.replace(SMALL, reach=1), "cuda")
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        m.perceive_frame(halves(0.9, 0.1, gen))
    cue = torch.tensor([0, 5])
    r = associate(m, cue, halves(0.9, 0.1, gen)[cue], units=False)
    assert r.pixels.device.type == "cuda" and r.pixels.shape == (14, 16)


def test_a_chain_reaches_what_only_a_second_step_can():
    """Look P was seen with letters xyz; letters xyz were also read with q (another look). A
    cue of P brings q to mind only through xyz: chain 2, not chain 1."""
    from cliste.core.associate import chain_steps, units_brought_to_mind

    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(0)
    P = torch.rand(g.sensors, g.features, generator=gen)
    Q = torch.rand(g.sensors, g.features, generator=gen)
    m.tick(200)
    m.perceive_photo(P, ["xyz"])
    m.tick(200)
    m.perceive_photo(Q, ["xyz qqqq"])
    for k in range(12):  # other moments, so "beyond the average" means something
        m.tick(200)
        other = torch.rand(g.sensors, g.features, generator=gen)
        m.perceive_photo(other, ["abcd efg" if k % 2 else "hij klm"])
    cue = m.encoder.encode(P, torch.arange(g.sensors)).sum(0)
    steps = chain_steps(m, cue, 2)
    first = [u for u, _ in units_brought_to_mind(m, steps[0][0], top=4)]
    second = [u for u, _ in units_brought_to_mind(m, steps[1][0], top=4)]
    assert "q" not in first and "q" in second


def test_the_now_term_favours_cliste_current_stretch(planted):
    frames = planted[0]
    g = Givens(seed=2, now_from=1000)
    m = Mind.born(g)
    for f in frames[:40]:  # an old stretch
        m.tick(4)
        m.perceive_frame(f)
    m.tick(500_000)
    for f in frames[:40]:  # the same sights again, in Cliste's current stretch of experience
        m.tick(4)
        m.perceive_frame(f)
    cue_s = torch.arange(0, 3)
    with_now = associate(m, cue_s, frames[5][cue_s], whole=True, now_gamma=30.0, units=False)
    without = associate(m, cue_s, frames[5][cue_s], whole=True, now_gamma=0.0, units=False)

    def recent(rec):
        return sum(w for r, w in rec if r >= 40)

    assert recent(with_now.recalled) > recent(without.recalled)


def test_a_chain_reaches_a_moment_related_only_by_time():
    """P was seen just before an unrelated look Q; much later, other sights. A cue of P recalls
    P's moment first, and through its context the moment beside it in time: Q."""
    from cliste.core.associate import chain_steps

    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(0)
    P = torch.rand(g.sensors, g.features, generator=gen)
    Q = torch.rand(g.sensors, g.features, generator=gen)
    m.tick(4)
    m.perceive_frame(P)
    m.tick(4)
    m.perceive_frame(Q)  # row 1: nothing like P, but right after it
    for _ in range(20):
        m.tick(1000)
        m.perceive_frame(torch.rand(g.sensors, g.features, generator=gen))
    cue = m.encoder.encode(P, torch.arange(g.sensors)).sum(0)
    steps = chain_steps(m, cue, 2)
    assert steps[0][1][0][0] == 0  # P's own moment first
    assert steps[1][1][0][0] == 1  # then, by time, the moment beside it


def test_text_cue_reads_words(monkeypatch):
    m = Mind.born(dataclasses.replace(Givens(), word_space=True), "cpu")
    m.perceive_photo(torch.rand(m.givens.sensors, m.givens.features), ["a red dog"])
    dd = m.units.add_join(3, 3)  # "d" + "d": only letters run together across "red dog"
    assert dd in m.units.read("areddog")  # the letters-only reading would use it
    seen: list[list[int]] = []
    real = m.units.bundle
    monkeypatch.setattr(m.units, "bundle", lambda ids: seen.append(list(ids)) or real(ids))
    associate_text(m, "A red, dog!")
    assert seen[0] == [u for u in m.units.read_text("a red dog") if u != m.units.space]
    assert dd not in seen[0]
