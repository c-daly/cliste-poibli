import dataclasses

import pytest
import torch

from cliste.core.givens import Givens, amount_of
from cliste.codecs.innate import Innate, InnateNet
from cliste.core.mind import Mind


def photo(value, g, gen, jitter=0.02):
    return (value + jitter * torch.randn(g.sensors, g.features, generator=gen)).clamp(0, 1)


def test_a_newborn_mind_is_empty():
    m = Mind.born(Givens(seed=2))
    assert (m.appearances.size, m.units.size, m.episodes.size, m.beliefs.size) == (0, 26, 0, 0)


def test_a_frame_is_its_vision_and_its_context_kept_apart(planted):
    m = Mind.born(Givens(seed=2))
    at_birth = m.context.vector.clone()
    assert m.perceive_frame(planted[0][0]) == 0
    vision = m.encoder.encode(planted[0][0], torch.arange(256)).sum(0)
    assert torch.allclose(m.episodes.bank[0], vision)  # no time in the content block
    assert torch.allclose(m.episodes.times[0], at_birth)  # Cliste's context then, in its own block
    assert len(m.episodes.descriptions) == 0
    assert abs(float(amount_of(m.beliefs.average, m.atoms.presence)) - 1) < 0.05


def test_a_photo_holds_vision_and_text_at_equal_strength():
    g = Givens(seed=2)
    m, gen = Mind.born(g), torch.Generator().manual_seed(0)
    pix = photo(0.6, g, gen)
    moment = m.perceive_photo(pix, ["A dog runs.", "a dog", "123 !!"])
    vision = m.encoder.encode(pix, torch.arange(256)).sum(0)
    text = m.episodes.bank[0] - vision
    assert abs(float(text.norm() / vision.norm()) - 1) < 1e-3
    assert len(moment.read) == 2 and len(m.episodes.descriptions) == 2
    assert m.beliefs.size == m.units.size
    ev = m.beliefs.evidence()
    assert abs(float(ev[ord("d") - 97]) - 1) < 0.05 and abs(float(ev[ord("z") - 97])) < 0.05


def test_a_photo_without_letters_is_vision_only():
    g = Givens(seed=2)
    m, gen = Mind.born(g), torch.Generator().manual_seed(0)
    pix = photo(0.4, g, gen)
    moment = m.perceive_photo(pix, ["123", "", "!!"])
    assert moment.read == [] and len(m.episodes.descriptions) == 0
    assert torch.allclose(m.episodes.bank[0], m.encoder.encode(pix, torch.arange(256)).sum(0))


@pytest.mark.parametrize("blend_scale", [0.0, 1.0])
def test_a_moment_is_written_with_the_context_before_any_historical_blend(planted, blend_scale):
    m = Mind.born(Givens(seed=2, blend_scale=blend_scale))
    m.tick(5)
    before = m.context.vector.clone()
    m.perceive_frame(planted[0][0])
    clock = m.context.clock
    assert torch.allclose(m.episodes.times[0], before)
    assert torch.allclose(before[clock], m.context.ahead(5)[clock], atol=1e-5)
    if blend_scale:
        assert not torch.allclose(m.context.vector[~clock], before[~clock])
    else:
        assert torch.equal(m.context.vector, before)


def test_a_reading_moment_is_one_unit_at_a_vision_parts_norm():
    g = Givens(seed=2)
    m = Mind.born(g)
    row = m.perceive_reading(ord("q") - 97)
    content = m.reading_content(ord("q") - 97)
    assert row == 0
    assert abs(float(content.norm()) - (g.sensors * g.dim) ** 0.5) < 1e-1
    assert torch.allclose(m.episodes.bank[0], content)
    assert m.beliefs.size == 0 or float(m.beliefs.evidence().sum()) == 0  # no scene, no belief


def test_patches_of_the_wrong_shape_are_refused():
    m = Mind.born(Givens(seed=2))
    with pytest.raises(ValueError, match="expected patches"):
        m.perceive_frame(torch.zeros(10, 16))


def test_colour_minds_see_three_channels():
    m = Mind.born(Givens.colour(seed=2))
    m.perceive_photo(torch.rand(256, 48), ["red"])
    assert m.appearances.size == 256 and m.episodes.size == 1


def innate():
    torch.manual_seed(0)
    return Innate(InnateNet().state_dict(), "cpu")


innate = pytest.fixture(innate)


def _givens():
    g = Givens.colour(seed=1)
    return dataclasses.replace(
        g, innate_vision="innate-vision.pt", innate_sha256="a" * 64, word_space=True
    )


def _patches(g, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(g.sensors, g.features, generator=gen)


def test_born_with_innate_vision_needs_it(innate):
    with pytest.raises(ValueError, match="innate"):
        Mind.born(_givens(), "cpu")
    Mind.born(_givens(), "cpu", innate=innate)


def test_photo_meaning_reaches_exactly_the_units_read(innate):
    g = _givens()
    m = Mind.born(g, "cpu", innate=innate)
    p = _patches(g, 1)
    mom = m.perceive_photo(p, ["ab cd"])
    meaning = m.meaning_of(p)
    assert torch.allclose(m.episodes.meanings[mom.row], meaning)
    read = {u for r in mom.read for u in r if u != m.units.space}
    sums = m.beliefs.first_sums
    for u in range(m.units.size):
        has = float(sums[u].abs().sum()) > 0
        assert has == (u in read), u


def test_photo_with_no_words_still_has_meaning(innate):
    g = _givens()
    m = Mind.born(g, "cpu", innate=innate)
    mom = m.perceive_photo(_patches(g, 2), ["... , \u0021"])
    assert mom.read == [] and float(m.beliefs.first_sums.abs().sum()) == 0
    assert float(m.episodes.meanings[mom.row].abs().sum()) > 0
    assert float(m.beliefs.average.abs().sum()) > 0


def test_frames_and_photos_feed_cliste_average_scene_from_meaning(innate):
    g = _givens()
    m = Mind.born(g, "cpu", innate=innate)
    p = _patches(g, 3)
    m.perceive_frame(p)
    avg = m.beliefs.average_scene()
    target = m.meaning_of(p) / 2048**0.5
    cos = (avg * target.conj()).real.sum() / (avg.norm() * target.norm())
    assert float(cos) > 0.99


def test_reading_moments_have_zero_meaning(innate):
    m = Mind.born(_givens(), "cpu", innate=innate)
    row = m.perceive_reading(0)
    assert float(m.episodes.meanings[row].abs().sum()) == 0


def test_a_mind_without_innate_behaves_as_iteration_3():
    m = Mind.born(Givens.colour(seed=1), "cpu")
    assert m.innate is None and m.meaning_of(torch.rand(256, 48)) is None


def test_set_dials_changes_cliste_givens_and_beliefs_together():
    m = Mind.born(Givens(seed=2))
    m.set_dials(
        belief_baseline="word_occasions", distinctiveness_by="size", replay_score="information_gain"
    )
    assert m.givens.replay_score == "information_gain"
    assert (m.beliefs.baseline, m.beliefs.distinctiveness_by) == ("word_occasions", "size")
