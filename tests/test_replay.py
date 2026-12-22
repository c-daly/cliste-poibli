import math

import torch

from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.replay import ReplayReport, replay


def frames_life(n, gap=4, seed=0, novel_at=None):
    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(seed)
    base = torch.rand(g.sensors, g.features, generator=gen)
    t = 0
    for i in range(n):
        m.tick(gap)
        t += gap
        f = base + 0.05 * torch.randn(g.sensors, g.features, generator=gen)
        if novel_at is not None and i == novel_at:
            f = torch.rand(g.sensors, g.features, generator=gen)
        m.perceive_frame(f.clamp(0, 1))
    return m, t


def test_reverse_replay_returns_the_recent_stretch_in_order():
    m, t = frames_life(30)
    rep = replay(m, 10, t, "uniform")
    assert rep.recent == list(range(20, 30))
    assert rep.recent_ticks == [4 * (r + 1) for r in rep.recent]


def test_surprise_ranks_the_novel_moment_first():
    m, t = frames_life(30, novel_at=27)
    rep = replay(m, 5, t, "signals")
    assert rep.recent[max(range(5), key=lambda i: rep.surprise[i])] == 27


def test_modes():
    m, t = frames_life(40)
    none = replay(m, 10, t, "none")
    assert isinstance(none, ReplayReport) and none.recent == [] and none.stretches == []
    uni = replay(m, 32, t, "uniform")
    assert uni.called == [] and set(uni.kinds) == {"random"} and len(uni.stretches) == 2
    sig = replay(m, 32, t, "signals")
    assert len(sig.called) >= 1 and all(c["row"] not in sig.recent for c in sig.called)


def test_replayed_reading_comes_back_as_unit_sequences():
    g = Givens(seed=2)
    m = Mind.born(g)
    word = [ord(c) - 97 for c in "thequickbrownfox"]
    for u in word:
        m.tick(5)
        m.perceive_reading(u)
    rep = replay(m, len(word), 5 * len(word), "uniform")
    assert word in rep.reading


def test_replay_on_a_young_mind():
    m = Mind.born(Givens(seed=2))
    assert replay(m, 25, 0, "signals").recent == []
    m2, t = frames_life(3)
    rep = replay(m2, 50, t, "signals")  # budget beyond Cliste's moments, nothing older to call up
    assert rep.recent == [0, 1, 2] and rep.called == []


def test_replayed_photo_scene_is_its_meaning():
    import dataclasses

    from cliste.codecs.innate import Innate, InnateNet
    from cliste.core.replay import _moments

    torch.manual_seed(0)
    g = dataclasses.replace(
        Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
    )
    m = Mind.born(g, "cpu", innate=Innate(InnateNet().state_dict(), "cpu"))
    for s in range(6):
        gen = torch.Generator().manual_seed(s)
        m.tick(g.photo_ticks)
        m.perceive_photo(
            torch.rand(g.sensors, g.features, generator=gen), [f"word{chr(97 + s)} dog"]
        )
    out = _moments(m, [2, 3], [0, 0], torch.zeros(m.episodes.size, dtype=torch.bool))
    for i, row in enumerate([2, 3]):
        scene, meaning = out["scene"][i], m.episodes.meanings[row]
        cos = (scene * meaning.conj()).real.sum() / (scene.norm() * meaning.norm())
        assert float(cos) > 0.999


def _word_space_life():
    """A word_space mind with innate vision: photos with a caption, then the caption read unit
    by unit, the space included. Returns Cliste and the row where each unit was first read."""
    import dataclasses

    from cliste.codecs.innate import Innate, InnateNet

    torch.manual_seed(0)
    g = dataclasses.replace(
        Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
    )
    m = Mind.born(g, "cpu", innate=Innate(InnateNet().state_dict(), "cpu"))
    for s in range(6):
        gen = torch.Generator().manual_seed(s)
        m.tick(g.photo_ticks)
        m.perceive_photo(torch.rand(g.sensors, g.features, generator=gen), ["a dog runs"])
    rows: dict[int, int] = {}
    for u in m.units.read_text("a dog runs"):
        m.tick(5)
        m.perceive_reading(u)
        rows.setdefault(u, m.episodes.size - 1)
    m.beliefs.grow_to(m.units.size)  # as replay does
    return m, rows


def test_reading_the_space_gives_replay_no_uncertainty(monkeypatch):
    from cliste.core import replay as rp

    m, rows = _word_space_life()
    space = m.units.space
    assert space == 26 and m.beliefs.size > space

    def nothing_brought(mind, blend, held=None):  # every moment brings nothing to mind
        n = len(blend)
        return torch.zeros(n, 1, dtype=torch.long), torch.zeros(n, 1)

    monkeypatch.setattr(rp, "_brought", nothing_brought)
    picked = [rows[space], rows[3], 0]  # the space read, d read, a photo
    out = rp._moments(m, picked, [0] * 3, torch.zeros(m.episodes.size, dtype=torch.bool))
    assert out["read"] == [True, True, False] and out["unit"][:2] == [space, 3]
    # a space reading moment is as uncertain as a moment holding no units
    assert out["unc"][0] == out["unc"][2] == 0.0
    assert out["unc"][1] > 0.0  # a letter read still counts


def test_the_space_is_never_brought_to_mind():
    from cliste.core import replay as rp

    m, rows = _word_space_life()
    space = m.units.space
    bound = m.units.bound()
    # Cliste's average moment with the space, or the space and d, most strongly in mind
    usual = m.episodes.bank.mean(0)
    blend = usual + torch.stack([bound[space], bound[space] + bound[3], bound[3]])
    index, weight = rp._brought(m, blend)
    assert space not in index[weight > 0].tolist()
    # nor in any moment of Cliste's life, settled as replay settles it
    every = torch.arange(m.episodes.size)
    settled, _, _ = rp._settle_content(m, m.episodes.bank[every], every)
    index, weight = rp._brought(m, settled)
    assert space not in index[weight > 0].tolist()
    out = rp._moments(
        m, every.tolist(), [0] * len(every), torch.zeros(len(every), dtype=torch.bool)
    )
    for units, read, unit in zip(out["units"], out["read"], out["unit"]):
        brought = units.tolist()[:-1] if read else units.tolist()
        assert space not in brought


def _gain_parts(n, w, far_scene=False, k_units=1):
    """One moment, k_units units with evidence n and weight w; the scene equals each unit's
    mean (far_scene False) or is an unrelated scene (True)."""
    from cliste.core.replay import information_gain

    m = Mind.born(Givens(seed=2))
    d = m.givens.dim
    gen = torch.Generator().manual_seed(3)
    mean = torch.polar(torch.ones(d), torch.rand(d, generator=gen) * 6.2832) / d**0.5
    other = torch.polar(torch.ones(d), torch.rand(d, generator=gen) * 6.2832)
    scene = other if far_scene else mean * d**0.5
    units = torch.arange(k_units)[None]
    weights = torch.full((1, k_units), float(w))
    inside = torch.ones(1, k_units, dtype=torch.bool)
    ev = torch.full((k_units,), float(n))
    means = mean[None].expand(k_units, -1)
    base = torch.zeros(d, dtype=torch.complex64)
    return information_gain(m, scene[None], units, weights, inside, ev, means, base)


def test_a_unit_seen_thousands_of_times_offers_almost_nothing():
    s_the, c_the = _gain_parts(5000, 1.0, far_scene=True)
    s_new, c_new = _gain_parts(2, 1.0, far_scene=True)
    assert float((s_the + c_the).sum()) < 0.01 * float((s_new + c_new).sum())


def test_the_gain_is_linear_in_how_strongly_a_unit_is_brought_to_mind():
    a = sum(t.sum() for t in _gain_parts(3, 0.1, far_scene=True))
    b = sum(t.sum() for t in _gain_parts(3, 0.2, far_scene=True))
    assert torch.isclose(b, 2 * a, rtol=1e-5)


def test_a_scene_far_from_what_a_unit_means_teaches_more_than_one_it_already_holds():
    near = sum(t.sum() for t in _gain_parts(20, 1.0, far_scene=False))
    far = sum(t.sum() for t in _gain_parts(20, 1.0, far_scene=True))
    assert far > 2 * near


def test_a_faint_unit_with_much_to_teach_outscores_a_strong_unit_with_little():
    faint = sum(t.sum() for t in _gain_parts(1, 0.1, far_scene=True))
    strong = sum(t.sum() for t in _gain_parts(1000, 0.9, far_scene=True))
    assert faint > strong


def test_units_outside_and_moments_without_a_scene_give_nothing():
    from cliste.core.replay import information_gain

    m = Mind.born(Givens(seed=2))
    d = m.givens.dim
    scene = torch.polar(torch.ones(d), torch.zeros(d))
    s, c = information_gain(
        m, scene[None], torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]]),
        torch.tensor([[False, False]]), torch.tensor([0.0, 3.0]),
        torch.zeros(2, d, dtype=torch.complex64), torch.zeros(d, dtype=torch.complex64),
    )  # fmt: skip
    assert float(s.abs().sum() + c.abs().sum()) == 0.0
    nan = torch.full((1, d), float("nan"), dtype=torch.complex64)  # a scene that is not there
    s, c = information_gain(
        m, nan, torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]]),
        torch.tensor([[False, False]]), torch.tensor([0.0, 3.0]),
        torch.zeros(2, d, dtype=torch.complex64), torch.zeros(d, dtype=torch.complex64),
    )  # fmt: skip
    assert torch.equal(s, torch.zeros_like(s)) and torch.equal(c, torch.zeros_like(c))


def test_replay_draws_by_gain_when_cliste_dial_says_so():
    from cliste.core import replay as rp

    m, _ = _word_space_life()
    m.set_dials(replay_score="information_gain")
    rows = list(range(m.episodes.size))
    out = rp._moments(m, rows, [0] * len(rows), torch.zeros(m.episodes.size, dtype=torch.bool))
    assert len(out["gain"]) == len(rows) and max(out["gain"]) > 0
    report = rp.replay(m, 6, m.now_tick())
    assert len(report.gain) == len(report.recent)


def test_under_the_default_dial_the_gain_is_not_computed():
    from cliste.core import replay as rp

    m, _ = _word_space_life()
    rows = list(range(m.episodes.size))
    out = rp._moments(m, rows, [0] * len(rows), torch.zeros(m.episodes.size, dtype=torch.bool))
    assert set(out["gain"]) == {0.0}


def test_a_young_mind_replays_under_the_gain_without_error():
    m = Mind.born(Givens(seed=2, replay_score="information_gain"))
    frames = torch.rand(3, m.givens.sensors, m.givens.features)
    for f in frames:
        m.tick(10)
        m.perceive_frame(f)
    report = replay(m, 3, m.now_tick())
    assert len(report.gain) == len(report.recent)


def test_a_mind_that_only_read_has_no_scenes_and_no_gain_but_replays():
    from cliste.core import replay as rp

    m = Mind.born(Givens(seed=2, replay_score="information_gain"))
    for unit in m.units.read_text("a dog runs"):
        m.tick(10)
        m.perceive_reading(unit)
    m.beliefs.grow_to(m.units.size)
    rows = list(range(m.episodes.size))
    out = rp._moments(m, rows, [0] * len(rows), torch.zeros(len(rows), dtype=torch.bool))
    assert all(math.isfinite(x) for x in out["gain"])
    assert [x for x, sc in zip(out["gain"], out["scene"]) if sc is None] == [0.0] * sum(
        sc is None for sc in out["scene"]
    )
    assert any(sc is None for sc in out["scene"])
    replay(m, 6, m.now_tick())


def test_settling_says_how_much_it_recalled():
    from cliste.core import replay as rp

    m, _ = _word_space_life()
    every = torch.arange(m.episodes.size)
    _, _, held = rp._settle_content(m, m.episodes.bank[every], every)
    # the sum of the passes' best fits: at least 0, at most one per pass
    assert held.shape == (len(every),)
    assert bool((held >= 0).all()) and bool((held <= m.givens.chain_passes + 1e-5).all())


def test_by_default_the_average_moment_is_subtracted_once_whatever_was_recalled():
    from cliste.core import replay as rp

    m, _ = _word_space_life()
    twice = 2 * m.episodes.bank.mean(0)[None]  # two average moments' worth of recall
    held = torch.tensor([2.0])
    i0, w0 = rp._brought(m, twice)
    i1, w1 = rp._brought(m, twice, held)
    assert torch.equal(i0, i1) and torch.equal(w0, w1)
    assert float(w0.sum()) > 0  # what is common in every moment comes to mind


def test_scaled_subtracts_the_average_moment_as_often_as_recall_held_one():
    from cliste.core import replay as rp

    m, _ = _word_space_life()
    usual = m.episodes.bank.mean(0)[None]
    held = torch.tensor([2.0])
    # two average moments recalled, with d a little more present than usual
    blend = 2 * usual + 0.5 * m.units.bound()[3][None]
    i_once, w_once = rp._brought(m, blend, held)
    m.set_dials(brought_base="scaled")
    i_scaled, w_scaled = rp._brought(m, blend, held)
    # once: the caption's common letters stay in mind beside d and share the weight
    assert int(i_once[0, 0]) == 3 and float(w_once[0, 0]) < 0.5
    # scaled: what is common is taken off as often as it was recalled, and d stands out
    assert int(i_scaled[0, 0]) == 3 and float(w_scaled[0, 0]) > 0.5
