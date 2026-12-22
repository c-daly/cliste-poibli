"""Tests for the whole-branch review's Important findings (iteration 3)."""

import torch

from cliste.core import recall, snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.replay import _visions, reading_units
from cliste.life.runner import Life
from cliste.observer.log import ObserverLog


def test_a_one_unit_caption_photo_is_not_reading_but_a_reading_moment_is():
    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(0)
    m.tick(200)
    m.perceive_photo(torch.rand(g.sensors, g.features, generator=gen), ["q"])
    m.tick(200)
    m.perceive_reading(ord("q") - 97)
    _, read = reading_units(m, m.episodes.bank[:2])
    assert read.tolist() == [False, True]


def test_replay_takes_the_caption_out_of_a_photo_moment():
    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(0)
    pix = torch.rand(g.sensors, g.features, generator=gen)
    m.tick(200)
    m.perceive_photo(pix, ["a dog runs in the snow"])
    content = m.episodes.bank[:1]
    vision = m.encoder.encode(pix, torch.arange(g.sensors)).sum(0)
    bound = m.units.bound()
    before = float((bound.conj() @ content[0]).real.abs().max()) / g.dim
    (residual,) = _visions(m, [content])
    v = residual[0]
    after = float((bound.conj() @ v).real.abs().max()) / g.dim
    assert after < 0.25 * before

    def like_vision(x):
        return float((x * vision.conj()).real.sum() / (x.norm() * vision.norm()))

    assert like_vision(v) > 0.95  # no time is mixed into a moment's content any more


def test_a_resumed_life_keeps_time_from_the_moment_cliste_holds(tmp_path):
    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    life = Life(snapshot.load(home), home)
    life.read("abcdefghij", "a.txt")
    life.end()
    log = ObserverLog(home)
    held = log.moments()[-1]
    # a crashed run logged moments Cliste's snapshot does not hold
    log.append("moment", row=held["row"] + 1, age=held["age"] + 1, source="x", tick=99_999)
    again = Life(snapshot.load(home), home)
    assert again.ticks == held["tick"]
    assert again._slept_at <= again.age


def test_ahead_on_some_dims_equals_ahead_sliced():
    from cliste.core.context import Context

    c = Context(Givens(seed=3))
    ts = torch.tensor([0, 5, 1_200_000])
    assert torch.allclose(c.ahead(ts, c.clock), c.ahead(ts)[:, c.clock])
    assert torch.allclose(c.ahead(7, c.clock), c.ahead(7)[c.clock])


def test_cliste_reads_elapsed_time_from_its_own_clock():
    m = Mind.born(Givens(seed=2))
    assert m.now_tick() == 0
    m.tick(12_345)
    assert m.now_tick() == 12_345
    m.tick(1_200_000)
    assert m.now_tick() == 1_212_345


def test_episode_ticks_are_recoverable_from_context_across_restart(tmp_path, planted):
    m = Mind.born(Givens(seed=2))
    for f in planted[0][:5]:
        m.tick(4)
        m.perceive_frame(f)
    assert recall.when_of(m, m.episodes.times, 0, m.now_tick()).tolist() == [4, 8, 12, 16, 20]
    m.tick(200)
    m.perceive_frame(planted[0][5])
    expected = [4, 8, 12, 16, 20, 220]
    assert recall.when_of(m, m.episodes.times, 0, m.now_tick()).tolist() == expected
    path = snapshot.save(m, tmp_path)
    assert not any("time" in p.name and p.name != "context.pt" for p in path.iterdir())
    restored = snapshot.load(tmp_path)
    ticks = recall.when_of(restored, restored.episodes.times, 0, restored.now_tick())
    assert ticks.tolist() == expected


def test_picture_recall_does_not_depend_on_when_cliste_saw(planted):
    """Time lives in its own block, so a picture cue meets the same memories whenever they
    happened: the same life lived at another pace recalls the same way (now term off)."""
    from cliste.core.associate import associate

    lives = []
    for gap in (4, 200):
        m = Mind.born(Givens(seed=2))
        for f in planted[0][:30]:
            m.tick(gap)
            m.perceive_frame(f)
        lives.append(m)
    cue = torch.arange(0, 3)
    a, b = (
        associate(m, cue, planted[0][7][cue], whole=True, units=False, now=False) for m in lives
    )
    assert [r for r, _ in a.recalled] == [r for r, _ in b.recalled]
    assert torch.allclose(a.pixels, b.pixels)
