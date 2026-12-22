import random

import torch

from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.recall import context_of, moment_at, settle, step, what_came_next, when_of


def frame_life(n, gaps, seed=0):
    """A newborn that saw n distinct random frames, gaps[i] ticks before frame i."""
    g = Givens(seed=2)
    m = Mind.born(g)
    gen = torch.Generator().manual_seed(seed)
    frames, ticks, t = [], [], 0
    for i in range(n):
        m.tick(gaps[i % len(gaps)])
        t += gaps[i % len(gaps)]
        f = torch.rand(g.sensors, g.features, generator=gen)
        m.perceive_frame(f)
        frames.append(f)
        ticks.append(t)
    return m, frames, ticks


def vision(m, f):
    return m.encoder.encode(f, torch.arange(m.givens.sensors)).sum(0)


def test_a_moment_tells_when_it_happened():
    m, _, ticks = frame_life(30, [4, 200, 5, 37])
    got = when_of(m, m.episodes.times, 0, ticks[-1])
    assert got.tolist() == ticks


def test_the_moment_at_a_tick_is_the_one_written_then():
    m, _, ticks = frame_life(30, [4, 200, 5, 37])
    assert moment_at(m, torch.tensor(ticks)).tolist() == list(range(30))


def test_stepping_finds_the_next_and_previous_moment_at_uneven_paces():
    m, _, ticks = frame_life(30, [4, 200, 5, 37, 1000])
    hi = ticks[-1]
    for i in range(29):
        ahead = step(m, i, ticks[i], context_of(m, i), 1, 0, hi)
        back = step(m, i + 1, ticks[i + 1], context_of(m, i + 1), -1, 0, hi)
        assert ahead is not None and ahead[:2] == (i + 1, ticks[i + 1])
        assert back is not None and back[:2] == (i, ticks[i])
    assert step(m, 29, hi, context_of(m, 29), 1, 0, hi) is None
    assert torch.allclose(context_of(m, 7), m.episodes.times[7])  # exact: its own block


def test_reverse_stepping_from_now_walks_cliste_whole_life():
    m, _, ticks = frame_life(30, [4, 200, 5, 37, 1000])
    row, t, c = 29, ticks[-1], m.context.vector
    seen = [row]
    while (s := step(m, row, t, c, -1, 0, ticks[-1])) is not None:
        row, t, c = s
        seen.append(row)
    assert seen == list(range(29, -1, -1))


def test_settling_on_unique_moments_recalls_what_came_next():
    m, frames, ticks = frame_life(40, [4])
    starts = list(range(0, 36))
    items = [torch.stack([vision(m, frames[s + j]) for s in starts]) for j in range(2)]
    back = torch.tensor([[ticks[s + 1] - ticks[s + j] for j in range(2)] for s in starts])
    got = what_came_next(m, items, back, 1, ticks[-1])
    assert [r[0] for r in got] == [s + 2 for s in starts]


def test_longer_cues_disambiguate_a_small_vocabulary():
    g = Givens(seed=2)
    m = Mind.born(g)
    rnd = random.Random(0)
    seq = [rnd.randrange(26) for _ in range(300)]
    for u in seq:
        m.tick(5)
        m.perceive_reading(u)
    t_end = 5 * len(seq)

    def accuracy(k):
        starts = list(range(10, 280, 3))
        items = [torch.stack([m.reading_content(seq[s + j]) for s in starts]) for j in range(k)]
        back = torch.tensor([[5 * (k - 1 - j) for j in range(k)] for s in starts])
        got = what_came_next(m, items, back, 1, t_end)
        return sum(r[0] == s + k for r, s in zip(got, starts) if r) / len(starts)

    one, four = accuracy(1), accuracy(4)
    assert four >= 0.8 and one <= 0.5, (one, four)


def test_settle_returns_one_context_per_cue():
    m, frames, ticks = frame_life(10, [4])
    items = [torch.stack([vision(m, frames[3]), vision(m, frames[6])])]
    est = settle(m, items, [0])
    assert est.shape == (2, 2048)
