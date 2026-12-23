import math

import torch

from cliste.core.context import Context
from cliste.core.givens import Givens


def test_ahead_composes_and_turns_back():
    c = Context(Givens(seed=3))
    assert torch.allclose(c.ahead(3) * c.ahead(5), c.ahead(8), atol=1e-5)
    ones = torch.ones(2048, dtype=torch.complex64)
    assert torch.allclose(c.ahead(-4) * c.ahead(4), ones, atol=1e-5)
    batch = c.ahead(torch.tensor([0, 7]))
    assert batch.shape == (2, 2048) and torch.allclose(batch[1], c.ahead(7), atol=1e-6)


def test_ahead_is_exact_after_millions_of_ticks():
    c = Context(Givens(seed=3))
    for _ in range(6000):  # a 6,000-photo life, 200 ticks a glance
        c.tick(200)
    exact = c.ahead(1_200_000)
    err = (c.vector[c.clock] * exact[c.clock].conj()).angle().abs().max()
    assert float(err) < 1e-3


def test_tick_retains_original_double_precision_update_and_subset_of_bands():
    c = Context(Givens(seed=19))
    original = c.state()["vector"].clone()
    for step in (19, 1_200_000, 7, 13):
        phase = torch.remainder(c.base * step, 2 * math.pi)
        rotated = original * torch.polar(torch.ones_like(phase), phase)
        original = rotated / rotated.abs().clamp_min(1e-12)
        c.tick(step)
    assert torch.equal(c.state()["vector"], original)
    ticks = torch.tensor([-1_200_000, 9, 200])
    phase = torch.remainder(ticks.double()[:, None] * c.base[c.clock][None], 2 * math.pi).float()
    assert torch.equal(c.ahead(ticks, c.clock), torch.polar(torch.ones_like(phase), phase))


def test_each_band_forgets_near_its_tau():
    g = Givens(seed=3)
    c = Context(g)
    start = 0
    for tau, d in g.bands:
        base = c.base[start : start + d]
        near = float(torch.cos(base * max(1, tau // 3)).mean())
        far = float(torch.cos(base * 3 * tau).mean())
        assert near > 0.6 or tau == 1, (tau, near)
        assert abs(far) < 0.3, (tau, far)
        start += d


def test_the_clock_bands_only_turn_and_the_slow_bands_also_blend():
    c = Context(Givens(seed=3, blend_scale=1.0))
    c.tick(37)
    before = c.vector.clone()
    content = torch.polar(torch.ones(2048), torch.rand(2048) * 2 * math.pi)
    c.blend(content * 7.0)
    assert torch.allclose(c.vector[c.clock], before[c.clock])
    assert not torch.allclose(c.vector[~c.clock], before[~c.clock])
    assert torch.allclose(c.vector.abs(), torch.ones(2048), atol=1e-5)
    assert bool((c.beta[c.clock] == 0).all()) and bool((c.beta[~c.clock] > 0).all())


def test_new_clock_is_independent_of_content():
    givens = Givens(seed=3)
    first, second = Context(givens), Context(givens)
    first.encounter(torch.ones(2048, dtype=torch.complex64), 37)
    second.tick(37)
    assert torch.equal(first.state()["vector"], second.state()["vector"])
    first.encounter(torch.full((2048,), 1j, dtype=torch.complex64), 11)
    second.tick(11)
    assert torch.equal(first.state()["vector"], second.state()["vector"])


def test_cliste_context_has_its_own_size():
    c = Context(Givens(seed=3, time_dim=512))
    assert c.vector.shape == (512,) and c.ahead(3).shape == (512,)


def test_now_dims_are_the_bands_from_now_from():
    g = Givens(seed=3)
    c = Context(g)
    assert int(c.now_dims.sum()) == 78 * 6  # tau 10,000 ... 3,000,000
    assert int(c.clock.sum()) == 1034 + 3 * 78  # tau 1, 3, 10, 30


def test_fork_shares_only_fixed_parameters_and_preserves_the_original_state():
    context = Context(Givens(seed=3))
    context.tick(987)
    before = context.state()["vector"]
    prospective = context.fork()
    for name in ("taus", "base", "clock", "now_dims", "beta", "places"):
        assert getattr(prospective, name) is getattr(context, name)
    assert torch.equal(prospective.state()["vector"], before)
    prospective.tick(200)
    prospective.blend(torch.full((2048,), 1j, dtype=torch.complex128))
    assert torch.equal(context.state()["vector"], before)
    assert not torch.equal(prospective.state()["vector"], before)
