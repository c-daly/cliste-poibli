import pytest
import torch

from cliste.core.appearances import Appearances
from cliste.codecs.patches import Encoder
from cliste.core.givens import Atoms, Givens


@pytest.fixture
def setup():
    g = Givens(seed=2)
    return g, Encoder(g), Appearances(g, Atoms(g))


def frame(enc, pix):
    return enc.encode(pix, torch.arange(pix.shape[0]))


def test_a_steady_patch_is_one_appearance_and_its_evidence_is_read_back(setup, planted):
    g, enc, app = setup
    for t in range(50):
        app.observe(frame(enc, planted[0][t]))
    assert int(app.n[100]) == 1
    assert abs(float(app.evidence()[100, 0]) - 50) < 0.5


def test_different_patterns_on_one_sensor_are_different_appearances(setup, planted):
    g, enc, app = setup
    for t in range(40):
        app.observe(frame(enc, planted[0][t]))
    assert int(app.n[0]) == 2 and int(app.n[1]) == 2 and int(app.n[2]) == 2
    assert abs(float(app.evidence()[0].sum()) - 40) < 0.5


def test_each_sensor_has_its_own_bank(setup):
    g, enc, app = setup
    app.observe(frame(enc, torch.full((256, 16), 0.5)))
    assert app.n.tolist() == [1] * 256 and app.size == 256


def test_banks_grow_past_their_first_capacity(setup):
    g, enc, app = setup
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        pix = torch.full((256, 16), 0.5)
        pix[0] = torch.rand(16, generator=gen)
        app.observe(frame(enc, pix))
    assert int(app.n[0]) == 40 and app.cap >= 40


def test_merging_keeps_evidence_and_leaves_distinct_appearances(setup):
    g, enc, app = setup
    pix = torch.stack([torch.full((16,), 0.3), torch.full((16,), 0.33), torch.full((16,), 0.9)])
    app.sums[0, :3] = enc.encode(pix, torch.zeros(3, dtype=torch.long)) + app.presence
    app.n[0] = 3
    assert app.merge() == 1
    assert int(app.n[0]) == 2
    assert abs(float(app.evidence()[0].sum()) - 3) < 0.05
    assert app.merge() == 0


def test_recall_and_cleanup_find_the_appearance_present(setup, planted):
    g, enc, app = setup
    first = None
    for t in range(40):
        slots = app.observe(frame(enc, planted[0][t]))
        if t == 0:
            first = slots
    trace = frame(enc, planted[0][0]).sum(0)
    assert torch.equal(app.cleanup(trace[None])[0, :3], first[:3])
    slots, chosen = app.recall(trace, torch.tensor([0, 1, 2]))
    assert torch.equal(slots, first[:3]) and chosen.shape == (3, 2048)


def test_state_round_trip(setup, planted):
    g, enc, app = setup
    for t in range(20):
        app.observe(frame(enc, planted[0][t]))
    again = Appearances.from_state(g, Atoms(g), app.state())
    assert torch.equal(again.n, app.n)
    width = int(app.n.max())
    assert torch.equal(
        torch.view_as_real(again.sums[:, :width]), torch.view_as_real(app.sums[:, :width])
    )


def _random_frames(g, n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.rand(g.sensors, g.features, generator=gen) for _ in range(n)]


def test_observing_keeps_every_prototype_without_recomputing_them_all(setup):
    g, enc, app = setup
    for pix in _random_frames(g, 40):  # past the first capacity of 16 per sensor
        app.observe(frame(enc, pix))
    # the kept prototypes are exactly what recomputing them from the bundles gives
    assert app._kept is not None
    assert torch.equal(app._kept, app._protos(app.sums))


def test_kept_prototypes_choose_exactly_as_recomputed_ones_through_growth_and_merges(setup):
    g, enc, app = setup
    ref = Appearances(g, Atoms(g))
    for t, pix in enumerate(_random_frames(g, 60, seed=1)):
        codes = frame(enc, pix)
        ref._kept = None  # the reference recomputes every prototype every time
        assert torch.equal(app.observe(codes), ref.observe(codes))
        if t in (25, 45):
            assert app.merge() == ref.merge()
    assert torch.equal(app.sums, ref.sums) and torch.equal(app.n, ref.n)


def test_banks_grow_by_a_quarter_not_by_doubling(setup):
    g, enc, app = setup
    caps = {app.cap}
    for pix in _random_frames(g, 60, seed=2):  # every frame new on every sensor: slots fill fast
        app.observe(frame(enc, pix))
        caps.add(app.cap)
    # 16, then 16 more at a time while a quarter is smaller than 16: never a doubling past 32
    assert sorted(caps)[:4] == [16, 32, 48, 64]
