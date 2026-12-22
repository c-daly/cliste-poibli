import math

import pytest
import torch

from cliste.core import associate, recall
from cliste.core.beliefs import Beliefs
from cliste.core.episodes import Episodes
from cliste.core.givens import Atoms, Givens
from cliste.core.mind import Mind
from cliste.core.rows import Rows

C = torch.complex64


def _ph(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.polar(torch.ones(n, d), torch.rand(n, d, generator=g) * 6.2832)


def test_meanings_stay_aligned_with_content_and_times():
    ep = Episodes(16, "cpu", time_dim=8, meanings=True)
    c, t, m = _ph(3, 16, 1), _ph(3, 8, 2), _ph(3, 16, 3)
    for i in range(3):
        assert ep.add(c[i], None, t[i], meaning=m[i]) == i
    assert torch.equal(ep.meanings, m) and torch.equal(ep.bank, c) and torch.equal(ep.times, t)
    back = Episodes.from_state(16, ep.state(), "cpu", time_dim=8, meanings=True)
    assert torch.equal(back.meanings, m)


def test_callers_cannot_modify_a_recorded_occurrence():
    ep = Episodes(16, time_dim=8, meanings=True)
    x, t, m = _ph(1, 16, 1)[0], _ph(1, 8, 2)[0], _ph(1, 16, 3)[0]
    descriptions = _ph(2, 16, 4)
    ep.add(x, descriptions, t, m)
    expected = ep.state()
    for tensor in (x, t, m, descriptions, ep.bank, ep.times, ep.meanings, ep.descriptions):
        tensor.zero_()
    ep.content_at(torch.tensor([0])).zero_()
    ep.descriptions_at(torch.arange(ep.description_count)).zero_()
    restored = Episodes.from_state(16, ep.state(), time_dim=8, meanings=True)
    for key, data in restored.state().items():
        assert torch.equal(data, expected[key])


def test_recall_results_are_owned_without_exporting_the_entire_memory(monkeypatch):
    m = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=64))
    cues = _ph(2, 64, 4)
    for cue in cues:
        m.perceive_state(cue)
    before = m.episodes.state()

    def forbid_export(_):
        pytest.fail("recall requested a full copy of memory")

    monkeypatch.setattr(Episodes, "bank", property(forbid_export))
    monkeypatch.setattr(Episodes, "times", property(forbid_export))
    associate.chain_steps(m, cues[0], 2)[0][0].zero_()
    associate.rank_cues(m, cues, beta=8192, top=2)[1].zero_()
    start = recall.context_of(m, 0)
    successor = recall.step(m, 0, 1, start, 1, 0, 2)
    assert successor is not None and successor[:2] == (1, 2)
    start.zero_()
    successor[2].zero_()
    assert all(torch.equal(value, before[key]) for key, value in m.episodes.state().items())


@pytest.mark.parametrize("column", ["bank", "times", "meanings", "descriptions"])
def test_malformed_rows_are_rejected_at_admission_and_recovery(column):
    ep = Episodes(16, time_dim=8, meanings=True)
    values = dict(
        bank=_ph(1, 16, 1), times=_ph(1, 8, 2), meanings=_ph(1, 16, 3), descriptions=_ph(2, 16, 4)
    )
    values[column] = values[column].reshape(2 * len(values[column]), -1)
    with pytest.raises(ValueError, match="aligned"):
        ep.add(values["bank"][0], values["descriptions"], values["times"][0], values["meanings"][0])
    assert ep.size == len(ep.times) == len(ep.meanings) == len(ep.descriptions) == 0
    with pytest.raises(ValueError, match="aligned"):
        Episodes.from_state(16, values, time_dim=8, meanings=True)


@pytest.mark.parametrize("column", ["times", "meanings"])
def test_recovery_requires_one_row_per_occurrence(column):
    ep = Episodes(16, time_dim=8, meanings=True)
    ep.add(_ph(1, 16, 1)[0], None, _ph(1, 8, 2)[0], _ph(1, 16, 3)[0])
    state = ep.state()
    state[column] = state[column][:0]
    with pytest.raises(ValueError, match="aligned"):
        Episodes.from_state(16, state, time_dim=8, meanings=True)


def test_recovery_rejects_nonfinite_content():
    ep = Episodes(16)
    ep.add(_ph(1, 16, 1)[0], None)
    state = ep.state()
    state["bank"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        Episodes.from_state(16, state)


def test_failed_context_copy_does_not_publish_content_or_advance_time(monkeypatch):
    m = Mind.born(Givens(grid=2, patch=2, dim=64, time_dim=32))
    x, y = _ph(2, 64, 4)
    m.perceive_state(x)
    before = m.episodes.state()
    when = m.context.vector
    stage = Rows.stage

    def fail_at_context(column, rows, count):
        if column.dim == 32:
            raise RuntimeError("failed context copy")
        return stage(column, rows, count)

    with monkeypatch.context() as patch:
        patch.setattr(Rows, "stage", fail_at_context)
        with pytest.raises(RuntimeError, match="failed context copy"):
            m.perceive_state(y)
    assert torch.equal(when, m.context.vector)
    assert all(torch.equal(value, before[key]) for key, value in m.episodes.state().items())
    assert m.perceive_state(x) == 1
    assert m.now_tick() == 2
    assert torch.equal(m.episodes.bank[0], m.episodes.bank[1])
    assert not torch.equal(m.episodes.times[0], m.episodes.times[1])
    m.episodes.times.zero_()
    assert recall.when_of(m, m.episodes.times, 0, m.now_tick()).tolist() == [1, 2]


def test_meaning_is_required_exactly_when_kept():
    with pytest.raises(ValueError, match="meaning"):
        Episodes(16, "cpu", time_dim=8, meanings=True).add(_ph(1, 16, 1)[0], None, _ph(1, 8, 2)[0])
    with pytest.raises(ValueError, match="meaning"):
        Episodes(16, "cpu", time_dim=8).add(
            _ph(1, 16, 1)[0], None, _ph(1, 8, 2)[0], meaning=_ph(1, 16, 3)[0]
        )
    with pytest.raises(ValueError, match="meanings"):
        Episodes(16, "cpu", time_dim=8).meanings


def phasor(d, gen):
    phase = torch.rand(d, generator=gen) * 2 * math.pi
    return torch.polar(torch.ones_like(phase), phase)


def test_episodes_keep_traces_and_descriptions():
    ep = Episodes(8)
    assert ep.add(torch.ones(8, dtype=C), None) == 0
    assert ep.add(2 * torch.ones(8, dtype=C), torch.ones(3, 8, dtype=C)) == 1
    assert ep.size == 2 and len(ep.descriptions) == 3
    ep.replace_descriptions(torch.zeros(5, 8, dtype=C))
    assert len(ep.descriptions) == 5 and torch.equal(ep.bank[1], 2 * torch.ones(8, dtype=C))
    again = Episodes.from_state(8, ep.state())
    assert torch.equal(again.bank, ep.bank) and torch.equal(again.descriptions, ep.descriptions)


def test_a_unit_with_a_consistent_scene_grows_distinct_and_a_random_one_does_not():
    d = 2048
    b = Beliefs(d, Atoms(Givens()).presence)
    gen = torch.Generator().manual_seed(0)
    bright = phasor(d, gen)
    b.grow_to(2)
    count1 = 0
    for t in range(200):
        noise = phasor(d, gen)
        if t % 2 == 0:
            scene = bright + 0.3 * noise
            scene = scene / scene.norm() * math.sqrt(d)
            units = [0]
        else:
            scene, units = noise, []
        if float(torch.rand(1, generator=gen)) < 0.5:
            units.append(1)
            count1 += 1
        if units:
            b.add(scene, torch.tensor(units))
        b.add_average(scene)
    ev, z = b.evidence(), b.distinctiveness()
    assert abs(float(ev[0]) - 100) < 1 and abs(float(ev[1]) - count1) < 1
    assert abs(float(ev[0]) - 100) < 0.01
    assert float(z[0]) >= 3 and 0.3 < float(z[1]) < 1.5


def test_grow_to_keeps_what_is_there_and_state_round_trips():
    d = 64
    atoms = Atoms(Givens(dim=d))
    b = Beliefs(d, atoms.presence)
    b.grow_to(2)
    b.add(torch.ones(d, dtype=C), torch.tensor([1]))
    b.grow_to(5)
    assert b.size == 5 and abs(float(b.evidence()[1]) - 1) < 0.5 and float(b.evidence()[4]) == 0.0
    again = Beliefs.from_state(d, atoms.presence, b.state())
    assert torch.equal(again.sums, b.sums) and torch.equal(again.average, b.average)


def _scene(d, seed):
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(d, generator=g) * 2 * math.pi
    return torch.polar(torch.ones(d), phase) * 1.0


def test_second_hand_evidence_counts_a_quarter_and_fades():
    d = 2048
    b = Beliefs(d, Atoms(Givens()).presence, second_weight=0.25)
    b.grow_to(3)
    b.add(_scene(d, 1), torch.tensor([0]))
    b.add_seconds(
        _scene(d, 2)[None], torch.tensor([0, 0]), torch.tensor([0, 1]), torch.tensor([1.0, 0.5])
    )
    assert abs(float(b.first_evidence()[0]) - 1) < 0.05
    assert abs(float(b.second_evidence()[0]) - 1) < 0.05
    assert abs(float(b.second_evidence()[1]) - 0.5) < 0.05
    assert abs(float(b.evidence()[0]) - 1.25) < 0.05
    b.fade_second(0.5)
    assert abs(float(b.second_evidence()[0]) - 0.5) < 0.05
    assert abs(float(b.first_evidence()[0]) - 1) < 0.05


def test_first_hand_distinctiveness_ignores_second_hand():
    d = 2048
    b = Beliefs(d, Atoms(Givens()).presence)
    b.grow_to(1)
    for k in range(5):
        b.add(_scene(d, 10 + k), torch.tensor([0]))
        b.add_average(_scene(d, 10 + k))
    z_first = b.distinctiveness(first_only=True).clone()
    b.add_seconds(_scene(d, 99)[None], torch.tensor([0]), torch.tensor([0]), torch.tensor([4.0]))
    assert torch.allclose(b.distinctiveness(first_only=True), z_first)
    assert not torch.allclose(b.distinctiveness(), z_first)


def test_second_hand_sums_survive_state():
    d = 2048
    presence = Atoms(Givens()).presence
    b = Beliefs(d, presence)
    b.grow_to(2)
    b.add_seconds(_scene(d, 3)[None], torch.tensor([0]), torch.tensor([1]), torch.tensor([2.0]))
    again = Beliefs.from_state(d, presence, b.state())
    assert torch.allclose(again.second_sums, b.second_sums)
    assert again.second_weight == b.second_weight


def test_the_word_occasion_baseline_is_all_sums_over_all_evidence():
    d = 2048
    presence = Atoms(Givens()).presence
    b = Beliefs(d, presence, baseline="word_occasions")
    b.grow_to(3)
    s1, s2 = _scene(d, 1), _scene(d, 2)
    b.add(s1, torch.tensor([0, 1]))  # one photo, two units read with it
    b.add(s2, torch.tensor([2]))
    expected = Beliefs(d, presence)  # every_scene over the same three unit occasions
    for s in (s1, s1, s2):
        expected.add_average(s)
    assert torch.allclose(b.average_scene(), expected.average_scene(), atol=1e-6)


def test_frames_without_words_do_not_move_the_word_occasion_baseline():
    d = 2048
    presence = Atoms(Givens()).presence
    b = Beliefs(d, presence, baseline="word_occasions")
    b.grow_to(1)
    b.add(_scene(d, 1), torch.tensor([0]))
    before = b.average_scene().clone()
    for k in range(50):
        b.add_average(_scene(d, 100 + k))  # trailer frames
    assert torch.equal(b.average_scene(), before)
    every = Beliefs.from_state(d, presence, b.state())  # the same sums under every_scene
    assert not torch.allclose(every.average_scene(), before, atol=1e-3)


def test_a_young_mind_has_the_zero_scene_as_its_word_occasion_baseline():
    b = Beliefs(2048, Atoms(Givens()).presence, baseline="word_occasions")
    g = b.average_scene()
    assert g.shape == (2048,) and torch.count_nonzero(g) == 0 and not torch.isnan(g.real).any()


def test_distinctiveness_by_size_does_not_grow_with_evidence():
    d = 2048
    presence = Atoms(Givens()).presence
    out = {}
    for by in ("significance", "size"):
        b = Beliefs(d, presence, distinctiveness_by=by)
        b.grow_to(2)
        s = _scene(d, 7)
        for _ in range(4):
            b.add(s, torch.tensor([0]))
        for _ in range(400):
            b.add(s, torch.tensor([1]))
        for k in range(400):
            b.add_average(_scene(d, 1000 + k))
        out[by] = b.distinctiveness()
    assert torch.isclose(out["size"][0], out["size"][1], rtol=1e-4)
    assert torch.isclose(
        out["significance"][1] / out["significance"][0], torch.tensor(10.0), rtol=1e-3
    )


def test_the_dials_survive_state():
    d = 2048
    presence = Atoms(Givens()).presence
    b = Beliefs(d, presence, baseline="word_occasions", distinctiveness_by="size")
    again = Beliefs.from_state(
        d, presence, b.state(), baseline="word_occasions", distinctiveness_by="size"
    )
    assert (again.baseline, again.distinctiveness_by) == ("word_occasions", "size")
