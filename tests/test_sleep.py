import random
from collections import Counter

import pytest
import torch

from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.sleep import sleep
from cliste.core.text import letters_of

WORDS = ["dog", "snow", "the", "runs", "in", "a", "red", "ball", "on", "grass"]


def sentences(n, seed):
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 7))) for _ in range(n)]


def merge(seq, a, b, new):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def reference_joins(letter_texts, min_pair):
    """Exact counting over the same text: the new units Cliste should make, in order, the final
    segmentation and the number of joins. Ties go to the smallest (left, right) pair of unit
    numbers, as in Cliste's units; a join that spells an existing unit reuses it, as Cliste does."""
    seqs = [[ord(c) - 97 for c in t] for t in letter_texts if t]
    names = [chr(97 + i) for i in range(26)]
    made, joins = [], 0
    while True:
        pairs, units, total = Counter(), Counter(), 0
        for s in seqs:
            units.update(s)
            for p in zip(s, s[1:]):
                pairs[p] += 1
                total += 1
        best = None
        for a, b in sorted(pairs):
            c = pairs[(a, b)]
            if c < min_pair:
                continue
            lift = (c * total) / (units[a] * units[b])
            if best is None or lift > best[0]:
                best = (lift, a, b)
        if best is None or not best[0] > 1.0:
            break
        _, a, b = best
        spelled = names[a] + names[b]
        if spelled in names:  # the same spelling is the same unit (one unit per vector)
            new = names.index(spelled)
        else:
            names.append(spelled)
            made.append(spelled)
            new = len(names) - 1
        joins += 1
        seqs = [merge(s, a, b, new) for s in seqs]
    return made, [[names[u] for u in s] for s in seqs], joins


@pytest.fixture
def lived():
    g = Givens(seed=2)
    m, gen = Mind.born(g), torch.Generator().manual_seed(0)
    texts = sentences(240, 0)
    for k in range(120):
        pix = (0.5 + 0.01 * torch.randn(256, 16, generator=gen)).clamp(0, 1)
        m.perceive_photo(pix, texts[2 * k : 2 * k + 2])
    return m, texts


def test_sleep_makes_the_joins_exact_counting_would(lived):
    m, texts = lived
    report = sleep(m)
    expected, segmented, joins = reference_joins([letters_of(t) for t in texts], m.givens.min_pair)
    assert m.units.spellings(list(range(26, m.units.size))) == expected
    assert report.joins_added == joins >= len(expected) > 0 and m.units.joins == joins
    stored = m.units.read_descriptions(m.episodes.descriptions)
    assert [m.units.spellings(s) for s in stored] == segmented
    spelled = [left + right for left, right in report.joins]  # the joins themselves, as spelled
    assert len(report.joins) == report.joins_added and set(expected) <= set(spelled)
    assert all(isinstance(left, str) and isinstance(right, str) for left, right in report.joins)


def test_sleep_never_touches_traces(lived):
    m, _ = lived
    before = m.episodes.bank.clone()
    sleep(m)
    assert torch.equal(torch.view_as_real(m.episodes.bank), torch.view_as_real(before))


def test_a_second_sleep_with_nothing_new_adds_nothing(lived):
    m, _ = lived
    sleep(m)
    stored = m.units.read_descriptions(m.episodes.descriptions)
    report = sleep(m)
    assert report.joins_added == 0
    assert m.units.read_descriptions(m.episodes.descriptions) == stored


def test_beliefs_have_a_row_for_every_unit_and_reading_uses_new_units(lived):
    m, texts = lived
    sleep(m)
    assert m.beliefs.size == m.units.size
    expected, _, _ = reference_joins([letters_of(t) for t in texts], m.givens.min_pair)
    made = m.units.spellings(m.units.read(letters_of("the dog runs")))
    assert "".join(made) == "thedogruns" and len(made) < len("thedogruns")
    assert set(made) <= set(expected) | set("abcdefghijklmnopqrstuvwxyz")


def reader(text):
    m = Mind.born(Givens(seed=2))
    t = 0
    for c in letters_of(text):
        m.tick(5)
        t += 5
        m.perceive_reading(ord(c) - 97)
    return m, t


def test_a_reading_life_learns_units_only_through_replay():
    text = " ".join(["the dog and the cat"] * 6)
    m, t = reader(text)
    n = m.episodes.size
    report = sleep(m, budget=n, now_tick=t, mode="uniform")
    letters = letters_of(text)
    assert report.replay is not None
    assert [chr(97 + u) for u in report.replay.reading[0]] == list(
        letters
    )  # Cliste's order, by time
    assert report.joins_added > 0
    spelled = m.units.spellings(list(range(26, m.units.size)))
    assert all(s in letters for s in spelled), spelled
    m2, t2 = reader(text)
    assert sleep(m2, budget=n, now_tick=t2, mode="none").joins_added == 0


def test_no_scene_no_second_hand():
    m, t = reader("the dog and the cat " * 4)
    sleep(m, budget=m.episodes.size, now_tick=t, mode="signals")
    assert float(m.beliefs.second_evidence().abs().sum()) < 1e-3


def test_unseen_frames_enrich_the_words_their_looks_bring_to_mind():
    g = Givens(seed=2)
    m, gen = Mind.born(g), torch.Generator().manual_seed(0)

    def bright():
        return (0.9 + 0.02 * torch.randn(256, 16, generator=gen)).clamp(0, 1)

    def dark():
        return (0.1 + 0.02 * torch.randn(256, 16, generator=gen)).clamp(0, 1)

    t = 0
    for k in range(20):
        m.tick(200)
        t += 200
        m.perceive_photo(bright() if k % 2 else dark(), ["wwww" if k % 2 else "iiii"])
    for _ in range(10):  # bright frames, no words
        m.tick(4)
        t += 4
        m.perceive_frame(bright())
    report = sleep(m, budget=10, now_tick=t, mode="signals")
    second = m.beliefs.second_evidence()
    assert float(second[ord("w") - 97]) > float(second[ord("i") - 97])
    assert report.gains and all(set(v) == {"seen", "read"} for v in report.gains.values())


def test_second_hand_fades_by_half_each_sleep():
    m = Mind.born(Givens(seed=2))
    m.beliefs.grow_to(m.units.size)
    m.beliefs.add_seconds(
        (m.beliefs.average + 1)[None], torch.tensor([0]), torch.tensor([3]), torch.tensor([2.0])
    )
    before = float(m.beliefs.second_evidence()[3])
    sleep(m)
    assert abs(float(m.beliefs.second_evidence()[3]) - before / 2) < 0.05


from cliste.core.givens import Atoms  # noqa: E402
from cliste.core.sleep import learn_joins  # noqa: E402
from cliste.core.text import Units  # noqa: E402


def test_joins_never_cross_a_space():
    g = Givens(word_space=True, min_pair=2)
    u = Units(g, Atoms(g), "cpu")
    s = u.space
    word = [0, 1, 2]  # abc
    seq = []
    for _ in range(30):
        seq += word + [s]
    out, added = learn_joins([seq], u, g.min_pair, never=s)
    assert added > 0
    for left, right in zip(u.left_id, u.right_id):
        assert s not in (left, right)
    assert out[0].count(s) == 30
    # the word is joined within itself: after ab the pair (ab, c) has lift exactly 1, so it stops
    assert u.spellings([out[0][0]]) == ["ab"]


def test_the_space_gets_no_second_hand_evidence():
    import dataclasses

    from cliste.codecs.innate import Innate, InnateNet

    torch.manual_seed(0)
    g = dataclasses.replace(
        Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
    )
    m = Mind.born(g, "cpu", innate=Innate(InnateNet().state_dict(), "cpu"))
    now = 0
    for s in range(8):
        now += g.photo_ticks
        m.tick(g.photo_ticks)
        m.perceive_photo(torch.rand(g.sensors, g.features), ["a red dog", "the dog runs"])
        for u in m.units.read_text("a red dog runs"):
            now += g.letter_ticks
            m.tick(g.letter_ticks)
            m.perceive_reading(u)
    report = sleep(m, budget=m.episodes.size, now_tick=now)
    assert report.replay is not None and report.gains  # replay ran and gave scenes
    assert m.units.space not in report.gains
    assert float(m.beliefs.second_sums[m.units.space].abs().sum()) == 0


def test_enrich_drops_the_space_from_a_scene_that_holds_it():
    import dataclasses

    from cliste.codecs.innate import Innate, InnateNet
    from cliste.core.replay import ReplayReport
    from cliste.core.sleep import enrich

    torch.manual_seed(0)
    g = dataclasses.replace(
        Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
    )
    m = Mind.born(g, "cpu", innate=Innate(InnateNet().state_dict(), "cpu"))
    m.tick(g.photo_ticks)
    m.perceive_photo(torch.rand(g.sensors, g.features), ["a red dog"])
    m.beliefs.grow_to(m.units.size)
    space, letter = m.units.space, 3
    scene = m.episodes.meanings[0]
    rep = ReplayReport()
    rep.scenes.append((scene, torch.tensor([space, letter]), torch.tensor([1.0, 1.0]), "seen"))
    gains = enrich(m, rep)
    assert space not in gains
    assert letter in gains and gains[letter]["seen"] == 1.0
    assert float(m.beliefs.second_sums[space].abs().sum()) == 0
    assert float(m.beliefs.second_sums[letter].abs().sum()) > 0
