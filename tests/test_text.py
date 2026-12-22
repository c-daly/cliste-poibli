import random

import pytest
import torch

from cliste.core.givens import Atoms, Givens
from cliste.core.text import Units, letters_of


@pytest.fixture
def units():
    g = Givens(seed=4)
    return Units(g, Atoms(g))


def ids(word):
    return [ord(c) - 97 for c in word]


def test_wide_spelling_stops_at_the_same_first_miss(units, monkeypatch):
    from cliste.core import text

    values = torch.stack([units.compose(ids(x)) for x in ("a", "words", "aab", "irises")])
    values = torch.cat((values, torch.zeros_like(values[:1]), units.vectors))
    expected = units.read_back(values)
    monkeypatch.setattr(text, "_ELEMENTS", units.givens.dim * 3)
    assert units._wide_spellings(values) == expected
    assert units._wide_spellings(values[:0]) == []


def letters_known():
    return {chr(97 + i): i for i in range(26)}


def add(units, known, left, right):
    """Join two known spellings. The dict is the test's own bookkeeping, separate from Cliste's."""
    known[left + right] = units.add_join(known[left], known[right])
    return known[left + right]


def reference_read(letters, joins):
    """Exact byte-pair application by rank, on strings: the reference Cliste is measured against."""
    rank = {}
    for j, pair in enumerate(joins):
        rank.setdefault(pair, j)
    seq = list(letters)
    while len(seq) > 1:
        best = min((rank[p] for p in zip(seq, seq[1:]) if p in rank), default=None)
        if best is None:
            break
        a, b = joins[best]
        out, i = [], 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        seq = out
    return seq


def test_only_letters_reach_cliste():
    assert letters_of("A dog, 2 cats!") == "adogcats"
    assert letters_of("Café — naïve") == "cafnave"
    assert letters_of("123 !!") == ""


@pytest.mark.parametrize("length", [1, 2, 5, 12, 24])
def test_a_unit_reads_back_to_its_exact_spelling(units, length):
    rng = random.Random(length)
    for _ in range(5):
        word = [rng.randrange(26) for _ in range(length)]
        assert units.read_back(units.compose(word)[None])[0] == word


def test_letters_are_units_of_length_one(units):
    assert units.size == 26 and units.joins == 0 and units.lengths == [1] * 26
    assert units.spellings([0, 1, 2]) == ["a", "b", "c"]


def test_a_join_is_the_composite_of_its_parts(units):
    known = letters_known()
    th = add(units, known, "t", "h")
    the = add(units, known, "th", "e")
    assert units.spellings([th, the]) == ["th", "the"] and units.lengths[the] == 3
    whole, v = units.compose(ids("the")), units.vectors[the]
    cos = float((v * whole.conj()).real.sum() / (v.norm() * whole.norm()))
    assert cos > 0.9999


def test_identity_tells_snow_from_snowy(units):
    known = letters_known()
    for left, right in [("s", "n"), ("sn", "o"), ("sno", "w"), ("snow", "y")]:
        add(units, known, left, right)
    probes = torch.stack([units.compose(ids(w)) for w in ("snow", "snowy", "wons")])
    assert units.resolve(probes).tolist() == [known["snow"], known["snowy"], -1]


def test_reading_by_vectors_matches_exact_reading(units):
    known = letters_known()
    merges = [
        ("t", "h"),
        ("th", "e"),
        ("a", "n"),
        ("an", "d"),
        ("e", "n"),
        ("h", "and"),
        ("the", "n"),
    ]
    for left, right in merges:
        add(units, known, left, right)
    rng = random.Random(0)
    vocab = ["the", "and", "then", "hand", "a", "hen", "than", "ant"]
    for _ in range(30):
        text = "".join(rng.choice(vocab) for _ in range(rng.randint(1, 6)))
        assert units.spellings(units.read(text)) == reference_read(text, merges)


def test_reading_with_no_joins_gives_letters(units):
    assert units.spellings(units.read("dog")) == ["d", "o", "g"]
    assert units.read("") == []


def test_stored_descriptions_read_back(units):
    known = letters_known()
    for left, right in [("t", "h"), ("th", "e"), ("s", "n"), ("sn", "o"), ("sno", "w")]:
        add(units, known, left, right)
    rng = random.Random(1)
    for length in (1, 3, 10, 25, 45):
        seq = [rng.randrange(units.size) for _ in range(length)]
        assert units.read_descriptions(units.describe(seq)[None])[0] == seq


def test_state_round_trip(units):
    known = letters_known()
    add(units, known, "t", "h")
    add(units, known, "th", "e")
    again = Units.from_state(units.givens, units.atoms, units.state())
    assert torch.equal(torch.view_as_real(again.vectors), torch.view_as_real(units.vectors))
    assert again.rank == units.rank and again.lengths == units.lengths
    assert again.read("thethe") == units.read("thethe")
    assert again.left_id == units.left_id and again.right_id == units.right_id
    assert again.result_id == units.result_id


def test_two_join_paths_to_the_same_spelling_are_one_unit(units):
    known = letters_known()
    add(units, known, "t", "h")
    the = add(units, known, "th", "e")
    add(units, known, "h", "e")
    assert add(units, known, "t", "he") == the
    assert units.size == 26 + 3 and units.joins == 4
    again = Units.from_state(units.givens, units.atoms, units.state())
    assert again.read("thethe") == units.read("thethe")
    assert again.result_id == units.result_id


def test_the_first_join_of_a_pair_keeps_its_rank(units):
    t, h = ord("t") - 97, ord("h") - 97
    units.add_join(t, h)
    units.add_join(t, h)
    assert units.rank[(t, h)] == 0 and units.joins == 2 and units.size == 27


def test_reading_refuses_non_letters(units):
    with pytest.raises(ValueError):
        units.read("a b")


from cliste.core.text import text_of  # noqa: E402


def test_text_of_collapses_everything_else():
    assert text_of("A dog , running ... 2 balls!") == "a dog running balls"
    assert text_of("  ") == ""
    assert text_of("Hello\n\tWorld") == "hello world"


def _units(word_space=True):
    g = Givens(word_space=word_space)
    return Units(g, Atoms(g), "cpu")


def test_space_is_a_unit_that_spells_nothing():
    u = _units()
    assert u.space == 26 and u.size == 27
    assert u.spellings([u.space]) == [""]
    assert _units(False).space is None and _units(False).size == 26


def test_read_text_puts_the_space_between_words():
    u = _units()
    ids = u.read_text("ab cd")
    assert ids == [0, 1, u.space, 2, 3]
    assert _units(False).read_text("ab cd") == [0, 1, 2, 3]


def test_descriptions_keep_word_breaks():
    u = _units()
    ids = u.read_text("ab cd")
    assert u.read_descriptions(u.describe(ids)[None])[0] == ids
