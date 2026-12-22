"""Behavior and persistence of revisable episodic word associations."""

from pathlib import Path

import pytest
import torch

from cliste.native.language_episodes import EpisodicLexicon, MODES

NAMESPACE = "a" * 64


@pytest.fixture(autouse=True)
def deterministic_small_test():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(911)
        yield
    torch.set_num_threads(before)


def random_evidence(count=11, vocabulary_size=7, dim=64):
    visuals = torch.polar(torch.ones(count, dim), torch.randn(count, dim) * 3)
    incidence = torch.rand(count, vocabulary_size) > 0.65
    keys = [f"episode-{index}" for index in range(count)]
    return keys, visuals, incidence


def contextual_evidence():
    # Forms 0 and 1 never occur together. Form 1 acquires a connection to 2,
    # which distinguishes the first of form 0's two retained experiences.
    visuals = torch.eye(64, dtype=torch.complex64)[[0, 1, 2, 2, 3, 3]] * 8
    incidence = torch.tensor(
        [
            [1, 0, 1, 0, 0],
            [1, 0, 0, 1, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    lexicon = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=5)
    lexicon.append([str(i) for i in range(6)], visuals, incidence)
    return lexicon


def test_context_selects_a_retained_experience_without_literal_pair_cooccurrence():
    lexicon = contextual_evidence()
    assert not (lexicon.incidence[:, 0] & lexicon.incidence[:, 1]).any()
    words = torch.tensor([[0, 1]])
    direct = lexicon.query(words)
    contextual = lexicon.query(words, mode="context")
    # Context makes the first target experience contribute more than the second.
    difference = lexicon.visuals[0] - lexicon.visuals[1]
    before = (direct.vectors @ difference.conj()).real.item()
    after = (contextual.vectors @ difference.conj()).real.item()
    assert after > before + 1
    assert contextual.observation_counts.tolist() == [[2, 2]]
    assert contextual.effective_occurrences[0, 0] < 1.01
    assert contextual.maximum_occurrence_weight[0, 0] > 0.999


@pytest.mark.parametrize("mode", MODES)
def test_queries_are_explicitly_unordered_and_batching_does_not_change_them(mode):
    lexicon = contextual_evidence()
    words = torch.tensor([[0, 1], [1, 0], [2, 4], [4, 2], [-1, 0], [0, -1]])
    small = lexicon.query(words, mode=mode, batch_size=1)
    large = lexicon.query(words, mode=mode, batch_size=8)
    torch.testing.assert_close(small.vectors, large.vectors)
    torch.testing.assert_close(small.vectors[::2], small.vectors[1::2])
    torch.testing.assert_close(small.effective_occurrences, large.effective_occurrences)


def test_direct_is_centered_and_company_changes_it_using_acquired_word_context():
    lexicon = contextual_evidence()
    expected = lexicon.visuals[:2].mean(0) - lexicon.visuals.mean(0)
    expected = expected / expected.norm() * 8
    torch.testing.assert_close(lexicon.direct[0], expected)
    assert lexicon.ppmi[1, 2] > 0
    assert lexicon.ppmi[0, 1] == 0
    assert not lexicon.ppmi.diagonal().any()
    torch.testing.assert_close(lexicon.ppmi, lexicon.ppmi.T)
    assert not torch.allclose(lexicon.direct[1], lexicon.company[1])


def test_ubiquitous_word_has_no_centered_evidence_not_amplified_roundoff():
    keys, visuals, incidence = random_evidence(count=17)
    incidence[:, 0] = True
    lexicon = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=7)
    lexicon.append(keys[:3], visuals[:3], incidence[:3])
    lexicon.append(keys[3:], visuals[3:], incidence[3:])
    for mode in MODES:
        result = lexicon.query(torch.tensor([[0, -1]]), mode=mode)
        assert result.covered[0, 0]
        assert result.observation_counts[0, 0] == 17
        assert not result.vectors.any()


@pytest.mark.parametrize("mode", MODES)
def test_single_word_context_is_direct_and_unknown_words_are_visible_zero_signal(mode):
    keys, visuals, incidence = random_evidence(vocabulary_size=8)
    incidence[:, 7] = False
    lexicon = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=8)
    lexicon.append(keys, visuals, incidence)
    words = torch.tensor([[0, -1], [7, -1], [8, -1], [100, -1]])
    result = lexicon.query(words, mode=mode)
    assert result.covered.tolist() == [
        [True, False],
        [False, False],
        [False, False],
        [False, False],
    ]
    assert torch.equal(result.vectors[1:], torch.zeros_like(result.vectors[1:]))
    assert not result.observation_counts[1:].any()
    assert not result.effective_occurrences[1:].any()
    assert not result.maximum_occurrence_weight[1:].any()
    assert torch.isfinite(result.vectors).all()
    if mode != "company":
        torch.testing.assert_close(result.vectors[0], lexicon.direct[0])


def test_append_revises_prototypes_and_matches_acquiring_same_experience_in_one_batch():
    keys, visuals, incidence = random_evidence(count=17)
    growing = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=7)
    growing.append(keys[:6], visuals[:6], incidence[:6], update_label="first")
    before = growing.direct.clone()
    growing.append(keys[6:], visuals[6:], incidence[6:], update_label="second")
    batch = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=7)
    batch.append(keys, visuals, incidence)
    assert not torch.allclose(before, growing.direct)
    assert growing.history == [
        dict(start=0, stop=6, label="first"),
        dict(start=6, stop=17, label="second"),
    ]
    torch.testing.assert_close(growing.direct, batch.direct, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(growing.company, batch.company, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(growing.ppmi, batch.ppmi)
    torch.testing.assert_close(growing.word_counts, batch.word_counts)
    for mode in MODES:
        words = torch.tensor([[0, 2], [3, 4]])
        torch.testing.assert_close(
            growing.query(words, mode=mode).vectors,
            batch.query(words, mode=mode).vectors,
            atol=2e-6,
            rtol=2e-6,
        )


def test_append_owns_detached_inputs_and_counts_each_photo_once():
    keys, visuals, incidence = random_evidence(count=4)
    visuals.requires_grad_()
    expected_visuals, expected_incidence = visuals.detach().clone(), incidence.clone()
    lexicon = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=7)
    lexicon.append(keys, visuals, incidence)
    with torch.no_grad():
        visuals.zero_()
    incidence.zero_()
    torch.testing.assert_close(lexicon.visuals, expected_visuals)
    torch.testing.assert_close(lexicon.incidence, expected_incidence)
    assert not lexicon.visuals.requires_grad
    assert lexicon.word_counts.max() <= 4
    with pytest.raises(ValueError, match="new unique"):
        lexicon.append(keys[:1], expected_visuals[:1], expected_incidence[:1])
    assert lexicon.count == 4
    # Repeated captions of one photo cannot become extra observations.
    with pytest.raises(ValueError, match="new unique"):
        lexicon.append(["new", "new"], expected_visuals[:2], expected_incidence[:2])


def test_caller_context_changes_only_the_context_selection_and_is_repeatable():
    lexicon = contextual_evidence()
    originals = (lexicon.visuals.clone(), lexicon.incidence.clone(), lexicon.ppmi.clone())
    words = torch.tensor([[0, 1], [2, 4]])
    actual = lexicon.query(words, mode="context")
    permutation = torch.randperm(len(lexicon.incidence), generator=torch.Generator().manual_seed(7))
    context = lexicon.incidence[permutation]
    shuffled = lexicon.query(words, mode="context", context_incidence=context)
    again = lexicon.query(words, mode="context", context_incidence=context)
    torch.testing.assert_close(shuffled.vectors, again.vectors, atol=0, rtol=0)
    torch.testing.assert_close(shuffled.observation_counts, actual.observation_counts)
    assert not torch.allclose(shuffled.vectors, actual.vectors)
    for before, after in zip(originals, (lexicon.visuals, lexicon.incidence, lexicon.ppmi)):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    with pytest.raises(ValueError, match="context evidence"):
        lexicon.query(words, mode="direct", context_incidence=context)
    with pytest.raises(ValueError, match="context evidence"):
        lexicon.query(words, mode="context", context_incidence=context.float())


def test_save_restart_retains_updates_and_supports_further_acquisition(tmp_path):
    keys, visuals, incidence = random_evidence(count=13)
    lexicon = EpisodicLexicon(NAMESPACE, dim=64, vocabulary_size=7)
    lexicon.append(keys[:4], visuals[:4], incidence[:4], update_label="first")
    lexicon.append(keys[4:9], visuals[4:9], incidence[4:9], update_label="second")
    path = tmp_path / "episodes.pt"
    checksum = lexicon.save(path)
    restored = EpisodicLexicon.load(path, expected_namespace=NAMESPACE, expected_sha256=checksum)
    assert restored.history == lexicon.history
    assert restored.episode_keys == lexicon.episode_keys
    words = torch.tensor([[0, 1], [2, 3], [4, -1]])
    for mode in MODES:
        torch.testing.assert_close(
            restored.query(words, mode=mode).vectors,
            lexicon.query(words, mode=mode).vectors,
            atol=0,
            rtol=0,
        )
    restored.append(keys[9:], visuals[9:], incidence[9:], update_label="third")
    lexicon.append(keys[9:], visuals[9:], incidence[9:], update_label="third")
    torch.testing.assert_close(restored.direct, lexicon.direct, atol=0, rtol=0)
    with pytest.raises(ValueError, match="incompatible model namespace"):
        EpisodicLexicon.load(path, expected_namespace="b" * 64)
    with pytest.raises(ValueError, match="checksum mismatch"):
        EpisodicLexicon.load(path, expected_namespace=NAMESPACE, expected_sha256="b" * 64)
    with pytest.raises(AttributeError):
        restored.namespace = "b" * 64


def test_query_does_not_consult_source_files(tmp_path, monkeypatch):
    lexicon = contextual_evidence()
    lexicon.save(tmp_path / "episodes.pt")
    restored = EpisodicLexicon.load(tmp_path / "episodes.pt", expected_namespace=NAMESPACE)

    def forbidden(*args, **kwargs):
        raise AssertionError("query tried to read source data")

    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    for mode in MODES:
        assert restored.query(torch.tensor([[0, 1]]), mode=mode).covered.all()


def test_empty_state_and_full_hyperdimensional_vectors_round_trip(tmp_path):
    lexicon = EpisodicLexicon(NAMESPACE, vocabulary_size=3)
    for mode in MODES:
        result = lexicon.query(torch.tensor([[0, -1]]), mode=mode)
        assert result.vectors.shape == (1, 16384)
        assert not result.vectors.any()
        assert not result.covered.any()
    path = tmp_path / "empty.pt"
    lexicon.save(path)
    loaded = EpisodicLexicon.load(path, expected_namespace=NAMESPACE)
    keys, visuals, incidence = random_evidence(count=3, vocabulary_size=3, dim=16384)
    loaded.append(keys, visuals, incidence)
    assert loaded.query(torch.tensor([[0, 1]])).vectors.shape == (1, 16384)


@pytest.mark.parametrize("mutation", ["namespace", "history", "extra", "dtype", "extra_row"])
def test_corrupt_saved_state_is_rejected(tmp_path, mutation):
    lexicon = contextual_evidence()
    path = tmp_path / "episodes.pt"
    lexicon.save(path)
    saved = torch.load(path, weights_only=True)
    if mutation == "namespace":
        saved["namespace"] = "b" * 64
    elif mutation == "history":
        saved["history"][0]["stop"] = 5
    elif mutation == "extra":
        saved["answer_strings"] = ["dog"]
    elif mutation == "dtype":
        saved["incidence"] = saved["incidence"].float()
    elif mutation == "extra_row":
        saved["visuals"] = torch.cat((saved["visuals"], saved["visuals"][:1]))
    torch.save(saved, path)
    with pytest.raises(ValueError):
        EpisodicLexicon.load(path, expected_namespace=NAMESPACE)
