"""Behavior and persistence of revisable episodic word associations."""

from pathlib import Path

import pytest
import torch

from cliste.core.cooccurrence import CooccurrenceLearner, MODES
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember

NAMESPACE = "a" * 64


@pytest.fixture(autouse=True)
def deterministic_small_test():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(911)
        yield
    torch.set_num_threads(before)


def random_evidence(count=11, feature_count=7, dim=64):
    contents = torch.polar(torch.ones(count, dim), torch.randn(count, dim) * 3)
    incidence = torch.rand(count, feature_count) > 0.65
    keys = [f"episode-{index}" for index in range(count)]
    return keys, contents, incidence


def contextual_evidence():
    # Forms 0 and 1 never occur together. Form 1 acquires a connection to 2,
    # which distinguishes the first of form 0's two retained experiences.
    contents = torch.eye(64, dtype=torch.complex64)[[0, 1, 2, 2, 3, 3]] * 8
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
    lexicon = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=5)
    lexicon.append([str(i) for i in range(6)], contents, incidence)
    return lexicon


def test_context_selects_a_retained_experience_without_literal_pair_cooccurrence():
    lexicon = contextual_evidence()
    assert not (lexicon.read_view().incidence[:, 0] & lexicon.read_view().incidence[:, 1]).any()
    words = torch.tensor([[0, 1]])
    direct = lexicon.query(words)
    contextual = lexicon.query(words, mode="context")
    # Context makes the first target experience contribute more than the second.
    difference = lexicon.read_view().contents[0] - lexicon.read_view().contents[1]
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
    expected = lexicon.read_view().contents[:2].mean(0) - lexicon.read_view().contents.mean(0)
    expected = expected / expected.norm() * 8
    torch.testing.assert_close(lexicon.read_view().direct[0], expected)
    assert lexicon.read_view().ppmi[1, 2] > 0
    assert lexicon.read_view().ppmi[0, 1] == 0
    assert not lexicon.read_view().ppmi.diagonal().any()
    torch.testing.assert_close(lexicon.read_view().ppmi, lexicon.read_view().ppmi.T)
    assert not torch.allclose(lexicon.read_view().direct[1], lexicon.read_view().company[1])


def test_view_tensor_access_does_not_change_captured_evidence_or_queries():
    learner = contextual_evidence()
    view = learner.read_view()
    words = torch.tensor([[0, 1], [2, 4], [-1, 3]])
    before = {mode: view.query(words, mode=mode) for mode in MODES}
    properties = ("contents", "incidence", "feature_counts", "direct", "ppmi", "company")
    original = {name: getattr(view, name).clone() for name in properties}
    for name in properties:
        getattr(view, name).zero_()
    for name in properties:
        torch.testing.assert_close(getattr(view, name), original[name], rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(learner.read_view(), name), original[name], rtol=0, atol=0
        )
    for mode in MODES:
        after = view.query(words, mode=mode)
        for name in vars(after):
            torch.testing.assert_close(
                getattr(after, name), getattr(before[mode], name), rtol=0, atol=0
            )


def test_ubiquitous_word_has_no_centered_evidence_not_amplified_roundoff():
    keys, contents, incidence = random_evidence(count=17)
    incidence[:, 0] = True
    lexicon = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=7)
    lexicon.append(keys[:3], contents[:3], incidence[:3])
    lexicon.append(keys[3:], contents[3:], incidence[3:])
    for mode in MODES:
        result = lexicon.query(torch.tensor([[0, -1]]), mode=mode)
        assert result.covered[0, 0]
        assert result.observation_counts[0, 0] == 17
        assert not result.vectors.any()


@pytest.mark.parametrize("mode", MODES)
def test_single_word_context_is_direct_and_unknown_words_are_visible_zero_signal(mode):
    keys, contents, incidence = random_evidence(feature_count=8)
    incidence[:, 7] = False
    lexicon = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=8)
    lexicon.append(keys, contents, incidence)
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
        torch.testing.assert_close(result.vectors[0], lexicon.read_view().direct[0])


def test_append_revises_prototypes_and_matches_acquiring_same_experience_in_one_batch():
    keys, contents, incidence = random_evidence(count=17)
    growing = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=7)
    growing.append(keys[:6], contents[:6], incidence[:6], update_label="first")
    before = growing.read_view().direct.clone()
    growing.append(keys[6:], contents[6:], incidence[6:], update_label="second")
    batch = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=7)
    batch.append(keys, contents, incidence)
    assert not torch.allclose(before, growing.read_view().direct)
    assert growing.history == [
        dict(start=0, stop=6, label="first"),
        dict(start=6, stop=17, label="second"),
    ]
    torch.testing.assert_close(
        growing.read_view().direct, batch.read_view().direct, atol=2e-6, rtol=2e-6
    )
    torch.testing.assert_close(
        growing.read_view().company, batch.read_view().company, atol=2e-6, rtol=2e-6
    )
    torch.testing.assert_close(growing.read_view().ppmi, batch.read_view().ppmi)
    torch.testing.assert_close(growing.read_view().feature_counts, batch.read_view().feature_counts)
    for mode in MODES:
        words = torch.tensor([[0, 2], [3, 4]])
        torch.testing.assert_close(
            growing.query(words, mode=mode).vectors,
            batch.query(words, mode=mode).vectors,
            atol=2e-6,
            rtol=2e-6,
        )


def test_append_owns_detached_inputs_and_counts_each_photo_once():
    keys, contents, incidence = random_evidence(count=4)
    contents.requires_grad_()
    expected_contents, expected_incidence = contents.detach().clone(), incidence.clone()
    lexicon = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=7)
    lexicon.append(keys, contents, incidence)
    with torch.no_grad():
        contents.zero_()
    incidence.zero_()
    torch.testing.assert_close(lexicon.read_view().contents, expected_contents)
    torch.testing.assert_close(lexicon.read_view().incidence, expected_incidence)
    assert not lexicon.read_view().contents.requires_grad
    assert lexicon.read_view().feature_counts.max() <= 4
    with pytest.raises(ValueError, match="new unique"):
        lexicon.append(keys[:1], expected_contents[:1], expected_incidence[:1])
    assert lexicon.count == 4
    # Repeated captions of one photo cannot become extra observations.
    with pytest.raises(ValueError, match="new unique"):
        lexicon.append(["new", "new"], expected_contents[:2], expected_incidence[:2])


def test_caller_context_changes_only_the_context_selection_and_is_repeatable():
    lexicon = contextual_evidence()
    originals = (
        lexicon.read_view().contents.clone(),
        lexicon.read_view().incidence.clone(),
        lexicon.read_view().ppmi.clone(),
    )
    words = torch.tensor([[0, 1], [2, 4]])
    actual = lexicon.query(words, mode="context")
    permutation = torch.randperm(
        len(lexicon.read_view().incidence), generator=torch.Generator().manual_seed(7)
    )
    context = lexicon.read_view().incidence[permutation]
    shuffled = lexicon.query(words, mode="context", context_incidence=context)
    again = lexicon.query(words, mode="context", context_incidence=context)
    torch.testing.assert_close(shuffled.vectors, again.vectors, atol=0, rtol=0)
    torch.testing.assert_close(shuffled.observation_counts, actual.observation_counts)
    assert not torch.allclose(shuffled.vectors, actual.vectors)
    for before, after in zip(
        originals,
        (lexicon.read_view().contents, lexicon.read_view().incidence, lexicon.read_view().ppmi),
    ):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    with pytest.raises(ValueError, match="context evidence"):
        lexicon.query(words, mode="direct", context_incidence=context)
    with pytest.raises(ValueError, match="context evidence"):
        lexicon.query(words, mode="context", context_incidence=context.float())


def test_save_restart_retains_updates_and_supports_further_acquisition(tmp_path):
    keys, contents, incidence = random_evidence(count=13)
    lexicon = CooccurrenceLearner(NAMESPACE, dim=64, feature_count=7)
    lexicon.append(keys[:4], contents[:4], incidence[:4], update_label="first")
    lexicon.append(keys[4:9], contents[4:9], incidence[4:9], update_label="second")
    path = tmp_path / "episodes.pt"
    checksum = lexicon.save(path)
    restored = CooccurrenceLearner.load(
        path, expected_namespace=NAMESPACE, expected_sha256=checksum
    )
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
    restored.append(keys[9:], contents[9:], incidence[9:], update_label="third")
    lexicon.append(keys[9:], contents[9:], incidence[9:], update_label="third")
    torch.testing.assert_close(
        restored.read_view().direct, lexicon.read_view().direct, atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="incompatible model namespace"):
        CooccurrenceLearner.load(path, expected_namespace="b" * 64)
    with pytest.raises(ValueError, match="checksum mismatch"):
        CooccurrenceLearner.load(path, expected_namespace=NAMESPACE, expected_sha256="b" * 64)
    with pytest.raises(AttributeError):
        restored.namespace = "b" * 64


def test_query_does_not_consult_source_files(tmp_path, monkeypatch):
    lexicon = contextual_evidence()
    lexicon.save(tmp_path / "episodes.pt")
    restored = CooccurrenceLearner.load(tmp_path / "episodes.pt", expected_namespace=NAMESPACE)

    def forbidden(*args, **kwargs):
        raise AssertionError("query tried to read source data")

    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    for mode in MODES:
        assert restored.query(torch.tensor([[0, 1]]), mode=mode).covered.all()


def test_empty_state_and_full_hyperdimensional_vectors_round_trip(tmp_path):
    lexicon = CooccurrenceLearner(NAMESPACE, feature_count=3)
    for mode in MODES:
        result = lexicon.query(torch.tensor([[0, -1]]), mode=mode)
        assert result.vectors.shape == (1, 2048)
        assert not result.vectors.any()
        assert not result.covered.any()
    path = tmp_path / "empty.pt"
    lexicon.save(path)
    loaded = CooccurrenceLearner.load(path, expected_namespace=NAMESPACE)
    keys, contents, incidence = random_evidence(count=3, feature_count=3, dim=2048)
    loaded.append(keys, contents, incidence)
    assert loaded.query(torch.tensor([[0, 1]])).vectors.shape == (1, 2048)


@pytest.mark.parametrize(
    "mutation", ["namespace", "history", "extra", "dtype", "extra_row", "receipt"]
)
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
        saved["memory"]["state"]["times"] = saved["memory"]["state"]["times"].to(torch.complex128)
        saved["memory"]["digest"] = content_digest(saved["memory"]["state"])
    elif mutation == "extra_row":
        saved["occurrences"].append(saved["occurrences"][0])
    elif mutation == "receipt":
        saved["episode_keys"][0] = "different-source"
    torch.save(saved, path)
    with pytest.raises(ValueError):
        CooccurrenceLearner.load(path, expected_namespace=NAMESPACE)


def test_2048_cooccurrence_evidence_shares_mixed_memory_and_restarts(tmp_path):
    memory = Memory()
    mind = Mind(memory.context.givens, memory=memory)
    mind.admit_encoded(torch.ones(memory.dim, dtype=torch.complex64), ticks=3)
    learner = CooccurrenceLearner(
        NAMESPACE, feature_namespace="c" * 64, feature_count=3, memory=memory
    )
    keys, contents, incidence = random_evidence(count=3, feature_count=3, dim=2048)
    incidence[:] = torch.tensor([[True, False, True], [False, True, True], [True, True, False]])
    learner.append(keys[:2], contents[:2], incidence[:2], ticks=[4, 6])
    captured = learner.read_view()
    mind.admit_encoded(torch.full((memory.dim,), 0.5j, dtype=torch.complex64), ticks=8)
    learner.append(keys[2:], contents[2:], incidence[2:], ticks=2)
    assert captured.count == 2 and learner.count == 3 and len(memory) == 5
    first = memory.whole_at(1)
    content, feature, _ = memory.members(first)
    assert isinstance(content, VectorMember) and isinstance(feature, VectorMember)
    assert torch.equal(content.decoded(), contents[0])
    assert torch.equal(memory.projection_at(1), contents[0])
    matches = memory.lookup([[feature]])[0]
    assert {memory.occurrence_index(whole) for whole in matches} == {1, 4}
    assert torch.equal(learner.read_view().contents, contents)
    assert torch.equal(learner.read_view().incidence, incidence)
    before = content_digest(memory.state())
    with pytest.raises(ValueError, match="new unique"):
        learner.append(keys[:1], contents[:1], incidence[:1])
    assert content_digest(memory.state()) == before
    path = tmp_path / "cooccurrence.pt"
    learner.save(path)
    restored = CooccurrenceLearner.load(path, expected_namespace=NAMESPACE)
    assert content_digest(restored.memory.state()) == before
    assert torch.equal(restored.memory.whole_at(1), first)
    for mode in MODES:
        torch.testing.assert_close(
            learner.query(torch.tensor([[0, 2]]), mode=mode).vectors,
            restored.query(torch.tensor([[0, 2]]), mode=mode).vectors,
            atol=0,
            rtol=0,
        )
