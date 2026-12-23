"""Ranking preserves both the admission and recall policies that use it."""

import pytest
import torch

from cliste.core.vsa import AMBIGUOUS, cleanup
from cliste.core.patterns import PatternBank, VocabularyConfig
from cliste.life.visual.region_search import scan, scan_vector


@pytest.mark.parametrize("bank_chunk", [1, 2, 8])
def test_pattern_ranking_keeps_legacy_ties_and_slot_eligibility(bank_chunk):
    bank = PatternBank(
        2,
        VocabularyConfig(
            max_entries=5,
            threshold=0.5,
            position_restricted=True,
            query_batch=2,
            bank_chunk=bank_chunk,
        ),
    )
    bank.vectors[:] = torch.tensor(
        [[1, 0], [2, 0], [0, 1j], [0, 0], [-1, 0]], dtype=torch.complex64
    )
    bank.slots[:] = torch.tensor([0, 0, 1, 1, 0])
    bank.n = 5
    queries = torch.tensor([[1, 0], [1, 0], [0, 2j], [0, 0], [1, 0]], dtype=torch.complex64)
    slots = torch.tensor([0, 1, 1, 1, 9])
    ids, values = bank.scores(queries, slots)
    assert ids.tolist() == [[0, 1], [2, 3], [2, 3], [2, 3], [-1, -1]]
    assert values.tolist() == [
        [1, 1],
        [0, 0],
        [1, 0],
        [0, 0],
        [-float("inf"), -float("inf")],
    ]
    accepted, _ = bank.match(queries, slots)
    assert accepted.tolist() == [0, -1, 2, -1, -1]
    # Identical candidates have two different acceptance policies, not two rankings.
    result = cleanup(queries[0], bank.vectors[:2], threshold=0.5, margin=0)
    assert result.candidates.item() == 0
    assert result.status.item() == AMBIGUOUS


def test_pattern_scores_retain_the_original_post_dot_cosine_arithmetic():
    gen = torch.Generator().manual_seed(904)
    probes = torch.randn((7, 37), generator=gen, dtype=torch.complex64)
    values = torch.randn((5, 37), generator=gen, dtype=torch.complex64)
    values *= torch.tensor([10, 0.1, 1, 2, 0.5])[:, None]
    bank = PatternBank(37, VocabularyConfig(max_entries=5))
    bank.vectors[:] = values
    bank.n = len(values)
    similarities = (probes @ values.conj().T).real / (
        probes.norm(dim=-1).clamp_min(1e-20)[:, None] * values.norm(dim=-1)[None].clamp_min(1e-20)
    )
    similarities = similarities.clamp(-1, 1)
    order = similarities.argsort(descending=True, stable=True, dim=1)[:, :2]
    actual, scores = bank.scores(probes)
    assert torch.equal(actual, order)
    assert torch.equal(scores, similarities.gather(1, order))


def test_pattern_admission_sees_only_preceding_new_patterns_and_respects_capacity():
    bank = PatternBank(2, VocabularyConfig(max_entries=2, threshold=0.95, position_restricted=True))
    features = torch.tensor([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], dtype=torch.complex64)
    slots = torch.tensor([0, 0, 1, 1, 0])
    chosen, before = bank.admit(features, slots)
    assert before == 0
    assert bank.n == 2
    assert chosen.tolist() == [0, 0, 1, -1, 0]
    assert torch.equal(bank.vectors[: bank.n], features[[0, 2]])
    assert bank.slots[: bank.n].tolist() == [0, 1]


def test_single_and_batched_region_scans_share_exact_arithmetic_and_stable_ties():
    records = [
        torch.tensor([[0, 0], [2, 0], [1, 0]], dtype=torch.complex64),
        torch.tensor([[0, 4j]], dtype=torch.complex64),
        torch.zeros((2, 2), dtype=torch.complex64),
    ]
    fingerprints = [(i,) for i in range(len(records))]
    calls = [0] * len(records)

    def chunks(record, fingerprint):
        calls[fingerprint[0]] += 1
        for start in range(0, len(record), 2):
            raw = record[start : start + 2]
            yield start, raw, raw.norm(dim=1)

    queries = torch.tensor([[3, 0], [0, 2j]], dtype=torch.complex64)
    norms = queries.norm(dim=1)
    expected_scores = [[1, 0, -float("inf")], [0, 1, -float("inf")]]
    expected_regions = [[1, 0, -1], [1, 0, -1]]
    for row, query in enumerate(queries):
        scores, regions = scan_vector(chunks, query, norms[row], records, fingerprints)
        assert scores == expected_scores[row]
        assert regions == expected_regions[row]
    assert calls == [2, 2, 2]

    calls[:] = [0, 0, 0]
    scores, regions, receipts = scan(chunks, queries, norms, records, fingerprints, 1)
    assert scores == expected_scores
    assert regions == expected_regions
    assert [r["episodes"] for r in receipts] == [2, 2]
    assert [r["chunks"] for r in receipts] == [3, 3]
    assert calls == [2, 2, 1]
