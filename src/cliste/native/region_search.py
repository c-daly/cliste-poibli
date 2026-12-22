"""Batched regional scoring, including exact scalar refinement of close results."""

import math
from collections.abc import Callable, Sequence

import torch

from cliste.core.host import to_host


def region_chunks(record, fingerprint, *, cache, device, dim, decode):
    """Reconstruct packed regions once per bounded block for any visual scan."""
    count = len(record["packed"])
    for start in range(0, count, 256):
        stop = min(start + 256, count)

        def reconstruct():
            return decode(record["packed"][start:stop], record["scales"][start:stop], 8).to(device)

        cached = cache.chunk(record, fingerprint, start, stop - start, dim, reconstruct)
        if cached is None:
            raw = reconstruct()
            cached = raw, raw.norm(dim=1)
        yield start, *cached


def _scan_exact(chunks, vectors, qnorms, record, fingerprint, rows, batch):
    """Scan selected queries with independent single-row products for one episode."""
    best = torch.full((len(rows),), -float("inf"), device=vectors.device)
    selected = torch.full((len(rows),), -1, dtype=torch.int64, device=vectors.device)
    chunk_count = 0
    for start, raw, norms in chunks(record, fingerprint):
        chunk_count += 1
        for begin in range(0, len(rows), batch):
            block = slice(begin, min(begin + batch, len(rows)))
            selected_rows = rows[block]
            similarity = torch.stack(
                [(vectors[row : row + 1] @ raw.conj().T).real[0] for row in selected_rows]
            )
            similarity /= qnorms[selected_rows, None] * norms.clamp_min(1e-20)[None]
            similarity.clamp_(-1, 1)
            similarity.masked_fill_((norms == 0)[None], -float("inf"))
            maximum, where = similarity.max(1)
            selected[block] = torch.where(maximum > best[block], where + start, selected[block])
            best[block] = torch.maximum(best[block], maximum)
    return best, selected, chunk_count


def scan_vector(
    chunks: Callable,
    vector: torch.Tensor,
    qnorm: torch.Tensor,
    records: Sequence[dict],
    fingerprints: Sequence[tuple],
) -> tuple[list[float], list[int]]:
    """Single-query regional scores with the same arithmetic as batched refinement."""
    scores, regions = [], []
    for record, fingerprint in zip(records, fingerprints):
        best, selected, _ = _scan_exact(
            chunks, vector[None], qnorm[None], record, fingerprint, [0], 1
        )
        scores.append(float(best[0]))
        regions.append(int(selected[0]))
    return scores, regions


def scan(chunks, vectors, qnorms, records, fingerprints, query_batch):
    """Scan retained chunks once, optionally bounding inner query matrix products.

    Query blocks share each reconstructed memory chunk. None preserves the
    original single-block calculation; scalar near-tie refinement is unchanged.
    """
    count = len(vectors)
    if query_batch is not None and (type(query_batch) is not int or query_batch < 1):
        raise ValueError("query scan batch must be a positive integer")
    batch = max(1, count) if query_batch is None else query_batch
    all_scores = torch.empty((count, len(records)), device=vectors.device)
    all_regions = torch.empty((count, len(records)), dtype=torch.int64, device=vectors.device)
    region_close = torch.empty((count, len(records)), dtype=torch.bool, device=vectors.device)
    guard = 4e-6
    for episode, (record, fingerprint) in enumerate(zip(records, fingerprints)):
        best = torch.full((count,), -float("inf"), device=vectors.device)
        second = best.clone()
        selected = torch.full((count,), -1, dtype=torch.int64, device=vectors.device)
        for start, raw, norms in chunks(record, fingerprint):
            for begin in range(0, count, batch):
                block = slice(begin, min(begin + batch, count))
                similarity = (vectors[block] @ raw.conj().T).real
                similarity /= qnorms[block, None] * norms.clamp_min(1e-20)[None]
                similarity.clamp_(-1, 1)
                similarity.masked_fill_((norms == 0)[None], -float("inf"))
                maximum, where = similarity.max(1)
                runners = (
                    similarity.topk(2, dim=1).values[:, 1]
                    if similarity.shape[1] > 1
                    else torch.full_like(maximum, -float("inf"))
                )
                second[block] = (
                    torch.stack((best[block], second[block], maximum, runners), 1)
                    .topk(2, dim=1)
                    .values[:, 1]
                )
                selected[block] = torch.where(maximum > best[block], where + start, selected[block])
                best[block] = torch.maximum(best[block], maximum)
        all_scores[:, episode] = best
        all_regions[:, episode] = selected
        region_close[:, episode] = torch.isfinite(best) & ((best - second) <= guard)
    # GEMM can differ from GEMV by a few ulps. Revisit close competitors with
    # the original single-row arithmetic, never change tie/threshold rules.
    # Always refine the best two episodes to retain exact acceptance margins.
    # Tail episodes need refinement only near one another or a regional tie.
    scores = all_scores.cpu().tolist()
    refine = region_close.cpu().tolist()
    for row, values in enumerate(scores):
        ranking = sorted(range(len(values)), key=lambda i: (-values[i], i))
        for index in ranking[:2]:
            refine[row][index] = True
        for left, right in zip(ranking, ranking[1:]):
            if math.isfinite(values[left]) and values[left] - values[right] <= guard:
                refine[row][left] = refine[row][right] = True
    receipts = [dict(episodes=0, chunks=0, score_guard=guard) for _ in range(count)]
    for episode, (record, fingerprint) in enumerate(zip(records, fingerprints)):
        rows = [row for row in range(count) if refine[row][episode]]
        if not rows:
            continue
        # These few single-row products deliberately reproduce the accepted
        # arithmetic where rounding could change a ranking or region.
        best, selected, chunk_count = _scan_exact(
            chunks, vectors, qnorms, record, fingerprint, rows, batch
        )
        all_scores[rows, episode], all_regions[rows, episode] = best, selected
        for row in rows:
            receipts[row]["episodes"] += 1
            receipts[row]["chunks"] += chunk_count
    return all_scores.cpu().tolist(), all_regions.cpu().tolist(), receipts


def score_cues(mind, view, encoded, acceptances):
    """Rank every cue in one scan. Select work only after the caller verifies the view."""
    records, fingerprints = view.records, view.fingerprints
    valid = [
        i
        for i, (vector, _) in enumerate(encoded)
        if vector is not None and float(vector.norm()) != 0
    ]
    raw_results = [mind._empty("insufficient") for _ in encoded]
    refinements = [dict(episodes=0, chunks=0, score_guard=4e-6) for _ in encoded]
    if valid and not records:
        for index in valid:
            raw_results[index] = mind._empty("empty")
    elif valid:
        vectors = torch.stack([encoded[index][0] for index in valid]).to(mind.device)
        norms = torch.stack([vector.norm() for vector in vectors]).clamp_min(1e-20)
        scores, regions, scan_refinements = mind._scan_query_matrix(
            vectors, norms, records, fingerprints
        )
        for row, index in enumerate(valid):
            raw_results[index] = mind._ranked_result(scores[row], regions[row])
            refinements[index] = scan_refinements[row]
    results, last_accepted = [], None
    for (vector, info), raw, refined in zip(encoded, raw_results, refinements):
        policies = {policy: mind._query_result(dict(raw, **info), policy) for policy in acceptances}
        for result in policies.values():
            if result["status"] == "accepted":
                last_accepted = result["episode"]
        results.append(
            dict(
                vector=None if vector is None else to_host(vector),
                policies=policies,
                numerical_refinement=refined,
            )
        )
    return results, last_accepted
