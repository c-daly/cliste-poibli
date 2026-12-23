"""Batched regional scoring, including exact scalar refinement of close results."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch

from cliste.core.host import to_host
from cliste.life.visual.history import NativeRecordRef

if TYPE_CHECKING:
    from cliste.life.visual.history import NativeHistoryRead


_REGION_CHUNK = 256
_SCORE_GUARD = 4e-6


def empty_result(status: str) -> dict[str, Any]:
    return dict(
        status=status,
        candidate=None,
        episode=None,
        top_score=None,
        margin=None,
        scores=[],
        regions=[],
    )


def result_status(
    top: float | None, margin: float | None, score_threshold: float, margin_threshold: float
) -> str:
    """Apply the native recognition and ambiguity rules to ordered scores."""
    if top is None or not math.isfinite(top) or top < score_threshold:
        return "below_threshold"
    if margin is not None and (margin <= 0 or margin < margin_threshold):
        return "ambiguous"
    return "accepted"


def ranked_result(
    scores: Sequence[float],
    regions: Sequence[int],
    score_threshold: float,
    margin_threshold: float,
    *,
    indices: Sequence[int] | None = None,
    row_count: int | None = None,
) -> dict[str, Any]:
    """Rank a captured result set, preserving native ordinal tie ordering."""
    if len(scores) != len(regions):
        raise ValueError("regional scores and selections must be aligned")
    if not len(scores):
        return empty_result("empty")
    ranking = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    candidate = ranking[0]
    top = scores[candidate]
    margin = top - scores[ranking[1]] if len(ranking) > 1 else None
    status = result_status(top, margin, score_threshold, margin_threshold)
    result_scores = [value if math.isfinite(value) else None for value in scores]
    result_regions = list(regions)
    if indices is not None:
        if row_count is None or len(indices) != len(scores):
            raise ValueError("regional scores and common occurrence indices must be aligned")
        candidate = indices[candidate]
        result_scores = expand_episode_values(result_scores, indices, row_count, None)
        result_regions = expand_episode_values(result_regions, indices, row_count, -1)
    return dict(
        status=status,
        candidate=candidate,
        episode=candidate if status == "accepted" else None,
        top_score=top if math.isfinite(top) else None,
        margin=margin if margin is None or math.isfinite(margin) else None,
        scores=result_scores,
        regions=result_regions,
    )


def expand_episode_values(values, indices, row_count, missing):
    """Scatter eligible-episode values into actual common occurrence order."""
    if len(values) != len(indices):
        raise ValueError("episode values and common occurrence indices must be aligned")
    expanded = [missing] * row_count
    for ordinal, value in zip(indices, values, strict=True):
        expanded[ordinal] = value
    return expanded


def recall_vector_norm(vector: torch.Tensor, dim: int) -> torch.Tensor:
    """Validate an ordinary native cue and retain its original normalization."""
    if (
        not isinstance(vector, torch.Tensor)
        or vector.shape != (dim,)
        or vector.dtype != torch.complex64
        or not torch.isfinite(vector).all()
    ):
        raise ValueError("recall requires finite complex64[D]")
    norm = vector.norm()
    if not torch.isfinite(norm):
        raise ValueError("nonfinite recall norm")
    return norm


def region_chunks(record, fingerprint, *, cache, device, dim, decode):
    """Reconstruct packed regions once per bounded block for any visual scan."""
    common = isinstance(record, NativeRecordRef)
    count = record.region_count if common else len(record["packed"])
    for start in range(0, count, _REGION_CHUNK):
        stop = min(start + _REGION_CHUNK, count)

        def reconstruct():
            if common:
                return record.decoded_regions(start, stop).to(device)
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
    records: Sequence[object],
    fingerprints: Sequence[object],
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
    guard = _SCORE_GUARD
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


def _history_chunks(
    view: NativeHistoryRead, device: torch.device | str
) -> Callable[[int, object], Iterator[tuple[int, torch.Tensor, torch.Tensor]]]:
    """Read bounded, ordered regions from one immutable common-history prefix."""

    def chunks(episode: int, _fingerprint: object):
        count = view.region_count_at(episode)
        for start in range(0, count, _REGION_CHUNK):
            stop = min(start + _REGION_CHUNK, count)
            raw = view.decoded_regions_at(episode, start, stop).to(device)
            yield start, raw, raw.norm(dim=1)

    return chunks


def _validate_thresholds(score_threshold: float, margin_threshold: float) -> None:
    for value, name, low, high in (
        (score_threshold, "score_threshold", -1, 1),
        (margin_threshold, "margin_threshold", 0, 2),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"invalid {name}")


@torch.no_grad()
def search_history_vector(
    view: NativeHistoryRead,
    vector: torch.Tensor,
    *,
    device: torch.device | str,
    score_threshold: float,
    margin_threshold: float,
) -> dict[str, Any]:
    """Search a captured common visual history using native single-cue scoring."""
    _validate_thresholds(score_threshold, margin_threshold)
    norm = recall_vector_norm(vector, view.dim)
    if float(norm) == 0:
        return empty_result("insufficient")
    indices = view.eligible_indices
    if not indices:
        return empty_result("empty")
    query = vector.to(device)
    scores, regions = scan_vector(
        _history_chunks(view, device),
        query,
        query.norm().clamp_min(1e-20),
        indices,
        (None,) * len(indices),
    )
    return ranked_result(
        scores, regions, score_threshold, margin_threshold, indices=indices, row_count=len(view)
    )


@torch.no_grad()
def search_history_vectors(
    view: NativeHistoryRead,
    vectors: torch.Tensor,
    *,
    device: torch.device | str,
    score_threshold: float,
    margin_threshold: float,
    query_batch: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, int | float]]]:
    """Search a captured common visual history with native batched refinement.

    Results and refinement receipts follow the original query order. No visual
    state is installed; a caller decides how to use these historical results.
    """
    _validate_thresholds(score_threshold, margin_threshold)
    if (
        not isinstance(vectors, torch.Tensor)
        or vectors.ndim != 2
        or vectors.shape[1] != view.dim
        or vectors.dtype != torch.complex64
    ):
        raise ValueError("recall requires complex64[B,D]")
    if query_batch is not None and (type(query_batch) is not int or query_batch < 1):
        raise ValueError("query scan batch must be a positive integer")
    source_norms = [recall_vector_norm(vector, view.dim) for vector in vectors]
    valid = [index for index, norm in enumerate(source_norms) if float(norm) != 0]
    results = [empty_result("insufficient") for _ in vectors]
    refinements: list[dict[str, int | float]] = [
        dict(episodes=0, chunks=0, score_guard=_SCORE_GUARD) for _ in vectors
    ]
    indices = view.eligible_indices
    if valid and not indices:
        for index in valid:
            results[index] = empty_result("empty")
    elif valid:
        queries = torch.stack([vectors[index] for index in valid]).to(device)
        norms = torch.stack([query.norm() for query in queries]).clamp_min(1e-20)
        scores, regions, receipts = scan(
            _history_chunks(view, device),
            queries,
            norms,
            indices,
            (None,) * len(indices),
            query_batch,
        )
        for row, index in enumerate(valid):
            results[index] = ranked_result(
                scores[row],
                regions[row],
                score_threshold,
                margin_threshold,
                indices=indices,
                row_count=len(view),
            )
            refinements[index] = receipts[row]
    return results, refinements


def score_cues(mind, view, encoded, acceptances):
    """Rank every cue in one scan. Select work only after the caller verifies the view."""
    records, fingerprints = view.records, view.fingerprints
    valid = [
        i
        for i, (vector, _) in enumerate(encoded)
        if vector is not None and float(vector.norm()) != 0
    ]
    raw_results = [empty_result("insufficient") for _ in encoded]
    refinements = [dict(episodes=0, chunks=0, score_guard=_SCORE_GUARD) for _ in encoded]
    if valid and not records:
        for index in valid:
            raw_results[index] = empty_result("empty")
    elif valid:
        vectors = torch.stack([encoded[index][0] for index in valid]).to(mind.device)
        norms = torch.stack([vector.norm() for vector in vectors]).clamp_min(1e-20)
        scores, regions, scan_refinements = mind.perception._scan_query_matrix(
            vectors, norms, records, fingerprints
        )
        for row, index in enumerate(valid):
            raw_results[index] = mind.perception._ranked_result(
                scores[row], regions[row], view=view
            )
            refinements[index] = scan_refinements[row]
    results, last_accepted = [], None
    for (vector, info), raw, refined in zip(encoded, raw_results, refinements):
        policies = {
            policy: mind.perception._query_result(dict(raw, **info), policy)
            for policy in acceptances
        }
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
