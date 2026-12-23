"""Read-only similarity associations, independent of recognition acceptance.

The default score is the strongest native regional cosine with any input region.
Optional means cover every representable input region, with uniform or bounded
feature-heterogeneity weights. None of these rules makes a semantic relevance claim.
All finite scores remain eligible, including negative scores and exact ties.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from cliste.life.visual.recall_cache import MemoryView
from cliste.codecs.features import DensePercept
from cliste.core.tensors import content_digest
from cliste.codecs.representation import _image, decode_dimensions, region_origins

SEARCH_BATCH = 16


@dataclass(frozen=True)
class AssociationMatch:
    """Remembered content, aggregate score, and explicit regional contributions.

    Legacy region fields identify the strongest local pair. For mean aggregation
    this pair is an illustration, not the sole cause of the aggregate ranking.
    """

    episode: int
    score: float
    query_region: int
    memory_region: int
    query_origin: tuple[int, int] | None
    memory_origin: tuple[int, int]
    content: DensePercept
    regional_score: float
    contributions: tuple[dict[str, Any], ...]

    def metadata(self) -> dict[str, Any]:
        return dict(
            episode=self.episode,
            score=self.score,
            query_region=self.query_region,
            memory_region=self.memory_region,
            query_origin=None if self.query_origin is None else list(self.query_origin),
            memory_origin=list(self.memory_origin),
            codec_identity=[self.content.state_sha256, self.content.checkpoint_sha256],
            regional_score=self.regional_score,
            region_role="strongest local pair; aggregate uses all listed contributions",
            contributions=[
                {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in contribution.items()
                }
                for contribution in self.contributions
            ],
        )


@dataclass(frozen=True)
class AssociationResult:
    """Owned vectors plus JSON-safe metadata; nothing is installed as working state."""

    status: str
    requested: int
    input_kind: str
    geometry: tuple[int, int] | None
    codec_identity: tuple[str, str]
    query_vectors: torch.Tensor
    query_origins: tuple[tuple[int, int], ...] | None
    matches: tuple[AssociationMatch, ...]
    episode_scores: tuple[dict[str, Any], ...]
    numerical_refinement: tuple[dict[str, Any], ...]
    aggregation: str
    regional_scores: torch.Tensor
    regional_memory_regions: torch.Tensor
    heterogeneity: torch.Tensor | None
    region_weights: torch.Tensor | None
    _view: MemoryView = field(repr=False, compare=False)
    _evidence_sha256: str = field(repr=False, compare=False)

    def metadata(self, *, include_scores: bool = False) -> dict[str, Any]:
        result = dict(
            status=self.status,
            requested=self.requested,
            returned=len(self.matches),
            input_kind=self.input_kind,
            geometry=None if self.geometry is None else list(self.geometry),
            codec_identity=list(self.codec_identity),
            query_region_count=len(self.query_vectors),
            query_origins=(
                None if self.query_origins is None else [list(x) for x in self.query_origins]
            ),
            aggregation=self.aggregation,
            similarity={
                "max": "maximum regional real cosine",
                "mean": "mean of regional best real cosines",
                "heterogeneity": "heterogeneity-weighted mean of regional best real cosines",
            }[self.aggregation],
            heterogeneity=None if self.heterogeneity is None else self.heterogeneity.tolist(),
            region_weights=None if self.region_weights is None else self.region_weights.tolist(),
            matches=[match.metadata() for match in self.matches],
            numerical_refinement=[dict(value) for value in self.numerical_refinement],
        )
        if include_scores:
            result["episode_scores"] = [dict(value) for value in self.episode_scores]
        return result


def _identity(mind, identity: Sequence[str]) -> tuple[str, str]:
    if not isinstance(identity, (tuple, list)) or len(identity) != 2:
        raise ValueError("association requires a registered codec identity pair")
    value = (identity[0], identity[1])
    if mind.perception._codec_trial is None:
        if value != mind.perception.identity:
            raise ValueError("association codec identity is not registered")
    else:
        mind.perception._codec_trial.producer(value)
    return value


def _vectors(vectors: torch.Tensor, dim: int) -> torch.Tensor:
    if (
        not isinstance(vectors, torch.Tensor)
        or vectors.layout != torch.strided
        or vectors.dtype != torch.complex64
        or vectors.ndim not in (1, 2)
        or vectors.shape[-1] != dim
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError("association requires finite complex64[D] or [regions,D] vectors")
    return vectors[None] if vectors.ndim == 1 else vectors


def _top_k(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("association top_k must be a positive integer")


def _aggregation(value: str) -> None:
    if value not in ("max", "mean", "heterogeneity"):
        raise ValueError("association aggregation must be max, mean or heterogeneity")


def _heterogeneity(value: object, count: int) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float32
        or value.shape != (count,)
        or not torch.isfinite(value).all()
        or ((value < 0) | (value > 1)).any()
    ):
        raise ValueError("heterogeneity requires finite float32[regions] values in [0,1]")
    return value.detach().cpu().clone()


def _weights(aggregation, valid, heterogeneity):
    if aggregation == "max":
        return None
    weights = valid.to(torch.float64)
    if aggregation == "heterogeneity":
        if heterogeneity is None:
            raise ValueError("heterogeneity aggregation requires unbound feature heterogeneity")
        values = _heterogeneity(heterogeneity, len(valid)).double()
        largest = float(values[valid].max()) if valid.any() else 0.0
        if largest > 1e-6:
            weights *= 1 + 3 * values / largest
    if valid.any():
        weights /= weights.sum()
    return weights


def _evidence(result):
    return content_digest(
        dict(
            query_vectors=result.query_vectors,
            query_origins=result.query_origins,
            regional_scores=result.regional_scores,
            regional_memory_regions=result.regional_memory_regions,
            heterogeneity=result.heterogeneity,
            codec_identity=result.codec_identity,
            input_kind=result.input_kind,
            geometry=result.geometry,
        )
    )


def _finish(
    mind,
    *,
    view,
    top_k,
    input_kind,
    geometry,
    codec_identity,
    query_vectors,
    query_origins,
    regional_scores,
    regional_memory_regions,
    heterogeneity,
    refinements,
    aggregation,
):
    valid = (query_vectors != 0).any(dim=1)
    weights = _weights(aggregation, valid, heterogeneity)
    count = view.row_count
    if len(query_vectors):
        local_best, best_query = regional_scores.max(dim=0)
    else:
        local_best = torch.full((count,), -float("inf"))
        best_query = torch.full((count,), -1, dtype=torch.int64)
    aggregate = local_best.clone()
    if weights is not None:
        # Invalid/empty rows never supply a cosine. Mask before multiplication
        # so zero weights cannot turn -inf into NaN. A zero-memory episode stays
        # ineligible even though all finite weak/negative scores remain eligible.
        finite = torch.isfinite(regional_scores)
        aggregate = (regional_scores.masked_fill(~finite, 0).double() * weights[:, None]).sum(0)
        represented = finite[valid].all(0) if valid.any() else torch.zeros(count, dtype=torch.bool)
        aggregate.masked_fill_(~represented, -float("inf"))
    eligible = torch.isfinite(aggregate).nonzero().flatten().tolist()
    ranking = sorted(eligible, key=lambda episode: (-float(aggregate[episode]), episode))
    best_memory = torch.full((count,), -1, dtype=torch.int64)
    if len(query_vectors):
        best_memory = regional_memory_regions[best_query, torch.arange(count)]
    matches = []
    valid_indices = valid.nonzero().flatten().tolist()
    for episode in ranking[:top_k]:
        content = view.memory.dense_percept(view.record_at(episode))
        remembered_origins = region_origins(*decode_dimensions(content.dimensions))
        qindex, mindex = int(best_query[episode]), int(best_memory[episode])
        contributions = []
        for query_index in valid_indices:
            memory_index = int(regional_memory_regions[query_index, episode])
            score = float(regional_scores[query_index, episode])
            weight = (
                float(query_index == qindex) if weights is None else float(weights[query_index])
            )
            contributions.append(
                dict(
                    query_region=query_index,
                    memory_region=memory_index,
                    query_origin=None if query_origins is None else query_origins[query_index],
                    memory_origin=tuple(remembered_origins[memory_index].tolist()),
                    regional_score=score,
                    weight=weight,
                    weighted_score=score * weight,
                )
            )
        matches.append(
            AssociationMatch(
                episode=episode,
                score=float(aggregate[episode]),
                query_region=qindex,
                memory_region=mindex,
                query_origin=None if query_origins is None else query_origins[qindex],
                memory_origin=tuple(remembered_origins[mindex].tolist()),
                content=content,
                regional_score=float(local_best[episode]),
                contributions=tuple(contributions),
            )
        )
    view.verify(mind, "native association")
    status = (
        "associated"
        if matches
        else "no_signal" if not valid.any() or view.records else "empty_memory"
    )
    result = AssociationResult(
        status=status,
        requested=top_k,
        input_kind=input_kind,
        geometry=geometry,
        codec_identity=codec_identity,
        query_vectors=query_vectors,
        query_origins=query_origins,
        matches=tuple(matches),
        episode_scores=tuple(
            dict(
                episode=index,
                score=float(aggregate[index]) if torch.isfinite(aggregate[index]) else None,
                query_region=int(best_query[index]) if torch.isfinite(local_best[index]) else None,
                memory_region=int(best_memory[index]) if best_memory[index] >= 0 else None,
            )
            for index in range(count)
        ),
        numerical_refinement=tuple(dict(item) for item in refinements),
        aggregation=aggregation,
        regional_scores=regional_scores,
        regional_memory_regions=regional_memory_regions,
        heterogeneity=heterogeneity,
        region_weights=weights,
        _view=view,
        _evidence_sha256="",
    )
    return replace(result, _evidence_sha256=_evidence(result))


@torch.no_grad()
def _associate(
    mind,
    batches: Iterable[tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]],
    *,
    top_k: int,
    input_kind: str,
    geometry: tuple[int, int] | None,
    codec_identity: tuple[str, str],
    has_origins: bool,
    aggregation: str,
) -> AssociationResult:
    mind._ready()
    view = MemoryView.capture(mind)
    records, fingerprints = view.records, view.fingerprints
    indices = torch.tensor(view.indices, dtype=torch.int64)
    captured: list[torch.Tensor] = []
    score_blocks, selected_blocks, heterogeneities = [], [], []
    origins: list[tuple[int, int]] = []
    refinements: list[dict[str, Any]] = []
    offset = 0
    for where, raw, heterogeneity in batches:
        raw = _vectors(raw, mind.perception.codec.dim)
        # The captured copy is also the searched input: later caller mutations
        # cannot change the evidence exported for this completed request.
        raw = raw.detach().cpu().clone()
        if (offset + len(raw)) * view.row_count * 12 > mind.perception.codec.model.max_vector_bytes:
            raise ValueError(
                "association regional score matrix exceeds max_vector_bytes resource budget"
            )
        captured.append(raw)
        if heterogeneity is not None:
            heterogeneities.append(_heterogeneity(heterogeneity, len(raw)))
        if has_origins:
            if where is None or where.shape != (len(raw), 2):
                raise ValueError("association origins do not match input regions")
            origins.extend((pair[0], pair[1]) for pair in where.cpu().tolist())
        for start in range(0, len(raw), SEARCH_BATCH):
            values = raw[start : start + SEARCH_BATCH].to(mind.device)
            block_scores = torch.full((len(values), view.row_count), -float("inf"))
            block_selected = torch.full((len(values), view.row_count), -1, dtype=torch.int64)
            score_blocks.append(block_scores)
            selected_blocks.append(block_selected)
            norms = values.norm(dim=1)
            if not torch.isfinite(norms).all():
                raise ValueError("association vector norm must be finite")
            if ((norms == 0) & (values != 0).any(dim=1)).any():
                raise ValueError("association vector norm underflowed for nonzero input")
            valid = (norms > 0).nonzero().flatten()
            if not len(valid) or not records:
                continue
            scores, selected, receipts = mind.perception._scan_query_matrix(
                values[valid], norms[valid], records, fingerprints
            )
            scores_tensor = torch.tensor(scores, dtype=torch.float32)
            selected_tensor = torch.tensor(selected, dtype=torch.int64)
            block_scores[valid.cpu()[:, None], indices[None, :]] = scores_tensor
            block_selected[valid.cpu()[:, None], indices[None, :]] = selected_tensor
            for local_index, receipt in zip(valid.cpu().tolist(), receipts):
                refinements.append(dict(query_region=offset + start + local_index, **receipt))
        offset += len(raw)
    query_vectors = (
        torch.cat(captured)
        if captured
        else torch.empty((0, mind.perception.codec.dim), dtype=torch.complex64)
    )
    query_origins = tuple(origins) if has_origins else None
    return _finish(
        mind,
        view=view,
        top_k=top_k,
        input_kind=input_kind,
        geometry=geometry,
        codec_identity=codec_identity,
        query_vectors=query_vectors,
        query_origins=query_origins,
        regional_scores=(
            torch.cat(score_blocks) if score_blocks else torch.empty((0, view.row_count))
        ),
        regional_memory_regions=(
            torch.cat(selected_blocks)
            if selected_blocks
            else torch.empty((0, view.row_count), dtype=torch.int64)
        ),
        heterogeneity=torch.cat(heterogeneities) if heterogeneities else None,
        refinements=refinements,
        aggregation=aggregation,
    )


@torch.no_grad()
def rescore(mind, result: AssociationResult, *, aggregation: str, top_k: int | None = None):
    """Reuse one checked scan under another scoring rule without encoding or search.

    The result belongs to this live memory view; it is not a portable search receipt.
    Owned input/score evidence may be inspected but changed evidence cannot be reused.
    """
    _aggregation(aggregation)
    if not isinstance(result, AssociationResult) or _evidence(result) != result._evidence_sha256:
        raise ValueError("association evidence changed before rescoring")
    requested = result.requested if top_k is None else top_k
    _top_k(requested)
    if aggregation == "heterogeneity" and result.heterogeneity is None:
        raise ValueError("heterogeneity aggregation requires unbound feature heterogeneity")
    result._view.verify(mind, "native association")
    return _finish(
        mind,
        view=result._view,
        top_k=requested,
        input_kind=result.input_kind,
        geometry=result.geometry,
        codec_identity=result.codec_identity,
        query_vectors=result.query_vectors.clone(),
        query_origins=result.query_origins,
        regional_scores=result.regional_scores.clone(),
        regional_memory_regions=result.regional_memory_regions.clone(),
        heterogeneity=None if result.heterogeneity is None else result.heterogeneity.clone(),
        refinements=result.numerical_refinement,
        aggregation=aggregation,
    )


@torch.no_grad()
def associate_vectors(
    mind,
    vectors: torch.Tensor,
    *,
    codec_identity: Sequence[str],
    top_k: int = 3,
    region_origins: torch.Tensor | None = None,
    aggregation: str = "max",
    heterogeneity: torch.Tensor | None = None,
) -> AssociationResult:
    """Associate unplaced native regional VSA sums with retained experience.

    The producer identity is mandatory: matching dimensionality alone cannot
    establish compatible vector meaning. Optional origins are provenance only.
    Empty and zero vectors return ``no_signal``; finite weak matches are returned.
    """
    _top_k(top_k)
    _aggregation(aggregation)
    mind._ready()
    identity = _identity(mind, codec_identity)
    values = _vectors(vectors, mind.perception.codec.dim)
    if aggregation == "heterogeneity":
        heterogeneity = _heterogeneity(heterogeneity, len(values))
    elif heterogeneity is not None:
        raise ValueError("supply vector heterogeneity only for heterogeneity aggregation")
    if region_origins is not None and (
        not isinstance(region_origins, torch.Tensor)
        or region_origins.dtype != torch.int64
        or region_origins.shape != (len(values), 2)
        or (region_origins < 0).any()
    ):
        raise ValueError("association origins require nonnegative int64[regions,2]")
    return _associate(
        mind,
        ((region_origins, values, heterogeneity),),
        top_k=top_k,
        input_kind="regional_vectors",
        geometry=None,
        codec_identity=identity,
        has_origins=region_origins is not None,
        aggregation=aggregation,
    )


@torch.no_grad()
def associate_image(
    mind, pixels: torch.Tensor, *, top_k: int = 3, aggregation: str = "max"
) -> AssociationResult:
    """Encode every native image region and return similar remembered percepts.

    The image is never admitted as memory. Recall does not install working state,
    change holds or scene evidence, or overwrite the last recognition query.
    """
    _top_k(top_k)
    _aggregation(aggregation)
    mind._ready()
    _image(pixels)
    codec = mind.perception.acquisition_codec

    def batches():
        pending_raw, pending_where, pending_h, count = [], [], [], 0
        for where, features, raw in codec.regions(pixels):
            pending_raw.append(raw)
            pending_where.append(where)
            pending_h.append(features.var(dim=1, correction=0).mean(dim=1).clamp(0, 1))
            count += len(raw)
            if count >= SEARCH_BATCH:
                yield torch.cat(pending_where), torch.cat(pending_raw), torch.cat(pending_h)
                pending_raw, pending_where, pending_h, count = [], [], [], 0
        if count:
            yield torch.cat(pending_where), torch.cat(pending_raw), torch.cat(pending_h)

    return _associate(
        mind,
        batches(),
        top_k=top_k,
        input_kind="image",
        geometry=(pixels.shape[1], pixels.shape[2]),
        codec_identity=tuple(codec.identity),
        has_origins=True,
        aggregation=aggregation,
    )
