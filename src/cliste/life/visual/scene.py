"""Recall one episode from several visible fields under one shared translation.

Field selection is supplied sensory machinery. The returned scores describe the
selected nonoverlapping fields, not every visible pixel or a calibrated probability.
"""

from __future__ import annotations

import math

import torch

from cliste.life.visual.recall_cache import MemoryView
from cliste.life.visual.history import NativeRecordRef
from cliste.codecs.visual_cues import eligible_features
from cliste.life.visual.region_search import expand_episode_values, region_chunks
from cliste.codecs.representation import (
    check_resources,
    decode_dimensions,
    extract_regions,
    region_origins,
)
from cliste.core.packing import dequantize


MEAN_THRESHOLD = 0.40
FIELD_THRESHOLD = 0.25
MARGIN_THRESHOLD = 0.02
MAX_FIELD_REGRET = 0.05
MIN_SUPPORT = 16


def _inputs(pixels, visibility, max_fields, *, minimum=2, maximum=4):
    if (
        not isinstance(pixels, torch.Tensor)
        or pixels.device.type != "cpu"
        or pixels.dtype != torch.uint8
        or pixels.ndim != 3
        or pixels.shape[0] != 3
        or min(pixels.shape[1:]) < 1
        or not isinstance(visibility, torch.Tensor)
        or visibility.device.type != "cpu"
        or visibility.dtype not in (torch.bool, torch.uint8)
        or visibility.shape != pixels.shape
        or not ((visibility == 0) | (visibility == 1)).all()
        or not torch.equal(visibility[:1].expand_as(visibility), visibility)
    ):
        raise ValueError("scene requires CPU uint8 CHW RGB and identical-channel binary visibility")
    if type(max_fields) is not int or not minimum <= max_fields <= maximum:
        raise ValueError(f"scene max_fields must be an integer from {minimum} through {maximum}")


@torch.no_grad()
def select_fields(pixels, visibility, *, max_fields=4, max_batch=32, allow_single=False):
    """Choose disjoint physical 80-pixel windows using available input only."""
    _inputs(pixels, visibility, max_fields, minimum=1 if allow_single else 2)
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError("selection batch must be a positive integer")
    height, width = pixels.shape[1:]
    origins = region_origins(height, width)
    visible = visibility.bool()
    visibility_bytes = visible.to(torch.uint8)
    observed = pixels.masked_fill(~visible, 128)
    candidates = []
    offset = torch.arange(-8, 72)
    for start in range(0, len(origins), max_batch):
        where = origins[start : start + max_batch]
        local = extract_regions(observed, where)[0]
        masks = extract_regions(visibility_bytes, where)[0].bool()
        counts = eligible_features(masks).sum(1)
        # Replicated boundary pixels belong to receptive fields, but are counted
        # once in visible-pixel variance and the physical-overlap exclusion.
        ys, xs = where[:, 0, None] + offset, where[:, 1, None] + offset
        inside = ((ys >= 0) & (ys < height))[:, :, None] & ((xs >= 0) & (xs < width))[:, None, :]
        available = masks & inside[:, None]
        values = local.to(torch.float64) / 255
        count = available.flatten(1).sum(1).clamp_min(1)
        total = values.masked_fill(~available, 0).flatten(1).sum(1)
        square = values.square().masked_fill(~available, 0).flatten(1).sum(1)
        variances = (square / count - (total / count).square()).clamp_min(0)
        for origin, support, variance in zip(where.tolist(), counts.tolist(), variances.tolist()):
            if support >= MIN_SUPPORT:
                y, x = origin
                candidates.append(
                    dict(
                        origin=origin,
                        window=[
                            max(0, y - 8),
                            max(0, x - 8),
                            min(height, y + 72),
                            min(width, x + 72),
                        ],
                        support=support,
                        visible_variance=variance,
                    )
                )
    candidates.sort(key=lambda row: (-row["support"], -row["visible_variance"], *row["origin"]))
    selected = []
    for candidate in candidates:
        a = candidate["window"]
        if any(
            max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
            for b in (row["window"] for row in selected)
        ):
            continue
        selected.append(candidate)
        if len(selected) == max_fields:
            break
    return dict(
        fields=selected,
        candidate_field_count=len(origins),
        eligible_field_count=len(candidates),
        selected_field_count=len(selected),
        unselected_eligible_field_count=len(candidates) - len(selected),
    )


def aggregate_alignments(similarities, field_origins, memory_origins):
    """Pure [field,region] aggregation over all shared 48-pixel translations.

    Memory origins form a complete row-major rectangle. Field order may differ
    from spatial order. The first memory region wins equal alignment scores.
    """
    if (
        not isinstance(similarities, torch.Tensor)
        or similarities.ndim != 2
        or not similarities.is_floating_point()
        or torch.isnan(similarities).any()
        or torch.isposinf(similarities).any()
        or not isinstance(field_origins, torch.Tensor)
        or field_origins.dtype != torch.int64
        or field_origins.shape != (len(similarities), 2)
        or not len(field_origins)
        or (field_origins < 0).any()
        or (field_origins % 48 != 0).any()
        or len(torch.unique(field_origins, dim=0)) != len(field_origins)
        or not isinstance(memory_origins, torch.Tensor)
        or memory_origins.dtype != torch.int64
        or memory_origins.shape != (similarities.shape[1], 2)
        or (memory_origins < 0).any()
        or (memory_origins % 48 != 0).any()
    ):
        raise ValueError(
            "alignment requires floating field-region scores and distinct 48-grid origins"
        )
    empty = dict(score=None, translation=None, regions=[], components=[], valid_alignment_count=0)
    if not len(memory_origins):
        return empty
    memory_origins, field_origins = memory_origins.cpu(), field_origins.cpu()
    rows, columns = (memory_origins.max(0).values // 48 + 1).tolist()
    if rows * columns != len(memory_origins):
        raise ValueError("memory origins must be a complete row-major 48-grid rectangle")
    expected = (
        torch.stack(
            torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij"), -1
        ).reshape(-1, 2)
        * 48
    )
    if not torch.equal(memory_origins, expected):
        raise ValueError("memory origins must be a complete row-major 48-grid rectangle")
    offsets = (field_origins - field_origins[0]) // 48
    destinations = memory_origins[:, None, :] // 48 + offsets[None]
    inside = (
        (destinations[..., 0] >= 0)
        & (destinations[..., 0] < rows)
        & (destinations[..., 1] >= 0)
        & (destinations[..., 1] < columns)
    ).all(1)
    indices = destinations[..., 0] * columns + destinations[..., 1]
    safe = indices.clamp(0, len(memory_origins) - 1)
    scores = similarities.detach().cpu().to(torch.float64)
    components = scores[torch.arange(len(field_origins))[None], safe]
    valid = inside & torch.isfinite(components).all(1)
    if not valid.any():
        return empty
    means = components.mean(1).masked_fill(~valid, -math.inf)
    best = int(means.argmax())
    return dict(
        score=float(means[best]),
        translation=(memory_origins[best] - field_origins[0]).tolist(),
        regions=indices[best].tolist(),
        components=components[best].tolist(),
        valid_alignment_count=int(valid.sum()),
    )


def _scan_episode(mind, vectors, norms, record, fingerprint):
    """One bounded retained-memory pass for joint and independent-field evidence."""
    count = record.region_count if isinstance(record, NativeRecordRef) else len(record["packed"])
    matrix = torch.empty((len(vectors), count), dtype=torch.float32)
    chunks = region_chunks(
        record,
        fingerprint,
        cache=mind.perception._recall_cache,
        device=mind.device,
        dim=mind.perception.codec.dim,
        decode=dequantize,
    )
    for start, raw, rnorms in chunks:
        stop = start + len(raw)
        similarities = (vectors @ raw.conj().T).real
        similarities /= norms[:, None] * rnorms.clamp_min(1e-20)[None]
        similarities.clamp_(-1, 1)
        similarities.masked_fill_((rnorms == 0)[None], -math.inf)
        matrix[:, start:stop] = similarities.cpu()
    return matrix


def _decision(alignments, best_field_scores=None):
    """Keep the top mean, rejecting a field that clearly prefers another match.

    ``best_field_scores`` must include every stored region, even when its episode
    cannot accommodate the entire scene. Alignment-only maxima are insufficient.
    """
    scores = [None if row is None else row["score"] for row in alignments]
    ranking = sorted(
        (i for i, value in enumerate(scores) if value is not None), key=lambda i: (-scores[i], i)
    )
    result = dict(
        status="no_alignment",
        candidate=None,
        episode=None,
        top_score=None,
        margin=None,
        runner_up=None,
        translation=None,
        regions=[],
        components=[],
        field_regrets=[],
        worst_field_regret=None,
        scores=scores,
    )
    if not ranking:
        return result
    candidate = ranking[0]
    top = scores[candidate]
    runner = ranking[1] if len(ranking) > 1 else None
    margin = None if runner is None else top - scores[runner]
    alignment = alignments[candidate]
    if (
        best_field_scores is None
        or len(best_field_scores) != len(alignment["components"])
        or not all(math.isfinite(value) for value in best_field_scores)
    ):
        raise ValueError("scene decision requires global independent field maxima")
    regrets = [
        max(0.0, best - component)
        for best, component in zip(best_field_scores, alignment["components"], strict=True)
    ]
    if top < MEAN_THRESHOLD:
        status = "below_threshold"
    elif min(alignment["components"]) < FIELD_THRESHOLD or max(regrets) > MAX_FIELD_REGRET:
        status = "inconsistent"
    elif margin is not None and (margin <= 0 or margin < MARGIN_THRESHOLD):
        status = "ambiguous"
    else:
        status = "accepted"
    result.update(
        status=status,
        candidate=candidate,
        episode=candidate if status == "accepted" else None,
        top_score=top,
        margin=margin,
        runner_up=runner,
        field_regrets=regrets,
        worst_field_regret=max(regrets),
        **{key: alignment[key] for key in ("translation", "regions", "components")},
    )
    return result


def _score_fields(mind, vectors, norms, origins, view):
    """Score only retained visual candidates and preserve their common ordinals."""
    alignments, single_scores, single_regions = [], [], []
    for record, fingerprint in zip(view.records, view.fingerprints, strict=True):
        matrix = _scan_episode(mind, vectors, norms, record, fingerprint)
        stored_origins = region_origins(*decode_dimensions(record["dimensions"]))
        alignments.append(aggregate_alignments(matrix, origins, stored_origins))
        best, where = matrix.max(1)
        single_scores.append(best.tolist())
        single_regions.append(where.tolist())
    global_best = torch.tensor(single_scores, dtype=torch.float64).max(0).values.tolist()
    aligned = expand_episode_values(alignments, view.indices, view.row_count, None)
    result = dict(_decision(aligned, global_best), alignments=aligned)
    return result, single_scores, single_regions


@torch.no_grad()
def query_scene(mind, pixels, visibility, *, max_fields=4):
    """Select available fields and recall only when all agree on one arrangement."""
    mind._ready()
    _inputs(pixels, visibility, max_fields)
    check_resources(
        *pixels.shape[1:],
        mind.perception.codec.dim,
        max_pixels=mind.perception.codec.model.max_pixels,
        max_vector_bytes=mind.perception.codec.model.max_vector_bytes,
    )
    view = MemoryView.capture(mind)
    selection = select_fields(
        pixels,
        visibility,
        max_fields=max_fields,
        max_batch=mind.perception.acquisition_codec.model.max_batch,
    )
    result = dict(
        _decision([]),
        **selection,
        input_shape=list(pixels.shape),
        alignments=[],
        independent=[],
        thresholds=dict(
            mean=MEAN_THRESHOLD,
            every_field=FIELD_THRESHOLD,
            margin=MARGIN_THRESHOLD,
            max_field_regret=MAX_FIELD_REGRET,
        ),
        method="selected-fields-shared-48-pixel-translation",
        independent_comparison="baseline policy from same GEMM; scalar scores may differ by rounding",
    )
    if len(selection["fields"]) < 2:
        result["status"] = "insufficient"
    else:
        origins = torch.tensor([row["origin"] for row in selection["fields"]], dtype=torch.int64)
        observed = pixels.masked_fill(~visibility.bool(), 128)
        fields = extract_regions(observed, origins)[0]
        masks = extract_regions(visibility.to(torch.uint8), origins)[0].bool()
        encoded = [
            mind.perception._encode_query(field, mask, "none", None)
            for field, mask in zip(fields, masks)
        ]
        vectors = torch.stack([vector for vector, _ in encoded]).to(mind.device)
        norms = torch.stack([vector.norm() for vector in vectors])
        if (norms == 0).any():
            result["status"] = "insufficient"
        elif not view.records:
            result["status"] = "empty"
        else:
            decision, single_scores, single_regions = _score_fields(
                mind, vectors, norms.clamp_min(1e-20), origins, view
            )
            result.update(decision)
            for index, (_, info) in enumerate(encoded):
                raw = mind.perception._ranked_result(
                    [row[index] for row in single_scores],
                    [row[index] for row in single_regions],
                    view=view,
                )
                result["independent"].append(
                    dict(
                        field_index=index,
                        **mind.perception._query_result(dict(raw, **info), "baseline"),
                    )
                )
    with mind._writer_lock:
        view.verify(mind, "scene search")
        if result["status"] == "accepted":
            mind.working = mind._working_at(
                result["episode"], 1, content=view.history.dense_percept_at(result["episode"])
            )
        # There is no single unqualified query vector for a multi-field scene. Avoid
        # leaving an older query's vector masquerading as evidence for this result.
        mind.perception._last_query_vector = None
    return result
