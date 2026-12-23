"""Read-only recall across the fixed encoder's integer sampling alignments.

The gather convention is q_s[u] = q[u+s]. Unknown pixels remain unknown, and
each contributing feature must have its entire 22x22 receptive field available.
These are input sampling phases, not FHRR phase angles or learned invariance.
"""

from __future__ import annotations

import math
import time

import torch

from cliste.life.visual.recall_cache import MemoryView
from cliste.codecs.vision import place_codes
from cliste.codecs.visual_cues import compose_visible, eligible_features
from cliste.life.visual.placement import OFFSETS, central_support, compose_placements
from cliste.codecs.representation import decode_dimensions, region_origins

PHASES = ((0, 0),) + tuple((y, x) for y in range(-4, 4) for x in range(-4, 4) if (y, x) != (0, 0))


def _input(pixels, visibility):
    from cliste.life.visual.perception import _tensor

    _tensor(pixels, (3, 80, 80), torch.uint8, "sampling RGB")
    if not isinstance(visibility, torch.Tensor) or visibility.dtype not in (
        torch.bool,
        torch.uint8,
    ):
        raise ValueError("sampling visibility must be bool or uint8")
    _tensor(visibility, pixels.shape, visibility.dtype, "sampling visibility")
    image_visibility(pixels, visibility)


def image_visibility(pixels, visibility=None):
    """Normalize optional binary visibility for an arbitrary nonempty RGB image."""
    if (
        not isinstance(pixels, torch.Tensor)
        or pixels.device.type != "cpu"
        or pixels.dtype != torch.uint8
        or pixels.ndim != 3
        or pixels.shape[0] != 3
        or min(pixels.shape[1:]) < 1
    ):
        raise ValueError("expected nonempty CPU uint8 RGB")
    if visibility is None:
        return torch.ones_like(pixels, dtype=torch.bool)
    if not isinstance(visibility, torch.Tensor):
        raise ValueError("visibility must be a tensor")
    if visibility.ndim == 2 and visibility.shape == pixels.shape[1:]:
        visibility = visibility[None].expand_as(pixels)
    if (
        visibility.device.type != "cpu"
        or visibility.dtype not in (torch.bool, torch.uint8)
        or visibility.shape != pixels.shape
        or not ((visibility == 0) | (visibility == 1)).all()
        or not torch.equal(visibility[:1].expand_as(visibility), visibility)
    ):
        raise ValueError("expected identical-channel binary visibility")
    return visibility.bool()


def translated_inputs(pixels, visibility, phases=PHASES):
    """Gather available input only; entering borders are masked gray, never wrapped."""
    visibility = image_visibility(pixels, visibility)
    if (
        not isinstance(phases, (list, tuple))
        or not 1 <= len(phases) <= 64
        or any(
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or tuple(pair) not in PHASES
            for pair in phases
        )
    ):
        raise ValueError("sampling phases require 1..64 integer pairs within [-4,3]")
    offsets = torch.tensor(phases, dtype=torch.int64)
    height, width = pixels.shape[1:]
    ys = torch.arange(height)[None] + offsets[:, :1]
    xs = torch.arange(width)[None] + offsets[:, 1:]
    inside = ((ys >= 0) & (ys < height))[:, :, None] & ((xs >= 0) & (xs < width))[:, None]
    yy, xx = ys.clamp(0, height - 1)[:, :, None], xs.clamp(0, width - 1)[:, None]
    fields = pixels[:, yy, xx].permute(1, 0, 2, 3).contiguous()
    masks = visibility[:, yy, xx].permute(1, 0, 2, 3).bool() & inside[:, None]
    fields.masked_fill_(~masks, 128)
    return fields, masks


def common_phase_support(phase_eligible):
    """Same slot indices/count across phases; their physical footprints may differ."""
    if phase_eligible.shape != (64, 64) or phase_eligible.dtype != torch.bool:
        raise ValueError("sampling eligibility requires bool[64,64]")
    return central_support(phase_eligible.all(0))


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _qualification(mind, result, episode_hypotheses, hypotheses, support):
    episode = result["candidate"]
    if episode is None or result["top_score"] is None:
        return None
    hypothesis, region = episode_hypotheses[episode], result["regions"][episode]
    if hypothesis < 0 or region < 0:
        return None
    height, width = decode_dimensions(mind.perception.history.envelope_at(episode)["dimensions"])
    origin = region_origins(height, width)[region].tolist()
    record = hypotheses[hypothesis]
    sy, sx = record["sampling_offset"]
    dy, dx = record["slot_offset"]
    slots = support.nonzero().flatten().tolist()
    return dict(
        candidate_episode=episode,
        region=region,
        region_origin_pixels=origin,
        hypothesis_index=hypothesis,
        sampling_index=record["sampling_index"],
        sampling_offset=[sy, sx],
        slot_index=record["slot_index"],
        offset_slots=[dy, dx],
        offset_pixels=[8 * dy, 8 * dx],
        query_core_origin_in_memory_pixels=[origin[0] + 8 * dy - sy, origin[1] + 8 * dx - sx],
        query_slots=slots,
        memory_slots=[(slot // 8 + dy) * 8 + slot % 8 + dx for slot in slots],
        meaning=(
            "q_s[u]=q[u+s]; sampled feature j is bound to memory slot j+offset. "
            "The response is the retained complete episode, not a translated image."
        ),
    )


def _arm(mind, indices, support, vectors, scores, regions, hypotheses, acceptances, view):
    selected = -1
    count = scores.shape[1]
    winners = [-1] * count
    valid = bool(indices) and bool((vectors[indices].norm(dim=1) > 0).any())
    if not support.any() or not valid:
        raw = mind.perception._empty("insufficient")
    elif not view.records:
        raw = mind.perception._empty("empty")
        selected = indices[0]
    else:
        ordinals = torch.tensor(view.indices, dtype=torch.long)
        query_indices = torch.tensor(indices, dtype=torch.long)
        best, local = scores[query_indices[:, None], ordinals[None, :]].max(0)
        selected_hypotheses = query_indices[local]
        for ordinal, hypothesis in zip(view.indices, selected_hypotheses.tolist(), strict=True):
            winners[ordinal] = hypothesis
        where = regions[selected_hypotheses, ordinals].tolist()
        raw = mind.perception._ranked_result(best.tolist(), where, view=view)
        if raw["candidate"] is not None and raw["top_score"] is not None:
            selected = winners[raw["candidate"]]
    info = dict(
        cleanup="none",
        visible_features=int(support.sum()),
        cleanup_matches=0,
        bank_patterns=mind.perception.bank.n,
    )
    policies = {
        policy: mind.perception._query_result(dict(raw, **info), policy) for policy in acceptances
    }
    return dict(
        policies=policies,
        hypothesis_indices=list(indices),
        episode_hypotheses=winners,
        support=support.clone(),
        vector=None if selected < 0 else vectors[selected].clone(),
        placement=_qualification(mind, raw, winners, hypotheses, support),
    )


@torch.no_grad()
def sampling_search(
    mind,
    pixels,
    visibility,
    *,
    encode_batch=4,
    query_batch=72,
    acceptances=("baseline", "support_scaled"),
    fallback_only=False,
):
    """Compare bounded sampling search, or execute an actual ordinary-first fallback.

    No acquired, working, held, scene or last-query state is written. Responses are
    owned DensePercepts, separately materialized only for accepted episodes. All
    search evidence is CPU-owned. Equal scores retain phase then slot then memory
    region order; distinct episodes compete before applying existing thresholds.

    Comparison mode returns ordinary/placement/matched/sampling and a retrospective
    fallback selection. fallback_only=True requires one acceptance policy and
    physically skips all further encoding/search after an ordinary acceptance.
    Timing distinguishes both modes and includes synchronized device execution.
    """
    result, view = _sampling_search(
        mind,
        pixels,
        visibility,
        encode_batch=encode_batch,
        query_batch=query_batch,
        acceptances=acceptances,
        fallback_only=fallback_only,
    )
    with mind._writer_lock:
        view.verify(mind, "sampling search")
    return result


def cooperative_search(
    mind,
    pixels,
    visibility,
    *,
    acceptance="baseline",
    encode_batch=4,
    query_batch=72,
):
    """Ordinary, position, then sampling recall with genuine early exits.

    Each executed stage uses its own support and acceptance rule. The first
    accepted response is preserved without pooling scores across stages.
    """
    result, view = _sampling_search(
        mind,
        pixels,
        visibility,
        encode_batch=encode_batch,
        query_batch=query_batch,
        acceptances=(acceptance,),
        fallback_only=True,
        cooperative=True,
    )
    with mind._writer_lock:
        view.verify(mind, "sampling search")
    return result


@torch.no_grad()
def _sampling_search(
    mind,
    pixels,
    visibility,
    *,
    encode_batch=4,
    query_batch=72,
    acceptances=("baseline", "support_scaled"),
    fallback_only=False,
    cooperative=False,
):
    """Shared checked lifetime; the cooperative route adds an actual position stage."""
    _input(pixels, visibility)
    with mind._writer_lock:
        mind._ready()
        codec = mind.perception.acquisition_codec
        if type(encode_batch) is not int or not 1 <= encode_batch <= codec.model.max_batch:
            raise ValueError("sampling encode_batch exceeds the codec's bounded batch")
        if type(query_batch) is not int or not 1 <= query_batch <= 576:
            raise ValueError("sampling query_batch must be an integer within [1,576]")
        if type(fallback_only) is not bool:
            raise ValueError("sampling fallback_only must be boolean")
        if (
            not isinstance(acceptances, (tuple, list))
            or not acceptances
            or len(set(acceptances)) != len(acceptances)
            or (fallback_only and len(acceptances) != 1)
        ):
            raise ValueError(
                "sampling requires distinct policies, or one policy for actual fallback"
            )
        for policy in acceptances:
            mind.perception._acceptance(policy)
        started = _clock(mind.device)
        view = MemoryView.capture(mind, patterns=True)
    memory, records, fingerprints = view.memory, view.records, view.fingerprints
    if memory.bits != 8 or len(memory.vectors):
        raise ValueError("sampling search requires native 8-bit dense retained regions")
    count = 577 if fallback_only and not cooperative else 586
    # Explicit hypothesis/features/evidence workspace bounds, separate from the
    # caller-configured retained cache and materialized response sizes.
    query_bytes = count * codec.dim * 8
    feature_bytes = (encode_batch + 2) * 64 * codec.dim * 8
    score_bytes = count * view.row_count * 16
    if 2 * query_bytes + feature_bytes + score_bytes > codec.model.max_vector_bytes:
        raise ValueError("sampling workspace exceeds codec max_vector_bytes")
    timing = dict(encode_seconds=0.0, search_seconds=0.0, materialization_seconds=0.0)
    statistics = dict(
        encoded_phases=0, encoder_batches=0, search_batches=0, query_blocks=0, max_query_batch=0
    )
    vectors = torch.zeros((count, codec.dim), dtype=torch.complex64)
    scores = torch.full((count, view.row_count), -math.inf, dtype=torch.float64)
    regions = torch.full((count, view.row_count), -1, dtype=torch.int64)
    refinements = [None] * count
    hypotheses = [
        dict(
            kind="ordinary",
            sampling_index=0,
            sampling_offset=[0, 0],
            slot_index=0,
            slot_offset=[0, 0],
        )
    ]
    if not fallback_only or cooperative:
        hypotheses.extend(
            dict(
                kind="placement",
                sampling_index=0,
                sampling_offset=[0, 0],
                slot_index=i,
                slot_offset=list(offset),
            )
            for i, offset in enumerate(OFFSETS)
        )
    phase_start = len(hypotheses)
    hypotheses.extend(
        dict(
            kind="sampling",
            sampling_index=p,
            sampling_offset=list(phase),
            slot_index=i,
            slot_offset=list(offset),
        )
        for p, phase in enumerate(PHASES)
        for i, offset in enumerate(OFFSETS)
    )
    # Masks/RGB are small; only feature tensors and query scans need device batches.
    fields, masks = translated_inputs(pixels, visibility)
    phase_eligible = eligible_features(masks)
    common = common_phase_support(phase_eligible)
    original = phase_eligible[0]
    placement_support = central_support(original)
    codes = place_codes(codec.model)
    zero = None

    def encode(indices):
        start = _clock(mind.device)
        value = codec.features(fields[indices].to(mind.device, torch.float32) / 255)
        timing["encode_seconds"] += _clock(mind.device) - start
        statistics["encoded_phases"] += len(indices)
        statistics["encoder_batches"] += 1
        if not torch.isfinite(value).all():
            raise ValueError("sampling encoder produced nonfinite features")
        return value

    def search(indices):
        start = _clock(mind.device)
        norms = vectors[indices].norm(dim=1)
        if not torch.isfinite(norms).all():
            raise ValueError("sampling query has nonfinite norm")
        valid = [index for index, norm in zip(indices, norms.tolist()) if norm > 0]
        if records and valid:
            # The whole query buffer is small and explicitly budgeted. Matrix
            # products remain bounded, while each retained block is loaded once.
            values = vectors[valid].to(mind.device)
            lengths = torch.stack([vector.norm() for vector in values]).clamp_min(1e-20)
            found, locations, refined = mind.perception._scan_query_matrix(
                values, lengths, records, fingerprints, query_batch=query_batch
            )
            rows = torch.tensor(valid, dtype=torch.long)
            ordinals = torch.tensor(view.indices, dtype=torch.long)
            scores[rows[:, None], ordinals[None, :]] = torch.tensor(found, dtype=torch.float64)
            regions[rows[:, None], ordinals[None, :]] = torch.tensor(locations, dtype=torch.int64)
            for index, receipt in zip(valid, refined):
                refinements[index] = receipt
            statistics["search_batches"] += 1
            statistics["query_blocks"] += math.ceil(len(valid) / query_batch)
            statistics["max_query_batch"] = max(
                statistics["max_query_batch"], min(len(valid), query_batch)
            )
        timing["search_seconds"] += _clock(mind.device) - start

    if original.any():
        zero = encode([0])[0]
        vectors[0] = compose_visible(codec, zero[None], original[None].to(mind.device))[0].cpu()
    search([0])
    ordinary = _arm(mind, [0], original, vectors, scores, regions, hypotheses, acceptances, view)
    timing["ordinary_seconds"] = _clock(mind.device) - started
    stop = fallback_only and ordinary["policies"][acceptances[0]]["status"] == "accepted"
    arms = dict(ordinary=ordinary)
    stages = ["ordinary"]
    executed_count = 1
    stage_seconds = dict(ordinary=timing["ordinary_seconds"])
    remainder_started = _clock(mind.device)
    if cooperative and not stop:
        position_started = _clock(mind.device)
        if zero is not None and placement_support.any():
            vectors[1:phase_start] = compose_placements(zero, codes, placement_support).cpu()
        search(list(range(1, phase_start)))
        arms["placement"] = _arm(
            mind,
            list(range(1, phase_start)),
            placement_support,
            vectors,
            scores,
            regions,
            hypotheses,
            acceptances,
            view,
        )
        stages.append("placement")
        executed_count = phase_start
        stage_seconds["placement"] = _clock(mind.device) - position_started
        stop = arms["placement"]["policies"][acceptances[0]]["status"] == "accepted"
    if not stop:
        sampling_started = _clock(mind.device) if cooperative else None
        if not fallback_only and zero is not None and placement_support.any():
            vectors[1:phase_start] = compose_placements(zero, codes, placement_support).cpu()
        if common.any():
            # Phase zero is encoded singly and reused: ordinary and existing
            # placement retain their original convolutional arithmetic/layout.
            if zero is None:
                raise ValueError("common sampling support cannot exist without phase-zero support")
            vectors[phase_start : phase_start + 9] = compose_placements(zero, codes, common).cpu()
            for begin in range(1, len(PHASES), encode_batch):
                indices = list(range(begin, min(begin + encode_batch, len(PHASES))))
                features = encode(indices)
                for phase, feature in zip(indices, features):
                    offset = phase_start + 9 * phase
                    vectors[offset : offset + 9] = compose_placements(feature, codes, common).cpu()
                del features
        search(list(range(phase_start if cooperative else 1, count)))
        if not fallback_only:
            arms["placement"] = _arm(
                mind,
                list(range(1, phase_start)),
                placement_support,
                vectors,
                scores,
                regions,
                hypotheses,
                acceptances,
                view,
            )
            arms["matched"] = _arm(
                mind,
                list(range(phase_start, phase_start + 9)),
                common,
                vectors,
                scores,
                regions,
                hypotheses,
                acceptances,
                view,
            )
        arms["sampling"] = _arm(
            mind,
            list(range(phase_start, count)),
            common,
            vectors,
            scores,
            regions,
            hypotheses,
            acceptances,
            view,
        )
        if cooperative:
            stages.append("sampling")
            executed_count = count
            stage_seconds["sampling"] = _clock(mind.device) - sampling_started
    timing["remainder_seconds"] = _clock(mind.device) - remainder_started
    fallback_policies, selected_arms = {}, {}
    for policy in acceptances:
        selected = (
            stages[-1]
            if cooperative
            else "ordinary" if ordinary["policies"][policy]["status"] == "accepted" else "sampling"
        )
        selected_arms[policy] = selected
        fallback_policies[policy] = dict(arms[selected]["policies"][policy])
    arms["cooperative" if cooperative else "fallback"] = dict(
        policies=fallback_policies, selected_arms=selected_arms
    )
    accepted = sorted(
        {
            result["episode"]
            for arm in arms.values()
            for result in arm["policies"].values()
            if result["status"] == "accepted"
        }
    )
    materialization_started = _clock(mind.device)
    responses = {episode: memory.dense_percept(view.record_at(episode)) for episode in accepted}
    timing["materialization_seconds"] = _clock(mind.device) - materialization_started
    timing["total_seconds"] = _clock(mind.device) - started
    if stop:
        limit = executed_count if cooperative else 1
        vectors, scores, regions = (
            vectors[:limit].clone(),
            scores[:limit].clone(),
            regions[:limit].clone(),
        )
        hypotheses, refinements = hypotheses[:limit], refinements[:limit]
    result = dict(
        mode="cooperative" if cooperative else "fallback" if fallback_only else "comparison",
        arms=arms,
        responses=responses,
        hypothesis_vectors=vectors,
        hypothesis_scores=scores,
        hypothesis_regions=regions,
        hypotheses=hypotheses,
        numerical_refinement=refinements,
        phase_eligible=phase_eligible.clone(),
        common_support=common.clone(),
        phase_zero_features=None if zero is None else zero.detach().cpu().clone(),
        place_codes=codes.detach().cpu().clone(),
        phases=[list(phase) for phase in PHASES],
        offsets=[list(offset) for offset in OFFSETS],
        codec_identity=list(codec.identity),
        timing=timing,
        statistics=statistics,
        workspace=dict(
            hypothesis_bytes=query_bytes,
            device_query_bytes=query_bytes,
            feature_bytes=feature_bytes,
            score_region_bytes=score_bytes,
        ),
    )
    if cooperative:
        timing["stage_seconds"] = stage_seconds
        result.update(
            acceptance=acceptances[0],
            stages_executed=stages,
            selected_stage=stages[-1],
        )
    return result, view
