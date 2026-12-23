"""Explicit local-role hypotheses for bounded, spatially qualified visual recall.

Local place codes are learned independently. A displacement is therefore composed
from individual feature terms and destination codes, never applied as one FHRR
multiplier to the whole bundle. Every hypothesis uses the same central support.
"""

from __future__ import annotations

import math

import torch

from cliste.core.host import to_host
from cliste.life.visual.recall_cache import MemoryView
from cliste.life.visual.region_search import expand_episode_values
from cliste.codecs.vision import place_codes
from cliste.codecs.visual_cues import eligible_features
from cliste.codecs.representation import decode_dimensions, region_origins


OFFSETS = ((0, 0),) + tuple(
    (row, col) for row in (-1, 0, 1) for col in (-1, 0, 1) if (row, col) != (0, 0)
)


def checked_offsets(offsets):
    if (
        not isinstance(offsets, (tuple, list))
        or not 1 <= len(offsets) <= 9
        or any(
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(type(value) is not int or not -1 <= value <= 1 for value in pair)
            for pair in offsets
        )
    ):
        raise ValueError("placement offsets require 1..9 distinct integer pairs within [-1,1]")
    result = tuple(tuple(pair) for pair in offsets)
    if len(set(result)) != len(result):
        raise ValueError("placement offsets must be distinct")
    return result


def central_support(eligible):
    """Fixed central 6x6, including for an offset-zero-only comparison."""
    if eligible.shape != (64,) or eligible.dtype != torch.bool:
        raise ValueError("placement support requires bool[64]")
    slots = torch.arange(64, device=eligible.device)
    row, col = slots // 8, slots % 8
    return eligible & (row >= 1) & (row <= 6) & (col >= 1) & (col <= 6)


@torch.no_grad()
def compose_placements(features, codes, support, offsets=OFFSETS):
    """Return [hypothesis,D] sums, without wraparound or hypothesis-dependent clipping."""
    offsets = checked_offsets(offsets)
    if (
        not isinstance(features, torch.Tensor)
        or features.dtype != torch.complex64
        or features.ndim != 2
        or features.shape[0] != 64
        or codes.shape != features.shape
        or codes.dtype != torch.complex64
        or codes.device != features.device
        or not torch.isfinite(features).all()
        or not torch.isfinite(codes).all()
        or support.shape != (64,)
        or support.dtype != torch.bool
        or not torch.equal(support, central_support(support))
    ):
        raise ValueError(
            "placement composition requires finite complex64[64,D] and central support"
        )
    slots = torch.arange(64, device=features.device)
    # One hypothesis at a time bounds the temporary to 64 complex vectors, even
    # for a larger codec. Multiplication and reduction are tensor operations.
    vectors = []
    for dr, dc in offsets:
        destination = (slots // 8 + dr) * 8 + slots % 8 + dc
        terms = features * codes[destination.clamp(0, 63)]
        terms.masked_fill_(~support.to(features.device)[:, None], 0)
        vectors.append(terms.sum(0))
    return torch.stack(vectors)


def _encode(mind, pixels, visibility, cleanup, offsets, replacements):
    from cliste.life.visual.perception import _tensor

    _tensor(pixels, (3, 80, 80), torch.uint8, "presented local RGB")
    if not isinstance(visibility, torch.Tensor) or visibility.dtype not in (
        torch.bool,
        torch.uint8,
    ):
        raise ValueError("visibility must be a boolean or uint8 field")
    _tensor(visibility, (3, 80, 80), visibility.dtype, "visibility")
    eligible = eligible_features(visibility[None])[0]
    support = central_support(eligible)
    info = dict(
        cleanup=cleanup,
        visible_features=int(support.sum()),
        original_visible_features=int(eligible.sum()),
        cleanup_matches=0,
        bank_patterns=mind.perception.bank.n,
        support_policy="central6x6-common-to-all-offsets",
    )
    if not support.any():
        return None, info, eligible, support
    codec = mind.perception.acquisition_codec
    observed = pixels.masked_fill(~visibility.bool(), 128)
    features = codec.features(observed[None].to(mind.device, torch.float32) / 255)[0]
    if cleanup != "none" and mind.perception.bank.n:
        # Keep the exact matching row count/order of ordinary full-support cleanup.
        # Only its accepted common-support terms enter any placement hypothesis.
        # Matching a smaller matrix can alter CUDA rounding at a bank threshold.
        slots = eligible.nonzero().flatten().to(mind.device)
        handles, _ = mind.perception.bank.match(features[slots])
        accepted = (handles >= 0) & support.to(mind.device)[slots]
        info["cleanup_matches"] = int(accepted.sum())
        if accepted.any():
            features = features.clone()
            features[slots[accepted]] = replacements[handles[accepted]]
    vectors = compose_placements(features, place_codes(codec.model), support, offsets)
    return vectors, info, eligible, support


def _qualified(mind, result, episode_offsets, offsets, support):
    episode = result["candidate"]
    if episode is None:
        return None
    index = episode_offsets[episode]
    region = result["regions"][episode]
    if index < 0 or region < 0:
        return None
    height, width = decode_dimensions(mind.perception.history.envelope_at(episode)["dimensions"])
    origin = region_origins(height, width)[region].tolist()
    dr, dc = offsets[index]
    source_slots = support.nonzero().flatten().tolist()
    return dict(
        candidate_episode=episode,
        region=region,
        region_origin_pixels=origin,
        offset_index=index,
        offset_slots=[dr, dc],
        offset_pixels=[8 * dr, 8 * dc],
        query_core_origin_in_memory_pixels=[origin[0] + 8 * dr, origin[1] + 8 * dc],
        query_slots=source_slots,
        memory_slots=[(slot // 8 + dr) * 8 + slot % 8 + dc for slot in source_slots],
        meaning="Query feature j is compared at memory slot j+offset; recalled work remains the original complete episode.",
    )


@torch.no_grad()
def query_placements(
    mind,
    local80,
    visibility,
    cleanup="none",
    *,
    offsets=OFFSETS,
    replacement_vectors=None,
    acceptances=("baseline",),
):
    """Search all memory regions for every supplied local-role hypothesis.

    Offset order breaks equal within-episode scores before region order. Each
    episode's maximum competes against every other episode's maximum. Multiple
    hypotheses can increase false matches; native thresholds are unchanged and
    this API does not claim calibrated confidence for the enlarged search.

    Returns evidence for every offset and episode. The final accepted response is
    materialized exactly as native recall; no stored content is moved or rewritten.
    The last-query vector belongs to the last cue's best candidate hypothesis,
    including refused candidates. Two memory byte checks surround the whole batch.
    """
    mind._ready()
    offsets = checked_offsets(offsets)
    if (
        not isinstance(local80, torch.Tensor)
        or local80.ndim != 4
        or not 1 <= len(local80) <= 16
        or local80.shape[1:] != (3, 80, 80)
        or not isinstance(visibility, torch.Tensor)
        or visibility.shape != local80.shape
        or cleanup not in ("none", "acquired")
    ):
        raise ValueError("placement query requires 1..16 RGB cues with matching visibility")
    if (
        not isinstance(acceptances, (tuple, list))
        or not acceptances
        or len(set(acceptances)) != len(acceptances)
    ):
        raise ValueError("placement acceptance policies must be a nonempty distinct sequence")
    for policy in acceptances:
        mind.perception._acceptance(policy)
    if replacement_vectors is not None and cleanup != "acquired":
        raise ValueError("replacement vectors require acquired-prototype cleanup")
    from cliste.life.visual.blending import prototype_vectors

    with mind._writer_lock:
        replacements = prototype_vectors(mind.perception.bank, replacement_vectors)
        view = MemoryView.capture(mind, patterns=True)
    records, fingerprints = view.records, view.fingerprints
    encoded = [
        _encode(mind, pixels, visible, cleanup, offsets, replacements)
        for pixels, visible in zip(local80, visibility)
    ]
    flat, owners = [], []
    for row, (vectors, _, _, _) in enumerate(encoded):
        if vectors is not None:
            for hypothesis, valid in enumerate((vectors.norm(dim=1) > 0).tolist()):
                if valid:
                    flat.append(vectors[hypothesis])
                    owners.append((row, hypothesis))
    evidence = [
        dict(
            scores=[[-math.inf] * len(records) for _ in offsets],
            regions=[[-1] * len(records) for _ in offsets],
            numerical_refinement=[],
        )
        for _ in encoded
    ]
    if flat and records:
        matrix = torch.stack(flat)
        norms = torch.stack([vector.norm() for vector in matrix]).clamp_min(1e-20)
        scores, regions, refinement = mind.perception._scan_query_matrix(
            matrix, norms, records, fingerprints
        )
        for (row, hypothesis), values, locations, refined in zip(
            owners, scores, regions, refinement
        ):
            evidence[row]["scores"][hypothesis] = values
            evidence[row]["regions"][hypothesis] = locations
            evidence[row]["numerical_refinement"].append(dict(offset_index=hypothesis, **refined))
    results, last_accepted = [], None
    for (vectors, info, eligible, support), record in zip(encoded, evidence):
        episode_offsets = [-1] * view.row_count
        if vectors is None or not bool((vectors.norm(dim=1) > 0).any()):
            raw = mind.perception._empty("insufficient")
        elif not records:
            raw = mind.perception._empty("empty")
        else:
            best, where = torch.tensor(record["scores"], dtype=torch.float64).max(0)
            compact_offsets = where.tolist()
            regions = [
                record["regions"][offset][episode] for episode, offset in enumerate(compact_offsets)
            ]
            raw = mind.perception._ranked_result(best.tolist(), regions, view=view)
            episode_offsets = expand_episode_values(
                compact_offsets, view.indices, view.row_count, -1
            )
        placement = _qualified(mind, raw, episode_offsets, offsets, support)
        selected = None if placement is None else vectors[placement["offset_index"]]
        # Empty memory still records the first explicit hypothesis, as query_batch
        # records its encoded cue before any memories are present.
        if selected is None and vectors is not None and raw["status"] == "empty":
            selected = vectors[0]
        policies = {
            policy: mind.perception._query_result(dict(raw, **info), policy)
            for policy in acceptances
        }
        for result in policies.values():
            if result["status"] == "accepted":
                last_accepted = result["episode"]
        results.append(
            dict(
                vector=None if selected is None else to_host(selected),
                policies=policies,
                placement=placement,
                offsets=[list(offset) for offset in offsets],
                eligible=to_host(eligible),
                support=to_host(support),
                hypothesis_vectors=None if vectors is None else to_host(vectors),
                hypothesis_scores=[
                    expand_episode_values(
                        [value if math.isfinite(value) else None for value in values],
                        view.indices,
                        view.row_count,
                        None,
                    )
                    for values in record["scores"]
                ],
                hypothesis_regions=[
                    expand_episode_values(values, view.indices, view.row_count, -1)
                    for values in record["regions"]
                ],
                episode_offsets=episode_offsets,
                numerical_refinement=record["numerical_refinement"],
            )
        )
    query_vector = None if results[-1]["vector"] is None else to_host(results[-1]["vector"])
    with mind._writer_lock:
        view.verify(mind, "placement search")
        if last_accepted is not None:
            mind.working = mind._working_at(
                last_accepted, 1, content=view.history.dense_percept_at(last_accepted)
            )
        mind.perception._last_query_vector = query_vector
    return results
