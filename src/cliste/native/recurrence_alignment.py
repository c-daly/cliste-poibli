"""Optional slow association through acquired pieces at different pixel alignments.

This query compares acquired pieces across coherent views without changing
acquired content.
It does not infer the requested displacement or enforce global image layout.

One view and bounded encoder batches are processed at a time. Every stored
candidate keeps its best score from one coherent view, with deterministic ties.
"""

from __future__ import annotations

from copy import deepcopy
import time

import torch

from cliste.native.cues import eligible_features
from cliste.codecs.representation import extract_regions, region_origins
from cliste.native.sampling import PHASES, image_visibility, translated_inputs


def _phases(phases):
    if (
        not isinstance(phases, (tuple, list))
        or not 1 <= len(phases) <= 64
        or any(
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or tuple(pair) not in PHASES
            for pair in phases
        )
    ):
        raise ValueError("alignment requires 1..64 distinct phases within [-4,3]")
    result = tuple(tuple(pair) for pair in phases)
    if result[0] != (0, 0) or len(set(result)) != len(result):
        raise ValueError("alignment phases must start at zero and contain no duplicates")
    return result


def _common_support(pixels, mask, phases, *, batch, device):
    # Receptive-field AND commutes with phase AND, avoiding repeated
    # eligibility convolutions per view.
    common = mask.clone()
    for phase in phases[1:]:
        _, shifted_mask = translated_inputs(pixels, mask, (phase,))
        common &= shifted_mask[0]
    origins = region_origins(*pixels.shape[1:])
    support = []
    for start in range(0, len(origins), batch):
        local, _, _ = extract_regions(common.to(torch.uint8), origins[start : start + batch])
        support.append(eligible_features(local.to(device)).cpu())
    return origins, torch.cat(support)


def _clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _match_eligible(bank, features, eligible):
    eligible = eligible.to(features.device)
    handles = torch.full(features.shape[:2], -1, dtype=torch.int64, device=features.device)
    similarities = torch.zeros(features.shape[:2], dtype=torch.float32, device=features.device)
    if eligible.any():
        slots = torch.arange(64, device=features.device).expand(features.shape[0], -1)
        matched, scores = bank.match(features[eligible], slots[eligible])
        handles[eligible] = matched
        similarities[eligible] = scores[:, 0]
    return handles, similarities


def _scaled_rank(mind, handles, similarities, denominator, minimum):
    recurrence = mind.recurrence
    group = recurrence._rank("pieces", handles, similarities, mind, minimum, mind.size)
    support = recurrence.support["pieces"]
    weights = torch.zeros_like(support, dtype=torch.float32)
    valid = handles >= 0
    if valid.any():
        weights.scatter_reduce_(
            0,
            handles[valid].cpu(),
            similarities[valid].detach().cpu().clamp_min(0),
            reduce="amax",
            include_self=True,
        )
    weights[support < minimum] = 0
    weights *= 1 + torch.log((1 + recurrence.acquired_episodes) / (1 + support.float()))
    mass = float(weights.sum())
    scale = mass / denominator if denominator else 0.0
    for row in group["scores"]:
        row["native_overlap_score"] = row["score"]
        row["score"] *= scale
    group.update(
        evidence_mass=mass,
        denominator=denominator,
        evidence_per_sample=scale,
        supported_handle_ids=(weights > 0).nonzero().flatten().tolist(),
    )
    return group


def _merge_phase(best, group, phase_index, phase):
    for row in group["scores"]:
        episode = row["episode"]
        if episode not in best or row["score"] > best[episode]["score"]:
            best[episode] = dict(
                deepcopy(row),
                phase_index=phase_index,
                sampling_offset=list(phase),
                matched_handles=group["matched_handles"],
                evidence_mass=group["evidence_mass"],
                denominator=group["denominator"],
            )


@torch.no_grad()
def associate_pieces_aligned(
    mind,
    pixels,
    visibility=None,
    *,
    min_support=None,
    limit=10,
    phases=PHASES,
    progress=None,
    diagnostics=False,
):
    """Return piece rankings from matched phase zero and coherent phase search.

    ``matched`` and ``search`` each contain a ``pieces`` group with scored
    episodes and supporting memory regions. Scores are not probabilities.
    ``phases`` is an explicit diagnostic option; the normal operation tries all
    64 alignments. ``diagnostics`` retains each view's complete candidate scores
    for parity checks, regardless of the displayed ``limit``.

    A progress callback receives ``completed_phases``, ``total_phases`` and
    ``elapsed_seconds`` before support preparation and after each completed view.
    Callback exceptions propagate; no learning or persistence occurs here.
    """
    mind._ready()
    recurrence = mind.recurrence
    if recurrence is None:
        raise ValueError("visual recurrence is not enabled")
    if tuple(mind.acquisition_codec.identity) != recurrence.identity:
        raise ValueError("recurrence query codec namespace mismatch")
    minimum = recurrence.config.min_support if min_support is None else min_support
    if type(minimum) is not int or minimum < 1:
        raise ValueError("alignment support must be positive")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("alignment limit must be positive")
    if progress is not None and not callable(progress):
        raise ValueError("alignment progress must be callable")
    if type(diagnostics) is not bool:
        raise ValueError("alignment diagnostics must be boolean")
    mask, phases = image_visibility(pixels, visibility), _phases(phases)
    started = _clock(mind.device)

    def report(completed):
        if progress is not None:
            progress(
                dict(
                    completed_phases=completed,
                    total_phases=len(phases),
                    elapsed_seconds=_clock(mind.device) - started,
                )
            )

    report(0)
    origins, common = _common_support(
        pixels, mask, phases, batch=mind.codec.model.max_batch, device=mind.device
    )
    support_seconds = _clock(mind.device) - started
    best, phase_results = {}, []
    matched, eligible_cells = None, None
    for phase_index, phase in enumerate(phases):
        phase_started = _clock(mind.device)
        shifted, _ = translated_inputs(pixels, mask, (phase,))
        shifted = shifted[0]
        collector = recurrence.collector(shifted, direct=False, arrangements=False)
        cursor = 0
        for where, features, _ in mind.codec.regions(shifted):
            count = len(where)
            if not torch.equal(where, origins[cursor : cursor + count]):
                raise ValueError("encoder region order differs from common support")
            eligible = common[cursor : cursor + count].to(mind.device)
            handles, similarities = _match_eligible(mind.bank, features, eligible)
            collector.add(where, features, handles.cpu(), eligible, similarities.cpu())
            cursor += count
        if cursor != len(origins):
            raise ValueError("encoder omitted common-support regions")
        handles = collector.metadata()["pieces"][:, 0]
        if eligible_cells is not None and len(handles) != eligible_cells:
            raise ValueError("sampling phases do not have equal feature counts")
        eligible_cells = len(handles)
        group = _scaled_rank(
            mind, handles, torch.tensor(collector.piece_similarities), eligible_cells, minimum
        )
        if phase_index == 0:
            matched = deepcopy(group)
        _merge_phase(best, group, phase_index, phase)
        if diagnostics:
            phase_results.append(
                dict(
                    phase_index=phase_index,
                    sampling_offset=list(phase),
                    eligible_cells=eligible_cells,
                    pieces=dict(
                        status=group["status"],
                        matched_handles=group["matched_handles"],
                        supported_handle_ids=group["supported_handle_ids"],
                        evidence_mass=group["evidence_mass"],
                        denominator=group["denominator"],
                        scores=[
                            row["score"]
                            for row in sorted(group["scores"], key=lambda row: row["episode"])
                        ],
                    ),
                    seconds=_clock(mind.device) - phase_started,
                )
            )
        report(phase_index + 1)
    scores = sorted(best.values(), key=lambda row: (-row["score"], row["episode"]))
    search = dict(
        status="matched" if any(row["score"] > 0 for row in scores) else "insufficient_support",
        scores=scores if limit is None else scores[:limit],
    )
    if limit is not None:
        matched["scores"] = matched["scores"][:limit]
    result = dict(
        matched={"pieces": matched},
        search={"pieces": search},
        query=dict(
            eligible_cells=eligible_cells,
            phases=len(phases),
            candidate_episodes=mind.size,
            min_support=minimum,
            common_support="same feature slots; physical receptive fields vary by phase",
            score="native overlap times supported unique-handle mass divided by cells",
        ),
        timing=dict(support_seconds=support_seconds, total_seconds=_clock(mind.device) - started),
    )
    if diagnostics:
        result["phase_results"] = phase_results
    return result
