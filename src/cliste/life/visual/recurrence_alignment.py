"""Optional slow association through acquired pieces at different pixel alignments.

This query compares acquired pieces across coherent views without changing
acquired content.
It does not infer the requested displacement or enforce global image layout.

One view and bounded encoder batches are processed at a time. Every stored
candidate keeps its best score from one coherent view, with deterministic ties.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
import time
from typing import Any, TYPE_CHECKING

import torch

from cliste.codecs.visual_cues import eligible_features
from cliste.codecs.representation import extract_regions, region_origins
from cliste.life.visual.sampling import PHASES, image_visibility, translated_inputs
from cliste.life.visual.region_search import expand_episode_values

if TYPE_CHECKING:
    from cliste.core.mind import Mind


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
def associate_recurrence_aligned(
    mind: Mind,
    pixels: torch.Tensor,
    visibility: torch.Tensor | None = None,
    *,
    min_support: int | None = None,
    limit: int | None = 10,
    phases: Sequence[Sequence[int]] = PHASES,
    progress: Callable[[dict[str, int | float]], None] | None = None,
    diagnostics: bool = False,
    arrangements: bool = False,
) -> dict[str, Any]:
    """Rank acquired constituents across coherent phases of the same image.

    ``matched`` and ``search`` each contain a ``pieces`` group with scored
    episodes and supporting memory regions. The optional ``arrangements``
    arm scores separately acquired relative arrangements using the same phase
    and common slot support, preserving the independent layout comparison.
    Scores are not probabilities.
    ``phases`` is an explicit diagnostic option; the normal operation tries all
    64 alignments. ``diagnostics`` retains each view's complete candidate scores
    for parity checks, regardless of the displayed ``limit``.

    A progress callback receives ``completed_phases``, ``total_phases`` and
    ``elapsed_seconds`` before support preparation and after each completed view.
    Callback exceptions propagate; no learning or persistence occurs here.
    """
    from cliste.life.visual.perception import VisualPerception

    mind._ready()
    visual = mind.perception
    if not isinstance(visual, VisualPerception) or visual.recurrence is None:
        raise ValueError("visual recurrence is not enabled")
    recurrence = visual.recurrence
    history = visual.history.read_view()
    recurrence.require_owner(mind, history)
    if tuple(visual.acquisition_codec.identity) != recurrence.identity:
        raise ValueError("recurrence query codec namespace mismatch")
    minimum = recurrence.config.min_support if min_support is None else min_support
    if type(minimum) is not int or minimum < 1:
        raise ValueError("alignment support must be positive")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("alignment limit must be positive")
    if progress is not None and not callable(progress):
        raise ValueError("alignment progress must be callable")
    if type(diagnostics) is not bool or type(arrangements) is not bool:
        raise ValueError("alignment diagnostics and arrangement selection must be boolean")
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
    recurrence.require_owner(mind, history)
    origins, common = _common_support(
        pixels, mask, phases, batch=visual.codec.model.max_batch, device=mind.device
    )
    support_seconds = _clock(mind.device) - started
    modes = ("pieces", "arrangements") if arrangements else ("pieces",)
    best: dict[str, dict[int, dict[str, Any]]] = {mode: {} for mode in modes}
    phase_results: list[dict[str, Any]] = []
    matched: dict[str, Any] = {}
    counts = (0, 0)
    for phase_index, phase in enumerate(phases):
        recurrence.require_owner(mind, history)
        phase_started = _clock(mind.device)
        shifted, _ = translated_inputs(pixels, mask, (phase,))
        shifted = shifted[0]
        collector = recurrence.collector(shifted, direct=False, arrangements=arrangements)
        cursor = 0
        for where, features, _ in visual.codec.regions(shifted):
            count = len(where)
            if not torch.equal(where, origins[cursor : cursor + count]):
                raise ValueError("encoder region order differs from common support")
            eligible = common[cursor : cursor + count].to(mind.device)
            handles, similarities = _match_eligible(visual.bank, features, eligible)
            collector.add(where, features, handles.cpu(), eligible, similarities.cpu())
            cursor += count
        if cursor != len(origins):
            raise ValueError("encoder omitted common-support regions")
        encoded_seconds = (
            _clock(mind.device) - phase_started if arrangements and diagnostics else 0.0
        )
        metadata = collector.metadata()
        handles = metadata["pieces"][:, 0]
        phase_counts = (len(handles), len(metadata["positions"]))
        if phase_index and phase_counts != counts:
            raise ValueError("sampling phases do not have equal feature/proposal counts")
        counts = phase_counts
        recurrence.require_owner(mind, history)
        groups = {
            "pieces": recurrence._rank(
                "pieces",
                handles,
                torch.tensor(collector.piece_similarities),
                mind,
                minimum,
                len(history),
                history=history,
                evidence_denominator=counts[0],
            )
        }
        if arrangements:
            handles, values = recurrence.arrangements.match(
                collector.arrangements, metadata["positions"][:, 2].to(mind.device)
            )
            groups["arrangements"] = recurrence._rank(
                "arrangements",
                handles,
                values[:, 0],
                mind,
                minimum,
                len(history),
                history=history,
                evidence_denominator=counts[1],
            )
        if phase_index == 0:
            matched = deepcopy(groups)
        for mode, group in groups.items():
            _merge_phase(best[mode], group, phase_index, phase)
        if diagnostics:
            record: dict[str, Any] = dict(
                phase_index=phase_index,
                sampling_offset=list(phase),
                eligible_cells=counts[0],
            )
            if arrangements:
                record.update(
                    selected_proposals=counts[1],
                    total_proposals=collector.total_proposals,
                    encode_and_match_seconds=encoded_seconds,
                )
            for mode, group in groups.items():
                record[mode] = dict(
                    status=group["status"],
                    matched_handles=group["matched_handles"],
                    supported_handle_ids=group["supported_handle_ids"],
                    evidence_mass=group["evidence_mass"],
                    denominator=group["denominator"],
                    scores=expand_episode_values(
                        [
                            row["score"]
                            for row in sorted(group["scores"], key=lambda row: row["episode"])
                        ],
                        history.eligible_indices,
                        len(history),
                        None,
                    ),
                )
            record["seconds"] = _clock(mind.device) - phase_started
            phase_results.append(record)
        report(phase_index + 1)
    search = {}
    for mode in modes:
        scores = sorted(best[mode].values(), key=lambda row: (-row["score"], row["episode"]))
        search[mode] = dict(
            status="matched" if any(row["score"] > 0 for row in scores) else "insufficient_support",
            scores=scores if limit is None else scores[:limit],
        )
        if limit is not None:
            matched[mode]["scores"] = matched[mode]["scores"][:limit]
    result: dict[str, Any] = dict(
        matched=matched,
        search=search,
        query=dict(
            eligible_cells=counts[0],
            phases=len(phases),
            candidate_episodes=len(history.eligible_indices),
            min_support=minimum,
            common_support="same feature slots; physical receptive fields vary by phase",
            score="native overlap times supported unique-handle mass divided by cells",
        ),
        timing=dict(support_seconds=support_seconds, total_seconds=_clock(mind.device) - started),
    )
    if arrangements:
        result["query"].update(
            selected_proposals=counts[1],
            score="native overlap times supported unique-handle mass divided by cells/proposals",
        )
    if diagnostics:
        result["phase_results"] = phase_results
    recurrence.require_owner(mind, history)
    return result


def associate_pieces_aligned(
    mind: Mind,
    pixels: torch.Tensor,
    visibility: torch.Tensor | None = None,
    *,
    min_support: int | None = None,
    limit: int | None = 10,
    phases: Sequence[Sequence[int]] = PHASES,
    progress: Callable[[dict[str, int | float]], None] | None = None,
    diagnostics: bool = False,
) -> dict[str, Any]:
    """Run the existing pieces-only slow recall without computing arrangements."""
    return associate_recurrence_aligned(
        mind,
        pixels,
        visibility,
        min_support=min_support,
        limit=limit,
        phases=phases,
        progress=progress,
        diagnostics=diagnostics,
    )
