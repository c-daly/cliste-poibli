"""Read-only, cue-selected feature exchange over retained VSA content.

The supplied positions are encoder feature roles, not segmented objects. The
learned readout estimates their difference; selected prototype pairs do not
establish independent identities for either original constituent.
"""

from __future__ import annotations

from copy import deepcopy
import math
import time
from typing import Any

import torch

from cliste.codecs.vision import place_codes
from cliste.life.visual.sampling import cooperative_search
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.codecs.visual_operations import clone_percept, select_pairs, validate_percept
from cliste.life.visual.placement import OFFSETS, central_support, compose_placements
from cliste.codecs.difference_readout import DifferenceReadout, compatible_readout
from cliste.codecs.representation import decode_dimensions, region_origins
from cliste.core.packing import dequantize


ARMS = (
    "unchanged",
    "mean_corrected",
    "learned_continuous",
    "learned_patterns",
)
# Retain validation of existing operation receipts and external proposals.
_LEGACY_ARMS = ("disrupted_patterns", "wrong_memory")


def _slots(value: Any) -> torch.Tensor:
    slots = torch.as_tensor(value)
    if (
        slots.dtype != torch.int64
        or slots.shape != (2,)
        or (slots < 0).any()
        or (slots >= 64).any()
        or slots[0] == slots[1]
    ):
        raise ValueError("two distinct integer query feature positions in 0..63 required")
    return slots.detach().cpu().clone()


def map_slots(slots: Any, placement: dict) -> tuple[torch.Tensor | None, str | None]:
    """Map query roles into the selected memory chart without wrapping or rounding.

    Sampling uses q_s[u] = q[u+s], so pixel coordinates map with 8*offset-s.
    This first operation supports only s=0; sub-stride role interpolation is not
    implemented. Requested roles need not be visible: they can address recalled
    content outside the cue's available evidence.
    """
    slots = _slots(slots)
    if not isinstance(placement, dict):
        raise ValueError("selected recall placement required")
    phase, offset = placement.get("sampling_offset"), placement.get("offset_slots")
    for values in (phase, offset):
        if (
            not isinstance(values, (tuple, list))
            or len(values) != 2
            or any(type(v) is not int for v in values)
        ):
            raise ValueError("integer sampling and placement offsets required")
    assert isinstance(phase, (tuple, list)) and isinstance(offset, (tuple, list))
    if any(phase):
        return None, "nonzero_sampling_phase"
    row = slots // 8 + offset[0]
    col = slots % 8 + offset[1]
    if ((row < 0) | (row >= 8) | (col < 0) | (col >= 8)).any():
        return None, "requested_position_outside_recalled_region"
    return row * 8 + col, None


def _corrected_difference(raw, slots, codes, readout):
    precise_codes = codes.to(torch.complex128)
    mean = readout.correction_mean.to(raw.device)
    residual = raw.to(torch.complex128) - mean * precise_codes.sum(0)
    probes = residual[:, None] * precise_codes[slots.to(raw.device)].conj() + mean
    result = (probes[:, 0] - probes[:, 1]).to(torch.complex64)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite corrected difference")
    return result


def _arm(original, region, slots, codes, difference, *, episode, handles=None, **extra):
    difference = difference.detach().clone()
    if (
        difference.shape != (1, original.raw.shape[1])
        or difference.dtype != torch.complex64
        or not torch.isfinite(difference).all()
    ):
        raise ValueError("finite complex64[1,D] feature difference required")
    row = original.raw[region : region + 1].to(codes.device)
    places = codes[slots.to(codes.device)]
    delta = difference * (places[1] - places[0])
    changed = torch.where(delta.eq(0).all(dim=1)[:, None], row, row + delta)
    if not torch.isfinite(changed).all():
        raise ValueError("feature exchange overflow")
    content = clone_percept(original)
    content.raw[region] = changed[0].cpu()
    return dict(
        status="ready",
        content=content,
        difference=difference[0].cpu().clone(),
        handles=None if handles is None else handles.detach().cpu().clone(),
        source_episode=episode,
        source_region=region,
        region_fallback=False,
        changed=not byte_equal(content.raw, original.raw),
        objective=None,
        **extra,
    )


@torch.no_grad()
def propose_cued_edit(
    mind,
    pixels,
    visibility,
    slots=(18, 45),
    *,
    readout: DifferenceReadout,
    acceptance="baseline",
    encode_batch=4,
    query_batch=72,
):
    """Recall by pixels, then propose owned working-content alternatives.

    No episode, expected location, source pixels, or clean constituent targets are
    accepted. A refused recall or unsupported role mapping yields no edit arms.
    Acquired/working state, hold, scene evidence and last-query state are untouched.
    Recall-cache accounting may change, as with cooperative_search itself.

    """
    query_slots = _slots(slots)
    mind._ready()
    if not isinstance(readout, DifferenceReadout):
        raise ValueError("compatible DifferenceReadout required")
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    readout.validate(mind.perception.codec, bank)
    evidence = cooperative_search(
        mind,
        pixels,
        visibility,
        acceptance=acceptance,
        encode_batch=encode_batch,
        query_batch=query_batch,
    )
    selected = evidence["arms"][evidence["selected_stage"]]
    decision = deepcopy(selected["policies"][acceptance])
    result: dict[str, Any] = dict(
        status=decision["status"],
        reason=None,
        recall=decision,
        search=evidence,
        episode=decision["episode"],
        region=None,
        query_slots=query_slots.tolist(),
        memory_slots=None,
        placement=deepcopy(selected["placement"]),
        original=None,
        readout_namespace=deepcopy(readout.namespace),
        bank_patterns=len(bank),
        bank_sha256=content_digest(bank),
        arms={},
    )
    if decision["status"] != "accepted":
        return _seal(mind, result)
    placement = result["placement"]
    if placement is None or placement["candidate_episode"] != decision["episode"]:
        raise ValueError("accepted recall lacks matching placement")
    episode, region = decision["episode"], placement["region"]
    original = clone_percept(evidence["responses"][episode])
    result.update(original=original, region=region)
    if not 0 <= region < len(original.raw):
        raise ValueError("selected region is outside recalled content")
    memory_slots, reason = map_slots(query_slots, placement)
    if reason is not None:
        result.update(status="unsupported_geometry", reason=reason)
        return _seal(mind, result)
    assert memory_slots is not None
    if (original.state_sha256, original.checkpoint_sha256) != mind.perception.codec.identity:
        raise ValueError("recalled content differs from the readout codec namespace")
    mind.perception.require_trial_permission("candidate_exchange", original)
    mind.perception.require_trial_permission("candidate_readout", original)
    result.update(status="ready", memory_slots=memory_slots.tolist())
    _populate_arms(mind, result, readout, bank)
    return _seal(mind, result)


def _populate_arms(mind, result, readout, bank):
    """Share the feature edit calculation after a geometry decision."""
    original, episode, region = result["original"], result["episode"], result["region"]
    memory_slots = torch.tensor(result["memory_slots"], dtype=torch.int64)
    codes = place_codes(mind.perception.codec.model)
    raw = original.raw[region : region + 1].to(codes.device)
    role_pair = memory_slots[None]
    corrected = _corrected_difference(raw, role_pair, codes, readout)
    predicted = readout.predict(raw, role_pair, mind.perception.codec, bank)
    selected_pair = select_pairs(predicted, role_pair, codes, bank)
    handles = selected_pair["handles"][0]
    differences = {
        "unchanged": torch.zeros_like(predicted),
        "mean_corrected": corrected,
        "learned_continuous": predicted,
        "learned_patterns": (bank[handles[0]] - bank[handles[1]])[None],
    }
    for name, difference in differences.items():
        result["arms"][name] = _arm(
            original,
            region,
            memory_slots,
            codes,
            difference,
            episode=episode,
            handles=handles if name == "learned_patterns" else None,
        )
        result["arms"][name]["source_row_sha256"] = content_digest(raw[0].cpu())
    result["arms"]["learned_patterns"]["objective"] = float(selected_pair["objective"][0])


def _geometry_inputs(search):
    return {
        key: search.get(key)
        for key in ("phase_zero_features", "place_codes", "phase_eligible", "codec_identity")
    }


def _geometry_tolerance(dimension):
    # The represented complex64 inputs are exact data for this score. A real
    # complex dot product and two squared norms use fewer than 8D+32 scalar
    # arithmetic steps along any reduction path. Four gamma_n bounds cover the
    # dot, norm and quotient errors conservatively for normalized finite inputs.
    # This covers float64 scoring roundoff, not encoder/representation error and
    # not statistical confidence in a remembered location.
    count = 8 * dimension + 32
    error = count * torch.finfo(torch.float64).eps
    if error >= 0.01:
        raise ValueError("geometry dimension exceeds numerical error budget")
    return 4 * error / (1 - error)


@torch.no_grad()
def _geometry_scores(vectors, raw, device, *, batch=256):
    """All nine by all regional cosines, with bounded complex128 products."""
    if type(batch) is not int or not 1 <= batch <= 256:
        raise ValueError("geometry region batch must be within [1,256]")
    if (
        vectors.ndim != 2
        or vectors.shape[0] != 9
        or raw.ndim != 2
        or raw.shape[1] != vectors.shape[1]
        or vectors.dtype != torch.complex64
        or raw.dtype != torch.complex64
        or not torch.isfinite(vectors).all()
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("geometry requires finite complex64 query and retained vectors")
    query = vectors.to(device=device, dtype=torch.complex128)
    qnorm = query.norm(dim=1)
    scores = torch.full((9, len(raw)), -math.inf, dtype=torch.float64)
    for start in range(0, len(raw), batch):
        block = raw[start : start + batch].to(device=device, dtype=torch.complex128)
        rnorm = block.norm(dim=1)
        if not torch.isfinite(qnorm).all() or not torch.isfinite(rnorm).all():
            raise ValueError("geometry vector norm is nonfinite")
        product = (query @ block.conj().T).real
        product /= qnorm.clamp_min(1e-300)[:, None] * rnorm.clamp_min(1e-300)[None]
        product.clamp_(-1, 1)
        product.masked_fill_((qnorm == 0)[:, None] | (rnorm == 0)[None], -math.inf)
        scores[:, start : start + len(block)] = product.cpu()
    return scores


def _rank_geometry(scores, dimension):
    flat = scores.flatten()
    if torch.isnan(flat).any() or torch.isposinf(flat).any():
        raise ValueError("nonfinite geometry score")
    valid = int(torch.isfinite(flat).sum())
    tolerance = _geometry_tolerance(dimension)
    result = dict(
        top_score=None,
        runner_up_score=None,
        gap=None,
        tie_tolerance=tolerance,
        candidate_count=flat.numel(),
        finite_candidate_count=valid,
        numerical_tie_count=0,
        best_index=None,
        runner_up_index=None,
    )
    if not valid:
        return dict(result, status="insufficient_geometry", reason="no_nonzero_signal")
    # Stable offset-major then region order is evidence order, not a resolution
    # of ambiguous locations: even exact ties return no editable geometry.
    order = torch.argsort(flat, descending=True, stable=True)
    best = int(order[0])
    top = float(flat[best])
    runner = int(order[1]) if valid > 1 else None
    second = None if runner is None else float(flat[runner])
    tied = int((torch.isfinite(flat) & (top - flat <= tolerance)).sum())
    result.update(
        top_score=top,
        runner_up_score=second,
        gap=None if second is None else top - second,
        numerical_tie_count=tied,
        best_index=best,
        runner_up_index=runner,
    )
    return dict(
        result,
        status="ambiguous_geometry" if tied > 1 else "ready",
        reason="numerically_tied_locations" if tied > 1 else None,
    )


def _refined_placement(original, episode, region, offset_index, support):
    height, width = decode_dimensions(original.dimensions)
    origin = region_origins(height, width)[region].tolist()
    dy, dx = OFFSETS[offset_index]
    slots = support.nonzero().flatten().tolist()
    return dict(
        candidate_episode=episode,
        region=region,
        region_origin_pixels=origin,
        hypothesis_index=offset_index,
        sampling_index=0,
        sampling_offset=[0, 0],
        slot_index=offset_index,
        offset_slots=[dy, dx],
        offset_pixels=[8 * dy, 8 * dx],
        query_core_origin_in_memory_pixels=[origin[0] + 8 * dy, origin[1] + 8 * dx],
        query_slots=slots,
        memory_slots=[(s // 8 + dy) * 8 + s % 8 + dx for s in slots],
        meaning=(
            "Within the already accepted episode, phase-zero query feature j is "
            "compared at memory slot j+offset. Scene recognition is unchanged."
        ),
    )


@torch.no_grad()
def refine_cued_edit(mind, baseline_proposal, *, readout: DifferenceReadout):
    """Explicitly refine location within one already accepted recalled scene.

    The baseline request is shared: no encoder or recall search runs here. Nine
    phase-zero placements use equal central support and compete over every region
    of that one episode. Float64 cosine ranks the realized complex64 vectors;
    ``4*gamma(8*D+32)`` detects only numerical ties, not semantic uncertainty.
    The best/runner gap is uncalibrated. Geometry is selected before checking the
    requested roles; an invalid winning mapping never falls back to a worse one.
    Nonzero sampling phases remain unsupported by this feature-edit operation.
    """
    started = time.perf_counter()
    if baseline_proposal.get("_owner") is not mind:
        raise ValueError("cued edit proposal belongs to another mind")
    if content_digest(proposal_metadata(baseline_proposal)) != baseline_proposal.get("_proof"):
        raise ValueError("cued edit proposal was changed after inference")
    if "geometry_refinement" in baseline_proposal:
        raise ValueError("geometry refinement requires an original proposal")
    mind._ready()
    if mind.size != baseline_proposal["_memory_size"]:
        raise ValueError("cued edit retained population changed before refinement")
    if not isinstance(readout, DifferenceReadout):
        raise ValueError("compatible DifferenceReadout required")
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    readout.validate(mind.perception.codec, bank)
    if (
        readout.namespace != baseline_proposal["readout_namespace"]
        or len(bank) != baseline_proposal["bank_patterns"]
        or content_digest(bank) != baseline_proposal["bank_sha256"]
    ):
        raise ValueError("cued edit readout or bank changed before refinement")
    result = {
        key: deepcopy(value)
        for key, value in baseline_proposal.items()
        if key not in {"original", "search", "arms"} and not key.startswith("_")
    }
    result.update(search=baseline_proposal["search"], arms={})
    original = baseline_proposal["original"]
    result["original"] = None if original is None else clone_percept(original)
    result["memory_slots"] = None
    evidence: dict[str, Any] = {}
    metadata = dict(
        schema=1,
        kind="accepted_scene_position_refinement",
        status="not_attempted",
        reason="recall_not_accepted",
        episode=result["episode"],
        original_placement=deepcopy(result["placement"]),
        selected_placement=None,
        offsets=[list(offset) for offset in OFFSETS],
        visible_features=0,
        score_precision="complex128/float64 cosine of realized complex64 vectors",
        tie_rule="4*gamma(8*D+32), gamma(n)=n*eps64/(1-n*eps64); numerical only",
        confidence="uncalibrated; no fitted location acceptance threshold",
    )
    result.update(geometry_refinement=metadata, geometry_evidence=evidence)

    def finish():
        metadata["evidence_sha256"] = content_digest(evidence)
        metadata["seconds"] = time.perf_counter() - started
        return _seal(mind, result)

    if result["recall"]["status"] != "accepted":
        return finish()
    episode = result["episode"]
    if original is None or content_digest(original.state()) != content_digest(
        mind.perception.history.dense_percept_at(episode).state()
    ):
        raise ValueError("cued edit retained source changed before refinement")
    validate_percept(original)
    if result["placement"]["sampling_offset"] != [0, 0]:
        metadata.update(status="unsupported_geometry", reason="nonzero_sampling_phase")
        result.update(status=metadata["status"], reason=metadata["reason"])
        return finish()
    search = result["search"]
    if content_digest(_geometry_inputs(search)) != baseline_proposal.get("_geometry_input_proof"):
        raise ValueError("cued edit geometry inputs changed after recall")
    features, codes, phase_eligible = (
        search.get("phase_zero_features"),
        search.get("place_codes"),
        search.get("phase_eligible"),
    )
    if (
        search.get("codec_identity") != list(mind.perception.codec.identity)
        or not isinstance(phase_eligible, torch.Tensor)
        or phase_eligible.shape != (64, 64)
        or phase_eligible.dtype != torch.bool
        or not isinstance(codes, torch.Tensor)
        or codes.shape != (64, mind.perception.codec.dim)
        or codes.dtype != torch.complex64
        or content_digest(codes) != readout.namespace["place_codes_sha256"]
    ):
        raise ValueError("invalid or incompatible recall geometry evidence")
    support = central_support(phase_eligible[0])
    evidence.update(eligible=phase_eligible[0].cpu().clone(), support=support.cpu().clone())
    metadata["visible_features"] = int(support.sum())
    if not support.any():
        metadata.update(status="insufficient_geometry", reason="no_common_visible_features")
        result.update(status=metadata["status"], reason=metadata["reason"])
        return finish()
    if (
        not isinstance(features, torch.Tensor)
        or features.shape != (64, mind.perception.codec.dim)
        or features.dtype != torch.complex64
        or not torch.isfinite(features).all()
    ):
        raise ValueError("invalid phase-zero encoder features")
    # The retained response is already owned. Only one block is transferred and
    # widened at a time; scores, features and output vectors stay CPU-owned.
    workspace = (2 * 64 + 9) * mind.perception.codec.dim * 8 + (
        9 + 256
    ) * mind.perception.codec.dim * 16
    workspace += 9 * len(original.raw) * 8
    if workspace > mind.perception.codec.model.max_vector_bytes:
        raise ValueError("geometry refinement workspace exceeds codec max_vector_bytes")
    vectors = compose_placements(features.to(mind.device), codes.to(mind.device), support)
    scores = _geometry_scores(vectors, original.raw, mind.device)
    evidence.update(hypothesis_vectors=vectors.cpu().clone(), scores=scores)
    ranked = _rank_geometry(scores, mind.perception.codec.dim)
    metadata.update(ranked, workspace_bytes=workspace)
    if ranked["status"] != "ready":
        result.update(status=ranked["status"], reason=ranked["reason"])
        return finish()
    offset_index, region = divmod(ranked["best_index"], len(original.raw))
    placement = _refined_placement(original, episode, region, offset_index, support)
    metadata["selected_placement"] = deepcopy(placement)
    result.update(region=region, placement=placement)
    slots, reason = map_slots(result["query_slots"], placement)
    if reason is not None:
        result.update(status="unsupported_geometry", reason=reason)
        metadata.update(status="unsupported_geometry", reason=reason)
        return finish()
    assert slots is not None
    mind.perception.require_trial_permission("candidate_exchange", original)
    mind.perception.require_trial_permission("candidate_readout", original)
    result.update(status="ready", reason=None, memory_slots=slots.tolist())
    _populate_arms(mind, result, readout, bank)
    return finish()


def proposal_metadata(proposal: dict) -> dict:
    """JSON-compatible provenance, with vector payloads kept outside metadata."""
    result = {
        key: deepcopy(value)
        for key, value in proposal.items()
        if key
        not in {
            "search",
            "original",
            "arms",
            "geometry_evidence",
            "_owner",
            "_proof",
            "_memory_size",
            "_geometry_input_proof",
        }
    }
    if "geometry_evidence" in proposal:
        result["geometry_evidence_sha256"] = content_digest(proposal["geometry_evidence"])
    result["selected_stage"] = proposal["search"]["selected_stage"]
    result["memory_size"] = proposal.get("_memory_size")
    result["stages_executed"] = list(proposal["search"]["stages_executed"])
    result["original_sha256"] = (
        None if proposal["original"] is None else content_digest(proposal["original"].state())
    )
    result["arms"] = {}
    for name, arm in proposal["arms"].items():
        item: dict[str, Any] = {}
        for key, value in arm.items():
            if isinstance(value, DensePercept):
                item[key + "_sha256"] = content_digest(value.state())
            elif isinstance(value, torch.Tensor):
                if key in {"handles", "selected_handles"}:
                    item[key] = value.tolist()
                else:
                    item[key + "_sha256"] = content_digest(value)
            else:
                item[key] = deepcopy(value)
        result["arms"][name] = item
    return result


def _seal(mind, proposal):
    # This request-local authority is deliberately not a persisted capability.
    # Installation validates all owned vector payloads against this receipt and
    # the current retained sources. Loading saved working content uses the full
    # operation provenance instead.
    proposal["_owner"] = mind
    proposal["_memory_size"] = mind.size
    proposal["_geometry_input_proof"] = content_digest(_geometry_inputs(proposal["search"]))
    proposal["_proof"] = content_digest(proposal_metadata(proposal))
    return proposal


def _operation(mind, proposal, arm_name):
    from cliste.life.visual.workspace import _pattern_reference

    arm = proposal["arms"][arm_name]
    handles = arm["handles"]
    count = proposal["bank_patterns"]
    source_region = arm["source_region"]
    operation = dict(
        kind="cued_feature_exchange",
        arm=arm_name,
        episode=proposal["episode"],
        region=proposal["region"],
        query_slots=list(proposal["query_slots"]),
        slots=list(proposal["memory_slots"]),
        placement=deepcopy(proposal["placement"]),
        recall=deepcopy(proposal["recall"]),
        selected_stage=proposal["search"]["selected_stage"],
        memory_size=proposal["_memory_size"],
        original_sha256=content_digest(proposal["original"].state()),
        difference=arm["difference"].clone(),
        difference_sha256=content_digest(arm["difference"]),
        source_episode=arm["source_episode"],
        source_region=source_region,
        source_row_sha256=arm["source_row_sha256"],
        region_fallback=arm["region_fallback"],
        handles=None if handles is None else handles.tolist(),
        selected_handles=(arm["selected_handles"].tolist() if "selected_handles" in arm else None),
        pattern_source=(
            None if handles is None else _pattern_reference(mind, count, handles.tolist())
        ),
        bank_patterns=count,
        bank_sha256=proposal["bank_sha256"],
        readout=deepcopy(proposal["readout_namespace"]),
    )
    if "geometry_refinement" in proposal:
        operation["geometry_refinement"] = dict(
            metadata=deepcopy(proposal["geometry_refinement"]),
            evidence=deepcopy(proposal["geometry_evidence"]),
        )
    return operation


def _validate_refinement(mind, original, operation):
    """Recheck saved geometry evidence without rerunning perception or recall."""
    refinement = operation["geometry_refinement"]
    if not isinstance(refinement, dict) or set(refinement) != {"metadata", "evidence"}:
        raise ValueError("invalid saved geometry refinement")
    metadata, evidence = refinement["metadata"], refinement["evidence"]
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema") != 1
        or metadata.get("kind") != "accepted_scene_position_refinement"
        or metadata.get("status") != "ready"
        or metadata.get("reason") is not None
        or metadata.get("episode") != operation["episode"]
        or metadata.get("selected_placement") != operation["placement"]
        or not isinstance(metadata.get("original_placement"), dict)
        or metadata["original_placement"].get("candidate_episode") != operation["episode"]
        or metadata["original_placement"].get("sampling_offset") != [0, 0]
        or metadata.get("offsets") != [list(offset) for offset in OFFSETS]
        or not isinstance(evidence, dict)
        or set(evidence) != {"eligible", "support", "hypothesis_vectors", "scores"}
        or metadata.get("evidence_sha256") != content_digest(evidence)
    ):
        raise ValueError("saved geometry refinement provenance disagrees")
    prior_region = metadata["original_placement"].get("region")
    recall_regions = operation["recall"].get("regions")
    if (
        type(prior_region) is not int
        or not 0 <= prior_region < len(original.raw)
        or not isinstance(recall_regions, list)
        or len(recall_regions) != operation["memory_size"]
        or recall_regions[operation["episode"]] != prior_region
    ):
        raise ValueError("saved geometry original location disagrees with scene recall")
    eligible, support, vectors, scores = (
        evidence["eligible"],
        evidence["support"],
        evidence["hypothesis_vectors"],
        evidence["scores"],
    )
    if (
        not isinstance(eligible, torch.Tensor)
        or eligible.shape != (64,)
        or eligible.dtype != torch.bool
        or not isinstance(support, torch.Tensor)
        or support.shape != (64,)
        or support.dtype != torch.bool
        or not support.any()
        or not torch.equal(support, central_support(eligible))
        or metadata.get("visible_features") != int(support.sum())
        or not isinstance(vectors, torch.Tensor)
        or vectors.shape != (9, mind.perception.codec.dim)
        or vectors.dtype != torch.complex64
        or not isinstance(scores, torch.Tensor)
        or scores.shape != (9, len(original.raw))
        or scores.dtype != torch.float64
    ):
        raise ValueError("invalid saved geometry evidence shape or support")
    ranked = _rank_geometry(scores, mind.perception.codec.dim)
    if ranked["status"] != "ready" or any(
        metadata.get(key) != value for key, value in ranked.items()
    ):
        raise ValueError("saved geometry ranking disagrees")
    actual = _geometry_scores(vectors, original.raw, mind.device)
    if not torch.allclose(actual, scores, rtol=0, atol=ranked["tie_tolerance"]):
        raise ValueError("saved geometry scores disagree with retained content")
    offset, region = divmod(ranked["best_index"], len(original.raw))
    expected = _refined_placement(original, operation["episode"], region, offset, support)
    if expected != operation["placement"] or region != operation["region"]:
        raise ValueError("saved geometry placement disagrees")


def validate_cued_operation(mind, content, operation):
    """Validate persisted source, geometry, namespace and actual difference data."""
    from cliste.life.visual.workspace import _episode, _pattern_reference, _vector

    fields = {
        "kind",
        "arm",
        "episode",
        "region",
        "query_slots",
        "slots",
        "placement",
        "recall",
        "selected_stage",
        "memory_size",
        "original_sha256",
        "difference",
        "difference_sha256",
        "source_episode",
        "source_region",
        "source_row_sha256",
        "region_fallback",
        "handles",
        "selected_handles",
        "pattern_source",
        "bank_patterns",
        "bank_sha256",
        "readout",
    }
    if not isinstance(operation, dict) or set(operation) not in (
        fields,
        fields | {"geometry_refinement"},
    ):
        raise ValueError("invalid cued exchange operation fields")
    if operation["kind"] != "cued_feature_exchange" or operation["arm"] not in (
        *ARMS[1:],
        *_LEGACY_ARMS,
    ):
        raise ValueError("invalid cued exchange arm")
    episode = _episode(mind, operation["episode"])
    size = operation["memory_size"]
    if type(size) is not int or not episode < size <= mind.size:
        raise ValueError("invalid cued exchange retained population")
    original = mind.perception.history.dense_percept_at(episode)
    if content_digest(original.state()) != operation["original_sha256"]:
        raise ValueError("cued exchange retained source changed")
    region = operation["region"]
    if type(region) is not int or not 0 <= region < len(original.raw):
        raise ValueError("invalid cued exchange region")
    placement, recall = operation["placement"], operation["recall"]
    if (
        not isinstance(placement, dict)
        or placement.get("candidate_episode") != episode
        or placement.get("region") != region
        or not isinstance(recall, dict)
        or recall.get("status") != "accepted"
        or recall.get("episode") != episode
        or recall.get("candidate") != episode
        or operation["selected_stage"] not in {"ordinary", "placement", "sampling"}
    ):
        raise ValueError("cued exchange recall provenance disagrees")
    if "geometry_refinement" in operation:
        _validate_refinement(mind, original, operation)
    mapped, reason = map_slots(operation["query_slots"], placement)
    slots = _slots(operation["slots"])
    if reason is not None or mapped is None or not torch.equal(mapped, slots):
        raise ValueError("cued exchange query mapping disagrees")
    difference = operation["difference"]
    _vector(difference, mind.perception.codec.dim, "cued difference")
    if content_digest(difference) != operation["difference_sha256"]:
        raise ValueError("cued exchange difference receipt disagrees")
    count, meta = operation["bank_patterns"], operation["readout"]
    if (
        type(count) is not int
        or not 0 < count <= mind.perception.bank.n
        or content_digest(mind.perception.bank.vectors[:count]) != operation["bank_sha256"]
        or not compatible_readout(meta, mind.perception.codec, mind.perception.bank.vectors[:count])
    ):
        raise ValueError("cued exchange readout or acquired bank changed")
    if (content.state_sha256, content.checkpoint_sha256) != mind.perception.codec.identity:
        raise ValueError("cued exchange content producer changed")
    mind.perception.require_trial_permission("candidate_exchange", content)
    mind.perception.require_trial_permission("candidate_readout", content)
    source_episode = _episode(mind, operation["source_episode"])
    source = mind.perception.history.record_at(source_episode)
    expected_episode = (episode + 1) % size if operation["arm"] == "wrong_memory" else episode
    if operation["arm"] == "wrong_memory" and size < 2:
        raise ValueError("wrong-memory control requires a different episode")
    expected_region = region if region < len(source["packed"]) else 0
    if (
        source_episode != expected_episode
        or type(operation["source_region"]) is not int
        or operation["source_region"] != expected_region
        or type(operation["region_fallback"]) is not bool
        or operation["region_fallback"] != (expected_region != region)
    ):
        raise ValueError("cued exchange difference source disagrees")
    source_row = dequantize(
        source["packed"][expected_region : expected_region + 1],
        source["scales"][expected_region : expected_region + 1],
        mind.perception.history.bits,
    )[0]
    if content_digest(source_row) != operation["source_row_sha256"]:
        raise ValueError("cued exchange difference source changed")
    handles = operation["handles"]
    if operation["arm"].endswith("patterns"):
        if (
            not isinstance(handles, list)
            or len(handles) != 2
            or any(type(h) is not int or not 0 <= h < count for h in handles)
            or operation["pattern_source"] != _pattern_reference(mind, count, handles)
        ):
            raise ValueError("cued exchange pattern handles disagree")
        selected = operation["selected_handles"]
        if operation["arm"] == "disrupted_patterns":
            if (
                not isinstance(selected, list)
                or len(selected) != 2
                or any(type(h) is not int or not 0 <= h < count for h in selected)
                or handles != [(h + 1) % count for h in selected]
            ):
                raise ValueError("cued exchange disruption disagrees")
        elif selected is not None:
            raise ValueError("unexpected cued exchange selection metadata")
        expected = (
            mind.perception.bank.vectors[handles[0]] - mind.perception.bank.vectors[handles[1]]
        ).cpu()
        if not byte_equal(difference, expected):
            raise ValueError("cued exchange difference does not match acquired handles")
    elif any(operation[k] is not None for k in ("handles", "selected_handles", "pattern_source")):
        raise ValueError("continuous cued exchange cannot claim acquired handles")
    expected = _arm(
        original,
        region,
        slots,
        place_codes(mind.perception.codec.model),
        difference[None].to(mind.device),
        episode=episode,
    )["content"]
    if content_digest(content.state()) != content_digest(expected.state()):
        raise ValueError("cued exchange content does not match its actual difference")


@torch.no_grad()
def install_cued_edit(mind, proposal, arm, *, history_limit=16, max_history_bytes=512 * 1024**2):
    """Explicitly install one owned proposal; failures leave all working state intact.

    The recalled original is the temporal anchor and undo target. An unchanged
    arm installs that original without a constructed history. Other arms use the
    same bounded journal even when their selected difference happens to be zero.
    No observation is admitted and no retained content is overwritten.
    """
    from cliste.life.visual.workspace import _commit, _pattern_reference

    if arm not in (*ARMS, *_LEGACY_ARMS):
        raise ValueError("unknown cued edit arm")
    if proposal.get("_owner") is not mind:
        raise ValueError("cued edit proposal belongs to another mind")
    if content_digest(proposal_metadata(proposal)) != proposal.get("_proof"):
        raise ValueError("cued edit proposal was changed after inference")
    if proposal["status"] != "ready":
        return dict(status=proposal["status"], installed=False, reason=proposal["reason"])
    if arm not in proposal["arms"]:
        raise ValueError("cued edit proposal does not contain the requested arm")
    selected = proposal["arms"][arm]
    if selected["status"] != "ready":
        return dict(status=selected["status"], installed=False, reason=selected.get("reason"))
    mind._ready()
    original, content = proposal["original"], selected["content"]
    validate_percept(original)
    validate_percept(content)
    recalled = mind._working_at(proposal["episode"], 1)
    if content_digest(recalled.content.state()) != content_digest(original.state()):
        raise ValueError("cued edit source no longer matches retained memory")
    operation = None if arm == "unchanged" else _operation(mind, proposal, arm)
    if operation is not None:
        validate_cued_operation(mind, content, operation)
    previous, held, owner = mind.working, mind.working_held, mind.perception._scene_owned_working
    try:
        mind.working = recalled
        if operation is None:
            receipt = dict(history_steps=0, history_tensor_bytes=0)
        else:
            sources = [proposal["episode"], selected["source_episode"]]
            patterns = (
                []
                if selected["handles"] is None
                else [
                    _pattern_reference(
                        mind, proposal["bank_patterns"], selected["handles"].tolist()
                    )
                ]
            )
            receipt = _commit(
                mind, content, sources, patterns, operation, history_limit, max_history_bytes
            )
    except BaseException:
        mind.workspace.restore(previous, held)
        mind.perception._scene_owned_working = owner
        raise
    return dict(status="installed", installed=True, arm=arm, **receipt)
