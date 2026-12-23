"""Explicit feature replacement between two cue-selected retained scenes.

Roles are supplied encoder positions, not segmented objects. The fixed learned
readout was trained on within-region differences; using it across scenes remains
an experimental operation. Bank pairs approximate a difference, not two verified
constituent identities. No original pixels enter this module.
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch

from cliste.codecs.vision import place_codes
from cliste.life.visual.cued_edit import map_slots, proposal_metadata
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.codecs.visual_operations import clone_percept, validate_percept
from cliste.codecs.difference_readout import DifferenceReadout, compatible_readout
from cliste.codecs.representation import valid_digest

ARMS = (
    "unchanged",
    "centered",
    "learned_continuous",
    "learned_patterns",
)
_LEGACY_ARMS = ("disrupted_patterns", "wrong_source")


@torch.no_grad()
def select_transfer_pairs(predicted, bank, *, block=64):
    """Unweighted difference fit; bounded block-by-K costs and row-major ties."""
    if (
        not isinstance(predicted, torch.Tensor)
        or predicted.ndim != 2
        or not len(predicted)
        or predicted.dtype != torch.complex64
        or not torch.isfinite(predicted).all()
        or not isinstance(bank, torch.Tensor)
        or bank.ndim != 2
        or not len(bank)
        or bank.shape[1] != predicted.shape[1]
        or bank.dtype != torch.complex64
        or bank.device != predicted.device
        or not torch.isfinite(bank).all()
        or bank.eq(0).all(-1).any()
        or type(block) is not int
        or not 1 <= block <= 256
    ):
        raise ValueError("finite compatible transfer vectors and a bounded block required")
    precise = bank.to(torch.complex128)
    flat = torch.view_as_real(precise - precise[:1]).flatten(1)
    norms = flat.square().sum(1)
    handles, objectives = [], []
    # Requests and row blocks bound the workspace; all element work is tensorized.
    for target in predicted.to(torch.complex128):
        projection = flat @ torch.view_as_real(target).flatten()
        norm = target.abs().square().sum()
        best, winner = math.inf, 0
        for start in range(0, len(bank), block):
            stop = min(start + block, len(bank))
            costs = (
                norms[start:stop, None]
                + norms[None]
                - 2 * (flat[start:stop] @ flat.T)
                - 2 * projection[start:stop, None]
                + 2 * projection[None]
                + norm
            )
            rows = torch.arange(stop - start, device=bank.device)
            costs[rows, rows + start] = norm
            if not torch.isfinite(costs).all():
                raise ValueError("nonfinite transfer pair objective")
            local = int(costs.flatten().argmin())
            score = float(costs.flatten()[local])
            if score < best:
                best, winner = score, start * len(bank) + local
        left, right = divmod(winner, len(bank))
        handles.append((left, right))
        objectives.append((target - (precise[left] - precise[right])).abs().square().sum())
    return dict(
        handles=torch.tensor(handles, dtype=torch.int64, device=bank.device),
        objective=torch.stack(objectives),
    )


def _weights(readout):
    return content_digest(readout.model.state_dict())


def _operand(mind, proposal, index, readout):
    if type(index) is not int or index not in (0, 1):
        raise ValueError("transfer operand index must be zero or one")
    if not isinstance(proposal, dict) or proposal.get("_owner") is not mind:
        raise ValueError("transfer input proposal belongs to another mind")
    if proposal.get("_proof") != content_digest(proposal_metadata(proposal)):
        raise ValueError("transfer input proposal changed after inference")
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    if (
        proposal["_memory_size"] != mind.size
        or proposal["bank_patterns"] != len(bank)
        or proposal["bank_sha256"] != content_digest(bank)
        or proposal["readout_namespace"] != readout.namespace
    ):
        raise ValueError("transfer input retained population, bank or readout changed")
    result = dict(
        status=proposal["status"],
        reason=proposal["reason"],
        episode=proposal["episode"],
        region=proposal["region"],
        index=index,
        query_slots=list(proposal["query_slots"]),
        slot=None,
        placement=deepcopy(proposal["placement"]),
        recall={key: proposal["recall"].get(key) for key in ("status", "candidate", "episode")},
        selected_stage=proposal["search"]["selected_stage"],
        proposal_sha256=proposal["_proof"],
        original_sha256=None,
        row_sha256=None,
        geometry_sha256=(
            content_digest(proposal["geometry_refinement"])
            if "geometry_refinement" in proposal
            else None
        ),
    )
    if proposal["status"] != "ready":
        return result
    original = proposal["original"]
    validate_percept(original)
    retained = mind.perception.history.dense_percept_at(result["episode"])
    if content_digest(original.state()) != content_digest(retained.state()):
        raise ValueError("transfer input no longer matches retained memory")
    if (original.state_sha256, original.checkpoint_sha256) != mind.perception.codec.identity:
        raise ValueError("transfer input differs from active codec")
    mapped, reason = map_slots(result["query_slots"], result["placement"])
    if reason is not None or mapped is None or mapped.tolist() != proposal["memory_slots"]:
        raise ValueError("transfer input mapping disagrees")
    mind.perception.require_trial_permission("candidate_exchange", original)
    mind.perception.require_trial_permission("candidate_readout", original)
    result.update(
        slot=int(mapped[index]),
        original_sha256=content_digest(original.state()),
        row_sha256=content_digest(original.raw[result["region"]]),
    )
    return result


def _probe(raw, slot, codes, mean):
    precise = codes.to(torch.complex128)
    return mean + (raw.to(torch.complex128) - mean * precise.sum(0)) * precise[slot].conj()


def _replacement(original, region, slot, codes, difference):
    if (
        difference.shape != (original.raw.shape[1],)
        or difference.dtype != torch.complex64
        or not torch.isfinite(difference).all()
    ):
        raise ValueError("finite complex64 transfer difference required")
    content = clone_percept(original)
    delta = difference.to(torch.complex128) * codes[slot].to(torch.complex128)
    if delta.ne(0).any():
        content.raw[region] = (
            (original.raw[region].to(delta.device).to(torch.complex128) + delta)
            .to(torch.complex64)
            .cpu()
        )
    validate_percept(content)
    return content


def transfer_metadata(proposal):
    """Compact JSON-safe receipt; request-local ownership is not persisted authority."""
    result = {
        k: deepcopy(v)
        for k, v in proposal.items()
        if not k.startswith("_") and k not in {"original", "arms"}
    }
    result["original_sha256"] = (
        None if proposal["original"] is None else content_digest(proposal["original"].state())
    )
    result["arms"] = {}
    for name, arm in proposal["arms"].items():
        item = {}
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


def _seal(mind, result, readout):
    result.update(_owner=mind, _readout=readout)
    result["_proof"] = content_digest(transfer_metadata(result))
    return result


@torch.no_grad()
def propose_transfer(
    mind,
    source_proposal,
    destination_proposal,
    *,
    readout,
    source_index=0,
    destination_index=1,
):
    """Propose a replacement using two already recalled and located regional rows."""
    mind._ready()
    if not isinstance(readout, DifferenceReadout):
        raise ValueError("compatible DifferenceReadout required")
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    readout.validate(mind.perception.codec, bank)
    source = _operand(mind, source_proposal, source_index, readout)
    destination = _operand(mind, destination_proposal, destination_index, readout)
    result = dict(
        status="ready",
        reason=None,
        source=source,
        destination=destination,
        memory_size=mind.size,
        bank_patterns=len(bank),
        bank_sha256=content_digest(bank),
        readout_namespace=deepcopy(readout.namespace),
        readout_weights_sha256=_weights(readout),
        original=None,
        arms={},
    )
    for name, operand in (("source", source), ("destination", destination)):
        if operand["status"] != "ready":
            result.update(
                status=operand["status"],
                reason=name + ":" + (operand["reason"] or operand["status"]),
            )
            return _seal(mind, result, readout)
    # K-by-D bank conversion and block-by-K objectives, plus the two probe rows.
    workspace = (3 * len(bank) + 16) * mind.perception.codec.dim * 16 + 64 * len(bank) * 8
    if workspace > mind.perception.codec.model.max_vector_bytes:
        raise ValueError("transfer pair workspace exceeds codec max_vector_bytes")
    codes = place_codes(mind.perception.codec.model)
    mean = readout.correction_mean.to(mind.device)
    original = clone_percept(destination_proposal["original"])
    result["original"] = original
    source_probe = _probe(
        source_proposal["original"].raw[source["region"]].to(mind.device),
        source["slot"],
        codes,
        mean,
    )
    destination_probe = _probe(
        original.raw[destination["region"]].to(mind.device), destination["slot"], codes, mean
    )
    centered = (source_probe - destination_probe).to(torch.complex64)
    predicted = readout.model(centered[None])[0]
    selected = select_transfer_pairs(predicted[None], bank)
    handles = selected["handles"][0]
    differences = dict(
        unchanged=torch.zeros_like(centered),
        centered=centered,
        learned_continuous=predicted,
        learned_patterns=bank[handles[0]] - bank[handles[1]],
    )
    for name, difference in differences.items():
        content = _replacement(
            original, destination["region"], destination["slot"], codes, difference
        )
        result["arms"][name] = dict(
            status="ready",
            reason=None,
            content=content,
            difference=difference.detach().cpu().clone(),
            handles=handles.cpu().clone() if name == "learned_patterns" else None,
            selected_handles=None,
            objective=float(selected["objective"][0]) if name == "learned_patterns" else None,
            changed=not byte_equal(content.raw, original.raw),
        )
    return _seal(mind, result, readout)


def _validate_operand(mind, operand, size):
    from cliste.life.visual.workspace import _episode

    fields = {
        "status",
        "reason",
        "episode",
        "region",
        "index",
        "query_slots",
        "slot",
        "placement",
        "recall",
        "selected_stage",
        "proposal_sha256",
        "original_sha256",
        "row_sha256",
        "geometry_sha256",
    }
    if not isinstance(operand, dict) or set(operand) != fields:
        raise ValueError("invalid transfer operand fields")
    episode = _episode(mind, operand["episode"])
    original = mind.perception.history.dense_percept_at(episode)
    region, index = operand["region"], operand["index"]
    if (
        operand["status"] != "ready"
        or operand["reason"] is not None
        or episode >= size
        or type(region) is not int
        or not 0 <= region < len(original.raw)
        or type(index) is not int
        or index not in (0, 1)
        or operand["recall"] != dict(status="accepted", candidate=episode, episode=episode)
        or operand["selected_stage"] not in {"ordinary", "placement", "sampling"}
        or not isinstance(operand["placement"], dict)
        or operand["placement"].get("candidate_episode") != episode
        or operand["placement"].get("region") != region
        or not valid_digest(operand["proposal_sha256"])
        or (operand["geometry_sha256"] is not None and not valid_digest(operand["geometry_sha256"]))
        or operand["original_sha256"] != content_digest(original.state())
        or operand["row_sha256"] != content_digest(original.raw[region])
        or (original.state_sha256, original.checkpoint_sha256) != mind.perception.codec.identity
    ):
        raise ValueError("transfer operand provenance or retained source changed")
    mapped, reason = map_slots(operand["query_slots"], operand["placement"])
    if (
        reason is not None
        or mapped is None
        or type(operand["slot"]) is not int
        or operand["slot"] != int(mapped[index])
    ):
        raise ValueError("transfer operand mapping disagrees")
    return original


def validate_transfer_operation(mind, content, operation):
    """Validate saved dependencies and actual update, without rerunning inference.

    Geometry inference was authenticated at proposal time; its digest points to
    external query evidence. Learned output is retained with a weight fingerprint,
    not recomputed from a second embedded copy of the readout weights.
    """
    from cliste.life.visual.workspace import _pattern_reference, _vector

    fields = {
        "kind",
        "arm",
        "source",
        "destination",
        "wrong_source",
        "memory_size",
        "bank_patterns",
        "bank_sha256",
        "readout_namespace",
        "readout_weights_sha256",
        "difference",
        "difference_sha256",
        "handles",
        "selected_handles",
        "pattern_source",
    }
    if (
        not isinstance(operation, dict)
        or set(operation) != fields
        or operation["kind"] != "cued_feature_transfer"
        or operation["arm"] not in (*ARMS[1:], *_LEGACY_ARMS)
    ):
        raise ValueError("invalid transfer operation fields or arm")
    size, count, meta = (
        operation["memory_size"],
        operation["bank_patterns"],
        operation["readout_namespace"],
    )
    if type(size) is not int or not 0 < size <= mind.size:
        raise ValueError("invalid transfer retained population")
    _validate_operand(mind, operation["source"], size)
    original = _validate_operand(mind, operation["destination"], size)
    wrong = operation["wrong_source"]
    if operation["arm"] == "wrong_source":
        _validate_operand(mind, wrong, size)
        if wrong["episode"] == operation["source"]["episode"]:
            raise ValueError("wrong-source control repeats the requested source")
    elif wrong is not None:
        raise ValueError("unused wrong-source provenance")
    if (
        type(count) is not int
        or not 0 < count <= mind.perception.bank.n
        or content_digest(mind.perception.bank.vectors[:count]) != operation["bank_sha256"]
        or not valid_digest(operation["readout_weights_sha256"])
        or not compatible_readout(meta, mind.perception.codec, mind.perception.bank.vectors[:count])
    ):
        raise ValueError("transfer readout or acquired bank changed")
    difference = operation["difference"]
    _vector(difference, mind.perception.codec.dim, "transfer difference")
    if content_digest(difference) != operation["difference_sha256"]:
        raise ValueError("transfer difference receipt disagrees")
    handles = operation["handles"]
    if operation["arm"].endswith("patterns"):
        if (
            not isinstance(handles, list)
            or len(handles) != 2
            or any(type(h) is not int or not 0 <= h < count for h in handles)
            or operation["pattern_source"] != _pattern_reference(mind, count, handles)
        ):
            raise ValueError("transfer pattern handles disagree")
        selected = operation["selected_handles"]
        if operation["arm"] == "disrupted_patterns":
            if (
                not isinstance(selected, list)
                or len(selected) != 2
                or any(type(h) is not int or not 0 <= h < count for h in selected)
                or handles != [(h + 1) % count for h in selected]
            ):
                raise ValueError("transfer pattern disruption disagrees")
        elif selected is not None:
            raise ValueError("unexpected transfer selected handles")
        if not byte_equal(
            difference,
            (
                mind.perception.bank.vectors[handles[0]] - mind.perception.bank.vectors[handles[1]]
            ).cpu(),
        ):
            raise ValueError("transfer difference differs from acquired patterns")
    elif any(
        operation[key] is not None for key in ("handles", "selected_handles", "pattern_source")
    ):
        raise ValueError("continuous transfer cannot claim acquired handles")
    destination = operation["destination"]
    expected = _replacement(
        original,
        destination["region"],
        destination["slot"],
        place_codes(mind.perception.codec.model),
        difference.to(mind.device),
    )
    if content_digest(expected.state()) != content_digest(content.state()):
        raise ValueError("transfer content differs from its actual update")
    mind.perception.require_trial_permission("candidate_exchange", content)
    mind.perception.require_trial_permission("candidate_readout", content)


@torch.no_grad()
def install_transfer(
    mind, proposal, arm="learned_continuous", *, history_limit=16, max_history_bytes=512 * 1024**2
):
    """Install an authenticated proposal with the destination as exact undo target."""
    from cliste.life.visual.workspace import _commit, _pattern_reference

    if arm not in (*ARMS, *_LEGACY_ARMS):
        raise ValueError("unknown transfer arm")
    if proposal.get("_owner") is not mind:
        raise ValueError("transfer proposal belongs to another mind")
    if proposal.get("_proof") != content_digest(transfer_metadata(proposal)):
        raise ValueError("transfer proposal changed after inference")
    if proposal["status"] != "ready":
        return dict(status=proposal["status"], reason=proposal["reason"], installed=False)
    if arm not in proposal["arms"]:
        raise ValueError("transfer proposal does not contain the requested arm")
    selected = proposal["arms"][arm]
    if selected["status"] != "ready":
        return dict(status=selected["status"], reason=selected["reason"], installed=False)
    mind._ready()
    readout = proposal["_readout"]
    readout.validate(mind.perception.codec, mind.perception.bank.vectors[: mind.perception.bank.n])
    if (
        mind.size != proposal["memory_size"]
        or mind.perception.bank.n != proposal["bank_patterns"]
        or _weights(readout) != proposal["readout_weights_sha256"]
        or readout.namespace != proposal["readout_namespace"]
    ):
        raise ValueError("transfer population or readout changed before installation")
    source, destination = proposal["source"], proposal["destination"]
    _validate_operand(mind, source, mind.size)
    _validate_operand(mind, destination, mind.size)
    handles = selected["handles"]
    reference = (
        None
        if handles is None
        else _pattern_reference(mind, proposal["bank_patterns"], handles.tolist())
    )
    operation = {
        key: deepcopy(proposal[key])
        for key in (
            "source",
            "destination",
            "memory_size",
            "bank_patterns",
            "bank_sha256",
            "readout_namespace",
            "readout_weights_sha256",
        )
    }
    operation.update(
        kind="cued_feature_transfer",
        arm=arm,
        wrong_source=deepcopy(proposal["wrong_source"]) if arm == "wrong_source" else None,
        difference=selected["difference"].clone(),
        difference_sha256=content_digest(selected["difference"]),
        handles=None if handles is None else handles.tolist(),
        selected_handles=(
            None if selected["selected_handles"] is None else selected["selected_handles"].tolist()
        ),
        pattern_source=reference,
    )
    if arm != "unchanged":
        validate_transfer_operation(mind, selected["content"], operation)
    elif (
        content_digest(mind.perception.bank.vectors[: mind.perception.bank.n])
        != proposal["bank_sha256"]
    ):
        raise ValueError("transfer acquired bank changed")
    recalled = mind._working_at(destination["episode"], 1)
    previous, held, owner = mind.working, mind.working_held, mind.perception._scene_owned_working
    try:
        mind.working = recalled
        if arm == "unchanged":
            receipt = dict(history_steps=0, history_tensor_bytes=0)
        else:
            contributor = proposal["wrong_source"] if arm == "wrong_source" else source
            receipt = _commit(
                mind,
                selected["content"],
                [destination["episode"], contributor["episode"]],
                [] if reference is None else [reference],
                operation,
                history_limit,
                max_history_bytes,
            )
    except BaseException:
        mind.workspace.restore(previous, held)
        mind.perception._scene_owned_working = owner
        raise
    return dict(status="installed", installed=True, arm=arm, **receipt)
