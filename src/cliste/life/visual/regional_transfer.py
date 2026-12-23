"""Translate retained feature groups into current constructed VSA content.

Scene selection and aligned rectangles are supplied. All overlapping destination
occurrences are edited; this does not segment objects or infer an intention.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from cliste.codecs.vision import place_codes
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.codecs.visual_operations import clone_percept, validate_percept
from cliste.codecs.difference_readout import DifferenceReadout, compatible_readout
from cliste.codecs.representation import check_resources, region_origins, valid_digest


def _coordinates(value, length, name):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != length
        or any(type(v) is not int or v < 0 or v % 8 for v in value)
    ):
        raise ValueError(name + " requires nonnegative 8-pixel-aligned integers")
    return list(value)


def region_mapping(source_shape, destination_shape, source_box, destination_origin):
    """CPU int64[N,4]: source row/slot, destination row/slot, in destination order.

    Duplicate source occurrences use the closest center, then lowest regional row.
    Destination duplicates are all retained. No feature interpolation or wrapping.
    """
    y, x, height, width = _coordinates(source_box, 4, "source box")
    dy, dx = _coordinates(destination_origin, 2, "destination origin")
    for shape in (source_shape, destination_shape):
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError("two-dimensional native geometry required")
        check_resources(*shape, 64)
    if (
        min(height, width) <= 0
        or y + height > source_shape[0]
        or x + width > source_shape[1]
        or dy + height > destination_shape[0]
        or dx + width > destination_shape[1]
    ):
        raise ValueError("transfer rectangle exceeds source or destination geometry")
    destinations = region_origins(*destination_shape) // 8
    slots = torch.arange(64)
    local = torch.stack((slots // 8, slots % 8), -1)
    global_slots = destinations[:, None] + local[None]
    top = torch.tensor([dy, dx]) // 8
    selected = (
        (global_slots >= top) & (global_slots < top + torch.tensor([height, width]) // 8)
    ).all(-1)
    rows, roles = selected.nonzero(as_tuple=True)
    source_cells = global_slots[rows, roles] + torch.tensor([y - dy, x - dx]) // 8
    source_origins = region_origins(*source_shape) // 8
    source_grid = source_origins.max(0).values // 6 + 1
    # With core=8 and stride=6, each cell has at most two occurrences per axis.
    offsets = torch.tensor([[0, 0], [0, -1], [-1, 0], [-1, -1]])
    candidates = source_cells[:, None] // 6 + offsets[None]
    relative = source_cells[:, None] - candidates * 6
    valid = ((candidates >= 0) & (candidates < source_grid)).all(-1)
    valid &= ((relative >= 0) & (relative < 8)).all(-1)
    candidate_rows = candidates[..., 0] * source_grid[1] + candidates[..., 1]
    distance = (2 * relative - 7).square().sum(-1)
    costs = distance * len(source_origins) + candidate_rows
    costs = costs.masked_fill(~valid, torch.iinfo(torch.int64).max)
    winners = costs.argmin(1)
    indices = torch.arange(len(rows))
    chosen = relative[indices, winners]
    return torch.stack(
        (candidate_rows[indices, winners], chosen[:, 0] * 8 + chosen[:, 1], rows, roles), 1
    )


def _mapping_vectors(mapping, differences, dim):
    if (
        not isinstance(mapping, torch.Tensor)
        or mapping.dtype != torch.int64
        or mapping.device.type != "cpu"
        or mapping.ndim != 2
        or mapping.shape[1] != 4
        or not len(mapping)
        or not isinstance(differences, torch.Tensor)
        or differences.dtype != torch.complex64
        or differences.device.type != "cpu"
        or differences.shape != (len(mapping), dim)
        or not torch.isfinite(differences).all()
    ):
        raise ValueError("invalid regional mapping or differences")


@torch.no_grad()
def apply_regional_differences(
    original, mapping, differences, codes, *, max_batch=4, max_vector_bytes=1 << 30
):
    """Apply simultaneous corrections, fixed slot order and one c64 cast per row.

    CPU accumulation makes saved-transition validation independent of CUDA
    reduction grouping. Batches bound [rows,64,D] workspace, never image pixels.
    """
    validate_percept(original)
    dim = original.raw.shape[1]
    _mapping_vectors(mapping, differences, dim)
    if (
        type(max_batch) is not int
        or max_batch < 1
        or type(max_vector_bytes) is not int
        or max_vector_bytes < 1
        or not isinstance(codes, torch.Tensor)
        or codes.shape != (64, dim)
        or codes.dtype != torch.complex64
        or not torch.isfinite(codes).all()
        or not ((codes.abs() - 1).abs() <= 32 * torch.finfo(torch.float32).eps).all()
        or (mapping < 0).any()
        or (mapping[:, [1, 3]] >= 64).any()
        or (mapping[:, 2] >= len(original.raw)).any()
    ):
        raise ValueError("invalid regional update bounds, codes or budget")
    keys = mapping[:, 2] * 64 + mapping[:, 3]
    if len(keys) > 1 and not (keys[1:] > keys[:-1]).all():
        raise ValueError("destination occurrences must be distinct and ordered")
    # Include retained input/output payloads as well as temporary bound terms.
    fixed = (
        2 * differences.numel() * differences.element_size()
        + codes.numel() * 16
        + 2
        * (
            original.raw.numel() * 8
            + original.dimensions.numel() * 16
            + original.overview.numel() * 16
        )
        + mapping.numel() * 8
    )
    per_row = (64 * 2 + 4) * dim * 16
    batch = min(max_batch, (max_vector_bytes - fixed) // per_row)
    if batch < 1:
        raise ValueError("regional update exceeds max_vector_bytes")
    result = clone_percept(original)
    precise_codes = codes.detach().cpu().to(torch.complex128)
    rows = mapping[:, 2].unique_consecutive()
    for start in range(0, len(rows), batch):
        selected = rows[start : start + batch]
        use = (mapping[:, 2] >= selected[0]) & (mapping[:, 2] <= selected[-1])
        current = mapping[use]
        terms = torch.zeros((len(selected), 64, dim), dtype=torch.complex128)
        local_rows = torch.searchsorted(selected, current[:, 2].contiguous())
        terms[local_rows, current[:, 3]] = differences[use].to(torch.complex128)
        delta = (terms * precise_codes[None]).sum(1)
        changed = delta.ne(0).any(1)
        result.raw[selected[changed]] = (
            original.raw[selected[changed]].to(torch.complex128) + delta[changed]
        ).to(torch.complex64)
    validate_percept(result)
    return result


def regional_transfer_metadata(proposal):
    """JSON-safe evidence, with numerical payloads fingerprinted separately."""
    result = {}
    for key, value in proposal.items():
        if key.startswith("_"):
            continue
        if isinstance(value, DensePercept):
            result[key + "_sha256"] = content_digest(value.state())
        elif isinstance(value, torch.Tensor):
            result[key + "_sha256"] = content_digest(value)
        elif key == "operation":
            result[key] = {
                k: (content_digest(v) if isinstance(v, torch.Tensor) else deepcopy(v))
                for k, v in value.items()
            }
        else:
            result[key] = deepcopy(value)
    return result


def _fingerprint(mind):
    # Hash existing tensors directly; duplicating the undo journal here would
    # consume another full history merely to authenticate its identity.
    working = mind.working
    return content_digest(
        dict(
            content=working.content.state(),
            context=working.context,
            origin=working.origin,
            episode=working.episode,
            provenance=working.provenance,
            history=list(working.history),
            held=mind.working_held,
        )
    )


@torch.no_grad()
def propose_regional_transfer(mind, source_episode, source_box, destination_origin, *, readout):
    """Propose a contiguous transfer into current work; no pixels or recall answers."""
    from cliste.life.visual.workspace import _current, _episode

    current = _current(mind)
    _episode(mind, source_episode)
    if not isinstance(readout, DifferenceReadout):
        raise ValueError("compatible DifferenceReadout required")
    source = mind.perception.history.dense_percept_at(source_episode)
    original = clone_percept(current.content)
    for content in (source, original):
        if (content.state_sha256, content.checkpoint_sha256) != mind.perception.codec.identity:
            raise ValueError("regional transfer requires the active codec namespace")
        mind.perception.require_trial_permission("candidate_exchange", content)
        mind.perception.require_trial_permission("candidate_readout", content)
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    readout.validate(mind.perception.codec, bank)
    mapping = region_mapping(
        validate_percept(source), validate_percept(original), source_box, destination_origin
    )
    dim = mind.perception.codec.dim
    budget = mind.perception.codec.model.max_vector_bytes
    fixed = (
        2 * len(mapping) * dim * 8
        + 64 * dim * 16
        + mapping.numel() * 8
        + source.raw.numel() * 8
        + 2 * original.raw.numel() * 8
        + 3 * (original.dimensions.numel() + original.overview.numel()) * 16
    )
    batch = min(mind.perception.codec.model.max_batch * 64, (budget - fixed) // (dim * 16 * 12))
    if batch < 1:
        raise ValueError("regional inference exceeds max_vector_bytes")
    codes = place_codes(mind.perception.codec.model).to(torch.complex128)
    mean = readout.correction_mean.to(mind.device)
    baseline = mean * codes.sum(0)
    differences = torch.empty((len(mapping), dim), dtype=torch.complex64)
    for start in range(0, len(mapping), batch):
        indices = mapping[start : start + batch].to(mind.device)
        source_raw = source.raw[mapping[start : start + batch, 0]].to(mind.device, torch.complex128)
        destination_raw = original.raw[mapping[start : start + batch, 2]].to(
            mind.device, torch.complex128
        )
        left = mean + (source_raw - baseline) * codes[indices[:, 1]].conj()
        right = mean + (destination_raw - baseline) * codes[indices[:, 3]].conj()
        differences[start : start + batch] = readout.model((left - right).to(torch.complex64)).cpu()
    content = apply_regional_differences(
        original,
        mapping,
        differences,
        codes.to(torch.complex64),
        max_batch=mind.perception.codec.model.max_batch,
        max_vector_bytes=budget,
    )
    operation = dict(
        kind="regional_transfer",
        source_episode=source_episode,
        source_sha256=content_digest(source.state()),
        source_box=list(source_box),
        destination_origin=list(destination_origin),
        before_sha256=content_digest(original.state()),
        mapping=mapping,
        mapping_sha256=content_digest(mapping),
        differences=differences,
        differences_sha256=content_digest(differences),
        readout_namespace=deepcopy(readout.namespace),
        readout_weights_sha256=content_digest(readout.model.state_dict()),
    )
    result = dict(
        status="ready",
        original=original,
        content=content,
        mapping=mapping,
        differences=differences,
        operation=operation,
        changed=not byte_equal(original.raw, content.raw),
        _owner=mind,
        _readout=readout,
        _working_sha256=_fingerprint(mind),
        _memory_size=mind.size,
        _bank_sha256=content_digest(bank),
    )
    result["_proof"] = content_digest(regional_transfer_metadata(result))
    return result


def validate_regional_operation(mind, content, operation):
    """Check dependencies; the saved history transition validates actual arithmetic."""
    from cliste.life.visual.workspace import _episode

    fields = {
        "kind",
        "source_episode",
        "source_sha256",
        "source_box",
        "destination_origin",
        "before_sha256",
        "mapping",
        "mapping_sha256",
        "differences",
        "differences_sha256",
        "readout_namespace",
        "readout_weights_sha256",
    }
    if (
        not isinstance(operation, dict)
        or set(operation) != fields
        or operation["kind"] != "regional_transfer"
    ):
        raise ValueError("invalid regional transfer operation fields")
    _episode(mind, operation["source_episode"])
    source = mind.perception.history.dense_percept_at(operation["source_episode"])
    mapping, differences = operation["mapping"], operation["differences"]
    _mapping_vectors(mapping, differences, mind.perception.codec.dim)
    expected_mapping = region_mapping(
        validate_percept(source),
        validate_percept(content),
        operation["source_box"],
        operation["destination_origin"],
    )
    if (
        operation["source_sha256"] != content_digest(source.state())
        or not valid_digest(operation["before_sha256"])
        or operation["mapping_sha256"] != content_digest(mapping)
        or operation["differences_sha256"] != content_digest(differences)
        or not valid_digest(operation["readout_weights_sha256"])
        or not byte_equal(mapping, expected_mapping)
        or (source.state_sha256, source.checkpoint_sha256) != mind.perception.codec.identity
        or (content.state_sha256, content.checkpoint_sha256) != mind.perception.codec.identity
    ):
        raise ValueError("regional transfer source, geometry or numerical receipt changed")
    meta = operation["readout_namespace"]
    if not compatible_readout(
        meta, mind.perception.codec, mind.perception.bank.vectors[: mind.perception.bank.n]
    ):
        raise ValueError("regional readout dependencies changed")
    mind.perception.require_trial_permission("candidate_exchange", content)
    mind.perception.require_trial_permission("candidate_readout", content)


def validate_regional_transition(mind, before, after):
    operation = after.provenance["operation"]
    if content_digest(before.content.state()) != operation["before_sha256"]:
        raise ValueError("regional transfer does not follow its actual preceding content")
    expected = apply_regional_differences(
        before.content,
        operation["mapping"],
        operation["differences"],
        place_codes(mind.perception.codec.model),
        max_batch=mind.perception.codec.model.max_batch,
        max_vector_bytes=mind.perception.codec.model.max_vector_bytes,
    )
    if content_digest(expected.state()) != content_digest(after.content.state()):
        raise ValueError("regional transfer content differs from its recorded update")


@torch.no_grad()
def install_regional_transfer(mind, proposal, *, history_limit=16, max_history_bytes=512 * 1024**2):
    """Install only while the full prior working state and inference inputs match."""
    from cliste.life.visual.workspace import _commit, _current, _patterns, _sources

    current = _current(mind)
    if not isinstance(proposal, dict) or proposal.get("_owner") is not mind:
        raise ValueError("regional proposal belongs to another mind")
    if proposal.get("_proof") != content_digest(regional_transfer_metadata(proposal)):
        raise ValueError("regional proposal changed after inference")
    readout = proposal["_readout"]
    readout.validate(mind.perception.codec, mind.perception.bank.vectors[: mind.perception.bank.n])
    if (
        _fingerprint(mind) != proposal["_working_sha256"]
        or mind.size != proposal["_memory_size"]
        or content_digest(mind.perception.bank.vectors[: mind.perception.bank.n])
        != proposal["_bank_sha256"]
        or content_digest(readout.model.state_dict())
        != proposal["operation"]["readout_weights_sha256"]
        or readout.namespace != proposal["operation"]["readout_namespace"]
    ):
        raise ValueError("regional proposal working state, memory, bank or readout changed")
    operation = proposal["operation"]
    validate_regional_operation(mind, proposal["content"], operation)
    expected = apply_regional_differences(
        current.content,
        operation["mapping"],
        operation["differences"],
        place_codes(mind.perception.codec.model),
        max_batch=mind.perception.codec.model.max_batch,
        max_vector_bytes=mind.perception.codec.model.max_vector_bytes,
    )
    if content_digest(expected.state()) != content_digest(proposal["content"].state()):
        raise ValueError("regional proposal content differs from update")
    previous, held, owner = mind.working, mind.working_held, mind.perception._scene_owned_working
    try:
        receipt = _commit(
            mind,
            proposal["content"],
            _sources(current) + [operation["source_episode"]],
            _patterns(current),
            operation,
            history_limit,
            max_history_bytes,
        )
    except BaseException:
        mind.workspace.restore(previous, held)
        mind.perception._scene_owned_working = owner
        raise
    # Numerical payloads remain in working state; the CLI receipt stays JSON-safe.
    receipt["operation"] = regional_transfer_metadata(proposal)["operation"]
    return dict(status="installed", installed=True, changed=proposal["changed"], **receipt)
