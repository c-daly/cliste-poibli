"""Visual construction and provenance on the common working-state lifecycle.

Construction operates on retained VSA content. The episode and context of
constructed work identify its temporal anchor.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from typing import Any

import torch

from cliste.core.origin import constructed_origin as constructed_origin
from cliste.core.working import (
    WorkingState,
    snapshot_working,
    validate_history,
    working_state as export_working_state,
)
from cliste.codecs.vision import place_codes
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest, tensor_bytes
from cliste.codecs.visual_operations import blend, clone_percept, exchange, validate_percept
from cliste.codecs.difference_readout import compatible_readout

DEFAULT_HISTORY_LIMIT = 16
DEFAULT_HISTORY_BYTES = 512 * 1024**2
SNAPSHOT_KEYS = {"content", "context", "origin", "episode", "provenance"}


def working_origin(mind: Any) -> str | None:
    working = mind.working
    if working is None:
        return None
    return working.origin_label(mind.origin_codes, spec=mind.perception.spec)


def _sources(working: Any) -> list[int]:
    return [working.episode] if working.provenance is None else list(working.provenance["sources"])


def _patterns(working: Any) -> list[dict]:
    return [] if working.provenance is None else deepcopy(working.provenance["patterns"])


def _snapshot(working: Any) -> dict:
    return snapshot_working(working, lambda content: clone_percept(content).state())


def working_state(working: Any) -> dict | None:
    return export_working_state(working, _snapshot)


def _episode(mind: Any, value: Any) -> int:
    if type(value) is not int or not 0 <= value < mind.size:
        raise ValueError("working source episode is outside retained memory")
    if not mind.perception.history.read_view().is_visual(value):
        raise ValueError("working source episode is not a visual percept")
    return value


def _vector(value, length, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != (length,)
        or value.dtype != torch.complex64
        or value.device.type != "cpu"
        or not torch.isfinite(value).all()
    ):
        raise ValueError("invalid working " + name)


def _pattern_reference(mind: Any, count: int, handles: list[int]) -> dict:
    return dict(
        count=count,
        prefix_sha256=content_digest(mind.perception.bank.vectors[:count]),
        handles=sorted(set(handles)),
    )


def _validate_patterns(mind: Any, patterns: Any) -> None:
    if not isinstance(patterns, list):
        raise ValueError("constructed pattern sources must be a list")
    for item in patterns:
        if not isinstance(item, dict) or set(item) != {"count", "prefix_sha256", "handles"}:
            raise ValueError("invalid constructed pattern source")
        count, handles = item["count"], item["handles"]
        if (
            type(count) is not int
            or not 0 < count <= mind.perception.bank.n
            or not isinstance(handles, list)
            or not handles
            or any(type(h) is not int or not 0 <= h < count for h in handles)
            or handles != sorted(set(handles))
            or item["prefix_sha256"] != content_digest(mind.perception.bank.vectors[:count])
        ):
            raise ValueError("constructed work references a changed pattern-bank prefix")


def _restore_snapshot(mind: Any, value: Any):
    if not isinstance(value, dict) or set(value) != SNAPSHOT_KEYS:
        raise ValueError("invalid constructed working snapshot fields")
    index = _episode(mind, value["episode"])
    try:
        content = DensePercept(**value["content"])
    except (TypeError, KeyError) as error:
        raise ValueError("invalid working percept fields") from error
    validate_percept(content)
    if content.raw.shape[1] != mind.perception.codec.dim:
        raise ValueError("working content has a different vector dimension")
    mind.perception.codec_for_content(content)
    _vector(value["context"], mind.perception.spec.time_dim, "context")
    _vector(value["origin"], mind.perception.spec.origin_dim, "origin")
    if not byte_equal(value["context"], mind.time_at(index)):
        raise ValueError("working context differs from its declared temporal anchor")
    provenance = value["provenance"]
    candidate = WorkingState(
        content, value["context"], value["origin"], index, provenance=provenance
    )
    label = candidate.origin_label(mind.origin_codes, spec=mind.perception.spec)
    if provenance is None:
        expected = mind._working_at(index, 0 if label == "observed" else 1)
        if content_digest(content.state()) != content_digest(expected.content.state()):
            raise ValueError("unconstructed working content differs from its retained episode")
    else:
        if (
            not isinstance(provenance, dict)
            or set(provenance) != {"kind", "sources", "patterns", "context_anchor", "operation"}
            or provenance["kind"] != "constructed"
            or provenance["context_anchor"] != index
        ):
            raise ValueError("invalid constructed provenance")
        sources = provenance["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError("constructed content requires its source episodes")
        for source in sources:
            _episode(mind, source)
        if sources != sorted(set(sources)):
            raise ValueError("constructed sources must be distinct and ordered")
        _validate_patterns(mind, provenance["patterns"])
        _validate_operation(mind, content, provenance["operation"])
    return replace(
        candidate,
        content=clone_percept(content),
        context=value["context"].clone(),
        origin=value["origin"].clone(),
        provenance=deepcopy(provenance),
    )


def _validate_operation(mind: Any, content: DensePercept, operation: Any) -> None:
    if not isinstance(operation, dict):
        raise ValueError("invalid constructed operation")
    if operation.get("kind") == "regional_transfer":
        from cliste.life.visual.regional_transfer import validate_regional_operation

        validate_regional_operation(mind, content, operation)
        return
    if operation.get("kind") == "cued_feature_transfer":
        from cliste.life.visual.transfer import validate_transfer_operation

        validate_transfer_operation(mind, content, operation)
        return
    if operation.get("kind") == "cued_feature_exchange":
        from cliste.life.visual.cued_edit import validate_cued_operation

        validate_cued_operation(mind, content, operation)
        return
    if operation.get("kind") == "blend":
        if set(operation) != {"kind", "episode", "weight"}:
            raise ValueError("invalid blend operation fields")
        _episode(mind, operation["episode"])
        weight = operation["weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("invalid recorded blend weight")
        target = mind._working_at(operation["episode"], 1)
        if not byte_equal(content.dimensions, target.content.dimensions):
            raise ValueError("recorded blend has incompatible source geometry")
        if (content.state_sha256, content.checkpoint_sha256) != (
            target.content.state_sha256,
            target.content.checkpoint_sha256,
        ):
            raise ValueError("recorded blend has incompatible source codec identities")
        return
    required = {"kind", "region", "slots", "handles", "pattern_source"}
    if operation.get("kind") != "feature_exchange" or set(operation) not in (
        required,
        required | {"readout"},
        required | {"readout", "readout_producer"},
    ):
        raise ValueError("unsupported constructed operation")
    region, slots, handles = operation["region"], operation["slots"], operation["handles"]
    if type(region) is not int or not 0 <= region < len(content.raw):
        raise ValueError("invalid recorded exchange region")
    for values, maximum in ((slots, 64), (handles, mind.perception.bank.n)):
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(type(v) is not int or not 0 <= v < maximum for v in values)
        ):
            raise ValueError("invalid recorded exchange positions or handles")
    if slots[0] == slots[1]:
        raise ValueError("recorded exchange positions must differ")
    reference = operation["pattern_source"]
    _validate_patterns(mind, [reference])
    if reference != _pattern_reference(mind, max(handles) + 1, handles):
        raise ValueError("recorded exchange handles disagree with their pattern source")
    if "readout" not in operation:
        mind.perception.require_trial_permission("candidate_exchange", content)
        return
    mind.perception.require_trial_permission("candidate_exchange", content)
    mind.perception.require_trial_permission("candidate_readout", content)
    producer = [content.state_sha256, content.checkpoint_sha256]
    if (
        producer != list(mind.perception.codec.identity)
        and operation.get("readout_producer") != producer
    ):
        raise ValueError("candidate readout requires its actual content producer")
    if "readout_producer" in operation and operation["readout_producer"] != producer:
        raise ValueError("recorded readout producer differs from working content")
    meta = operation["readout"]
    if not compatible_readout(
        meta, mind.perception.codec, mind.perception.bank.vectors[: mind.perception.bank.n]
    ):
        raise ValueError("recorded readout dependencies changed")


def _validate_transition(mind: Any, before: Any, after: Any) -> None:
    """Check contributor semantics as well as the byte-level history chain."""
    if not byte_equal(before.content.dimensions, after.content.dimensions) or (
        before.content.state_sha256,
        before.content.checkpoint_sha256,
    ) != (after.content.state_sha256, after.content.checkpoint_sha256):
        raise ValueError("working operation changed its geometry or producer")
    operation = after.provenance["operation"]
    sources, patterns = _sources(before), _patterns(before)
    if operation["kind"] == "blend":
        weight = operation["weight"]
        sources = (sources if weight < 1 else []) + ([operation["episode"]] if weight > 0 else [])
        patterns = patterns if weight < 1 else []
    elif operation["kind"] == "regional_transfer":
        from cliste.life.visual.regional_transfer import validate_regional_transition

        validate_regional_transition(mind, before, after)
        sources.append(operation["source_episode"])
    elif operation["kind"] == "cued_feature_transfer":
        destination = operation["destination"]
        if (
            before.provenance is not None
            or before.episode != destination["episode"]
            or content_digest(before.content.state()) != destination["original_sha256"]
        ):
            raise ValueError("transfer must start from its selected retained destination")
        contributor = (
            operation["wrong_source"] if operation["arm"] == "wrong_source" else operation["source"]
        )
        sources.append(contributor["episode"])
        reference = operation["pattern_source"]
        if reference is not None and reference not in patterns:
            patterns.append(reference)
    elif operation["kind"] == "cued_feature_exchange":
        if (
            before.provenance is not None
            or before.episode != operation["episode"]
            or content_digest(before.content.state()) != operation["original_sha256"]
        ):
            raise ValueError("cued exchange must start from its selected retained episode")
        sources.append(operation["source_episode"])
        reference = operation["pattern_source"]
        if reference is not None and reference not in patterns:
            patterns.append(reference)
    else:
        reference = operation["pattern_source"]
        if reference not in patterns:
            patterns.append(reference)
        region = operation["region"]
        if (
            not byte_equal(before.content.overview, after.content.overview)
            or not byte_equal(before.content.raw[:region], after.content.raw[:region])
            or not byte_equal(before.content.raw[region + 1 :], after.content.raw[region + 1 :])
        ):
            raise ValueError("recorded exchange changed content outside its declared region")
    if (
        after.provenance["sources"] != sorted(set(sources))
        or after.provenance["patterns"] != patterns
    ):
        raise ValueError("constructed operation lost or invented contributor provenance")


def load_working(mind: Any, value: Any):
    """Validate schema-3 work without rewriting acquisition identities."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != SNAPSHOT_KEYS | {"history"}:
        raise ValueError("invalid native working state")
    current = _restore_snapshot(mind, {k: v for k, v in value.items() if k != "history"})
    return validate_history(
        current,
        value["history"],
        _snapshot,
        lambda saved: _restore_snapshot(mind, saved),
        lambda before, after: _validate_transition(mind, before, after),
    )


def _current(mind: Any):
    mind._ready()
    current = mind.workspace.require()
    if not isinstance(current.content, DensePercept):
        raise ValueError("current working content is not a visual percept")
    return current


def _commit(mind, content, sources, patterns, operation, history_limit, max_history_bytes):
    current = _current(mind)
    updated = replace(
        current,
        content=clone_percept(content),
        origin=constructed_origin(mind.perception.spec),
        provenance=dict(
            kind="constructed",
            sources=sorted(set(sources)),
            patterns=deepcopy(patterns),
            context_anchor=current.episode,
            operation=deepcopy(operation),
        ),
    )
    cost = mind.workspace.commit(
        updated, _snapshot, history_limit=history_limit, max_history_bytes=max_history_bytes
    )
    mind.perception._scene_owned_working = None
    return dict(
        operation=deepcopy(operation),
        sources=_sources(updated),
        history_steps=len(mind.workspace.require().history),
        history_tensor_bytes=cost,
    )


@torch.no_grad()
def exchange_features(
    mind,
    region,
    slots,
    *,
    handles=None,
    readout=None,
    history_limit=DEFAULT_HISTORY_LIMIT,
    max_history_bytes=DEFAULT_HISTORY_BYTES,
):
    """Exchange supplied feature positions using explicit or learned-selected patterns."""
    current = _current(mind)
    mind.perception.require_trial_permission("candidate_exchange", current.content)
    if type(region) is not int or not 0 <= region < len(current.content.raw):
        raise ValueError("working region outside current content")
    slots = torch.as_tensor(slots)
    if (
        slots.dtype != torch.int64
        or slots.shape != (2,)
        or (slots < 0).any()
        or (slots >= 64).any()
        or slots[0] == slots[1]
    ):
        raise ValueError("two distinct integer feature positions in 0..63 required")
    if (handles is None) == (readout is None):
        raise ValueError("provide acquired pattern handles or one compatible readout")
    device, bank = (
        mind.perception.codec.device,
        mind.perception.bank.vectors[: mind.perception.bank.n],
    )
    row = current.content.raw[region : region + 1].to(device)
    codes = place_codes(mind.perception.codec.model)
    if readout is not None:
        mind.perception.require_trial_permission("candidate_readout", current.content)
        proposal = readout.propose(row, slots[None], mind.perception.codec, bank, bank)
        handles = proposal["handles"][0].cpu()
        changed = proposal["exchange"][0].cpu()
    else:
        handles = torch.as_tensor(handles)
        if (
            handles.dtype != torch.int64
            or handles.shape != (2,)
            or (handles < 0).any()
            or (handles >= mind.perception.bank.n).any()
        ):
            raise ValueError("two existing acquired pattern handles required")
        changed = exchange(row, bank[handles.to(device)][None], codes[slots.to(device)][None])[
            0
        ].cpu()
    content = clone_percept(current.content)
    content.raw[region] = changed
    reference = _pattern_reference(mind, int(handles.max()) + 1, handles.tolist())
    patterns = _patterns(current)
    if reference not in patterns:
        patterns.append(reference)
    operation = dict(
        kind="feature_exchange",
        region=region,
        slots=slots.tolist(),
        handles=handles.tolist(),
        pattern_source=reference,
    )
    if readout is not None:
        operation["readout"] = deepcopy(readout.namespace)
        producer = [current.content.state_sha256, current.content.checkpoint_sha256]
        if producer != list(mind.perception.codec.identity):
            operation["readout_producer"] = producer
    return _commit(
        mind, content, _sources(current), patterns, operation, history_limit, max_history_bytes
    )


@torch.no_grad()
def blend_working(
    mind,
    episode,
    weight,
    *,
    history_limit=DEFAULT_HISTORY_LIMIT,
    max_history_bytes=DEFAULT_HISTORY_BYTES,
):
    """Blend working VSA with a retained episode; this is an overlay operation."""
    current = _current(mind)
    episode = _episode(mind, episode)
    recalled = mind._working_at(episode, 1)
    content = blend(current.content, recalled.content, weight)
    sources = (_sources(current) if weight < 1 else []) + ([episode] if weight > 0 else [])
    patterns = _patterns(current) if weight < 1 else []
    return _commit(
        mind,
        content,
        sources,
        patterns,
        dict(kind="blend", episode=episode, weight=float(weight)),
        history_limit,
        max_history_bytes,
    )


def undo_working(mind):
    """Restore an actual saved before-vector, not an inferred inverse transform."""
    _current(mind)
    restored = mind.workspace.undo(lambda saved: _restore_snapshot(mind, saved))
    mind.perception._scene_owned_working = None
    return dict(
        undone=True,
        history_steps=len(restored.history),
        history_tensor_bytes=tensor_bytes(restored.history),
    )
