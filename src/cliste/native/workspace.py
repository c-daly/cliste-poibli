"""Constructed native working content with explicit sources and recorded undo.

The sole owner remains NativeMind. These functions install actual VSA content;
they never admit observations or use original image pixels. The episode/context
of constructed work is an explicit temporal anchor, not a claim of observation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from typing import Any

import torch

from cliste.core.origin import origin_label
from cliste.codecs.vision import place_codes
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest, tensor_bytes
from cliste.native.operations import blend, clone_percept, exchange, validate_percept
from cliste.native.readout import compatible_readout

DEFAULT_HISTORY_LIMIT = 16
DEFAULT_HISTORY_BYTES = 512 * 1024**2
SNAPSHOT_KEYS = {"content", "context", "origin", "episode", "provenance"}


def constructed_origin(spec: Any) -> torch.Tensor:
    """A third native-only origin, leaving historical two-code generation intact."""
    generator = torch.Generator().manual_seed(spec.seed * 1_000_003 + 29)
    phases = (
        torch.rand(3, spec.origin_dim, generator=generator, dtype=torch.float32)[2] * (2 * math.pi)
        - math.pi
    )
    return torch.polar(torch.ones_like(phases), phases)


def working_origin(mind: Any) -> str | None:
    working = mind.working
    if working is None:
        return None
    if working.provenance is not None:
        if not byte_equal(working.origin, constructed_origin(mind.spec)):
            raise ValueError("constructed provenance requires its declared origin vector")
        return "constructed"
    return origin_label(working.origin, mind.origin_codes)


def _sources(working: Any) -> list[int]:
    return [working.episode] if working.provenance is None else list(working.provenance["sources"])


def _patterns(working: Any) -> list[dict]:
    return [] if working.provenance is None else deepcopy(working.provenance["patterns"])


def _snapshot(working: Any) -> dict:
    return dict(
        content=clone_percept(working.content).state(),
        context=working.context.detach().cpu().clone(),
        origin=working.origin.detach().cpu().clone(),
        episode=working.episode,
        provenance=deepcopy(working.provenance),
    )


def working_state(working: Any) -> dict | None:
    if working is None:
        return None
    return dict(**_snapshot(working), history=deepcopy(list(working.history)))


def _episode(mind: Any, value: Any) -> int:
    if type(value) is not int or not 0 <= value < mind.size:
        raise ValueError("working source episode is outside retained memory")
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
        prefix_sha256=content_digest(mind.bank.vectors[:count]),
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
            or not 0 < count <= mind.bank.n
            or not isinstance(handles, list)
            or not handles
            or any(type(h) is not int or not 0 <= h < count for h in handles)
            or handles != sorted(set(handles))
            or item["prefix_sha256"] != content_digest(mind.bank.vectors[:count])
        ):
            raise ValueError("constructed work references a changed pattern-bank prefix")


def _restore_snapshot(mind: Any, value: Any):
    from cliste.native.mind import NativeWorking

    if not isinstance(value, dict) or set(value) != SNAPSHOT_KEYS:
        raise ValueError("invalid constructed working snapshot fields")
    index = _episode(mind, value["episode"])
    try:
        content = DensePercept(**value["content"])
    except (TypeError, KeyError) as error:
        raise ValueError("invalid working percept fields") from error
    validate_percept(content)
    if content.raw.shape[1] != mind.codec.dim:
        raise ValueError("working content has a different vector dimension")
    mind.codec_for_content(content)
    _vector(value["context"], mind.spec.time_dim, "context")
    _vector(value["origin"], mind.spec.origin_dim, "origin")
    if not byte_equal(value["context"], mind.contexts[index]):
        raise ValueError("working context differs from its declared temporal anchor")
    provenance = value["provenance"]
    if provenance is None:
        label = origin_label(value["origin"], mind.origin_codes)
        expected = mind._working(mind.memory, mind.contexts, index, 0 if label == "observed" else 1)
        if content_digest(content.state()) != content_digest(expected.content.state()):
            raise ValueError("unconstructed working content differs from its retained episode")
    else:
        if (
            not isinstance(provenance, dict)
            or set(provenance) != {"kind", "sources", "patterns", "context_anchor", "operation"}
            or provenance["kind"] != "constructed"
            or provenance["context_anchor"] != index
            or not byte_equal(value["origin"], constructed_origin(mind.spec))
        ):
            raise ValueError("invalid constructed provenance or origin")
        sources = provenance["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError("constructed content requires its source episodes")
        for source in sources:
            _episode(mind, source)
        if sources != sorted(set(sources)):
            raise ValueError("constructed sources must be distinct and ordered")
        _validate_patterns(mind, provenance["patterns"])
        _validate_operation(mind, content, provenance["operation"])
    return NativeWorking(
        clone_percept(content),
        value["context"].clone(),
        value["origin"].clone(),
        index,
        provenance=deepcopy(provenance),
    )


def _validate_operation(mind: Any, content: DensePercept, operation: Any) -> None:
    if not isinstance(operation, dict):
        raise ValueError("invalid constructed operation")
    if operation.get("kind") == "regional_transfer":
        from cliste.native.regional_transfer import validate_regional_operation

        validate_regional_operation(mind, content, operation)
        return
    if operation.get("kind") == "cued_feature_transfer":
        from cliste.native.transfer import validate_transfer_operation

        validate_transfer_operation(mind, content, operation)
        return
    if operation.get("kind") == "cued_feature_exchange":
        from cliste.native.cued_edit import validate_cued_operation

        validate_cued_operation(mind, content, operation)
        return
    if operation.get("kind") == "blend":
        if set(operation) != {"kind", "episode", "weight"}:
            raise ValueError("invalid blend operation fields")
        _episode(mind, operation["episode"])
        weight = operation["weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("invalid recorded blend weight")
        target = mind._working(mind.memory, mind.contexts, operation["episode"], 1)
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
    for values, maximum in ((slots, 64), (handles, mind.bank.n)):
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
        mind.require_trial_permission("candidate_exchange", content)
        return
    mind.require_trial_permission("candidate_exchange", content)
    mind.require_trial_permission("candidate_readout", content)
    producer = [content.state_sha256, content.checkpoint_sha256]
    if producer != list(mind.codec.identity) and operation.get("readout_producer") != producer:
        raise ValueError("candidate readout requires its actual content producer")
    if "readout_producer" in operation and operation["readout_producer"] != producer:
        raise ValueError("recorded readout producer differs from working content")
    meta = operation["readout"]
    if not compatible_readout(meta, mind.codec, mind.bank.vectors[: mind.bank.n]):
        raise ValueError("recorded readout dependencies changed")


def _validate_transition(mind: Any, before: Any, after: Any) -> None:
    """Check contributor semantics as well as the byte-level history chain."""
    if (
        after.provenance is None
        or before.episode != after.episode
        or not byte_equal(before.context, after.context)
        or not byte_equal(before.content.dimensions, after.content.dimensions)
        or (before.content.state_sha256, before.content.checkpoint_sha256)
        != (after.content.state_sha256, after.content.checkpoint_sha256)
    ):
        raise ValueError("working operation changed its temporal anchor, geometry or producer")
    operation = after.provenance["operation"]
    sources, patterns = _sources(before), _patterns(before)
    if operation["kind"] == "blend":
        weight = operation["weight"]
        sources = (sources if weight < 1 else []) + ([operation["episode"]] if weight > 0 else [])
        patterns = patterns if weight < 1 else []
    elif operation["kind"] == "regional_transfer":
        from cliste.native.regional_transfer import validate_regional_transition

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
    history = value["history"]
    if not isinstance(history, list) or (bool(history) != (current.provenance is not None)):
        raise ValueError("constructed content and saved undo history disagree")
    previous_after = None
    previous_before = None
    for index, item in enumerate(history):
        if not isinstance(item, dict) or set(item) != {"before", "after_sha256"}:
            raise ValueError("invalid saved working history")
        before = _restore_snapshot(mind, item["before"])
        if index == 0 and before.provenance is not None:
            raise ValueError("working history must begin at observed or recalled content")
        if previous_after is not None and content_digest(item["before"]) != previous_after:
            raise ValueError("saved working history does not form a continuous chain")
        if previous_before is not None:
            _validate_transition(mind, previous_before, before)
        previous_before = before
        previous_after = item["after_sha256"]
    if history and content_digest(_snapshot(current)) != previous_after:
        raise ValueError("saved working content differs from its recorded history")
    if previous_before is not None:
        _validate_transition(mind, previous_before, current)
    return replace(current, history=tuple(deepcopy(history)))


def _current(mind: Any):
    mind._ready()
    if mind.working is None:
        raise ValueError("an operation requires current working content")
    return mind.working


def _commit(mind, content, sources, patterns, operation, history_limit, max_history_bytes):
    current = _current(mind)
    for value, name in ((history_limit, "history limit"), (max_history_bytes, "history byte cap")):
        if type(value) is not int or value < 1:
            raise ValueError(name + " must be a positive integer")
    if len(current.history) >= history_limit:
        raise ValueError("working history limit reached; undo or choose an explicit larger limit")
    updated = replace(
        current,
        content=clone_percept(content),
        origin=constructed_origin(mind.spec),
        provenance=dict(
            kind="constructed",
            sources=sorted(set(sources)),
            patterns=deepcopy(patterns),
            context_anchor=current.episode,
            operation=deepcopy(operation),
        ),
    )
    history = (
        *current.history,
        dict(before=_snapshot(current), after_sha256=content_digest(_snapshot(updated))),
    )
    cost = tensor_bytes(history)
    if cost > max_history_bytes:
        raise ValueError("saved working history exceeds the declared byte cap")
    mind.working = replace(updated, history=history)
    mind.hold()
    return dict(
        operation=deepcopy(operation),
        sources=_sources(updated),
        history_steps=len(history),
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
    mind.require_trial_permission("candidate_exchange", current.content)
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
    device, bank = mind.codec.device, mind.bank.vectors[: mind.bank.n]
    row = current.content.raw[region : region + 1].to(device)
    codes = place_codes(mind.codec.model)
    if readout is not None:
        mind.require_trial_permission("candidate_readout", current.content)
        proposal = readout.propose(row, slots[None], mind.codec, bank, bank)
        handles = proposal["handles"][0].cpu()
        changed = proposal["exchange"][0].cpu()
    else:
        handles = torch.as_tensor(handles)
        if (
            handles.dtype != torch.int64
            or handles.shape != (2,)
            or (handles < 0).any()
            or (handles >= mind.bank.n).any()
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
        if producer != list(mind.codec.identity):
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
    recalled = mind._working(mind.memory, mind.contexts, episode, 1)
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
    current = _current(mind)
    if not current.history:
        raise ValueError("no recorded working operation to undo")
    restored = _restore_snapshot(mind, current.history[-1]["before"])
    mind.working = replace(restored, history=current.history[:-1])
    mind.hold()
    return dict(
        undone=True,
        history_steps=len(mind.working.history),
        history_tensor_bytes=tensor_bytes(mind.working.history),
    )
