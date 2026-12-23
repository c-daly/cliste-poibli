"""Encode and validate the visual components of a core Mind checkpoint."""

from dataclasses import asdict
from typing import Any

import torch

from cliste.core.host import copy_state
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from cliste.core.origin import origin_label
from cliste.core.tensors import byte_equal
from cliste.life.visual.perception import (
    KIND,
    NativeSpec,
    VisualPerception,
    UnsupportedVisualSnapshotSchema,
    _configure_visual_mind,
    _integer,
    _tensor,
)
from cliste.codecs.codec_versions import CodecTrial, UnsupportedCodecTrial, _identity


COMMON_MEMORY_KIND = "cliste-native-common-memory"
COMMON_MEMORY_SCHEMA = 3
CORE_WORKING_KIND = "cliste-core-working"


def _common_memory(memory):
    return isinstance(memory, dict) and memory.get("kind") == COMMON_MEMORY_KIND


def _visual(mind: Mind) -> VisualPerception:
    visual = mind.perception
    if not isinstance(visual, VisualPerception) or visual.mind is not mind:
        raise ValueError("visual checkpoints require configured visual perception")
    return visual


def export(mind: Mind, *, history: dict, copy: bool) -> dict:
    if type(copy) is not bool:
        raise ValueError("state copy must be boolean")
    visual = _visual(mind)
    visual.history.validate_checkpoint(history)
    working = mind.working
    constructed = working is not None and (working.provenance is not None or bool(working.history))
    saved_working: dict[str, Any] | None
    if working is not None and isinstance(working.content, torch.Tensor):
        saved_working = dict(kind=CORE_WORKING_KIND, state=mind.working_state())
    elif constructed or visual._codec_trial is not None:
        from cliste.life.visual.workspace import working_state

        saved_working = None if working is None else working_state(working)
    else:
        saved_working = (
            None
            if working is None
            else dict(
                content=working.content.state(),
                context=working.context,
                origin=working.origin,
                episode=working.episode,
            )
        )
    memory = dict(
        schema=COMMON_MEMORY_SCHEMA,
        kind=COMMON_MEMORY_KIND,
        identity=visual.identity,
        bits=8,
        allowed_identities=visual.history.allowed_identities,
    )
    result: dict[str, Any] = dict(
        schema=4 if visual._codec_trial is not None else (3 if constructed else 2),
        kind=KIND,
        identity=visual.identity,
        spec=asdict(visual.spec),
        memory=memory,
    )
    result.update(
        bank=visual.bank.state(copy=not copy),
        working=saved_working,
        working_held=mind.working_held,
    )
    if visual._codec_trial is not None:
        visual._codec_trial.validate_bank(
            visual.bank.vectors[: visual.bank.n], visual.bank.slots[: visual.bank.n]
        )
        result["codec_trial"] = dict(
            manifest=visual.codec_trial_manifest, active=visual._active_acquisition
        )
    if visual._scene_recall is not None:
        result["base_schema"] = result["schema"]
        result["schema"] = 5
        result["scene_recall"] = visual.scene_recall_state()
    if visual.recurrence is not None:
        if visual.recurrence.history is not mind.memory:
            raise ValueError("recurrence belongs to a different learner history")
        visual.recurrence.validate_checkpoint(history)
        # Default export copies the complete raw tree once. A recurrence
        # snapshot here would duplicate its potentially large banks twice.
        recurrence = visual.recurrence._state() if copy else visual.recurrence.state(copy=False)
        result = dict(schema=6, kind=KIND, base=result, recurrence=recurrence)
    if visual.audio is not None:
        if visual.audio.history is not mind.memory:
            raise ValueError("audio view belongs to a different learner history")
        result = dict(schema=7, kind=KIND, base=result, audio=visual.audio.state(history=history))
    if visual.lidar is not None:
        if visual.lidar.history is not mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        lidar = visual.lidar.state(history=history)
        result = dict(schema=8, kind=KIND, base=result, lidar=lidar)
    # Mind already captured the owned common Memory; attach it after copying
    # the visual components to avoid duplicating the retained history.
    exported = copy_state(result, reuse_tuples=False) if copy else result
    components(exported)[0]["memory"]["history"] = history
    return exported


def components(state):
    """Check component order once for both home validation and in-memory restore."""
    if not isinstance(state, dict) or type(state.get("schema")) is not int:
        raise ValueError("invalid native life schema")
    parts = {}
    if "mind" in state:
        raise UnsupportedVisualSnapshotSchema("unsupported separate motor snapshot")
    if type(state.get("schema")) is not int:
        raise ValueError("invalid native life schema")
    if state["schema"] not in range(2, 9):
        raise UnsupportedVisualSnapshotSchema(
            f"unsupported visual snapshot schema {state['schema']}"
        )
    for schema, name, allowed in (
        (8, "lidar", (2, 3, 5, 6, 7)),
        (7, "audio", (2, 3, 5, 6)),
        (6, "recurrence", (2, 3, 5)),
    ):
        if state.get("schema") != schema:
            continue
        if (
            state.keys() != {"schema", "kind", "base", name}
            or type(state["schema"]) is not int
            or state["kind"] != KIND
            or not isinstance(state["base"], dict)
            or state["base"].get("schema") not in allowed
        ):
            raise ValueError(f"invalid native {name} base schema")
        parts[name] = state[name]
        state = state["base"]
    if type(state.get("schema")) is not int:
        raise ValueError("invalid native life schema")
    return state, parts


def encounter_count(base) -> int:
    """Read the native episode count from a captured base snapshot payload."""
    memory = base["memory"]
    if _common_memory(memory):
        history = memory.get("history")
        inner = history.get("state") if isinstance(history, dict) else None
        times = inner.get("times") if isinstance(inner, dict) else None
        if not isinstance(times, torch.Tensor) or times.ndim != 2:
            raise ValueError("invalid native common history count")
        return len(times)
    raise ValueError("invalid native common memory episode count")


def visual_encounter_count(base) -> int:
    """Count the visual claims in the captured, validated common-memory snapshot."""
    from cliste.life.visual.history import checkpoint_visual_claims

    encounter_count(base)
    return sum(1 for _ in checkpoint_visual_claims(base["memory"]["history"]))


def restore(codec, state, *, candidate_codec=None) -> Mind:
    """Rebuild one learner and validate each component against its encounters."""
    codec.ready()
    base, parts = components(state)
    mind = _restore_base(codec, base, candidate_codec)
    visual = _visual(mind)
    if "recurrence" in parts:
        from cliste.life.visual.recurrence import NativeRecurrence

        if visual._codec_trial is not None:
            raise ValueError("recurrence requires single codec namespace")
        recurrence = NativeRecurrence._from_state(
            codec,
            visual.spec.max_patterns,
            parts["recurrence"],
            history=mind.memory,
            episode_count=mind.size,
            local_count=visual.bank.n,
        )
        history = base["memory"]["history"]
        visual.history.validate_checkpoint(history)
        recurrence.validate_checkpoint(history)
        visual.recurrence = recurrence
    if "audio" in parts:
        from cliste.life.acoustic_memory import AudioMemory

        visual.audio = AudioMemory.from_state(parts["audio"], mind)
    if "lidar" in parts:
        from cliste.life.lidar_memory import LidarMemory

        visual.lidar = LidarMemory.from_state(parts["lidar"], mind)
    return mind


def _restore_common_memory(codec, memory, spec, allowed_identities, *, trial):
    from cliste.life.visual.history import native_history_settings

    if (
        not _common_memory(memory)
        or memory.keys() != {"schema", "kind", "identity", "bits", "allowed_identities", "history"}
        or type(memory["schema"]) is not int
        or memory["schema"] != COMMON_MEMORY_SCHEMA
        or not isinstance(memory["identity"], (list, tuple))
        or tuple(memory["identity"]) != tuple(codec.identity)
        or type(memory["bits"]) is not int
        or memory["bits"] != 8
    ):
        raise ValueError("invalid native common memory")
    registry = memory["allowed_identities"]
    try:
        declared = (
            tuple(_identity(pair) for pair in registry)
            if isinstance(registry, (list, tuple))
            else ()
        )
    except UnsupportedCodecTrial as error:
        if trial:
            raise
        raise ValueError("invalid native common memory producer registry") from error
    if declared != allowed_identities:
        if trial:
            raise UnsupportedCodecTrial("native memory producer registry differs from trial")
        raise ValueError("native common memory producer registry mismatch")
    history = Memory.from_state(memory["history"], device=codec.device)
    if history.context.givens != native_history_settings(spec):
        raise ValueError("native common history temporal settings differ from specification")
    return history


def _restore_base(codec, state, candidate_codec):
    if state["schema"] == 5:
        from cliste.life.visual import revisable

        if (
            type(state.get("base_schema")) is not int
            or state["base_schema"] not in (2, 3, 4)
            or "scene_recall" not in state
        ):
            raise ValueError("invalid revisable scene schema")
        base = {
            key: value for key, value in state.items() if key not in ("base_schema", "scene_recall")
        }
        base["schema"] = state["base_schema"]
        mind = _restore_base(codec, base, candidate_codec)
        revisable.restore(mind, state["scene_recall"])
        return mind
    expected = {
        "schema",
        "kind",
        "identity",
        "spec",
        "memory",
        "bank",
        "working",
        "working_held",
    }
    if state["schema"] not in (2, 3, 4):
        raise ValueError("native common memory requires versioned working control")
    if state["schema"] == 4:
        expected.add("codec_trial")
    if (
        state.keys() != expected
        or state["kind"] != KIND
        or not isinstance(state["identity"], (list, tuple))
        or tuple(state["identity"]) != tuple(codec.identity)
    ):
        raise ValueError("invalid native life schema or codec identity")
    held = state["working_held"]
    if type(held) is not bool or (held and state["working"] is None):
        raise ValueError("invalid native working hold")
    spec = NativeSpec.from_dict(state["spec"])
    if spec.dim != codec.dim:
        raise ValueError("native specification dimension differs from codec")
    registered_trial = None
    if state["schema"] == 4:
        trial = state["codec_trial"]
        if (
            candidate_codec is None
            or not isinstance(trial, dict)
            or set(trial) != {"manifest", "active"}
        ):
            raise UnsupportedCodecTrial(
                "mixed native state requires its registered candidate codec"
            )
        registered_trial = CodecTrial(codec, candidate_codec, trial["manifest"])
        registered_trial.codec(trial["active"])
    elif candidate_codec is not None:
        raise ValueError("single-version state does not register a candidate codec")
    allowed = (tuple(codec.identity),) if registered_trial is None else registered_trial.identities
    memory = _restore_common_memory(
        codec, state["memory"], spec, allowed, trial=registered_trial is not None
    )
    count = len(memory)
    contexts = memory.times.cpu()
    current = memory.context.state()["vector"]
    contexts = _tensor(contexts, (count, spec.time_dim), torch.complex64, "encounter contexts")
    current = _tensor(current, (spec.time_dim,), torch.complex128, "current context")
    for values in (contexts, current):
        if not torch.allclose(values.abs(), torch.ones_like(values.real), atol=1e-5, rtol=0):
            raise ValueError("temporal vectors must be unit phasors")
    try:
        mind = _configure_visual_mind(codec, spec, memory, allowed_identities=allowed)
    except (TypeError, KeyError, AttributeError, IndexError) as error:
        raise ValueError("invalid native common memory record") from error
    visual = _visual(mind)
    if registered_trial is not None:
        visual._install_codec_trial(registered_trial, state["codec_trial"]["active"])
    try:
        visual.bank.restore(
            state["bank"],
            role_count=64,
            unit_phasors=True,
        )
    except ValueError as error:
        raise ValueError("invalid acquired bank") from error
    if visual._codec_trial is not None:
        visual._codec_trial.validate_bank(
            visual.bank.vectors[: visual.bank.n], visual.bank.slots[: visual.bank.n]
        )
        visual._frozen_bank_signature = visual._bank_signature()
    working = state["working"]
    if isinstance(working, dict) and working.get("kind") == CORE_WORKING_KIND:
        core_working = working.get("state")
        if (
            set(working) != {"kind", "state"}
            or not isinstance(core_working, dict)
            or core_working.get("held") is not held
            or core_working.get("working") is None
        ):
            raise ValueError("invalid native core working selection")
        mind.restore_working(core_working)
        return mind
    if state["schema"] in (3, 4):
        from cliste.life.visual.workspace import load_working

        mind.workspace.restore(load_working(mind, working), held)
        return mind
    expected_working = None
    if working is not None:
        if not isinstance(working, dict) or working.keys() != {
            "content",
            "context",
            "origin",
            "episode",
        }:
            raise ValueError("invalid native working fields")
        index = _integer(working["episode"], "working episode")
        if index >= count:
            raise ValueError("working episode outside native memory")
        if not visual.history.read_view().is_visual(index):
            raise ValueError("native working selection has no retained visual encounter")
        context = _tensor(working["context"], (spec.time_dim,), torch.complex64, "working context")
        origin = _tensor(working["origin"], (spec.origin_dim,), torch.complex64, "working origin")
        label = origin_label(origin, mind.origin_codes)
        expected_working = mind._working_at(index, 0 if label == "observed" else 1)
        content = working["content"]
        if (
            not isinstance(content, dict)
            or content.keys() != expected_working.content.state().keys()
        ):
            raise ValueError("invalid native working percept")
        for key, value in expected_working.content.state().items():
            actual = content[key]
            if isinstance(value, torch.Tensor):
                same = isinstance(actual, torch.Tensor) and byte_equal(actual, value)
            else:
                same = type(actual) is type(value) and actual == value
            if not same:
                raise ValueError("working content differs from retained episode")
        if not byte_equal(context, expected_working.context):
            raise ValueError("working context differs from retained encounter")
    mind.workspace.restore(expected_working, held)
    return mind
