"""Encode and restore a native learner's state independently of the filesystem."""

from dataclasses import asdict

import torch

from cliste.core.context import Context
from cliste.core.host import copy_state, to_host
from cliste.core.origin import origin_label
from cliste.core.packing import restore_packed_regions, share_packed_regions
from cliste.core.tensors import byte_equal
from cliste.native.mind import (
    KIND,
    NativeMind,
    NativeSpec,
    UnsupportedNativeMindSchema,
    _integer,
    _tensor,
)
from cliste.native.versions import CodecTrial, UnsupportedCodecTrial, _identity


def export(mind: NativeMind, *, copy: bool):
    if type(copy) is not bool:
        raise ValueError("state copy must be boolean")
    mind._ready()
    working = mind.working
    constructed = working is not None and (working.provenance is not None or bool(working.history))
    if constructed or mind._codec_trial is not None:
        from cliste.native.workspace import working_state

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
    result = dict(
        schema=4 if mind._codec_trial is not None else (3 if constructed else 2),
        kind=KIND,
        identity=mind.identity,
        spec=asdict(mind.spec),
        memory=mind.memory._state(),
        contexts=mind.contexts,
        current_context=mind.context.state()["vector"],
        bank=dict(vectors=mind.bank.vectors[: mind.bank.n], slots=mind.bank.slots[: mind.bank.n]),
        working=saved_working,
        working_held=mind.working_held,
    )
    if mind._codec_trial is not None:
        mind._codec_trial.validate_bank(
            mind.bank.vectors[: mind.bank.n], mind.bank.slots[: mind.bank.n]
        )
        result["codec_trial"] = dict(
            manifest=mind.codec_trial_manifest, active=mind._active_acquisition
        )
    if mind._scene_recall is not None:
        result["base_schema"] = result["schema"]
        result["schema"] = 5
        result["scene_recall"] = mind.scene_recall_state()
    if not copy:
        result["bank"] = {key: to_host(value) for key, value in result["bank"].items()}
    if mind.recurrence is not None:
        # Default export copies the complete raw tree once. A recurrence
        # snapshot here would duplicate its potentially large banks twice.
        recurrence = mind.recurrence._state() if copy else mind.recurrence.state(copy=False)
        result = dict(schema=6, kind=KIND, base=result, recurrence=recurrence)
    if mind.audio is not None:
        result = dict(schema=7, kind=KIND, base=result, audio=mind.audio.state())
    if mind.lidar is not None:
        result = dict(schema=8, kind=KIND, base=result, lidar=mind.lidar.state())
    if len(mind.actions) or mind.outcomes or mind.sound_occurrences:
        result = dict(
            schema=1,
            mind=result,
            records=mind.actions,
            outcomes=mind.outcomes,
            audio_rows=mind.sound_occurrences,
        )
    # Tuple sharing affects the published file checksum.
    return copy_state(result, reuse_tuples=False) if copy else result


def _with_episodes(state, records):
    """Preserve the existing native wrapper schemas around the episode list."""
    if "memory" not in state:
        return dict(state, base=_with_episodes(state["base"], records))
    return dict(state, memory=dict(state["memory"], episodes=records))


def share_snapshot_regions(state):
    """Index the native eight-bit coordinates. Each occurrence keeps its own scale and context."""
    if "mind" in state:
        return dict(state, mind=share_snapshot_regions(state["mind"]))
    memory = components(state)[0]["memory"]
    records = memory["episodes"]
    if memory["bits"] != 8 or not records:
        return state
    shared = share_packed_regions(records)
    if shared is None:
        return state
    bank, indexed = shared
    return dict(
        schema=9,
        kind=state["kind"],
        base=_with_episodes(state, indexed),
        packed_regions=bank,
    )


def restore_snapshot_regions(state):
    if isinstance(state, dict) and "mind" in state:
        inner = state["mind"]
        if isinstance(inner, dict) and inner.get("schema") == 9:
            return dict(state, mind=_restore_regions(inner))
    return _restore_regions(state)


def _restore_regions(state):
    if not isinstance(state, dict) or state.get("schema") != 9:
        return state

    if (
        set(state) != {"schema", "kind", "base", "packed_regions"}
        or type(state["schema"]) is not int
        or state["kind"] != KIND
        or not isinstance(state["base"], dict)
        or state["base"].get("schema") not in (1, 2, 3, 4, 5, 6, 7, 8)
        or state["base"].get("kind") != KIND
    ):
        raise ValueError("invalid native shared-region snapshot")
    base = components(state["base"])[0]
    if base["memory"]["bits"] != 8:
        raise ValueError("invalid packed region bank")
    records = restore_packed_regions(
        base["memory"]["episodes"], state["packed_regions"], base["spec"]["dim"]
    )
    return _with_episodes(state["base"], records)


def components(state):
    """Check component order once for both home validation and in-memory restore."""
    if not isinstance(state, dict) or type(state.get("schema")) is not int:
        raise ValueError("invalid native life schema")
    parts = {}
    if state["schema"] == 1 and "mind" in state:
        if state.keys() != {"schema", "mind", "records", "outcomes", "audio_rows"}:
            raise ValueError("invalid sensorimotor snapshot")
        parts["links"] = state
        state = state["mind"]
        if not isinstance(state, dict) or state.get("kind") != KIND:
            raise ValueError("invalid sensorimotor base")
    if type(state.get("schema")) is not int:
        raise ValueError("invalid native life schema")
    if state["schema"] not in range(1, 9):
        raise UnsupportedNativeMindSchema(f"unsupported native mind schema {state['schema']}")
    for schema, name, allowed in (
        (8, "lidar", (1, 2, 3, 5, 6, 7)),
        (7, "audio", (1, 2, 3, 5, 6)),
        (6, "recurrence", (1, 2, 3, 5)),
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


def restore(codec, state, *, candidate_codec=None) -> NativeMind:
    """Rebuild one learner and validate each component against its encounters."""
    codec.ready()
    base, parts = components(restore_snapshot_regions(state))
    mind = _restore_base(codec, base, candidate_codec)
    if "recurrence" in parts:
        from cliste.native.recurrence import NativeRecurrence

        if mind._codec_trial is not None:
            raise ValueError("recurrence requires single codec namespace")
        mind.recurrence = NativeRecurrence.from_state(
            codec,
            mind.spec.max_patterns,
            parts["recurrence"],
            episode_count=mind.size,
            local_count=mind.bank.n,
        )
    if "audio" in parts:
        from cliste.native.audio import AudioMemory

        mind.audio = AudioMemory.from_state(parts["audio"], mind.device)
    if "lidar" in parts:
        from cliste.native.lidar import LidarMemory

        mind.lidar = LidarMemory.from_state(parts["lidar"], mind)
    if "links" in parts:
        _restore_links(mind, parts["links"])
    return mind


def _restore_base(codec, state, candidate_codec):
    if state["schema"] == 5:
        from cliste.native import revisable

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
        "contexts",
        "current_context",
        "bank",
        "working",
    }
    if state["schema"] >= 2:
        expected.add("working_held")
    if state["schema"] == 4:
        expected.add("codec_trial")
    if (
        state.keys() != expected
        or state["kind"] != KIND
        or not isinstance(state["identity"], (list, tuple))
        or tuple(state["identity"]) != tuple(codec.identity)
    ):
        raise ValueError("invalid native life schema or codec identity")
    held = False if state["schema"] == 1 else state["working_held"]
    if type(held) is not bool or (held and state["working"] is None):
        raise ValueError("invalid native working hold")
    spec = NativeSpec.from_dict(state["spec"])
    if spec.dim != codec.dim:
        raise ValueError("native specification dimension differs from codec")
    mind = NativeMind(
        codec, spec.seed, spec.max_patterns, spec.score_threshold, spec.margin_threshold
    )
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
        mind._install_codec_trial(
            CodecTrial(codec, candidate_codec, trial["manifest"]), trial["active"]
        )
    elif candidate_codec is not None:
        raise ValueError("single-version state does not register a candidate codec")
    memory = state["memory"]
    expected_memory = mind.memory._state()
    if (
        not isinstance(memory, dict)
        or memory.keys() != expected_memory.keys()
        or type(memory["schema"]) is not int
        or memory["schema"] != (2 if state["schema"] == 4 else 1)
        or memory["kind"] != expected_memory["kind"]
        or not isinstance(memory["identity"], (list, tuple))
        or tuple(memory["identity"]) != mind.identity
        or type(memory["bits"]) is not int
        or memory["bits"] != 8
        or not isinstance(memory["episodes"], list)
    ):
        raise ValueError("invalid native dense8 memory")
    if state["schema"] == 4 and (
        not isinstance(memory["allowed_identities"], (list, tuple))
        or tuple(_identity(pair) for pair in memory["allowed_identities"])
        != mind.memory.allowed_identities
    ):
        raise UnsupportedCodecTrial("native memory producer registry differs from trial")
    _tensor(memory["vectors"], (0, codec.dim), torch.complex64, "unexpected memory predictor")
    _tensor(memory["slots"], (0,), torch.int64, "unexpected memory slots")
    for record in memory["episodes"]:
        try:
            mind.memory.validate_record(record)
        except (TypeError, KeyError, AttributeError, IndexError) as error:
            raise ValueError("invalid native memory record") from error
    count = len(memory["episodes"])
    contexts = _tensor(
        state["contexts"], (count, spec.time_dim), torch.complex64, "encounter contexts"
    )
    current = _tensor(
        state["current_context"], (spec.time_dim,), torch.complex128, "current context"
    )
    for values in (contexts, current):
        if not torch.allclose(values.abs(), torch.ones_like(values.real), atol=1e-5, rtol=0):
            raise ValueError("temporal vectors must be unit phasors")
    bank = state["bank"]
    if not isinstance(bank, dict) or bank.keys() != {"vectors", "slots"}:
        raise ValueError("invalid acquired bank fields")
    if not isinstance(bank["vectors"], torch.Tensor) or bank["vectors"].ndim != 2:
        raise ValueError("invalid acquired bank vectors")
    n = len(bank["vectors"])
    if n > spec.max_patterns:
        raise ValueError("acquired bank exceeds capacity")
    vectors = _tensor(bank["vectors"], (n, spec.dim), torch.complex64, "acquired bank vectors")
    slots = _tensor(bank["slots"], (n,), torch.int64, "acquired bank slots")
    if (
        (slots < 0).any()
        or (slots >= 64).any()
        or not torch.allclose(vectors.abs(), torch.ones_like(vectors.real), atol=1e-5, rtol=0)
    ):
        raise ValueError("invalid acquired feature phasors or slots")
    mind.memory.episodes = copy_state(memory["episodes"])
    mind.contexts = to_host(contexts)
    mind.context = Context(spec, mind.device, vector=current)
    mind.bank.n = n
    mind.bank.vectors[:n].copy_(vectors.to(mind.device))
    mind.bank.slots[:n].copy_(slots.to(mind.device))
    if mind._codec_trial is not None:
        mind._codec_trial.validate_bank(mind.bank.vectors[:n], mind.bank.slots[:n])
        mind._frozen_bank_signature = mind._bank_signature()
    working = state["working"]
    if state["schema"] in (3, 4):
        from cliste.native.workspace import load_working

        mind.working = load_working(mind, working)
        mind.working_held = held
        return mind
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
        context = _tensor(working["context"], (spec.time_dim,), torch.complex64, "working context")
        origin = _tensor(working["origin"], (spec.origin_dim,), torch.complex64, "working origin")
        label = origin_label(origin, mind.origin_codes)
        expected_working = mind._working(
            mind.memory, mind.contexts, index, 0 if label == "observed" else 1
        )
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
        mind.working = expected_working
    mind.working_held = held
    return mind


def _restore_links(mind: NativeMind, state: dict) -> None:
    """Validate the supplied movement rows and explicit links to observed encounters."""
    records, outcomes, sounds = state["records"], state["outcomes"], state["audio_rows"]
    if not isinstance(records, torch.Tensor) or records.ndim != 2:
        raise ValueError("invalid motor records")
    _tensor(records, (len(records), mind.spec.time_dim), torch.complex64, "motor records")
    if not isinstance(outcomes, dict) or not isinstance(sounds, dict):
        raise ValueError("invalid encounter links")
    for episode in (*outcomes, *sounds):
        if type(episode) is not int or not 0 <= episode < mind.size:
            raise ValueError("expected an observed episode")
    for bound in outcomes.values():
        _tensor(bound, (mind.spec.time_dim,), torch.complex64, "remembered displacement")
    for rows in sounds.values():
        if (
            mind.audio is None
            or not isinstance(rows, list)
            or not all(type(i) is int and 0 <= i < len(mind.audio.rows) for i in rows)
        ):
            raise ValueError("invalid sound occurrence")
    mind.actions = to_host(records)
    mind.outcomes = copy_state(outcomes)
    mind.sound_occurrences = copy_state(sounds)
