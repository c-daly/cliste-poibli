"""Bounded observed VSA evidence, separate from revisable recalled working content.

Coordinates and attention are supplied. No pixels or inferred scene content enter
the evidence state. Fields are accumulated only when their physical windows do not
overlap; rejected additions never replace an older observation.
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch

from cliste.life.visual import scene
from cliste.core.tensors import content_digest
from cliste.codecs.representation import check_resources, extract_regions
from cliste.life.visual.recall_cache import MemoryView
from cliste.life.visual.workspace import working_state


def namespace(mind):
    """Stable across restart; changes when the actual acquisition producer changes."""
    return dict(
        identity=list(mind.perception.acquisition_codec.identity),
        trial=None if mind.perception._codec_trial is None else mind.perception._codec_trial.digest,
        active=mind.perception.active_acquisition,
        dim=mind.perception.codec.dim,
    )


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def begin(mind, *, max_fields=8):
    with mind._writer_lock:
        mind._ready()
        if mind.perception._scene_recall is not None:
            raise ValueError("scene recall context already active; end it before beginning another")
        if type(max_fields) is not int or not 1 <= max_fields <= 8:
            raise ValueError("scene evidence capacity must be an integer from one through eight")
        mind.perception._scene_recall = dict(
            namespace=namespace(mind),
            max_fields=max_fields,
            input_shape=None,
            fields=[],
            vectors=torch.empty((0, mind.perception.codec.dim), dtype=torch.complex64),
            hypothesis=dict(status="pending", candidate=None, episode=None),
            observations=0,
        )
        mind.perception._scene_owned_working = None
        return dict(status="begun", max_fields=max_fields, total_field_count=0)


def end(mind):
    with mind._writer_lock:
        count = (
            0
            if mind.perception._scene_recall is None
            else len(mind.perception._scene_recall["fields"])
        )
        mind.perception._scene_recall = None
        mind.perception._scene_owned_working = None
        return dict(status="ended", dropped_field_count=count, working_action="preserved")


def owned(mind):
    return mind.working is not None and mind.working is mind.perception._scene_owned_working


def state(mind):
    if mind.perception._scene_recall is None:
        return None
    result = deepcopy(mind.perception._scene_recall)
    result["owns_working"] = owned(mind) and not mind.working_held
    result["owned_working_digest"] = (
        content_digest(working_state(mind.working)) if result["owns_working"] else None
    )
    validate(mind, result)
    return result


def validate(mind, value):
    keys = {
        "namespace",
        "max_fields",
        "input_shape",
        "fields",
        "vectors",
        "hypothesis",
        "observations",
        "owns_working",
        "owned_working_digest",
    }
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("invalid scene evidence fields")
    if value["namespace"] != namespace(mind):
        raise ValueError("scene evidence acquisition namespace differs from current codec")
    capacity, fields, vectors, shape = (
        value["max_fields"],
        value["fields"],
        value["vectors"],
        value["input_shape"],
    )
    if (
        type(capacity) is not int
        or not 1 <= capacity <= 8
        or not isinstance(fields, list)
        or len(fields) > capacity
        or not isinstance(vectors, torch.Tensor)
        or vectors.device.type != "cpu"
        or vectors.dtype != torch.complex64
        or vectors.shape != (len(fields), mind.perception.codec.dim)
        or not torch.isfinite(vectors).all()
        or (len(vectors) and (vectors.norm(dim=1) == 0).any())
        or type(value["observations"]) is not int
        or value["observations"] < 0
        or type(value["owns_working"]) is not bool
    ):
        raise ValueError("invalid scene evidence tensors or capacity")
    if shape is None:
        if fields or value["observations"]:
            raise ValueError("scene evidence requires its canvas")
    elif (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[0] != 3
        or any(type(v) is not int or v < 1 for v in shape)
    ):
        raise ValueError("invalid scene canvas")
    else:
        check_resources(
            *shape[1:],
            mind.perception.codec.dim,
            max_pixels=mind.perception.codec.model.max_pixels,
            max_vector_bytes=mind.perception.codec.model.max_vector_bytes,
        )
    for index, field in enumerate(fields):
        if not isinstance(field, dict) or set(field) != {
            "origin",
            "window",
            "support",
            "visible_variance",
        }:
            raise ValueError("invalid scene field metadata")
        origin, window = field["origin"], field["window"]
        if (
            not isinstance(origin, list)
            or len(origin) != 2
            or any(type(v) is not int or v < 0 or v % 48 for v in origin)
        ):
            raise ValueError("invalid scene field origin")
        y, x = origin
        if (
            shape is None
            or y >= shape[1]
            or x >= shape[2]
            or window
            != [max(0, y - 8), max(0, x - 8), min(shape[1], y + 72), min(shape[2], x + 72)]
        ):
            raise ValueError("invalid scene field window")
        if (
            type(field["support"]) is not int
            or not scene.MIN_SUPPORT <= field["support"] <= 64
            or type(field["visible_variance"]) not in (float, int)
            or not math.isfinite(field["visible_variance"])
            or not 0 <= field["visible_variance"] <= 1
        ):
            raise ValueError("invalid scene field support")
        if any(overlaps(window, previous["window"]) for previous in fields[:index]):
            raise ValueError("overlapping scene evidence")
    hypothesis = value["hypothesis"]
    if (
        not isinstance(hypothesis, dict)
        or set(hypothesis) != {"status", "candidate", "episode"}
        or hypothesis["status"]
        not in (
            "pending",
            "insufficient",
            "empty",
            "no_alignment",
            "below_threshold",
            "inconsistent",
            "ambiguous",
            "accepted",
        )
    ):
        raise ValueError("invalid scene hypothesis")
    for key in ("candidate", "episode"):
        if hypothesis[key] is not None and (
            type(hypothesis[key]) is not int
            or not 0 <= hypothesis[key] < mind.size
            or not mind.perception.history.read_view().is_visual(hypothesis[key])
        ):
            raise ValueError("invalid scene hypothesis episode")
    if (hypothesis["status"] == "accepted") != (hypothesis["episode"] is not None) or (
        hypothesis["episode"] is not None and hypothesis["episode"] != hypothesis["candidate"]
    ):
        raise ValueError("scene hypothesis acceptance differs from episode")
    if value["owns_working"]:
        if (
            mind.working is None
            or mind.working_held
            or hypothesis["status"] != "accepted"
            or mind.working.episode != hypothesis["episode"]
            or mind.working_origin != "recalled"
            or value["owned_working_digest"] != content_digest(working_state(mind.working))
        ):
            raise ValueError("scene ownership differs from exact working state")
    elif value["owned_working_digest"] is not None:
        raise ValueError("unowned scene cannot carry a working digest")


def restore(mind, value):
    validate(mind, value)
    value = deepcopy(value)
    owns = value.pop("owns_working")
    value.pop("owned_working_digest")
    mind.perception._scene_recall = value
    mind.perception._scene_owned_working = mind.working if owns else None


def _score(mind, vectors, fields, view):
    result = dict(scene._decision([]), alignments=[], independent=[])
    if not len(vectors):
        return dict(result, status="insufficient")
    if not view.records:
        return dict(result, status="empty")
    device_vectors = vectors.to(mind.device)
    norms = device_vectors.norm(dim=1).clamp_min(1e-20)
    origins = torch.tensor([field["origin"] for field in fields], dtype=torch.int64)
    decision, single_scores, single_regions = scene._score_fields(
        mind, device_vectors, norms, origins, view
    )
    result.update(decision)
    for index, field in enumerate(fields):
        raw = mind.perception._ranked_result(
            [row[index] for row in single_scores],
            [row[index] for row in single_regions],
            view=view,
        )
        info = dict(
            cleanup="none",
            visible_features=field["support"],
            cleanup_matches=0,
            bank_patterns=mind.perception.bank.n,
        )
        result["independent"].append(
            dict(field_index=index, **mind.perception._query_result(dict(raw, **info), "baseline"))
        )
    return result


@torch.no_grad()
def observe(mind, pixels, visibility, *, max_fields=4):
    scene._inputs(pixels, visibility, max_fields, minimum=1)
    with mind._writer_lock:
        mind._ready()
        scene_owner = mind.perception._scene_recall
        if scene_owner is None:
            raise ValueError("begin a scene recall context before observing")
        old = state(mind)
        view = MemoryView.capture(mind)
    check_resources(
        *pixels.shape[1:],
        mind.perception.codec.dim,
        max_pixels=mind.perception.codec.model.max_pixels,
        max_vector_bytes=mind.perception.codec.model.max_vector_bytes,
    )
    shape = list(pixels.shape)
    if old["input_shape"] is not None and shape != old["input_shape"]:
        raise ValueError("successive scene observations require the same native canvas")
    selection = scene.select_fields(
        pixels,
        visibility,
        max_fields=max_fields,
        max_batch=mind.perception.acquisition_codec.model.max_batch,
        allow_single=True,
    )
    fields, additions, ignored = deepcopy(old["fields"]), [], []
    for selected in selection["fields"]:
        reason = None
        if any(overlaps(selected["window"], field["window"]) for field in fields):
            reason = "overlap"
        elif len(fields) >= old["max_fields"]:
            reason = "capacity"
        if reason is not None:
            ignored.append(dict(selected, reason=reason))
        else:
            fields.append(deepcopy(selected))
            additions.append(selected)
    vectors = old["vectors"]
    if additions:
        origins = torch.tensor([field["origin"] for field in additions], dtype=torch.int64)
        observed = pixels.masked_fill(~visibility.bool(), 128)
        local = extract_regions(observed, origins)[0]
        masks = extract_regions(visibility.to(torch.uint8), origins)[0].bool()
        encoded = [
            mind.perception._encode_query(field, mask, "none", None)[0]
            for field, mask in zip(local, masks, strict=True)
        ]
        if any(
            vector is None or not torch.isfinite(vector).all() or vector.norm() == 0
            for vector in encoded
        ):
            raise ValueError("scene acquisition produced invalid evidence")
        vectors = torch.cat((vectors, torch.stack(encoded).detach().cpu()), 0)
    result = _score(mind, vectors, fields, view)
    hypothesis = {key: result[key] for key in ("status", "candidate", "episode")}
    updated = {key: deepcopy(old[key]) for key in ("namespace", "max_fields")}
    updated.update(
        input_shape=shape,
        fields=fields,
        vectors=vectors,
        hypothesis=hypothesis,
        observations=old["observations"] + 1,
    )
    with mind._writer_lock:
        mind._ready()
        if not view.current(mind) or mind.perception._scene_recall is not scene_owner:
            mind.perception.clear_recall_cache()
            raise ValueError(
                "retained memory or query namespace changed during accumulated scene search"
            )
        action = "preserved"
        if result["status"] == "accepted" and not mind.working_held:
            mind.working = mind._working_at(
                result["episode"], 1, content=view.history.dense_percept_at(result["episode"])
            )
            mind.perception._scene_owned_working = mind.working
            action = "installed"
        elif result["status"] != "accepted" and owned(mind) and not mind.working_held:
            mind.working = None
            mind.perception._scene_owned_working = None
            action = "retracted"
        elif not owned(mind) or mind.working_held:
            mind.perception._scene_owned_working = None
        mind.perception._scene_recall = updated
        mind.perception._last_query_vector = None
    return dict(
        result,
        method="accumulated-observed-fields-shared-48-pixel-translation",
        thresholds=dict(
            mean=scene.MEAN_THRESHOLD,
            every_field=scene.FIELD_THRESHOLD,
            margin=scene.MARGIN_THRESHOLD,
            max_field_regret=scene.MAX_FIELD_REGRET,
        ),
        previous_status=old["hypothesis"]["status"],
        previous_episode=old["hypothesis"]["episode"],
        hypothesis_changed=hypothesis != old["hypothesis"],
        input_shape=shape,
        fields=deepcopy(fields),
        total_field_count=len(fields),
        added_field_count=len(additions),
        evidence_changed=bool(additions),
        reevaluated=True,
        observations=updated["observations"],
        selection=selection,
        ignored_fields=ignored,
        ignored_overlap_count=sum(row["reason"] == "overlap" for row in ignored),
        ignored_capacity_count=sum(row["reason"] == "capacity" for row in ignored),
        working_action=action,
        working_held=mind.working_held,
        owns_working=owned(mind),
    )
