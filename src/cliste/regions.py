"""Ordered sensor detail for a sequence of ordinary episodes.

An encoder supplies an overview and local vectors in the same VSA space.
Sensor names, source stamps and layout stay on the occurrence. Storage shares
only byte-identical packed coordinates, across all parts of all episodes.
"""

from collections.abc import Iterable
import math
from pathlib import Path

import torch

from cliste.core.host import copy_state, to_host
from cliste.core.packing import dequantize, quantize, restore_packed_regions, share_packed_regions
from cliste.core.similarity import cos
from cliste.core.snapshot_io import atomic_save
from cliste.core.tensors import content_digest, tensor_bytes

_BITS = 8
_BATCH = 256


def part(overview: torch.Tensor, vectors: torch.Tensor, *, stamps: Iterable[int], layout=None):
    """Pack local vectors once, retaining the full-precision overview and source times."""
    packed, scales = quantize(vectors, _BITS)
    row = dict(
        overview=to_host(overview), stamps=list(stamps), layout=layout, packed=packed, scales=scales
    )
    _check_part(row, vectors.shape[1])
    return row


def vectors(row: dict, selection: slice = slice(None)) -> torch.Tensor:
    """Read ordered local vectors at their own occurrence scales."""
    return dequantize(row["packed"][selection], row["scales"][selection], _BITS)


def _check_part(row, dim):
    overview = row.get("overview")
    if (
        not isinstance(overview, torch.Tensor)
        or overview.device.type != "cpu"
        or overview.dtype != torch.complex64
        or overview.shape != (dim,)
        or not torch.isfinite(overview).all()
    ):
        raise ValueError("invalid sensor overview")
    stamps = row.get("stamps")
    if not isinstance(stamps, list) or not stamps or any(type(t) is not int for t in stamps):
        raise ValueError("invalid sensor timestamps")
    packed = row.get("packed")
    if (
        not isinstance(packed, torch.Tensor)
        or packed.device.type != "cpu"
        or packed.ndim != 2
        or not len(packed)
        or packed.dtype != torch.int8
        or packed.shape[1] != 2 * dim
    ):
        raise ValueError("invalid sensor region width or encoding")
    scales = row.get("scales")
    if not isinstance(scales, torch.Tensor) or scales.shape != (len(packed),):
        raise ValueError("invalid sensor scales")


def records(episodes):
    """Visit parts in occurrence order. A non-sensory moment has no regional detail."""
    for event in episodes:
        if event is not None:
            yield from event["parts"].values()


def _with_records(events, rows):
    ordered = iter(rows)
    return [
        None if e is None else dict(e, parts={name: next(ordered) for name in e["parts"]})
        for e in events
    ]


def _check_payload(value, *, key=False):
    """Metadata must be independently copyable and readable by the safe checkpoint loader."""
    if isinstance(value, torch.Tensor):
        # Tensor values have an owned, dense byte representation. Tensor keys
        # would retain mutable identity, even inside an otherwise immutable tuple.
        if key or value.layout != torch.strided or value.is_quantized or value.is_nested:
            raise ValueError("sensor metadata tensors must be dense values")
        return
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is dict:
        for name, item in value.items():
            _check_payload(name, key=True)
            _check_payload(item)
        try:
            sorted(value)  # The checkpoint digest uses this ordering.
        except TypeError as exc:
            raise ValueError("sensor metadata keys must have a stable sort order") from exc
    elif type(value) in (list, tuple, torch.Size):
        for item in value:
            _check_payload(item, key=key)
    else:
        raise ValueError("sensor metadata requires plain containers, finite scalars or tensors")


def _check_events(events, last=None):
    for event in events:
        if event is None:
            continue
        if (
            not isinstance(event, dict)
            or type(event.get("end")) is not int
            or not isinstance(event.get("parts"), dict)
            or not event["parts"]
            or (last is not None and event["end"] <= last)
        ):
            raise ValueError("empty or unordered sensor episode")
        for name, row in event["parts"].items():
            if not isinstance(name, str) or not name or not isinstance(row, dict):
                raise ValueError("invalid sensor part")
        _check_payload(event)
        last = event["end"]


def _check_rows(events, dim):
    for row in records(events):
        if dim is None:
            overview = row.get("overview")
            if not isinstance(overview, torch.Tensor) or overview.ndim != 1:
                raise ValueError("invalid sensor overview")
            dim = len(overview)
        _check_part(row, dim)
        # Keep the native quantizer's validation, including reserved codes and zero scales.
        for start in range(0, len(row["packed"]), _BATCH):
            vectors(row, slice(start, start + _BATCH))


def validate(episodes, *, dim: int | None = None, after: int | None = None) -> None:
    """Check the common space and temporal order before writing any of the observations."""
    events = list(episodes)
    _check_events(events, after)
    _check_rows(events, dim)


def snapshot(episodes, *, dim: int | None = None, share: bool = True) -> dict:
    """Build the same self-contained block for an episode snapshot or an offline recording."""
    events = list(episodes)
    validate(events, dim=dim)
    # Keep the original field and tensor serialization order. Only the retained
    # occurrence data needs copying once the optional index has been built.
    state = dict(schema=1, episodes=events, digest=content_digest(events))
    shared = share_packed_regions(records(events)) if share else None
    if shared is not None:
        state["packed_regions"], rows = shared
        events = _with_records(events, rows)
    state["episodes"] = copy_state(events)
    return state


def restore(state: dict, dim: int) -> list:
    """Restore dense parts without mutating a checkpoint or following external references."""
    if (
        not isinstance(state, dict)
        or type(state.get("schema")) is not int
        or state["schema"] != 1
        or state.keys() - {"schema", "episodes", "digest", "packed_regions"}
        or not isinstance(state.get("episodes"), list)
    ):
        raise ValueError("unknown sensor replay schema")
    events = state["episodes"]
    _check_events(events)
    if "packed_regions" in state:
        # Copy the small handles and metadata before expanding owned coordinates.
        events = copy_state(events)
        rows = restore_packed_regions(records(events), state["packed_regions"], dim)
        events = _with_records(events, rows)
    if content_digest(events) != state.get("digest"):
        raise ValueError("sensor occurrence content changed")
    _check_rows(events, dim)
    return events if "packed_regions" in state else copy_state(events)


def save(episodes, path: Path | str, *, share: bool = True) -> dict:
    """Publish one new offline recording. Dense storage is available as a matched control."""
    state = snapshot(episodes, share=share)
    atomic_save(path, state, replace=False)
    bank = state.get("packed_regions")
    return dict(
        file_bytes=Path(path).stat().st_size,
        tensor_bytes=tensor_bytes(state),
        indexed=bank is not None,
        unique_rows=len(bank) if bank is not None else None,
    )


def load(path: Path | str, dim: int) -> list:
    return restore(torch.load(path, map_location="cpu", weights_only=True), dim)


def search(episodes, cues: torch.Tensor):
    """Maximum regional cosine per episode with the originating sensor and local position."""
    if cues.ndim != 2 or cues.dtype != torch.complex64 or not torch.isfinite(cues).all():
        raise ValueError("expected finite complex64 regional cues [N, D]")
    cues = cues.detach().cpu()
    results = []
    for episode in episodes:
        best = torch.full((len(cues),), -torch.inf)
        source: list[tuple[str, int] | None] = [None] * len(cues)
        parts = {} if episode is None else episode["parts"]
        for name, row in parts.items():
            for start in range(0, len(row["packed"]), _BATCH):
                batch = vectors(row, slice(start, start + _BATCH))
                scores = cos(cues, batch)
                scores[:, batch.norm(dim=1) == 0] = -torch.inf
                maxima, offsets = scores.max(1)
                for i in (maxima > best).nonzero().flatten().tolist():
                    source[i] = (name, start + int(offsets[i]))
                best = torch.maximum(maxima, best)
        results.append((best, source))
    return results
