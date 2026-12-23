"""Ordered sensor detail in common Memory and standalone sensor recordings.

An encoder supplies an overview and local vectors in the same VSA space.
Sensor names, source stamps and layout stay on the occurrence. Memory retains
the original precision and ordered members; standalone recordings also support
sharing packed coordinates with independent row scales.
"""

import base64
from collections.abc import Iterable
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch

from cliste.core.history import MemoryReader
from cliste.core.host import copy_state, to_host
from cliste.core.packing import dequantize, quantize, restore_packed_regions, share_packed_regions
from cliste.core.similarity import cos
from cliste.core.snapshot_io import atomic_save
from cliste.core.tensors import content_digest, tensor_bytes
from cliste.core.vector_storage import PackedVector, VectorMember

_BITS = 8
_BATCH = 256
SENSOR_METADATA_REPRESENTATION = "cliste-regions-metadata-v1"
SENSOR_OVERVIEW_REPRESENTATION = "cliste-regions-overview-v1"
SENSOR_REGION_REPRESENTATION = "cliste-regions-local-v1"
_MEMORY_REPRESENTATIONS = {
    SENSOR_METADATA_REPRESENTATION,
    SENSOR_OVERVIEW_REPRESENTATION,
    SENSOR_REGION_REPRESENTATION,
}
_PART_PAYLOAD = {"overview", "packed", "scales"}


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


def _metadata_tree(value):
    """Tag container types and tensor bytes without serializing Python object identity."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        return ["tensor", str(tensor.dtype), list(tensor.shape), base64.b64encode(raw).decode()]
    if type(value) is dict:
        return ["dict", [[_metadata_tree(k), _metadata_tree(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_metadata_tree(item) for item in value]]
    return value


def _metadata_bytes(value) -> bytes:
    _check_payload(value)
    return json.dumps(_metadata_tree(value), allow_nan=False, separators=(",", ":")).encode()


def _restore_metadata(tree):
    if not isinstance(tree, list):
        return tree
    if len(tree) == 4 and tree[0] == "tensor":
        _, dtype_name, shape, encoded = tree
        dtype = (
            getattr(torch, dtype_name[6:], None)
            if isinstance(dtype_name, str) and dtype_name.startswith("torch.")
            else None
        )
        if (
            not isinstance(dtype, torch.dtype)
            or not isinstance(shape, list)
            or any(type(size) is not int or size < 0 for size in shape)
            or not isinstance(encoded, str)
        ):
            raise ValueError("invalid sensor metadata tensor")
        sample = torch.empty((), dtype=dtype, device="cpu")
        if sample.is_quantized:
            raise ValueError("invalid sensor metadata tensor dtype")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != math.prod(shape) * sample.element_size():
            raise ValueError("invalid sensor metadata tensor size")
        if not raw:
            return torch.empty(shape, dtype=dtype, device="cpu")
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)
    if len(tree) != 2 or not isinstance(tree[1], list):
        raise ValueError("invalid sensor metadata container")
    tag, items = tree
    if tag == "dict":
        return {_restore_metadata(k): _restore_metadata(v) for k, v in items}
    if tag == "list":
        return [_restore_metadata(item) for item in items]
    if tag == "tuple":
        return tuple(_restore_metadata(item) for item in items)
    if tag == "Size":
        return torch.Size(_restore_metadata(item) for item in items)
    raise ValueError("unknown sensor metadata container")


def _envelope_members(value, dim: int) -> list[VectorMember]:
    serialized = _metadata_bytes(value)
    raw = len(serialized).to_bytes(8, "little") + serialized
    raw += bytes(-len(raw) % dim)
    octets = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, dim)
    # Two nibbles occupy the interleaved real/imag coordinates of a retained
    # vector. Unit scale gives exact bytes with no approximation or extra width.
    coordinates = torch.stack((octets >> 4, octets & 15), -1).flatten(1).to(torch.int8)
    return [
        VectorMember(
            PackedVector(row, torch.tensor(1.0, dtype=torch.float32, device="cpu"), _BITS),
            SENSOR_METADATA_REPRESENTATION,
        )
        for row in coordinates
    ]


def _read_envelope(members, dim: int):
    if not members:
        raise ValueError("missing sensor metadata envelope")
    octets = bytearray()
    for member in members:
        if not isinstance(member, VectorMember) or not isinstance(member.value, PackedVector):
            raise ValueError("invalid sensor metadata envelope")
        coordinates = member.value.coordinates
        if member.value.scale.item() != 1.0 or (coordinates < 0).any() or (coordinates > 15).any():
            raise ValueError("invalid sensor metadata envelope coordinates")
        nibbles = coordinates.to(torch.uint8).reshape(-1, 2)
        octets.extend(((nibbles[:, 0] << 4) | nibbles[:, 1]).numpy().tobytes())
    length = int.from_bytes(octets[:8], "little")
    stop = 8 + length
    if not length or stop > len(octets) or len(octets) - stop >= dim or any(octets[stop:]):
        raise ValueError("invalid sensor metadata envelope length or padding")
    serialized = bytes(octets[8:stop])
    try:
        value = _restore_metadata(json.loads(serialized))
        if _metadata_bytes(value) != serialized:
            raise ValueError("noncanonical sensor metadata")
    except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid sensor metadata envelope") from exc
    return value


def memory_members(observation: dict, dim: int) -> tuple[VectorMember, ...]:
    """Prepare owned ordered members for one actual regional encounter in Memory.

    The source envelope contains only field metadata and part counts. Full
    overviews and original packed coordinates/scales are independent members.
    The caller admits these alongside its ordinary replay projection.
    """
    if not isinstance(observation, dict) or type(dim) is not int or dim < 1:
        raise ValueError("invalid sensor observation or width")
    validate([observation], dim=dim)
    event = {key: val for key, val in observation.items() if key != "parts"}
    parts = [
        (
            name,
            len(row["packed"]),
            {key: val for key, val in row.items() if key not in _PART_PAYLOAD},
        )
        for name, row in observation["parts"].items()
    ]
    members = _envelope_members(dict(event=event, parts=parts), dim)
    for row in observation["parts"].values():
        members.append(VectorMember(to_host(row["overview"]), SENSOR_OVERVIEW_REPRESENTATION))
        members.extend(
            VectorMember(
                PackedVector(to_host(packed), to_host(scale), _BITS), SENSOR_REGION_REPRESENTATION
            )
            for packed, scale in zip(row["packed"], row["scales"], strict=True)
        )
    return tuple(members)


@dataclass(frozen=True)
class _MemoryPart:
    name: str
    fields: dict
    start: int
    count: int


@dataclass(frozen=True)
class _MemoryObservation:
    whole: torch.Tensor
    fields: dict
    parts: list[_MemoryPart]


def _regional_span(view: MemoryReader, row: int) -> tuple[int, list[str]] | None:
    """Find only this boundary's directly retained representations in one row."""
    metadata = view.occurrence_member_metadata(row)
    positions = [
        i
        for i, item in enumerate(metadata)
        if item is not None and item.representation in _MEMORY_REPRESENTATIONS
    ]
    if not positions:
        return None
    start, stop = positions[0], positions[-1] + 1
    if len(positions) != stop - start:
        raise ValueError("noncontiguous sensor members")
    roles = []
    for item in metadata[start:stop]:
        assert item is not None
        precision = None if item.representation == SENSOR_OVERVIEW_REPRESENTATION else _BITS
        if (
            item.width != view.dim
            or item.dtype != torch.complex64
            or item.packed_bits != precision
            or item.residual
            or item.producer
        ):
            raise ValueError("invalid sensor member representation")
        roles.append(item.representation)
    return start, roles


def _memory_observation(view: MemoryReader, row: int) -> _MemoryObservation | None:
    span = _regional_span(view, row)
    if span is None:
        return None
    start, roles = span
    envelope_count = 0
    while envelope_count < len(roles) and roles[envelope_count] == SENSOR_METADATA_REPRESENTATION:
        envelope_count += 1
    whole = view.whole_at(row)
    envelope = _read_envelope(
        view.members(whole, start=start, stop=start + envelope_count), view.dim
    )
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"event", "parts"}
        or not isinstance(envelope["event"], dict)
        or "parts" in envelope["event"]
        or type(envelope["event"].get("end")) is not int
        or not isinstance(envelope["parts"], list)
        or not envelope["parts"]
    ):
        raise ValueError("invalid sensor metadata fields")
    fields = envelope["event"]
    parts: list[_MemoryPart] = []
    names: set[str] = set()
    position = envelope_count
    for item in envelope["parts"]:
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError("invalid sensor part descriptor")
        name, count, attributes = item
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or type(count) is not int
            or not 1 <= count <= len(roles) - position - 1
            or not isinstance(attributes, dict)
            or attributes.keys() & _PART_PAYLOAD
        ):
            raise ValueError("invalid sensor part descriptor")
        stamps = attributes.get("stamps")
        if not isinstance(stamps, list) or not stamps or any(type(t) is not int for t in stamps):
            raise ValueError("invalid sensor timestamps")
        stop = position + count + 1
        if roles[position] != SENSOR_OVERVIEW_REPRESENTATION or any(
            role != SENSOR_REGION_REPRESENTATION for role in roles[position + 1 : stop]
        ):
            raise ValueError("sensor members disagree with part descriptor")
        names.add(name)
        parts.append(_MemoryPart(name, attributes, start + position, count))
        position = stop
    if position != len(roles):
        raise ValueError("unclaimed sensor members")
    return _MemoryObservation(whole, fields, parts)


def _packed_rows(view: MemoryReader, whole: torch.Tensor, start: int, stop: int) -> dict:
    rows = view.members(whole, start=start, stop=stop)
    values = []
    for row in rows:
        if not isinstance(row, VectorMember) or not isinstance(row.value, PackedVector):
            raise ValueError("invalid packed sensor member")
        values.append(row.value)
    return dict(
        packed=torch.stack([value.coordinates for value in values]),
        scales=torch.stack([value.scale for value in values]),
    )


def read_observation(view: MemoryReader, row: int) -> dict | None:
    """Read one occurrence's actual owned regional members and source metadata."""
    view = view.read_view()
    observation = _memory_observation(view, row)
    if observation is None:
        return None
    parts = {}
    for info in observation.parts:
        (overview,) = view.members(observation.whole, start=info.start, stop=info.start + 1)
        if not isinstance(overview, VectorMember) or not isinstance(overview.value, torch.Tensor):
            raise ValueError("invalid sensor overview member")
        rows = _packed_rows(view, observation.whole, info.start + 1, info.start + 1 + info.count)
        parts[info.name] = dict(info.fields, overview=overview.value, **rows)
    return dict(observation.fields, parts=parts)


def last_observation_end(view: MemoryReader) -> int | None:
    """Return the last retained sensor source stamp independently of the life clock."""
    view = view.read_view()
    for row in range(len(view) - 1, -1, -1):
        observation = _memory_observation(view, row)
        if observation is not None:
            return observation.fields["end"]
    return None


def detailed_count(view: MemoryReader) -> int:
    """Count validated detailed occurrences without opening their local vectors."""
    view = view.read_view()
    return sum(_memory_observation(view, row) is not None for row in range(len(view)))


def validate_memory(view: MemoryReader, *, start: int = 0, after: int | None = None) -> int | None:
    """Validate all source envelopes, member geometry and chronology on restore.

    Common Memory validates each retained vector's actual tensor or packed
    payload. Only the small source envelopes and member metadata need opening.
    An already validated prefix supplies its last source stamp to check only
    the new suffix. Return the latest known source stamp.
    """
    view = view.read_view()
    if type(start) is not int or not 0 <= start <= len(view):
        raise ValueError("invalid sensor validation start")
    if after is not None and type(after) is not int:
        raise ValueError("invalid prior sensor timestamp")
    last = after
    for row in range(start, len(view)):
        observation = _memory_observation(view, row)
        if observation is None:
            continue
        end = observation.fields["end"]
        if last is not None and end <= last:
            raise ValueError("empty or unordered sensor episode")
        last = end
    return last


def snapshot(episodes, *, dim: int | None = None, share: bool = True) -> dict:
    """Build a self-contained standalone recording of regional observations."""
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


def _search_cues(cues: torch.Tensor) -> torch.Tensor:
    if cues.ndim != 2 or cues.dtype != torch.complex64 or not torch.isfinite(cues).all():
        raise ValueError("expected finite complex64 regional cues [N, D]")
    return cues.detach().cpu()


def _best_regions(cues: torch.Tensor, batches: Iterable[tuple[str, int, torch.Tensor]]):
    best = torch.full((len(cues),), -torch.inf)
    source: list[tuple[str, int] | None] = [None] * len(cues)
    for name, start, batch in batches:
        scores = cos(cues, batch)
        scores[:, batch.norm(dim=1) == 0] = -torch.inf
        maxima, offsets = scores.max(1)
        for i in (maxima > best).nonzero().flatten().tolist():
            source[i] = (name, start + int(offsets[i]))
        best = torch.maximum(maxima, best)
    return best, source


def _record_batches(episode):
    parts = {} if episode is None else episode["parts"]
    for name, row in parts.items():
        for start in range(0, len(row["packed"]), _BATCH):
            yield name, start, vectors(row, slice(start, start + _BATCH))


def _memory_batches(view: MemoryReader, row: int):
    observation = _memory_observation(view, row)
    if observation is None:
        return
    for part in observation.parts:
        first = part.start + 1
        for start in range(0, part.count, _BATCH):
            stop = min(start + _BATCH, part.count)
            retained = _packed_rows(view, observation.whole, first + start, first + stop)
            yield part.name, start, vectors(retained)


def search(episodes, cues: torch.Tensor):
    """Maximum regional cosine per episode with the originating sensor and local position."""
    cues = _search_cues(cues)
    return [_best_regions(cues, _record_batches(episode)) for episode in episodes]


def search_memory(view: MemoryReader, cues: torch.Tensor):
    """Score actual retained local vectors in bounded batches of a captured history."""
    cues = _search_cues(cues)
    view = view.read_view()
    return [_best_regions(cues, _memory_batches(view, row)) for row in range(len(view))]
