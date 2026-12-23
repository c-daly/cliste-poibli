"""Native visual representations at the common-history boundary."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, TypedDict, cast

import torch

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.codecs.representation import (
    FORMAT,
    check_resources,
    decode_dimensions,
    region_count,
    valid_digest,
)
from cliste.core.givens import Givens
from cliste.core.history import MemoryReader, MemoryView
from cliste.core.memory import Memory, RecordedEncounter
from cliste.core.packing import dequantize
from cliste.core.tensors import byte_equal
from cliste.core.vector_storage import (
    PackedVector,
    PredictorBank,
    ResidualVector,
    VectorMember,
    VectorMemberMetadata,
)
from cliste.codecs.visual_cues import exact_matches
from cliste.codecs.visual_storage import (
    ENVELOPE,
    PackedArchive,
    PackedPerceptCodec,
    packed_archive_state,
    packed_codec_identities,
    validate_packed_producer,
)

if TYPE_CHECKING:
    from cliste.life.visual.perception import NativeSpec


class NativeEnvelope(TypedDict):
    dimensions: torch.Tensor
    overview: torch.Tensor
    state_sha256: str
    checkpoint_sha256: str


def _claims_representation(representation: str) -> bool:
    return representation == FORMAT or representation.startswith(f"{FORMAT}:")


def _claims_visual(metadata: Sequence[VectorMemberMetadata | None]) -> bool:
    return any(
        member is not None and _claims_representation(member.representation) for member in metadata
    )


def _validate_direct8_metadata(
    metadata: Sequence[VectorMemberMetadata | None],
    dim: int,
    allowed_identities: tuple[tuple[str, str], ...],
) -> None:
    if len(metadata) < 4 or any(member is None for member in metadata):
        raise ValueError("expected represented native encounter members")
    members = cast(Sequence[VectorMemberMetadata], metadata)
    producer = members[0].producer
    if len(producer) != 2 or not all(valid_digest(value) for value in producer):
        raise ValueError("native encounter producer or member width mismatch")
    validate_packed_producer((producer[0], producer[1]), allowed_identities)
    geometry = f"{FORMAT}:geometry"
    features = f"{FORMAT}:features:{producer[0]}"
    for index, member in enumerate(members):
        if (
            member.producer != producer
            or member.width != dim
            or member.representation != (geometry if index < 2 else features)
        ):
            raise ValueError("native encounter representation mismatch")
        if index < 3:
            if member.dtype != torch.complex128 or member.packed_bits is not None:
                raise ValueError("native encounter requires an exact envelope")
        elif member.dtype != torch.complex64 or member.packed_bits != 8 or member.residual:
            raise ValueError("native direct8 read requires direct eight-bit region members")


def checkpoint_visual_claims(
    checkpoint: dict,
) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Find directly claimed visual occurrences in an owned common-memory payload."""
    state = checkpoint["state"]
    count = len(state["times"])
    typed = state.get("typed", {})
    if not count or not typed:
        return
    if checkpoint["schema"] not in (4, 5):
        raise ValueError("invalid represented common-memory checkpoint")
    occurrences = state.get("occurrences", ())
    if len(occurrences) != count:
        raise ValueError("invalid represented common-memory occurrence count")
    for root in occurrences:
        slots = state["links"][root]
        if any(
            slot in typed and _claims_representation(typed[slot]["representation"])
            for slot in slots
        ):
            yield root, slots


def _predictor(packed: PackedPerceptCodec) -> PredictorBank | None:
    if not len(packed.vectors):
        return None
    return PredictorBank(packed.vectors, packed.codec.place_codes(), source_indices=packed.slots)


def packed_record_members(
    packed: PackedPerceptCodec,
    record: dict[str, Any],
) -> tuple[tuple[VectorMember, ...], VectorMember]:
    """Convert one exact packed encounter, retaining its overview as projection."""
    packed.codec.ready()
    packed.validate_record(record)
    return _validated_record_members(packed, record, _predictor(packed))


def _validated_record_members(
    packed: PackedPerceptCodec,
    record: dict[str, Any],
    predictor: PredictorBank | None,
) -> tuple[tuple[VectorMember, ...], VectorMember]:
    producer = (record["state_sha256"], record["checkpoint_sha256"])
    if not all(valid_digest(value) for value in producer):
        raise ValueError("invalid native encounter producer identity")
    geometry = f"{FORMAT}:geometry"
    features = f"{FORMAT}:features:{producer[0]}"
    height = VectorMember(record["dimensions"][0], geometry, producer).owned()
    width = VectorMember(record["dimensions"][1], geometry, producer).owned()
    overview = VectorMember(record["overview"], features, producer).owned()
    members = [height, width, overview]
    for i, coordinates in enumerate(record["packed"]):
        value: torch.Tensor | PackedVector | ResidualVector
        if packed.bits:
            value = PackedVector(coordinates, record["scales"][i], packed.bits)
            if predictor is not None:
                value = ResidualVector(value, predictor, record["references"][i])
        else:
            value = coordinates
        members.append(VectorMember(value, features, producer).owned())
    if predictor is not None and torch.device(packed.codec.device).type != "cpu":
        # The retained operands compose on the common CPU reader. A source
        # device can use a different floating-point reduction, so qualify
        # this record against the source's actual reconstructed coordinates.
        source = packed.dense_percept(record).raw
        if (
            source.shape != (len(members) - 3, packed.codec.dim)
            or source.dtype != torch.complex64
            or any(
                not byte_equal(member.decoded(), row.cpu())
                for member, row in zip(members[3:], source, strict=True)
            )
        ):
            raise ValueError(
                f"native predictor reconstruction differs from source device {packed.codec.device}"
            )
    return tuple(members), overview


def iter_packed_members(
    archive: PackedArchive,
    indices: Sequence[int] | None = None,
) -> Iterator[tuple[tuple[VectorMember, ...], VectorMember]]:
    """Read independently owned members and their actual overview projection.

    Each encounter retains the two dimension vectors, overview and all regions
    in their original order. This operation requires no temporal information.
    Supplied indices select the source ordinals before materializing their members.
    """
    packed = archive.packer
    packed.codec.ready()
    if indices is not None and any(
        type(index) is not int or not 0 <= index < len(archive) for index in indices
    ):
        raise ValueError("unknown packed encounter ordinal")
    predictor = _predictor(packed)
    records = archive.iter_records() if indices is None else (archive.record_at(i) for i in indices)
    for record in records:
        packed.codec.ready()
        packed.validate_record(record)
        yield _validated_record_members(packed, record, predictor)


def admit_native_encounters(
    memory: Memory,
    packer: PackedPerceptCodec,
    dense: Sequence[DensePercept],
    *,
    ticks: int | Sequence[int] = 1,
    references: Sequence[torch.Tensor | None] | None = None,
) -> list[torch.Tensor]:
    """Pack only new percepts and atomically admit their actual retained payloads."""
    if packer.codec.dim != memory.dim:
        raise ValueError("native packer width differs from memory")
    if not isinstance(dense, Sequence) or isinstance(dense, (str, bytes)):
        raise ValueError("expected a sequence of native percepts")
    if references is None:
        references = [None] * len(dense)
    if (
        not isinstance(references, Sequence)
        or isinstance(references, (str, bytes))
        or len(references) != len(dense)
        or any(refs is not None and not isinstance(refs, torch.Tensor) for refs in references)
    ):
        raise ValueError("expected matching native pattern references")
    predictor = _predictor(packer)
    encounters = []
    projections = []
    for percept, refs in zip(dense, references, strict=True):
        if not isinstance(percept, DensePercept):
            raise ValueError("expected a native dense percept")
        record = packer.pack_record(percept, refs)
        members, projection = _validated_record_members(packer, record, predictor)
        encounters.append(members)
        projections.append(projection)
    return memory.observe_many(encounters, ticks=ticks, projections=projections)


def iter_packed_encounters(
    archive: PackedArchive, times: torch.Tensor
) -> Iterator[RecordedEncounter]:
    """Pair each retained visual record with an authentic supplied encounter context."""
    if (
        not isinstance(times, torch.Tensor)
        or times.layout != torch.strided
        or times.ndim != 2
        or times.shape[1] < 1
        or times.dtype != torch.complex64
        or len(times) != len(archive)
        or not torch.isfinite(times).all()
        or not torch.allclose(times.abs(), torch.ones_like(times.real), atol=1e-5, rtol=0)
    ):
        raise ValueError("require one retained complex64 context per packed encounter")
    for (members, projection), when in zip(iter_packed_members(archive), times, strict=True):
        yield RecordedEncounter(members, when.detach().cpu().clone(), projection=projection)


def native_history_settings(spec: NativeSpec) -> Givens:
    """Translate the native learner's temporal settings into common memory settings."""
    return Givens(
        seed=spec.seed,
        dim=spec.dim,
        time_dim=spec.time_dim,
        tick_ms=spec.tick_ms,
        photo_ticks=spec.photo_ticks,
        bands=spec.bands,
        blend_from=spec.blend_from,
        blend_scale=spec.blend_scale,
        now_from=spec.now_from,
    )


def _native_envelope(
    memory: MemoryReader, whole: torch.Tensor
) -> tuple[NativeEnvelope, int, tuple[int, int]]:
    count = memory.member_count(whole) - 3
    if count < 1:
        raise ValueError("expected represented native encounter members")
    members = memory.members(whole, start=0, stop=3)
    if any(not isinstance(member, VectorMember) for member in members):
        raise ValueError("expected represented native encounter members")
    represented = cast(tuple[VectorMember, ...], members)
    height, width, overview = represented
    producer = height.producer
    if (
        len(producer) != 2
        or not all(valid_digest(value) for value in producer)
        or any(member.producer != producer or member.width != memory.dim for member in represented)
    ):
        raise ValueError("native encounter producer or member width mismatch")
    geometry = f"{FORMAT}:geometry"
    features = f"{FORMAT}:features:{producer[0]}"
    if (
        height.representation != geometry
        or width.representation != geometry
        or overview.representation != features
        or any(
            not isinstance(member.value, torch.Tensor) or member.dtype != torch.complex128
            for member in (height, width, overview)
        )
    ):
        raise ValueError("native encounter representation mismatch")
    dimensions = torch.stack((height.decoded(), width.decoded()))
    shape = decode_dimensions(dimensions)
    if count != region_count(*shape):
        raise ValueError("native encounter region count mismatch")
    projection = overview.decoded()
    if not byte_equal(memory.projection(whole), projection):
        raise ValueError("native encounter projection differs from its overview")
    return (
        dict(
            dimensions=dimensions,
            overview=projection,
            state_sha256=producer[0],
            checkpoint_sha256=producer[1],
        ),
        count,
        shape,
    )


def _native_regions(
    memory: MemoryReader,
    whole: torch.Tensor,
    envelope: NativeEnvelope,
    start: int,
    stop: int,
) -> tuple[VectorMember, ...]:
    members = memory.members(whole, start=start + 3, stop=stop + 3)
    if any(not isinstance(member, VectorMember) for member in members):
        raise ValueError("expected represented native encounter members")
    regions = cast(tuple[VectorMember, ...], members)
    producer = (envelope["state_sha256"], envelope["checkpoint_sha256"])
    features = f"{FORMAT}:features:{producer[0]}"
    if any(member.producer != producer or member.width != memory.dim for member in regions):
        raise ValueError("native encounter producer or member width mismatch")
    if any(
        member.representation != features or member.dtype != torch.complex64 for member in regions
    ):
        raise ValueError("native encounter representation mismatch")
    return regions


def read_native_encounter(memory: MemoryReader, whole: torch.Tensor) -> DensePercept:
    """Recover a retained native percept, including historical residual or dense regions."""
    view = memory.read_view()
    envelope, count, _ = _native_envelope(view, whole)
    regions = _native_regions(view, whole, envelope, 0, count)
    return DensePercept(raw=torch.stack([member.decoded() for member in regions]), **envelope)


class NativeHistoryRead:
    """Native direct8 read operations over one captured common-memory prefix."""

    def __init__(
        self,
        view: MemoryView,
        codec: FeatureCodec,
        allowed_identities: tuple[tuple[str, str], ...] | None = None,
        *,
        _owner_key: object | None = None,
        _visual_rows: dict[int, bool] | None = None,
    ) -> None:
        codec.ready()
        if not isinstance(view, MemoryView):
            raise ValueError("expected a captured common-memory view")
        if view.dim != codec.dim:
            raise ValueError("native codec width differs from history")
        self.view = view
        self.codec = codec
        self.allowed_identities = packed_codec_identities(codec, allowed_identities)
        self._owner_key = _owner_key
        # Store-owned readers share only the append-only, derived eligibility
        # index. Old readers never extend past their captured row count.
        self._visual_rows = {} if _visual_rows is None else _visual_rows

    @property
    def dim(self) -> int:
        return self.view.dim

    def __len__(self) -> int:
        return len(self.view)

    def whole_at(self, index: int) -> torch.Tensor:
        return self.view.whole_at(index)

    def is_visual(self, index: int) -> bool:
        """Check one actual row, refusing malformed claims to this visual representation."""
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("unknown native encounter")
        if index not in self._visual_rows:
            metadata = self.view.occurrence_member_metadata(index)
            eligible = _claims_visual(metadata)
            if eligible:
                _validate_direct8_metadata(metadata, self.dim, self.allowed_identities)
                _native_envelope(self.view, self.whole_at(index))
            self._visual_rows[index] = eligible
        return self._visual_rows[index]

    @cached_property
    def eligible_indices(self) -> tuple[int, ...]:
        """Actual occurrence ordinals claimed by this supported visual representation."""
        return tuple(index for index in range(len(self)) if self.is_visual(index))

    def record_ref(self, index: int, owner_key: object) -> NativeRecordRef:
        if not self.is_visual(index):
            raise ValueError("occurrence does not contain a native visual encounter")
        return NativeRecordRef(self, index, owner_key)

    def _read_at(self, index: int) -> tuple[torch.Tensor, NativeEnvelope, int]:
        self.codec.ready()
        whole = self.whole_at(index)
        envelope, count, shape = _native_envelope(self.view, whole)
        validate_packed_producer(
            (envelope["state_sha256"], envelope["checkpoint_sha256"]), self.allowed_identities
        )
        check_resources(
            *shape,
            self.dim,
            max_pixels=self.codec.model.max_pixels,
            max_vector_bytes=self.codec.model.max_vector_bytes,
        )
        return whole, envelope, count

    def envelope_at(self, index: int) -> NativeEnvelope:
        """Read the exact retained dimensions, overview and producer."""
        _, envelope, _ = self._read_at(index)
        return envelope

    def match_overview(self, cue: torch.Tensor) -> list[int]:
        """Return actual common ordinals with a familiar visual overview."""
        matches: list[int] = []
        indices = self.eligible_indices
        for start in range(0, len(indices), 256):
            batch = indices[start : start + 256]
            overviews = torch.stack([self.envelope_at(row)["overview"] for row in batch])
            matches.extend(batch[index] for index in exact_matches(cue, overviews).tolist())
        return matches

    def region_count_at(self, index: int) -> int:
        return self._read_at(index)[2]

    def validate_retained(self) -> None:
        """Validate all visual claims without reconstructing the retained regions."""
        for index in self.eligible_indices:
            self._read_at(index)

    def _packed_rows(
        self,
        whole: torch.Tensor,
        envelope: NativeEnvelope,
        start: int,
        stop: int,
        count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= count:
            raise ValueError("invalid native region range")
        regions = _native_regions(self.view, whole, envelope, start, stop)
        coordinates, scales = [], []
        for member in regions:
            value = member.value
            if not isinstance(value, PackedVector) or value.bits != 8:
                raise ValueError("native direct8 read requires direct eight-bit region members")
            coordinates.append(value.coordinates)
            scales.append(value.scale)
        if not coordinates:
            return torch.empty((0, 2 * self.dim), dtype=torch.int8), torch.empty(
                0, dtype=torch.float32
            )
        return torch.stack(coordinates), torch.stack(scales)

    def packed_record_at(self, index: int) -> dict[str, Any]:
        """Materialize a detached legacy direct8 record only for this encounter."""
        whole, envelope, count = self._read_at(index)
        packed, scales = self._packed_rows(whole, envelope, 0, count, count)
        return dict(
            **envelope,
            packed=packed,
            scales=scales,
            references=torch.empty((0, 64), dtype=torch.int64),
        )

    def decoded_regions_at(self, index: int, start: int, stop: int) -> torch.Tensor:
        """Decode only a requested range of the retained direct8 regions on CPU."""
        whole, envelope, count = self._read_at(index)
        packed, scales = self._packed_rows(whole, envelope, start, stop, count)
        if not len(packed):
            return torch.empty((0, self.dim), dtype=torch.complex64)
        return dequantize(packed, scales, 8)

    def dense_percept_at(self, index: int) -> DensePercept:
        """Materialize this selected percept from its retained direct8 members."""
        whole, envelope, count = self._read_at(index)
        packed, scales = self._packed_rows(whole, envelope, 0, count, count)
        return DensePercept(raw=dequantize(packed, scales, 8), **envelope)


@dataclass(frozen=True, eq=False)
class NativeRecordRef(Mapping[str, Any]):
    """Lightweight reference into a captured native read, with owned field access."""

    reader: NativeHistoryRead
    index: int
    _owner_key: object

    @property
    def key(self) -> tuple[object, int]:
        return self._owner_key, self.index

    @property
    def cache_key(self) -> tuple[object, int]:
        """Stable encounter key without retaining the captured buffers in the key."""
        return self.key

    @property
    def region_count(self) -> int:
        return self.reader.region_count_at(self.index)

    def decoded_regions(self, start: int, stop: int) -> torch.Tensor:
        return self.reader.decoded_regions_at(self.index, start, stop)

    def dense_percept(self) -> DensePercept:
        return self.reader.dense_percept_at(self.index)

    def __getitem__(self, field: str) -> Any:
        if field in ENVELOPE:
            envelope: Mapping[str, Any] = self.reader.envelope_at(self.index)
            return envelope[field]
        if field == "references":
            return torch.empty((0, 64), dtype=torch.int64)
        if field in ("packed", "scales"):
            return self.reader.packed_record_at(self.index)[field]
        raise KeyError(field)

    def __iter__(self) -> Iterator[str]:
        return iter((*ENVELOPE, "references", "packed", "scales"))

    def __len__(self) -> int:
        return len(ENVELOPE) + 3


class NativeHistoryStore:
    """Codec-specific direct8 operations borrowing a learner's common Memory."""

    bits = 8

    def __init__(
        self,
        codec: FeatureCodec,
        history: Memory,
        *,
        allowed_identities: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        codec.ready()
        if not isinstance(history, Memory) or codec.dim != history.dim:
            raise ValueError("native codec width differs from history")
        self.codec = codec
        self._history = history
        self._owner_key = object()
        self._eligibility: tuple[tuple[tuple[str, str], ...], dict[int, bool]] = (
            packed_codec_identities(codec, allowed_identities),
            {},
        )

    @property
    def history(self) -> Memory:
        return self._history

    @property
    def allowed_identities(self) -> tuple[tuple[str, str], ...]:
        return self._eligibility[0]

    @allowed_identities.setter
    def allowed_identities(self, identities: tuple[tuple[str, str], ...]) -> None:
        self.codec.ready()
        registered = packed_codec_identities(self.codec, identities)
        if registered != self.allowed_identities:
            self._eligibility = registered, {}

    @property
    def vectors(self) -> torch.Tensor:
        """Direct8 storage has no predictor bank."""
        return torch.empty((0, self.codec.dim), dtype=torch.complex64)

    @property
    def slots(self) -> torch.Tensor:
        return torch.empty(0, dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.history)

    def read_view(self) -> NativeHistoryRead:
        allowed, visual_rows = self._eligibility
        return NativeHistoryRead(
            self.history.read_view(),
            self.codec,
            allowed,
            _owner_key=self._owner_key,
            _visual_rows=visual_rows,
        )

    def validate_checkpoint(self, checkpoint: dict) -> None:
        """Validate visual claims in the captured common Memory payload.

        Inspect the serialized slot directory so the check applies to that
        exact committed prefix without materializing packed regions.
        """
        state = checkpoint["state"]
        typed = state.get("typed", {})
        projections = state.get("projections", {})
        region_counts: dict[tuple[int, int], int] = {}
        for root, slots in checkpoint_visual_claims(checkpoint):
            members = tuple(
                VectorMemberMetadata.from_state(typed[slot]) if slot in typed else None
                for slot in slots
            )
            _validate_direct8_metadata(members, self.codec.dim, self.allowed_identities)
            if projections.get(root) != slots[2]:
                raise ValueError("native encounter projection differs from its overview")

            # Geometry is exact and normally shared by many encounters. Check
            # each distinct shape once rather than decoding every visual row.
            dimensions = (slots[0], slots[1])
            if dimensions not in region_counts:
                shape = decode_dimensions(
                    torch.stack([typed[slot]["value"] for slot in dimensions])
                )
                region_counts[dimensions] = check_resources(
                    *shape,
                    self.codec.dim,
                    max_pixels=self.codec.model.max_pixels,
                    max_vector_bytes=self.codec.model.max_vector_bytes,
                )
            if len(slots) - 3 != region_counts[dimensions]:
                raise ValueError("visual checkpoint encounter region count mismatch")

    def records_in_view(self, view: NativeHistoryRead | None = None) -> tuple[NativeRecordRef, ...]:
        """Capture only encounter references, never materialized record tensors."""
        if view is None:
            view = self.read_view()
        if view._owner_key is not self._owner_key:
            raise ValueError("native history view has a different owner")
        return tuple(view.record_ref(i, self._owner_key) for i in view.eligible_indices)

    def record_at(self, index: int) -> dict[str, Any]:
        return self.read_view().packed_record_at(index)

    def envelope_at(self, index: int) -> NativeEnvelope:
        return self.read_view().envelope_at(index)

    def iter_envelopes(self) -> Iterator[NativeEnvelope]:
        view = self.read_view()
        return (view.envelope_at(i) for i in view.eligible_indices)

    def dense_percept_at(self, index: int) -> DensePercept:
        return self.read_view().dense_percept_at(index)

    def iter_records(self) -> Iterator[dict[str, Any]]:
        view = self.read_view()
        return (view.packed_record_at(i) for i in view.eligible_indices)

    @property
    def episodes(self) -> list[dict[str, Any]]:
        """Explicit detached legacy record export; not the retained history."""
        return list(self.iter_records())

    def _packer(self) -> PackedPerceptCodec:
        return PackedPerceptCodec(self.codec, self.bits, allowed_identities=self.allowed_identities)

    def validate_record(self, record: dict[str, Any]) -> None:
        self._packer().validate_record(record)

    def pack_record(
        self, dense: DensePercept, references: torch.Tensor | None = None
    ) -> dict[str, Any]:
        return self._packer().pack_record(dense, references)

    def dense_percept(self, record: dict[str, Any] | NativeRecordRef) -> DensePercept:
        if isinstance(record, NativeRecordRef):
            if record.key[0] is not self._owner_key:
                raise ValueError("native record has a different owner")
            return record.dense_percept()
        return self._packer().dense_percept(record)

    def prepare_records(
        self, records: Sequence[dict[str, Any]]
    ) -> tuple[list[tuple[VectorMember, ...]], list[VectorMember]]:
        """Prepare actual retained members and overview projections before admission."""
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ValueError("expected a sequence of packed native records")
        packer = self._packer()
        encounters = []
        projections = []
        for record in records:
            packer.validate_record(record)
            members, projection = _validated_record_members(packer, record, None)
            encounters.append(members)
            projections.append(projection)
        return encounters, projections

    def append_records(
        self, records: Sequence[dict[str, Any]], *, ticks: int | Sequence[int] = 1
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Admit prepared codec records through the sole common Memory."""
        encounters, projections = self.prepare_records(records)
        return self.history.observe_many(
            encounters, ticks=ticks, projections=projections, return_times=True
        )

    def _state(self) -> dict[str, Any]:
        """Derive the complete legacy packed state for explicit compatibility export."""
        return packed_archive_state(self._packer(), self.episodes)

    def state(self) -> dict[str, Any]:
        return self._state()

    def storage(self) -> dict[str, int]:
        """Report tensor payload bytes of the actual common retained state."""
        encounters, total = self.history.storage_bytes()
        return dict(
            patterns=0,
            encounters=len(self.history),
            pattern_bytes=0,
            pattern_metadata_bytes=0,
            encounter_bytes=encounters,
            total_tensor_bytes=total,
        )
