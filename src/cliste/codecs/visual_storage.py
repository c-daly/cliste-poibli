"""Quantized VSA coordinates and optional immutable prototype predictions.

All content remains in the original complex VSA space. Storage references address
shared vectors; scales carry numerical amplitude, never pixels or answer labels.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cliste.core.host import copy_state
from cliste.core.packing import dequantize, quantize
from cliste.core.snapshot_io import digest
from cliste.codecs.representation import check_resources, decode_dimensions, region_count
from cliste.codecs.features import DensePercept, FeatureCodec

ENVELOPE = ("dimensions", "overview", "state_sha256", "checkpoint_sha256")
KIND = "cliste-packed-vsa-memory"


def packed_codec_identities(
    codec: FeatureCodec, allowed_identities: tuple[tuple[str, str], ...] | None
) -> tuple[tuple[str, str], ...]:
    """Validate the original producer and the optional registered candidate."""
    from cliste.codecs.codec_versions import _identity

    identities = (
        (_identity(codec.identity),)
        if allowed_identities is None
        else tuple(_identity(pair) for pair in allowed_identities)
    )
    if (
        len(identities) not in (1, 2)
        or identities[0] != tuple(codec.identity)
        or len(set(identities)) != len(identities)
    ):
        raise ValueError("invalid explicit packed codec registry")
    return identities


def validate_packed_producer(
    producer: tuple[str, str], allowed_identities: tuple[tuple[str, str], ...]
) -> None:
    if producer not in allowed_identities:
        if len(allowed_identities) == 2:
            from cliste.codecs.codec_versions import UnsupportedCodecTrial

            raise UnsupportedCodecTrial("packed encounter codec mismatch")
        raise ValueError("packed encounter codec mismatch")


class PackedPerceptCodec:
    """Encode and decode individual visual records with exact envelopes and optional residuals.

    bits=0 is the exact dense control. Four/eight-bit residuals use the same
    quantizer as direct dense storage, exposing the vocabulary's actual overhead.
    No acquisition or reassignment happens during readback.
    """

    def __init__(
        self,
        codec: FeatureCodec,
        bits: int,
        vectors: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        *,
        allowed_identities: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        codec.ready()
        if type(bits) is not int or bits not in (0, 4, 8):
            raise ValueError("invalid packed memory precision")
        self.codec, self.bits = codec, bits
        self.allowed_identities = packed_codec_identities(codec, allowed_identities)
        self.vectors = (
            torch.empty((0, codec.dim), dtype=torch.complex64)
            if vectors is None
            else vectors.detach().cpu().clone()
        )
        self.slots = (
            torch.empty(0, dtype=torch.int64) if slots is None else slots.detach().cpu().clone()
        )
        if (
            self.vectors.ndim != 2
            or self.vectors.shape[1] != codec.dim
            or self.vectors.dtype != torch.complex64
            or not torch.isfinite(self.vectors).all()
            or self.slots.dtype != torch.int64
            or self.slots.shape != (len(self.vectors),)
            or (self.slots < 0).any()
            or (self.slots >= 64).any()
            or (bits == 0 and len(self.vectors))
        ):
            raise ValueError("invalid immutable predictor bank")
        self._device_vectors = self.vectors.to(codec.device)

    def _base(self, references: torch.Tensor, count: int) -> torch.Tensor:
        raw = torch.zeros((count, self.codec.dim), dtype=torch.complex64)
        if not len(references):
            return raw
        selected = (references[:, 0] >= 0).nonzero().flatten()
        for start in range(0, len(selected), self.codec.model.max_batch):
            rows = selected[start : start + self.codec.model.max_batch]
            handles = references[rows].to(self.codec.device)
            raw[rows] = self.codec.compose(self._device_vectors[handles]).cpu()
        return raw

    @torch.no_grad()
    def pack_record(
        self, dense: DensePercept, references: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """Prepare one exact retained record without admitting it to a history."""
        self.codec.ready()
        refs = (
            torch.empty((0, 64), dtype=torch.int64)
            if references is None
            else references.detach().cpu().clone()
        )
        # Validate IDs before any bank indexing.
        self._validate_refs(refs, len(dense.raw))
        content = dense.raw.cpu()
        if len(refs):
            content = content - self._base(refs, len(content))
        if self.bits:
            packed, scales = quantize(content, self.bits)
        else:
            packed, scales = content.clone(), torch.empty(0, dtype=torch.float32)
        record = dict(
            **copy_state({key: getattr(dense, key) for key in ENVELOPE}),
            references=refs,
            packed=packed,
            scales=scales,
        )
        self.validate_record(record)
        return record

    def _validate_refs(self, refs: torch.Tensor, n: int) -> None:
        if (
            not isinstance(refs, torch.Tensor)
            or refs.dtype != torch.int64
            or refs.device.type != "cpu"
            or refs.shape != ((n, 64) if len(self.vectors) else (0, 64))
        ):
            raise ValueError("invalid packed pattern references")
        if len(refs):
            fallback = (refs == -1).all(1)
            if (refs[~fallback] < 0).any() or (refs[~fallback] >= len(self.vectors)).any():
                raise ValueError("invalid or partial packed pattern references")

    def validate_record(self, record: dict[str, Any]) -> None:
        if not isinstance(record, dict) or record.keys() != {
            *ENVELOPE,
            "references",
            "packed",
            "scales",
        }:
            raise ValueError("invalid packed encounter schema")
        validate_packed_producer(
            (record["state_sha256"], record["checkpoint_sha256"]), self.allowed_identities
        )
        d = self.codec.dim
        for key, shape in (("dimensions", (2, d)), ("overview", (d,))):
            value = record[key]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != shape
                or value.dtype != torch.complex128
                or value.device.type != "cpu"
                or not torch.isfinite(value).all()
            ):
                raise ValueError("invalid packed envelope")
        h, w = decode_dimensions(record["dimensions"])
        check_resources(
            h,
            w,
            d,
            max_pixels=self.codec.model.max_pixels,
            max_vector_bytes=self.codec.model.max_vector_bytes,
        )
        n = region_count(h, w)
        self._validate_refs(record["references"], n)
        packed, scales = record["packed"], record["scales"]
        if (
            not isinstance(packed, torch.Tensor)
            or packed.device.type != "cpu"
            or packed.shape != (n, d * (2 if self.bits == 8 else 1))
            or not isinstance(scales, torch.Tensor)
            or scales.device.type != "cpu"
        ):
            raise ValueError("packed geometry mismatch")
        if self.bits:
            dequantize(packed, scales, self.bits)
        elif (
            packed.dtype != torch.complex64
            or not torch.isfinite(packed).all()
            or scales.shape != (0,)
            or scales.dtype != torch.float32
        ):
            raise ValueError("invalid exact dense coordinates")

    @torch.no_grad()
    def dense_percept(self, record: dict[str, Any]) -> DensePercept:
        self.codec.ready()
        self.validate_record(record)
        raw = (
            dequantize(record["packed"], record["scales"], self.bits)
            if self.bits
            else record["packed"].clone()
        )
        if len(record["references"]):
            raw += self._base(record["references"], len(raw))
        return DensePercept(raw=raw, **copy_state({key: record[key] for key in ENVELOPE}))


def packed_archive_state(
    packer: PackedPerceptCodec, records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Describe supplied packed evidence in the historical archive layout.

    The tensors are borrowed for immediate compatibility readout. The codec
    itself owns no collection of past observations.
    """
    packer.codec.ready()
    state: dict[str, Any] = dict(
        schema=2 if len(packer.allowed_identities) == 2 else 1,
        kind=KIND,
        identity=packer.codec.identity,
        bits=packer.bits,
        vectors=packer.vectors,
        slots=packer.slots,
        episodes=list(records),
    )
    if len(packer.allowed_identities) == 2:
        state["allowed_identities"] = packer.allowed_identities
    return state


@dataclass(frozen=True)
class PackedArchive:
    """Read-only import of a historical standalone visual archive."""

    packer: PackedPerceptCodec
    _records: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        for record in self._records:
            self.packer.validate_record(record)

    @classmethod
    def from_records(
        cls, packer: PackedPerceptCodec, records: Sequence[dict[str, Any]]
    ) -> PackedArchive:
        """Capture independently owned historical records already supplied by a caller."""
        return cls(packer, tuple(copy_state(record) for record in records))

    def __len__(self) -> int:
        return len(self._records)

    def record_at(self, index: int) -> dict[str, Any]:
        """Resolve a detached record by its original archive ordinal."""
        return copy_state(self._records[index])

    def iter_records(self) -> Iterator[dict[str, Any]]:
        return (copy_state(record) for record in self._records)

    def dense_percept_at(self, index: int) -> DensePercept:
        return self.packer.dense_percept(self._records[index])

    def state(self) -> dict[str, Any]:
        """Return independent archive evidence without publishing a checkpoint."""
        return copy_state(packed_archive_state(self.packer, self._records))

    @classmethod
    def load(
        cls,
        path: Path | str,
        codec: FeatureCodec,
        *,
        expected_sha256: str,
        allowed_identities: tuple[tuple[str, str], ...] | None = None,
    ) -> PackedArchive:
        codec.ready()
        if digest(path) != expected_sha256:
            raise ValueError("packed memory checksum mismatch")
        state = torch.load(path, weights_only=True, map_location="cpu")
        from cliste.codecs.codec_versions import _identity

        identities = (
            (_identity(codec.identity),)
            if allowed_identities is None
            else tuple(_identity(pair) for pair in allowed_identities)
        )
        mixed = len(identities) == 2
        expected_fields = {"schema", "kind", "identity", "bits", "vectors", "slots", "episodes"}
        if mixed:
            expected_fields.add("allowed_identities")
        if (
            not isinstance(state, dict)
            or state.keys() != expected_fields
            or type(state["schema"]) is not int
            or state["schema"] != (2 if mixed else 1)
            or state["kind"] != KIND
            or tuple(state["identity"]) != codec.identity
            or not isinstance(state["episodes"], list)
            or not isinstance(state["vectors"], torch.Tensor)
            or not isinstance(state["slots"], torch.Tensor)
        ):
            raise ValueError("invalid packed memory namespace/schema")
        if mixed and (
            not isinstance(state["allowed_identities"], (list, tuple))
            or tuple(_identity(pair) for pair in state["allowed_identities"]) != identities
        ):
            raise ValueError("packed producer registry differs from declared versions")
        packer = PackedPerceptCodec(
            codec,
            state["bits"],
            state["vectors"],
            state["slots"],
            allowed_identities=identities,
        )
        return cls(packer, tuple(state["episodes"]))
