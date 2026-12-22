"""Quantization and exact coordinate reuse for any collection of packed, ordered occurrences.

Only this module substitutes handles for coordinates. The surrounding record
(including its scale per row) stays with the occurrence, even across sensors.
"""

import hashlib
from collections.abc import Iterable

import torch

from cliste.core.tensors import byte_equal


def quantize(raw: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric row scale over interleaved real/imag coordinates; ties to even."""
    if (
        type(bits) is not int
        or bits not in (4, 8)
        or not isinstance(raw, torch.Tensor)
        or raw.dtype != torch.complex64
        or raw.ndim != 2
        or min(raw.shape) < 1
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("expected finite complex64[N,D] and 4 or 8 bits")
    coordinates = torch.view_as_real(raw.contiguous()).flatten(1)
    limit = (1 << (bits - 1)) - 1
    peak = coordinates.abs().amax(1)
    scale = peak / limit
    if ((scale == 0) & (peak != 0)).any():
        raise ValueError("quantization scale underflow")
    integer = (coordinates / scale.where(scale > 0, 1)[:, None]).round().clamp(-limit, limit)
    if bits == 8:
        packed = integer.to(torch.int8)
    else:
        offset = (integer + 7).to(torch.uint8)
        packed = offset[:, 0::2] | (offset[:, 1::2] << 4)
    return packed.cpu(), scale.cpu()


def dequantize(packed: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """Validate serialized quantizer values before full-dimensional reconstruction."""
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("invalid coordinate precision")
    if (
        not isinstance(packed, torch.Tensor)
        or packed.ndim != 2
        or min(packed.shape) < 1
        or packed.dtype != (torch.uint8 if bits == 4 else torch.int8)
        or not isinstance(scale, torch.Tensor)
        or scale.shape != (len(packed),)
        or scale.dtype != torch.float32
        or scale.device != packed.device
        or not torch.isfinite(scale).all()
        or (scale < 0).any()
        or (bits == 8 and packed.shape[1] % 2)
    ):
        raise ValueError("invalid packed coordinates or scales")
    if bits == 4:
        low, high = packed & 15, packed >> 4
        if (low == 15).any() or (high == 15).any():
            raise ValueError("reserved four-bit code")
        integer = torch.stack((low, high), -1).float() - 7
    else:
        if (packed == -128).any():
            raise ValueError("reserved eight-bit code")
        integer = packed.reshape(len(packed), -1, 2).float()
    if (integer[scale == 0] != 0).any():
        raise ValueError("zero scale requires canonical zero coordinates")
    value = torch.view_as_complex((integer * scale[:, None, None]).contiguous())
    if not torch.isfinite(value).all():
        raise ValueError("dequantization overflow")
    return value


def index_regions(encounters: Iterable[torch.Tensor]):
    """Keep first-seen handles and check equality when a content hash repeats."""
    lookup: dict[bytes, int] = {}
    unique: list[torch.Tensor] = []
    references = []
    for regions in encounters:
        handles = []
        for row in regions:
            key = hashlib.sha256(row.contiguous().view(torch.uint8).numpy()).digest()
            handle = lookup.get(key)
            if handle is None:
                handle = lookup[key] = len(unique)
                unique.append(row)
            elif not byte_equal(unique[handle], row):
                raise RuntimeError("Exact deduplication hash collision")
            handles.append(handle)
        references.append(torch.tensor(handles, dtype=torch.int64))
    return unique, lookup.keys(), references


def _replace(records, coordinates):
    return [dict(row, packed=value) for row, value in zip(records, coordinates, strict=True)]


def share_packed_regions(records: Iterable[dict]):
    """Return a bank and copied occurrence records, or None when dense costs less."""
    rows = list(records)
    if not rows:
        return None
    count = sum(len(row["packed"]) for row in rows)
    width = rows[0]["packed"].shape[1]
    overhead = count * torch.int64.itemsize + 4096
    # Even a single distinct row cannot pay for the references and archive header.
    if (count - 1) * width <= overhead:
        return None
    unique, _, handles = index_regions(row["packed"] for row in rows)
    if (count - len(unique)) * width <= overhead:
        return None
    return torch.stack(unique), _replace(rows, handles)


def restore_packed_regions(records: Iterable[dict], bank: torch.Tensor, dim: int):
    """Check every reference before restoring independent dense records."""
    if (
        not isinstance(bank, torch.Tensor)
        or bank.device.type != "cpu"
        or bank.dtype != torch.int8
        or bank.ndim != 2
        or not len(bank)
        or bank.shape[1] != 2 * dim
    ):
        raise ValueError("invalid packed region bank")
    rows = list(records)
    for row in rows:
        handles = row.get("packed")
        if (
            not isinstance(handles, torch.Tensor)
            or handles.device.type != "cpu"
            or handles.dtype != torch.int64
            or handles.ndim != 1
            or not len(handles)
            or not isinstance(row.get("scales"), torch.Tensor)
            or handles.shape != row["scales"].shape
            or int(handles.min()) < 0
            or int(handles.max()) >= len(bank)
        ):
            raise ValueError("invalid packed region handles")
    return _replace(rows, (bank.index_select(0, row["packed"]) for row in rows))
