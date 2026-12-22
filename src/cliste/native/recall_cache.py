"""Bounded, disposable reconstructed regions; durable vectors remain authoritative.

Content fingerprints deliberately read CPU bytes even for unchanged tensor versions:
NumPy views and ``.data`` aliases can modify storage without updating those versions.
Search is synchronous; concurrent mutation during a query is unsupported.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import time
from typing import Any

import torch

from cliste.native.storage import PackedLife


RECORD_TENSORS = ("dimensions", "overview", "references", "packed", "scales")
RECORD_KEYS = {*RECORD_TENSORS, "state_sha256", "checkpoint_sha256"}


def fingerprint_records(
    records: Sequence[dict[str, Any]],
    *,
    dim: int,
    identity: Sequence[str],
    allowed_identities: Sequence[Sequence[str]] | None = None,
) -> tuple[tuple[tuple[Any, ...], ...], int]:
    """One byte pass per record, returning ownership/metadata/content signatures.

    Contexts are intentionally excluded: changing their association must affect later
    temporal use, but does not change the visual search that a saved receipt describes.
    """
    allowed = (
        (tuple(identity),)
        if allowed_identities is None
        else tuple(tuple(pair) for pair in allowed_identities)
    )
    signatures, byte_count = [], 0
    for record in records:
        if (
            not isinstance(record, dict)
            or record.keys() != RECORD_KEYS
            or (record["state_sha256"], record["checkpoint_sha256"]) not in allowed
        ):
            raise ValueError("invalid recall record namespace or fields")
        packed = record["packed"]
        if not isinstance(packed, torch.Tensor) or packed.ndim != 2 or packed.shape[1] != 2 * dim:
            raise ValueError("invalid recall packed geometry")
        rows = len(packed)
        specifications = (
            ("dimensions", (2, dim), torch.complex128),
            ("overview", (dim,), torch.complex128),
            ("references", (0, 64), torch.int64),
            ("packed", (rows, 2 * dim), torch.int8),
            ("scales", (rows,), torch.float32),
        )
        digest, metadata = hashlib.sha256(), []
        digest.update(repr((record["state_sha256"], record["checkpoint_sha256"])).encode())
        for name, shape, dtype in specifications:
            value = record[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != shape
                or value.dtype != dtype
                or value.device.type != "cpu"
                or value.layout != torch.strided
            ):
                raise ValueError(f"invalid recall {name} tensor")
            description = (
                name,
                id(value),
                value.data_ptr(),
                tuple(value.shape),
                tuple(value.stride()),
                value.storage_offset(),
                str(value.dtype),
                str(value.device),
            )
            metadata.append(description)
            digest.update(repr((name, shape, str(dtype))).encode())
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(raw))
            byte_count += raw.nbytes
        signatures.append((tuple(metadata), digest.hexdigest()))
    return tuple(signatures), byte_count


@dataclass
class _Record:
    owner: dict[str, Any]
    signature: tuple[Any, ...]
    chunks: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    payload_bytes: int = 0


class RecallCache:
    """Deterministic admission without eviction churn during full-memory scans.

    The cap covers resident raw/norm tensor payload, not allocator reservations or
    uncached temporaries. Entries are private and never exported or persisted.
    """

    def __init__(self, cap_bytes: int = 0) -> None:
        if type(cap_bytes) is not int or cap_bytes < 0:
            raise ValueError("recall cache cap must be a nonnegative integer")
        self.cap_bytes = cap_bytes
        self.clear()

    def clear(self) -> None:
        self._records: dict[int, _Record] = {}
        self._namespace: tuple[Any, ...] | None = None
        self.payload_bytes = 0
        self.hits = self.misses = self.fallbacks = self.invalidations = 0
        self.fingerprint_calls = self.fingerprint_bytes = 0
        self.fingerprint_seconds = 0.0

    def fingerprint(self, memory: PackedLife) -> tuple[tuple[Any, ...], ...]:
        if (
            type(memory.bits) is not int
            or memory.bits != 8
            or memory.vectors.shape != (0, memory.codec.dim)
            or memory.slots.shape != (0,)
        ):
            raise ValueError("recall cache requires native dense8 retained memory")
        started = time.perf_counter()
        signatures, size = fingerprint_records(
            memory.episodes,
            dim=memory.codec.dim,
            identity=memory.codec.identity,
            allowed_identities=memory.allowed_identities,
        )
        self.fingerprint_calls += 1
        self.fingerprint_bytes += size
        self.fingerprint_seconds += time.perf_counter() - started
        return signatures

    def reconcile(
        self,
        records: Sequence[dict[str, Any]],
        signatures: Sequence[tuple[Any, ...]],
        *,
        identity: Sequence[str],
        device: torch.device | str,
        dim: int,
    ) -> None:
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        namespace = (tuple(identity), str(target), dim, torch.complex64, 8)
        if self._namespace is not None and self._namespace != namespace:
            self.invalidations += len(self._records)
            self._records.clear()
            self.payload_bytes = 0
        self._namespace = namespace
        retained = {
            id(record): (record, signature) for record, signature in zip(records, signatures)
        }
        for handle, entry in tuple(self._records.items()):
            current = retained.get(handle)
            if current is None or current[0] is not entry.owner or current[1] != entry.signature:
                self.payload_bytes -= entry.payload_bytes
                self.invalidations += 1
                del self._records[handle]

    def chunk(
        self,
        record: dict[str, Any],
        signature: tuple[Any, ...],
        start: int,
        rows: int,
        dim: int,
        loader: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return private unchanged raw/norm tensors, or None for ordinary fallback."""
        if not self.cap_bytes:
            return None
        entry = self._records.get(id(record))
        if entry is not None and start in entry.chunks:
            self.hits += 1
            return entry.chunks[start]
        self.misses += 1
        size = rows * (dim * 8 + 4)
        if self.payload_bytes + size > self.cap_bytes:
            self.fallbacks += 1
            return None
        raw = loader()
        norms = raw.norm(dim=1)
        actual_size = raw.numel() * raw.element_size() + norms.numel() * norms.element_size()
        if actual_size != size:
            raise ValueError("unexpected reconstructed cache payload")
        if entry is None:
            entry = _Record(record, signature)
            self._records[id(record)] = entry
        entry.chunks[start] = (raw, norms)
        entry.payload_bytes += size
        self.payload_bytes += size
        return raw, norms

    def info(self) -> dict[str, bool | int | float]:
        return dict(
            enabled=bool(self.cap_bytes),
            cap_bytes=self.cap_bytes,
            payload_bytes=self.payload_bytes,
            records=len(self._records),
            chunks=sum(len(entry.chunks) for entry in self._records.values()),
            hits=self.hits,
            misses=self.misses,
            fallbacks=self.fallbacks,
            invalidations=self.invalidations,
            fingerprint_calls=self.fingerprint_calls,
            fingerprint_bytes=self.fingerprint_bytes,
            fingerprint_seconds=self.fingerprint_seconds,
        )


@dataclass(frozen=True, eq=False)
class MemoryView:
    """Borrow one ordered set of records for a synchronous visual search.

    Only operations that also depend on acquired patterns pin that bank. The
    temporal context is deliberately independent of the visual score.
    """

    memory: PackedLife
    records: tuple[dict[str, Any], ...]
    spec: Any
    namespace: tuple
    fingerprints: tuple
    patterns: tuple | None

    @classmethod
    def capture(cls, mind, *, patterns=False):
        memory = mind.memory
        records = tuple(memory.episodes)
        namespace = mind._codec_namespace()
        bank = (mind.bank, mind.bank.config, mind._bank_signature()) if patterns else None
        fingerprints = mind._recall_cache.fingerprint(memory)
        mind._recall_cache.reconcile(
            records, fingerprints, identity=namespace, device=mind.device, dim=mind.codec.dim
        )
        return cls(memory, records, mind.spec, namespace, fingerprints, bank)

    def current(self, mind):
        return (
            mind.memory is self.memory
            and mind.spec == self.spec
            and mind._codec_namespace() == self.namespace
            and len(self.records) == mind.size
            and all(a is b for a, b in zip(self.records, mind.memory.episodes))
            and mind._recall_cache.fingerprint(self.memory) == self.fingerprints
            and (
                self.patterns is None
                or (mind.bank, mind.bank.config, mind._bank_signature()) == self.patterns
            )
        )

    def verify(self, mind, operation):
        mind._ready()
        if not self.current(mind):
            mind.clear_recall_cache()
            raise ValueError(f"retained memory changed during {operation}")
