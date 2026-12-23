"""Bounded, disposable reconstructed regions; durable vectors remain authoritative.

Common history holds immutable retained members, so a captured prefix can be searched
and cached using its stable record identities.
"""

from collections.abc import Callable, Sequence
from bisect import bisect_left
from dataclasses import dataclass, field
import time
from typing import Any

import torch

from cliste.life.visual.history import NativeHistoryRead, NativeHistoryStore, NativeRecordRef

type Record = dict[str, Any] | NativeRecordRef
type RecordKey = int | tuple[object, int]


def _record_key(record: Record) -> RecordKey:
    return record.cache_key if isinstance(record, NativeRecordRef) else id(record)


@dataclass
class _Record:
    # A legacy record remains pinned to prevent reuse of its Python object ID.
    # Common keys contain an immutable history identity, and retaining their
    # record reference would keep an entire older view and its buffers alive.
    owner: dict[str, Any] | None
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
        self._records: dict[RecordKey, _Record] = {}
        self._namespace: tuple[Any, ...] | None = None
        self.payload_bytes = 0
        self.hits = self.misses = self.fallbacks = self.invalidations = 0
        self.fingerprint_calls = self.fingerprint_bytes = 0
        self.fingerprint_seconds = 0.0

    def fingerprint(
        self,
        memory: NativeHistoryStore,
        *,
        records: Sequence[NativeRecordRef] | None = None,
    ) -> tuple[tuple[Any, ...], ...]:
        started = time.perf_counter()
        captured = memory.records_in_view() if records is None else records
        signatures: tuple[tuple[Any, ...], ...] = tuple(record.cache_key for record in captured)
        self.fingerprint_calls += 1
        self.fingerprint_seconds += time.perf_counter() - started
        return signatures

    def history_current(self, reader: NativeHistoryRead, memory: NativeHistoryStore) -> bool:
        """Validate immutable history identity and watermark, without reading content bytes."""
        started = time.perf_counter()
        current = (
            reader.allowed_identities == memory.allowed_identities
            and reader.codec.identity == memory.codec.identity
            and reader.view.is_current(memory.history)
        )
        self.fingerprint_calls += 1
        self.fingerprint_seconds += time.perf_counter() - started
        return current

    def reconcile(
        self,
        records: Sequence[Record],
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
            _record_key(record): (record, signature)
            for record, signature in zip(records, signatures)
        }
        for handle, entry in tuple(self._records.items()):
            current = retained.get(handle)
            if (
                current is None
                or (entry.owner is not None and current[0] is not entry.owner)
                or current[1] != entry.signature
            ):
                self.payload_bytes -= entry.payload_bytes
                self.invalidations += 1
                del self._records[handle]

    def chunk(
        self,
        record: Record,
        signature: tuple[Any, ...],
        start: int,
        rows: int,
        dim: int,
        loader: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return private unchanged raw/norm tensors, or None for ordinary fallback."""
        if not self.cap_bytes:
            return None
        handle = _record_key(record)
        entry = self._records.get(handle)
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
            entry = _Record(None if isinstance(record, NativeRecordRef) else record, signature)
            self._records[handle] = entry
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

    memory: NativeHistoryStore
    records: tuple[NativeRecordRef, ...]
    spec: Any
    namespace: tuple
    fingerprints: tuple
    patterns: tuple | None
    history: NativeHistoryRead

    @property
    def indices(self) -> tuple[int, ...]:
        """Actual common ordinals aligned with the compact eligible records."""
        return self.history.eligible_indices

    @property
    def row_count(self) -> int:
        return len(self.history)

    def record_at(self, index: int) -> NativeRecordRef:
        """Find a captured visual record by its actual common encounter ordinal."""
        if type(index) is not int or not 0 <= index < self.row_count:
            raise IndexError("unknown native encounter")
        position = bisect_left(self.indices, index)
        if position >= len(self.indices) or self.indices[position] != index:
            raise ValueError("occurrence does not contain a native visual encounter")
        return self.records[position]

    @classmethod
    def capture(cls, mind, *, patterns=False):
        with mind._writer_lock:
            memory = mind.perception.history
            namespace = mind.perception._codec_namespace()
            bank = (
                (
                    mind.perception.bank,
                    mind.perception.bank.config,
                    mind.perception._bank_signature(),
                )
                if patterns
                else None
            )
            history = memory.read_view()
            records = memory.records_in_view(history)
            fingerprints = mind.perception._recall_cache.fingerprint(memory, records=records)
            mind.perception._recall_cache.reconcile(
                records,
                fingerprints,
                identity=namespace,
                device=mind.device,
                dim=mind.perception.codec.dim,
            )
            return cls(
                memory, records, mind.perception.spec, namespace, fingerprints, bank, history
            )

    def current(self, mind):
        if (
            mind.perception.history is not self.memory
            or mind.perception.spec != self.spec
            or mind.perception._codec_namespace() != self.namespace
        ):
            return False
        current = mind.perception._recall_cache.history_current(
            self.history, mind.perception.history
        )
        return current and (
            self.patterns is None
            or (
                mind.perception.bank,
                mind.perception.bank.config,
                mind.perception._bank_signature(),
            )
            == self.patterns
        )

    def verify(self, mind, operation):
        mind._ready()
        if not self.current(mind):
            mind.perception.clear_recall_cache()
            raise ValueError(f"retained memory changed during {operation}")
