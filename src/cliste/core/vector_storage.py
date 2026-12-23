"""Exact vector storage and compatible full-vector comparisons in one slot space.

Ordinary life-width states occupy a dense column. Represented vectors occupy
logical slots in that same history and retain their declared payloads.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from types import MappingProxyType

import torch

from cliste.core.host import copy_state
from cliste.core.packing import dequantize
from cliste.core.predictor import PredictorBank
from cliste.core.rows import Rows
from cliste.core.similarity import cosine
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes


_SCORE_ELEMENTS = 2**24
_COMPLEX_TYPES = (torch.complex64, torch.complex128)


def _owned(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().contiguous().resolve_conj().resolve_neg().clone()


@dataclass(frozen=True)
class PackedVector:
    """One retained direct-quantized vector, including its original scale."""

    coordinates: torch.Tensor
    scale: torch.Tensor
    bits: int

    def __post_init__(self) -> None:
        self.decoded()

    def decoded(self) -> torch.Tensor:
        if (
            not isinstance(self.coordinates, torch.Tensor)
            or self.coordinates.layout != torch.strided
            or self.coordinates.ndim != 1
            or not isinstance(self.scale, torch.Tensor)
            or self.scale.layout != torch.strided
            or self.scale.ndim != 0
        ):
            raise ValueError("expected packed vector coordinates and a scalar scale")
        return dequantize(self.coordinates[None], self.scale[None], self.bits)[0].detach()

    @property
    def width(self) -> int:
        return self.coordinates.numel() // 2 if self.bits == 8 else self.coordinates.numel()

    def owned(self) -> PackedVector:
        return PackedVector(_owned(self.coordinates), _owned(self.scale), self.bits)

    def _state(self) -> dict:
        return dict(coordinates=self.coordinates, scale=self.scale, bits=self.bits)

    @classmethod
    def from_state(cls, state: dict) -> PackedVector:
        if not isinstance(state, dict) or set(state) != {"coordinates", "scale", "bits"}:
            raise ValueError("invalid packed vector fields")
        return cls(**state)


@dataclass(frozen=True, init=False, eq=False)
class ResidualVector:
    """An exact packed residual with its immutable composition dependency."""

    _residual: PackedVector
    predictor: PredictorBank
    _references: torch.Tensor

    def __init__(
        self, residual: PackedVector, predictor: PredictorBank, references: torch.Tensor
    ) -> None:
        if (
            not isinstance(residual, PackedVector)
            or not isinstance(predictor, PredictorBank)
            or residual.width != predictor.width
            or not isinstance(references, torch.Tensor)
            or references.layout != torch.strided
        ):
            raise ValueError("invalid residual vector or predictor dependency")
        # Own and validate the payload once. Subsequent member readbacks can
        # share this immutable record without recomposing the entire base.
        object.__setattr__(self, "_residual", residual.owned())
        object.__setattr__(self, "predictor", predictor)
        object.__setattr__(self, "_references", _owned(references))
        self.decoded()

    @property
    def width(self) -> int:
        return self._residual.width

    @property
    def residual(self) -> PackedVector:
        return self._residual.owned()

    @property
    def references(self) -> torch.Tensor:
        return self._references.clone()

    def decoded(self) -> torch.Tensor:
        value = self._residual.decoded()
        value += self.predictor.compose(self._references)
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite reconstructed residual vector")
        return value

    def owned(self, predictor: PredictorBank | None = None) -> ResidualVector:
        if predictor is None or self.predictor is predictor:
            return self
        if not self.predictor.same(predictor):
            raise ValueError("predictor dependency would change reconstructed residual")
        # Equal immutable banks have identical operands. Intern the reference
        # without reconstructing or copying an already-validated residual.
        result = copy(self)
        object.__setattr__(result, "predictor", predictor)
        return result

    def _state(self, *, inline_predictor: bool = False) -> dict:
        return dict(
            residual=self._residual._state(),
            predictor=self.predictor._state() if inline_predictor else self.predictor.identity,
            references=self._references,
        )

    @classmethod
    def from_state(
        cls, state: dict, predictors: Mapping[str, PredictorBank] | None = None
    ) -> ResidualVector:
        if not isinstance(state, dict) or set(state) != {"residual", "predictor", "references"}:
            raise ValueError("invalid residual vector fields")
        raw = state["predictor"]
        if predictors is None:
            predictor = PredictorBank.from_state(raw)
        else:
            if type(raw) is not str or raw not in predictors:
                raise ValueError("missing predictor dependency")
            predictor = predictors[raw]
        return cls(PackedVector.from_state(state["residual"]), predictor, state["references"])


@dataclass(frozen=True)
class VectorMemberMetadata:
    """Immutable representation information without retained tensor payloads."""

    representation: str
    producer: tuple[str, ...]
    width: int
    dtype: torch.dtype
    packed_bits: int | None
    residual: bool

    @classmethod
    def from_state(cls, state: dict) -> VectorMemberMetadata:
        """Describe an already validated checkpoint member without reconstructing it."""
        value = state["value"]
        residual = isinstance(value, dict) and "residual" in value
        payload = value["residual"] if residual else value
        if isinstance(payload, dict):
            bits = payload["bits"]
            coordinates = payload["coordinates"]
            width = coordinates.numel() // 2 if bits == 8 else coordinates.numel()
            dtype = torch.complex64
        else:
            bits = None
            width = payload.numel()
            dtype = payload.dtype
        return cls(state["representation"], state["producer"], width, dtype, bits, residual)


@dataclass(frozen=True)
class VectorMember:
    """An actual retained vector in a caller-declared comparison representation.

    Producer identifies its source. Callers declare compatibility using the
    representation; comparisons also require matching width and dtype.
    """

    value: torch.Tensor | PackedVector | ResidualVector
    representation: str
    producer: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self._validate_metadata()
        if isinstance(self.value, PackedVector):
            self.value.decoded()
        elif not isinstance(self.value, ResidualVector):
            self._validate_dense()

    def _validate_metadata(self) -> None:
        if (
            type(self.representation) is not str
            or not self.representation.strip()
            or type(self.producer) is not tuple
            or any(type(item) is not str or not item.strip() for item in self.producer)
        ):
            raise ValueError("expected an explicit representation and producer identifiers")

    def _validate_dense(self) -> None:
        if (
            not isinstance(self.value, torch.Tensor)
            or self.value.layout != torch.strided
            or self.value.dtype not in _COMPLEX_TYPES
            or self.value.ndim != 1
            or not self.value.numel()
            or not torch.isfinite(self.value).all()
        ):
            raise ValueError("expected a finite one-dimensional complex64 or complex128 vector")

    @property
    def width(self) -> int:
        if isinstance(self.value, (PackedVector, ResidualVector)):
            return self.value.width
        return self.value.numel()

    @property
    def dtype(self) -> torch.dtype:
        if isinstance(self.value, (PackedVector, ResidualVector)):
            return torch.complex64
        return self.value.dtype

    @property
    def comparison_key(self) -> tuple[str, int, torch.dtype]:
        return self.representation, self.width, self.dtype

    def metadata(self) -> VectorMemberMetadata:
        """Describe the stored vector without returning or reconstructing payloads."""
        packed = self.value._residual if isinstance(self.value, ResidualVector) else self.value
        return VectorMemberMetadata(
            self.representation,
            self.producer,
            self.width,
            self.dtype,
            packed.bits if isinstance(packed, PackedVector) else None,
            isinstance(self.value, ResidualVector),
        )

    def decoded(self) -> torch.Tensor:
        """Return a detached copy of the actual complete retained vector."""
        self._validate_metadata()
        if isinstance(self.value, (PackedVector, ResidualVector)):
            return self.value.decoded()
        self._validate_dense()
        return self.value.detach().clone()

    def owned(self, predictor: PredictorBank | None = None) -> VectorMember:
        value: torch.Tensor | PackedVector | ResidualVector
        if isinstance(self.value, ResidualVector):
            value = self.value.owned(predictor)
        elif isinstance(self.value, PackedVector):
            value = self.value.owned()
        else:
            value = _owned(self.value)
        return VectorMember(value, self.representation, self.producer)

    def _state(self, *, inline_predictor: bool = False) -> dict:
        value: torch.Tensor | dict
        if isinstance(self.value, ResidualVector):
            value = self.value._state(inline_predictor=inline_predictor)
        elif isinstance(self.value, PackedVector):
            value = self.value._state()
        else:
            value = self.value
        return dict(representation=self.representation, producer=self.producer, value=value)

    def state(self) -> dict:
        if isinstance(self.value, ResidualVector):
            return copy_state(self._state(inline_predictor=True))
        return self.owned()._state()

    @classmethod
    def from_state(
        cls, state: dict, predictors: Mapping[str, PredictorBank] | None = None
    ) -> VectorMember:
        if not isinstance(state, dict) or set(state) != {"representation", "producer", "value"}:
            raise ValueError("invalid represented vector fields")
        value = state["value"]
        if isinstance(value, dict):
            if "predictor" in value:
                value = ResidualVector.from_state(value, predictors)
            else:
                value = PackedVector.from_state(value)
        return cls(value, state["representation"], state["producer"]).owned()


type State = torch.Tensor | VectorMember


def state_digest(value: State) -> str:
    """Legacy dense hashes remain the hashes of the ordinary vectors themselves."""
    return content_digest(value._state() if isinstance(value, VectorMember) else value)


def state_equal(left: State, right: State) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return byte_equal(left, right)
    if not isinstance(left, VectorMember) or not isinstance(right, VectorMember):
        return False
    if left.representation != right.representation or left.producer != right.producer:
        return False
    a, b = left.value, right.value
    if isinstance(a, ResidualVector) and isinstance(b, ResidualVector):
        return (
            a.predictor.same(b.predictor)
            and byte_equal(a._references, b._references)
            and _packed_equal(a._residual, b._residual)
        )
    if isinstance(a, PackedVector) and isinstance(b, PackedVector):
        return _packed_equal(a, b)
    return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and byte_equal(a, b)


def _packed_equal(a: PackedVector, b: PackedVector) -> bool:
    return (
        a.bits == b.bits
        and byte_equal(a.coordinates, b.coordinates)
        and byte_equal(a.scale.reshape(1), b.scale.reshape(1))
    )


def ordinary_rows(value: torch.Tensor, dim: int, *, allow_empty: bool = False) -> torch.Tensor:
    """Validate and normalize ordinary rows using bounded finite-value checks."""
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.dtype != torch.complex64
        or value.ndim not in (1, 2)
        or value.shape[-1] != dim
        or (not allow_empty and not value.numel())
    ):
        raise ValueError(f"expected finite complex64 vectors of width {dim}")
    rows = value.detach().reshape(-1, dim).contiguous().resolve_conj().resolve_neg()
    for block in rows.split(max(1, 2**20 // dim)):
        if not torch.isfinite(block).all():
            raise ValueError(f"expected finite complex64 vectors of width {dim}")
    return rows


def _stable_unit(vectors: torch.Tensor) -> torch.Tensor:
    """Normalize every nonzero finite vector without squaring its original scale."""
    scale = torch.maximum(vectors.real.abs(), vectors.imag.abs()).amax(dim=1, keepdim=True)
    scale = scale.where(scale > 0, 1)
    # Component-wise real division avoids overflow and underflow in complex
    # magnitudes even for coordinates near either limit of complex128.
    scaled = torch.complex(vectors.real / scale, vectors.imag / scale)
    norms = scaled.norm(dim=-1, keepdim=True)
    return scaled / norms.where(norms > 0, 1)


class _StateReader:
    """Common logical slot reads for live storage and a captured prefix."""

    dim: int
    typed: Mapping[int, VectorMember]
    slots: Mapping[str, int]
    _typed_slots: Sequence[int]

    @property
    def dense_rows(self) -> torch.Tensor:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.dense_rows) + len(self.typed)

    def at(self, slot: int) -> State:
        """Resolve a logical slot internally, without cloning its owned value."""
        if type(slot) is not int or not 0 <= slot < len(self):
            raise ValueError("invalid state slot")
        if slot in self.typed:
            return self.typed[slot]
        return self.dense_rows[slot - bisect_left(self._typed_slots, slot)]

    def tensor_at(self, slot: int) -> torch.Tensor:
        value = self.at(slot)
        if isinstance(value, VectorMember):
            raise ValueError("represented member has a distinct vector representation")
        return value

    def tensor_rows(self, slots: torch.Tensor) -> torch.Tensor:
        if not self.typed:
            return self.dense_rows.index_select(0, slots)
        if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected one-dimensional integer state slots")
        indices = slots.to(device="cpu", dtype=torch.long)
        if ((indices < 0) | (indices >= len(self))).any():
            raise ValueError("invalid state slot")
        typed = torch.tensor(self._typed_slots, dtype=torch.long)
        offsets = torch.searchsorted(typed, indices)
        if (typed[offsets.clamp(max=len(typed) - 1)] == indices).any():
            raise ValueError("represented members require typed readback")
        return self.dense_rows.index_select(0, indices - offsets)

    def members(self, slots: Sequence[int]) -> tuple[State, ...]:
        return tuple(self._owned_at(slot) for slot in slots)

    def iter_states(self) -> Iterator[State]:
        return (self._owned_at(slot) for slot in range(len(self)))

    def _owned_at(self, slot: int) -> State:
        value = self.at(slot)
        return value.owned() if isinstance(value, VectorMember) else value.clone()

    def _dense_slots(self) -> torch.Tensor:
        mask = torch.ones(len(self), dtype=torch.bool)
        mask[list(self._typed_slots)] = False
        return mask.nonzero().flatten()

    def _ordinary_scores(
        self, cues: torch.Tensor, device: torch.device | str | None, block_elements: int
    ) -> torch.Tensor:
        rows = ordinary_rows(cues, self.dim)
        if (rows.abs().amax(1) == 0).any():
            raise ValueError("a zero cue has no direction")
        dense = self.dense_rows
        if not len(dense):
            return torch.empty((len(rows), 0), dtype=torch.float64)
        query = rows.to(cues.device if device is None else device, torch.complex128)
        width = max(1, block_elements // self.dim)
        blocks = [
            cosine(query, block.to(query)).clamp_(-1, 1).cpu() for block in dense.split(width)
        ]
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, 1)

    def scores(
        self,
        cues: torch.Tensor | Sequence[State],
        *,
        device: torch.device | str | None = None,
        block_elements: int = _SCORE_ELEMENTS,
    ) -> torch.Tensor:
        """Score full compatible states in logical slot order, using -inf otherwise."""
        if isinstance(cues, torch.Tensor):
            raw = self._ordinary_scores(cues, device, block_elements)
            if not self.typed:
                return raw
            result = raw.new_full((len(raw), len(self)), -torch.inf)
            result[:, self._dense_slots()] = raw
            return result
        if not isinstance(cues, Sequence) or not len(cues):
            raise ValueError("expected one or more state cues")
        ordinary: dict[int, torch.Tensor] = {}
        typed: dict[tuple[str, int, torch.dtype], dict[int, torch.Tensor]] = defaultdict(dict)
        for i, cue in enumerate(cues):
            if isinstance(cue, VectorMember):
                value = cue.decoded()
                if not torch.any(value != 0):
                    raise ValueError("a zero cue has no direction")
                typed[cue.comparison_key][i] = value
            else:
                rows = ordinary_rows(cue, self.dim)
                if len(rows) != 1:
                    raise ValueError("expected one vector per cue")
                ordinary[i] = rows[0]

        result = torch.full((len(cues), len(self)), -torch.inf, dtype=torch.float64)
        if ordinary:
            target = next(iter(ordinary.values())).device if device is None else device
            rows = torch.stack([value.to(target) for value in ordinary.values()])
            result[torch.tensor(list(ordinary))[:, None], self._dense_slots()] = (
                self._ordinary_scores(rows, target, block_elements)
            )
        candidates: dict[tuple[str, int, torch.dtype], list[int]] = defaultdict(list)
        for slot, member in self.typed.items():
            candidates[member.comparison_key].append(slot)
        for key, group in typed.items():
            target = next(iter(group.values())).device if device is None else device
            query = torch.stack([value.to(target, torch.complex128) for value in group.values()])
            query = _stable_unit(query)
            query_rows = torch.tensor(list(group))[:, None]
            slots = candidates[key]
            block = max(1, block_elements // key[1])
            for start in range(0, len(slots), block):
                indices = slots[start : start + block]
                values = torch.stack([self.typed[slot].decoded().to(query) for slot in indices])
                scores = (query @ _stable_unit(values).conj().T).real.clamp_(-1, 1)
                result[query_rows, torch.tensor(indices)] = scores.cpu()
        return result


@dataclass(frozen=True, eq=False)
class StateReadView(_StateReader):
    """A captured slot prefix. Internal tensor reads borrow immutable stored rows."""

    dim: int
    _dense_rows: torch.Tensor
    typed: Mapping[int, VectorMember]
    slots: Mapping[str, int]
    _typed_slots: tuple[int, ...]

    @property
    def dense_rows(self) -> torch.Tensor:
        return self._dense_rows


class StateStorage(_StateReader):
    """One logical slot directory backed by dense rows and represented payloads."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.dense = Rows(dim)
        self.typed: dict[int, VectorMember] = {}
        self._typed_slots: list[int] = []
        self.slots: dict[str, int] = {}
        self._predictors: dict[str, PredictorBank] = {}

    @property
    def dense_rows(self) -> torch.Tensor:
        return self.dense.rows

    def __len__(self) -> int:
        return len(self.dense) + len(self.typed)

    def read_view(self) -> StateReadView:
        """Capture a published prefix while the owner holds its admission lock.

        Rows only writes unused capacity and replaces its buffer on growth, so
        this slice keeps its original storage and length without copying values.
        Typed records and predictor dependencies are already retained and owned.
        """
        return StateReadView(
            self.dim,
            self.dense.rows,
            MappingProxyType(self.typed.copy()),
            MappingProxyType(self.slots.copy()),
            tuple(self._typed_slots),
        )

    def fork(self) -> StateStorage:
        """Stage a batch while sharing the published vector payloads."""
        staged = copy(self)
        staged.dense = self.dense.fork()
        staged.typed = self.typed.copy()
        staged._typed_slots = self._typed_slots.copy()
        staged.slots = self.slots.copy()
        staged._predictors = self._predictors.copy()
        return staged

    def stage(self, added: Sequence[State]) -> tuple[int, dict[int, VectorMember]]:
        """Prepare backing rows and typed records while retaining published lengths."""
        rows = []
        typed = {}
        pending: dict[str, PredictorBank] = {}
        for offset, value in enumerate(added):
            if isinstance(value, VectorMember):
                canonical = None
                if isinstance(value.value, ResidualVector):
                    bank = value.value.predictor
                    canonical = self._predictors.get(bank.identity, pending.get(bank.identity))
                    if canonical is None:
                        canonical = pending[bank.identity] = bank
                    elif not canonical.same(bank):
                        raise ValueError("different predictor banks with one digest")
                typed[len(self) + offset] = value.owned(canonical)
            else:
                if not isinstance(value, torch.Tensor) or value.ndim != 1:
                    raise ValueError("expected a single ordinary state vector")
                rows.append(ordinary_rows(value, self.dim)[0].cpu())
        length = self.dense.stage(torch.stack(rows)) if rows else len(self.dense)
        return length, typed

    def publish(
        self, dense_length: int, typed_delta: dict[int, VectorMember], new_slots: Mapping[str, int]
    ) -> None:
        """Publish a prepared storage delta as part of the membership transaction."""
        self.dense.n = dense_length
        self.typed.update(typed_delta)
        self._typed_slots.extend(typed_delta)
        self.slots.update(new_slots)
        for member in typed_delta.values():
            if isinstance(member.value, ResidualVector):
                bank = member.value.predictor
                self._predictors[bank.identity] = bank

    def snapshot_fields(self) -> dict:
        fields: dict = {"vectors": self.dense.rows.clone()}
        if self.typed:
            fields["typed"] = {
                slot: copy_state(member._state()) for slot, member in self.typed.items()
            }
        if self._predictors:
            fields["predictors"] = {
                key: self._predictors[key].state() for key in sorted(self._predictors)
            }
        return fields

    def payload_bytes(self) -> int:
        """Count logical state tensors and shared dependencies without copying them."""
        return (
            tensor_bytes(self.dense.rows)
            + sum(tensor_bytes(member._state()) for member in self.typed.values())
            + sum(tensor_bytes(bank._state()) for bank in self._predictors.values())
        )

    @classmethod
    def from_state(
        cls,
        dim: int,
        vectors: torch.Tensor,
        typed: dict[int, dict] | None = None,
        predictors: dict[str, dict] | None = None,
    ) -> StateStorage:
        if not isinstance(vectors, torch.Tensor) or vectors.ndim != 2:
            raise ValueError("invalid memory vector column")
        result = cls(dim)
        result.dense.n = result.dense.stage(ordinary_rows(vectors, dim, allow_empty=True))
        if predictors is not None:
            if (
                not isinstance(predictors, dict)
                or not predictors
                or any(type(key) is not str for key in predictors)
                or list(predictors) != sorted(predictors)
            ):
                raise ValueError("invalid predictor dependencies")
            for identity, record in predictors.items():
                bank = PredictorBank.from_state(record)
                if identity != bank.identity:
                    raise ValueError("predictor dependency digest mismatch")
                result._predictors[identity] = bank
        if typed is not None:
            if (
                not isinstance(typed, dict)
                or any(type(slot) is not int for slot in typed)
                or list(typed) != sorted(typed)
                or any(slot < 0 or slot >= len(vectors) + len(typed) for slot in typed)
            ):
                raise ValueError("invalid represented state slots")
            result.typed = {
                slot: VectorMember.from_state(record, result._predictors)
                for slot, record in typed.items()
            }
            result._typed_slots = list(typed)
        used = {
            member.value.predictor.identity
            for member in result.typed.values()
            if isinstance(member.value, ResidualVector)
        }
        if used != result._predictors.keys():
            raise ValueError("unreferenced predictor dependency")
        for slot in range(len(result)):
            key = state_digest(result.at(slot))
            if key in result.slots:
                raise ValueError("duplicate state")
            result.slots[key] = slot
        return result
