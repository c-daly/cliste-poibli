"""Read standalone encoded occurrences and exact references to earlier experience."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch

from cliste.core.history import MemoryView
from cliste.core.vector_storage import VectorMember, VectorMemberMetadata


@dataclass(frozen=True)
class LinkedOccurrence:
    """Actual common occurrence ordinals, resolved in a single captured history."""

    index: int
    target: int | None

    def member(self, view: MemoryView) -> VectorMember:
        """Read the encoded member without storing a second copy of its payload."""
        (member,) = view.members(view.whole_at(self.index), stop=1)
        if not isinstance(member, VectorMember):
            raise ValueError("linked occurrence has no represented member")
        return member


def _compatible(
    first: VectorMemberMetadata | None,
    representation: str,
    producer: tuple[str, ...],
    width: int,
) -> bool:
    if first is None or first.representation != representation:
        return False
    if (
        first.producer != producer
        or first.width != width
        or first.dtype != torch.complex64
        or first.packed_bits is not None
        or first.residual
    ):
        raise ValueError("incompatible linked occurrence representation")
    return True


def linked_occurrences(
    view: MemoryView,
    *,
    representation: str,
    producer: tuple[str, ...],
    width: int,
) -> tuple[LinkedOccurrence, ...]:
    """Find a dense represented member alone or linked to one earlier timed whole.

    The representation declares the comparison domain. The producer and width
    identify the compatible encoded evidence. An exact ordinary whole reference
    supplies the optional relationship, independently of its clock value.
    Only entries of this component's representation and layout are interpreted.
    """
    records = []
    for row in range(len(view)):
        first = view.occurrence_member_metadata(row, stop=1)
        if not first or not _compatible(first[0], representation, producer, width):
            continue
        metadata = view.occurrence_member_metadata(row)
        if len(metadata) == 1:
            target = None
        elif len(metadata) == 2 and metadata[1] is None:
            (reference,) = view.members(view.whole_at(row), start=1)
            if not isinstance(reference, torch.Tensor):
                raise ValueError("expected a timed whole reference")
            target = view.occurrence_index(reference)
            if target is None:
                # An unrelated ordinary vector is valid generic encounter
                # content. It does not assert a prior-encounter relationship.
                continue
            if target >= row:
                raise ValueError("linked occurrence requires an earlier timed whole")
        else:
            # More complex encounters may retain the same sensory representation.
            # They remain available through ordinary Memory membership and queries.
            continue
        records.append(LinkedOccurrence(row, target))
    return tuple(records)


def checkpoint_linked_members(
    checkpoint: dict,
    *,
    representation: str,
    producer: tuple[str, ...],
    width: int,
) -> Iterator[torch.Tensor]:
    """Inspect the actual captured checkpoint's eligible linked-member payloads.

    Validate each claimed reference while yielding distinct raw payloads once.
    The serialized common slots are already owned by the checkpoint capture.
    """
    state = checkpoint["state"]
    typed = state.get("typed", {})
    occurrences = state.get("occurrences", ())
    timed = set(occurrences)
    seen: set[int] = set()
    for root in occurrences:
        slots = state["links"][root]
        first = typed.get(slots[0])
        if first is None or first["representation"] != representation:
            continue
        metadata = VectorMemberMetadata.from_state(first)
        if not _compatible(metadata, representation, producer, width):
            continue
        if len(slots) == 2 and slots[1] not in typed:
            target = slots[1]
            if target not in timed:
                continue
            if target >= root:
                raise ValueError("linked occurrence requires an earlier timed whole")
        elif len(slots) != 1:
            continue
        first_slot = slots[0]
        if first_slot not in seen:
            seen.add(first_slot)
            yield first["value"]
