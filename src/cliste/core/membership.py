"""Ordered vector membership and prospective whole identities.

One admission stages all literal states and structural groups before its outer
encounter is published. The same membership links open both kinds of whole.
"""

from collections import ChainMap
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
import math

import torch

from cliste.core.tensors import content_digest
from cliste.core.vector_storage import State, StateStorage, VectorMember, state_digest, state_equal
from cliste.core.vsa import bundle


type Member = State | Sequence[Member]
type IndexedMember = int | tuple[IndexedMember, ...]


@dataclass
class MembershipAdmission:
    added: list[State]
    slots: dict[str, int]
    links: dict[int, tuple[int, ...]]
    rng: torch.Generator
    whole: int

    def at(self, slot: int, storage: StateStorage) -> State:
        return storage.at(slot) if slot < len(storage) else self.added[slot - len(storage)]


def prepare_membership(
    parts: Sequence[Member],
    storage: StateStorage,
    generator: torch.Generator,
) -> MembershipAdmission:
    """Prepare one acyclic membership tree without modifying the live history."""
    new: dict[str, int] = {}
    added: list[State] = []
    links: dict[int, tuple[int, ...]] = {}
    rng = generator.clone_state()

    def index(part: Member) -> IndexedMember:
        if not isinstance(part, (torch.Tensor, VectorMember)):
            return tuple(index(child) for child in part)
        key = state_digest(part)
        slot = storage.slots.get(key, new.get(key))
        if slot is None:
            slot = len(storage) + len(added)
            new[key] = slot
            added.append(part)
        else:
            previous = storage.at(slot) if slot < len(storage) else added[slot - len(storage)]
            if not state_equal(previous, part):
                raise ValueError("different vectors with one digest")
        return slot

    # Reserve every input state before drawing any identity, including a
    # literal from a different memory that coincides with a future RNG draw.
    indexed = tuple(index(part) for part in parts)

    def compose(children: tuple[IndexedMember, ...]) -> int:
        members = tuple(child if isinstance(child, int) else compose(child) for child in children)
        for _ in range(len(storage.slots) + len(new) + 1):
            phase = torch.rand(storage.dense.dim, generator=rng) * (2 * math.pi)
            vector = torch.polar(torch.ones_like(phase), phase)
            key = content_digest(vector)
            if key not in storage.slots and key not in new:
                break
        else:
            raise ValueError("no fresh whole identity")
        whole = len(storage) + len(added)
        new[key] = whole
        added.append(vector)
        links[whole] = members
        return whole

    whole = compose(indexed)
    return MembershipAdmission(added, new, links, rng, whole)


def evidence_slots(
    members: Sequence[int],
    links: Mapping[int, tuple[int, ...]],
    is_group: Callable[[int], bool],
) -> list[int]:
    """Include structural groups and their members, stopping at encountered wholes."""
    seen: set[int] = set()
    evidence: list[int] = []
    pending = list(reversed(members))
    while pending:
        slot = pending.pop()
        if slot in seen:
            continue
        seen.add(slot)
        evidence.append(slot)
        if is_group(slot):
            pending.extend(reversed(links[slot]))
    return evidence


def select_projection(
    draft: MembershipAdmission,
    storage: StateStorage,
    links: dict[int, tuple[int, ...]],
    groups: set[int],
    projection: State | None,
) -> tuple[int, torch.Tensor] | None:
    """Resolve an explicit actual member suitable for the life-width projection."""
    # The common history can be very large. Only traverse reachable structural
    # children rather than copying its entire membership table.
    all_links = ChainMap(draft.links, links)
    evidence = evidence_slots(
        draft.links[draft.whole], all_links, lambda slot: slot in groups or slot in draft.links
    )
    represented = any(isinstance(draft.at(slot, storage), VectorMember) for slot in evidence)
    if projection is None:
        if represented:
            raise ValueError("represented content requires a life-width projection")
        return None
    key = state_digest(projection)
    slot = storage.slots.get(key, draft.slots.get(key))
    if slot is None or slot not in evidence or slot in groups or slot in draft.links:
        raise ValueError("projection must select an actual member of the encounter")
    value = draft.at(slot, storage)
    if not state_equal(value, projection):
        raise ValueError("different projection values with one digest")
    return slot, projection_vector(value, storage.dense.dim)


def projection_vector(value: State, dim: int) -> torch.Tensor:
    """Read the exact chosen content, validating the derived core replay width."""
    vector = value.decoded() if isinstance(value, VectorMember) else value
    if vector.shape != (dim,) or not torch.isfinite(vector.to(torch.complex64)).all():
        raise ValueError("projection needs a finite life-width replay representation")
    return vector


def include_group_scores(
    scores: torch.Tensor, links: Mapping[int, tuple[int, ...]], groups: Set[int]
) -> None:
    """Promote evidence through structural links once in membership order.

    The supplied score matrix belongs to this read. Raw state scores and timed
    encounter references retain their own values outside the structural columns.
    """
    for slot in sorted(groups):
        members = torch.tensor(links[slot], dtype=torch.long, device=scores.device)
        scores[:, slot] = torch.maximum(scores[:, slot], scores.index_select(1, members).amax(1))


def project_members(
    members: Sequence[int],
    links: Mapping[int, tuple[int, ...]],
    is_group: Callable[[int], bool],
    vector_at: Callable[[int], torch.Tensor],
) -> torch.Tensor:
    """Bundle real structural content in group order, retaining multiplicity.

    Shared groups are evaluated once for the projection. A timed encounter
    referenced by identity contributes that state directly.
    """
    projected: dict[int, torch.Tensor] = {}

    def combine(children: Sequence[int]) -> torch.Tensor:
        rows = [projected[slot] if is_group(slot) else vector_at(slot) for slot in children]
        content = rows[0] if len(rows) == 1 else bundle(torch.stack(rows))
        if not torch.isfinite(content).all():
            raise ValueError("nonfinite structural projection")
        return content

    # Links always point to earlier slots, so descendant projections are
    # available before their parents without expanding repeated groups.
    for slot in sorted(slot for slot in evidence_slots(members, links, is_group) if is_group(slot)):
        projected[slot] = combine(links[slot])
    return combine(members)
