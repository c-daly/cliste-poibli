"""Ordinary replay evidence and learned reconsolidation of retained descriptions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import RLock

import torch

from cliste.core.givens import Givens
from cliste.core.history import MemoryView
from cliste.core.host import to_host
from cliste.core.memory import Memory
from cliste.core.rows import Rows
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember, ordinary_rows, state_digest


@dataclass(frozen=True)
class DescriptionRef:
    """The origin of one description, including repeated identical captions."""

    row: int
    member: int
    whole_digest: str
    member_digest: str


class ReplayEvidence:
    """The replay reader's derived rows and revision state over one common Memory."""

    def __init__(self, memory: Memory, *, meanings: bool) -> None:
        settings = memory.context.givens
        if not isinstance(settings, Givens) or type(meanings) is not bool:
            raise ValueError("expected ordinary replay settings")
        if meanings and settings.innate_sha256 is None:
            raise ValueError("scene evidence requires a declared innate model")
        self.memory = memory
        self._dim = memory.dim
        self._device = memory.context.device
        mode = "words" if settings.word_space else "letters"
        self.description_representation = f"cliste.replay.description.v1:{settings.seed}:{mode}"
        self._description_producer = ("cliste.core.text.Units:v1", str(settings.seed), mode)
        model = settings.innate_sha256
        self.scene_representation = None if model is None else f"cliste.replay.scene.v1:{model}"
        self._scene_producer = () if model is None else (model,)
        self._scenes = Rows(self._dim, self._device) if meanings else None
        self._descriptions = Rows(self._dim, self._device)
        self._references: list[DescriptionRef] = []
        self._revisions: dict[DescriptionRef, torch.Tensor] = {}
        self._watermark = 0
        self._lock = RLock()

    def _description_rows(self, value: torch.Tensor, count: int | None = None) -> torch.Tensor:
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 2
            or (count is not None and len(value) != count)
        ):
            raise ValueError("expected aligned description rows")
        return ordinary_rows(value, self._dim, allow_empty=True)

    def _description_member(self, value: torch.Tensor) -> VectorMember:
        return VectorMember(value, self.description_representation, self._description_producer)

    def admission_members(
        self, meaning: torch.Tensor | None, descriptions: torch.Tensor | None
    ) -> tuple[VectorMember, ...]:
        """Prepare the actual scene and ordered text encodings for one admission."""
        if (meaning is None) != (self._scenes is None):
            raise ValueError("a moment's meaning is written exactly when episodes keep meanings")
        members = []
        if meaning is not None:
            if not isinstance(meaning, torch.Tensor) or meaning.shape != (self._dim,):
                raise ValueError("expected one life-width scene vector")
            assert self.scene_representation is not None
            members.append(
                VectorMember(
                    to_host(ordinary_rows(meaning, self._dim)[0]),
                    self.scene_representation,
                    self._scene_producer,
                )
            )
        if descriptions is not None:
            members.extend(
                self._description_member(row)
                for row in to_host(self._description_rows(descriptions))
            )
        return tuple(members)

    def _finish_device_write(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.current_stream(self._device).synchronize()

    def _sync(self, view: MemoryView | None = None) -> None:
        """Extend the derived views from one captured suffix, after validating every row."""
        with self._lock:
            if view is None:
                count = len(self.memory)
                if count == self._watermark:
                    return
                view = self.memory._represented_view()
            elif not view.belongs_to(self.memory):
                raise ValueError("replay evidence belongs to a different Memory")
            if view is not None:
                count = len(view)
            if count < self._watermark:
                raise ValueError("replay evidence requires its original retained prefix")
            if count == self._watermark:
                return
            scenes = None if self._scenes is None else self._scenes.fork()
            descriptions = self._descriptions.fork()
            refs: list[DescriptionRef] = []
            try:
                if scenes is not None:
                    scenes.reserve(count)
                    scenes.buf[scenes.n : count].zero_()
                    scenes.n = count
                if view is not None:
                    for row in range(self._watermark, count):
                        seen_scene = False
                        whole = None
                        whole_digest = ""
                        for position, item in enumerate(view.occurrence_member_metadata(row)):
                            if item is None:
                                continue
                            is_scene = item.representation == self.scene_representation
                            is_description = item.representation == self.description_representation
                            if not (is_scene or is_description):
                                continue
                            producer = (
                                self._scene_producer if is_scene else self._description_producer
                            )
                            if (
                                item.width != self._dim
                                or item.dtype != torch.complex64
                                or item.packed_bits is not None
                                or item.residual
                                or item.producer != producer
                            ):
                                raise ValueError("invalid replay evidence representation")
                            if is_scene and (seen_scene or scenes is None):
                                raise ValueError("duplicate or unexpected replay scene")
                            if whole is None:
                                whole = view.whole_at(row)
                                whole_digest = content_digest(whole)
                            (member,) = view.members(whole, start=position, stop=position + 1)
                            assert isinstance(member, VectorMember)
                            assert isinstance(member.value, torch.Tensor)
                            if is_scene:
                                assert scenes is not None
                                scenes.buf[row] = member.value
                                seen_scene = True
                            else:
                                descriptions.n = descriptions.stage(member.value[None], 1)
                                refs.append(
                                    DescriptionRef(
                                        row, position, whole_digest, state_digest(member)
                                    )
                                )
            finally:
                self._finish_device_write()
            self._references.extend(refs)
            self._scenes = scenes
            self._descriptions = descriptions
            self._watermark = count

    def validate(self) -> None:
        """Validate this replay component against the current shared history."""
        self._sync()

    @property
    def scene_rows(self) -> torch.Tensor:
        self._sync()
        if self._scenes is None:
            raise ValueError("these episodes keep no meanings")
        return self._scenes.rows

    @property
    def description_rows(self) -> torch.Tensor:
        self._sync()
        return self._descriptions.rows

    def replace_descriptions(self, new: torch.Tensor) -> None:
        """Publish learned rewrites, leaving every original description in Memory."""
        with self._lock:
            self._sync()
            owned = to_host(self._description_rows(new, len(self._references)))
            revisions = {
                ref: value.clone()
                for ref, value in zip(self._references, owned, strict=True)
                if state_digest(self._description_member(value)) != ref.member_digest
            }
            updated = Rows(self._dim, self._device)
            updated.n = updated.stage(owned, len(self._references))
            self._finish_device_write()
            self._descriptions = updated
            self._revisions = revisions

    def revision_state(self) -> dict | None:
        """Export only learned replacements with receipts for their real source members."""
        with self._lock:
            self._sync()
            if not self._references:
                return None
            return {
                "schema": 1,
                "description_count": len(self._references),
                "records": [
                    {**asdict(ref), "vector": to_host(self._revisions[ref])}
                    for ref in self._references
                    if ref in self._revisions
                ],
            }

    def restore_revisions(self, state: dict | None, *, view: MemoryView | None = None) -> None:
        """Validate and install learned revisions against the actual source prefix."""
        with self._lock:
            self._sync(view)
            if not self._references:
                if state is not None:
                    raise ValueError("unexpected description revision state")
                return
            if (
                not isinstance(state, dict)
                or set(state) != {"schema", "description_count", "records"}
                or type(state["schema"]) is not int
                or state["schema"] != 1
                or type(state["description_count"]) is not int
                or state["description_count"] != len(self._references)
                or not isinstance(state["records"], list)
            ):
                raise ValueError("invalid description revision state or source count")
            indices = {ref: i for i, ref in enumerate(self._references)}
            revisions: dict[DescriptionRef, torch.Tensor] = {}
            for record in state["records"]:
                if (
                    not isinstance(record, dict)
                    or set(record) != {"row", "member", "whole_digest", "member_digest", "vector"}
                    or type(record["row"]) is not int
                    or type(record["member"]) is not int
                    or type(record["whole_digest"]) is not str
                    or type(record["member_digest"]) is not str
                ):
                    raise ValueError("invalid description revision receipt")
                ref = DescriptionRef(
                    record["row"], record["member"], record["whole_digest"], record["member_digest"]
                )
                if ref not in indices or ref in revisions:
                    raise ValueError("duplicate or foreign description revision source")
                value = record["vector"]
                if not isinstance(value, torch.Tensor) or value.shape != (self._dim,):
                    raise ValueError("invalid description revision vector")
                owned = to_host(ordinary_rows(value, self._dim)[0])
                if state_digest(self._description_member(owned)) == ref.member_digest:
                    raise ValueError("description revision duplicates original source")
                revisions[ref] = owned

            # Existing revisions are removed only after all incoming receipts have
            # passed validation. Sources without a new override regain their exact
            # admission vector from the immutable encounter members.
            updated = Rows(self._dim, self._device)
            updated.n = updated.stage(self._descriptions.rows, len(self._references))
            removed = self._revisions.keys() - revisions.keys()
            if removed:
                if view is None:
                    view = self.memory.read_view()
                for ref in removed:
                    whole = view.whole_at(ref.row)
                    (member,) = view.members(whole, start=ref.member, stop=ref.member + 1)
                    assert isinstance(member, VectorMember) and isinstance(
                        member.value, torch.Tensor
                    )
                    updated.buf[indices[ref]] = member.value
            for ref, vector in revisions.items():
                updated.buf[indices[ref]] = vector
            self._finish_device_write()
            self._descriptions = updated
            self._revisions = revisions
