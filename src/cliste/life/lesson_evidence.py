"""Admit learned examples and resolve their exact common-memory receipts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from cliste.core.history import MemoryView
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import State, VectorMember

if TYPE_CHECKING:
    from cliste.core.mind import Mind


class LessonEvidence:
    """A learned operation's reference to actual encoded examples in one life."""

    def __init__(self, mind: Mind) -> None:
        self.mind = mind
        self.history = mind.memory

    def _view(self, view: MemoryView | None = None) -> MemoryView:
        if self.mind.memory is not self.history:
            raise ValueError("lesson evidence belongs to a different learner history")
        captured = self.history.read_view() if view is None else view
        if not captured.belongs_to(self.history):
            raise ValueError("lesson evidence view belongs to a different learner history")
        return captured

    @staticmethod
    def _digest(whole: torch.Tensor, members: Sequence[State]) -> str:
        values = [
            member.state() if isinstance(member, VectorMember) else member for member in members
        ]
        return content_digest((whole, values))

    @torch.no_grad()
    def admit(self, members: Sequence[VectorMember], *, related: Sequence[int] = ()) -> dict:
        """Retain actual encoded examples and optional earlier encounter references."""
        if not members or any(not isinstance(member, VectorMember) for member in members):
            raise ValueError("lesson evidence requires encoded members")
        if members[0].width != self.history.dim:
            raise ValueError("lesson evidence projection requires the learner width")
        with self.mind._writer_lock:
            view = self._view()
            if any(type(row) is not int or not 0 <= row < len(view) for row in related):
                raise ValueError("lesson evidence requires actual earlier encounters")
            parts: list[State] = [*members, *(view.whole_at(row) for row in related)]
            row = self.mind.admit_encoded(
                parts,
                ticks=0,
                projection=members[0],
                select_working=False,
                expected_start=view.watermark,
            )
            retained = self.history.read_view()
            whole = retained.whole_at(row)
            return dict(row=row, digest=self._digest(whole, retained.members(whole)))

    def read(self, reference: dict, *, view: MemoryView | None = None) -> tuple[State, ...]:
        """Open the actual retained evidence and validate its ordered payload receipt."""
        captured = self._view(view)
        if (
            not isinstance(reference, dict)
            or set(reference) != {"row", "digest"}
            or type(reference["row"]) is not int
            or not 0 <= reference["row"] < len(captured)
            or type(reference["digest"]) is not str
        ):
            raise ValueError("invalid lesson evidence reference")
        row = reference["row"]
        whole = captured.whole_at(row)
        members = captured.members(whole)
        if (
            not members
            or not isinstance(members[0], VectorMember)
            or members[0].width != captured.dim
            or not byte_equal(captured.projection_at(row), members[0].decoded().to(torch.complex64))
        ):
            raise ValueError("invalid lesson evidence projection")
        linked = False
        for member in members:
            if isinstance(member, VectorMember):
                if linked:
                    raise ValueError("invalid lesson evidence member order")
            else:
                linked = True
                earlier = captured.occurrence_index(member)
                if earlier is None or earlier >= row:
                    raise ValueError("lesson evidence requires earlier encounter references")
        if self._digest(whole, members) != reference["digest"]:
            raise ValueError("lesson evidence receipt differs from the retained members")
        return members
