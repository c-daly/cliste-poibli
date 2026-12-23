"""Current working content and reversible construction over one learner's history.

The occurrence ordinal addresses the same history used by the learner. Codecs
own the meaning of the content and the validation of their operations.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar

import torch

from cliste.core.host import to_host
from cliste.core.origin import Origin, OriginSettings, constructed_origin, origin_label
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes


T = TypeVar("T")


@dataclass(frozen=True)
class WorkingState(Generic[T]):
    """Selected or constructed content with its actual encounter anchor."""

    content: T
    context: torch.Tensor
    origin: torch.Tensor
    episode: int
    provenance: dict[str, Any] | None = None
    history: tuple[dict[str, Any], ...] = ()

    def origin_label(self, codes: torch.Tensor, *, spec: OriginSettings | None = None) -> Origin:
        if self.provenance is not None:
            if spec is None or not byte_equal(
                self.origin, constructed_origin(spec).to(self.origin.device)
            ):
                raise ValueError("constructed provenance requires its declared origin vector")
            return "constructed"
        return origin_label(self.origin, codes)


def snapshot_working(working: WorkingState[T], encode_content: Callable[[T], Any]) -> dict:
    """Own the common working fields and the content supplied by its serializer."""
    return dict(
        content=encode_content(working.content),
        context=to_host(working.context),
        origin=to_host(working.origin),
        episode=working.episode,
        provenance=deepcopy(working.provenance),
    )


def working_state(
    working: WorkingState[T] | None, snapshot: Callable[[WorkingState[T]], dict]
) -> dict | None:
    """Export current content and the owned before-state journal."""
    if working is None:
        return None
    return dict(**snapshot(working), history=deepcopy(list(working.history)))


def _validate_anchor(before: WorkingState[T], after: WorkingState[T]) -> None:
    if (
        after.provenance is None
        or before.episode != after.episode
        or not byte_equal(before.context, after.context)
    ):
        raise ValueError("working operation changed its temporal anchor")


def validate_history(
    current: WorkingState[T],
    history: Any,
    snapshot: Callable[[WorkingState[T]], dict],
    restore: Callable[[dict], WorkingState[T]],
    validate_transition: Callable[[WorkingState[T], WorkingState[T]], None] | None = None,
) -> WorkingState[T]:
    """Verify a continuous edit journal and delegate content checks to its codec."""
    if not isinstance(history, list) or (bool(history) != (current.provenance is not None)):
        raise ValueError("constructed content and saved undo history disagree")
    previous_after = None
    previous_before = None
    for index, item in enumerate(history):
        if not isinstance(item, dict) or set(item) != {"before", "after_sha256"}:
            raise ValueError("invalid saved working history")
        before = restore(item["before"])
        if index == 0 and before.provenance is not None:
            raise ValueError("working history must begin at observed or recalled content")
        if previous_after is not None and content_digest(item["before"]) != previous_after:
            raise ValueError("saved working history does not form a continuous chain")
        if previous_before is not None:
            _validate_anchor(previous_before, before)
            if validate_transition is not None:
                validate_transition(previous_before, before)
        previous_before = before
        previous_after = item["after_sha256"]
    if history and content_digest(snapshot(current)) != previous_after:
        raise ValueError("saved working content differs from its recorded history")
    if previous_before is not None:
        _validate_anchor(previous_before, current)
        if validate_transition is not None:
            validate_transition(previous_before, current)
    return replace(current, history=tuple(deepcopy(history)))


class Workspace(Generic[T]):
    """Own one current working value, its retention control and edit journal."""

    def __init__(self) -> None:
        self._current: WorkingState[T] | None = None
        self._held = False

    @property
    def current(self) -> WorkingState[T] | None:
        return self._current

    @property
    def held(self) -> bool:
        return self._held

    def restore(self, state: WorkingState[T] | None, held: bool) -> None:
        """Install a validated checkpoint or roll back a prepared operation."""
        if type(held) is not bool or (held and state is None):
            raise ValueError("invalid working hold")
        if state is not None and not isinstance(state, WorkingState):
            raise ValueError("invalid working state")
        self._current, self._held = state, held

    def select(self, state: WorkingState[T] | None) -> None:
        """Install an explicit selection, preserving the caller's hold control."""
        self.restore(state, self.held)

    def observe(self, state: WorkingState[T]) -> None:
        """Replace work after committed intake only when it is released."""
        if not self.held:
            self.select(state)

    def require(self) -> WorkingState[T]:
        if self.current is None:
            raise ValueError("an operation requires current working content")
        return self.current

    def hold(self) -> None:
        if self.current is None:
            raise ValueError("cannot hold without working content")
        self._held = True

    def release(self) -> None:
        """Allow later intake to replace working content."""
        self._held = False

    def commit(
        self,
        updated: WorkingState[T],
        snapshot: Callable[[WorkingState[T]], dict],
        *,
        history_limit: int,
        max_history_bytes: int,
    ) -> int:
        """Publish constructed work only after its journal fits the declared limits."""
        current = self.require()
        for value, name in (
            (history_limit, "history limit"),
            (max_history_bytes, "history byte cap"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(name + " must be a positive integer")
        if len(current.history) >= history_limit:
            raise ValueError(
                "working history limit reached; undo or choose an explicit larger limit"
            )
        _validate_anchor(current, updated)
        history = (
            *current.history,
            dict(before=snapshot(current), after_sha256=content_digest(snapshot(updated))),
        )
        cost = tensor_bytes(history)
        if cost > max_history_bytes:
            raise ValueError("saved working history exceeds the declared byte cap")
        self.restore(replace(updated, history=history), True)
        return cost

    def undo(self, restore: Callable[[dict], WorkingState[T]]) -> WorkingState[T]:
        """Restore the recorded before-state and retain work across intake."""
        current = self.require()
        if not current.history:
            raise ValueError("no recorded working operation to undo")
        restored = restore(current.history[-1]["before"])
        restored = replace(restored, history=current.history[:-1])
        self.restore(restored, True)
        return restored
