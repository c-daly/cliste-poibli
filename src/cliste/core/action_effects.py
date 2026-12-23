"""Estimate and recall an action's effects from supplied retained observations."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

from cliste.core.vsa import bundle, cleanup

Action = TypeVar("Action", bound=Hashable)


@dataclass(frozen=True)
class EffectObservation(Generic[Action]):
    """Observed transformation and measured change at its supporting occurrence."""

    occurrence: int
    action: Action
    transformation: torch.Tensor
    measured: Sequence[float]


@dataclass(frozen=True)
class EffectForecast:
    mean: list[float]
    support: tuple[int, ...]


@dataclass(frozen=True)
class RecalledAction(Generic[Action]):
    action: Action
    support: tuple[int, ...]


def predict_effect(
    observations: Iterable[EffectObservation[Action]], action: Action
) -> EffectForecast | None:
    """Average actual measured effects of an action and return their occurrence ordinals."""
    rows = [row for row in observations if row.action == action]
    if not rows:
        return None
    measured = torch.tensor([list(row.measured) for row in rows], dtype=torch.get_default_dtype())
    if measured.ndim != 2 or not measured.shape[-1] or not torch.isfinite(measured).all():
        raise ValueError("expected compatible finite measured effects")
    return EffectForecast(measured.mean(0).tolist(), tuple(row.occurrence for row in rows))


def recall_action(
    observations: Iterable[EffectObservation[Action]],
    offered: Sequence[Action],
    desired: torch.Tensor,
    *,
    threshold: float = 0.70,
    margin: float = 0.04,
) -> RecalledAction[Action] | None:
    """Clean up a desired effect against bundles of observations for each offered action."""
    grouped: dict[Action, list[EffectObservation[Action]]] = {}
    for row in observations:
        grouped.setdefault(row.action, []).append(row)
    candidates = [action for action in offered if action in grouped]
    if not candidates:
        return None
    bank = torch.stack(
        [bundle(torch.stack([row.transformation for row in grouped[a]])) for a in candidates]
    )
    match = cleanup(desired, bank, threshold=threshold, margin=margin)
    if not bool(match.accepted):
        return None
    action = candidates[int(match.indices)]
    return RecalledAction(action, tuple(row.occurrence for row in grouped[action]))
