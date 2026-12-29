"""Credit for an action or a decision to pursue another goal.

The actor hears the critic's committed reply. Only the critic gets a grade
for that reply. Both can be reconstructed from the same retained experiences.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import Literal, NamedTuple, TypeVar

import torch

from cliste.core.tensors import content_digest

Reply = Literal[1, -10]
Grade = Literal[1, -1]
Option = TypeVar("Option")


class Decision(NamedTuple):
    evidence: tuple[str, ...]
    reply: Reply


class Critic:
    """Judge ordered state evidence before the consequence is available."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.preference: dict[tuple[str, ...], int] = {}

    def judge(self, evidence: Iterable[torch.Tensor]) -> Decision:
        return self._judge(tuple(content_digest(state) for state in evidence))

    def _judge(self, key: tuple[str, ...]) -> Decision:
        if not key:
            raise ValueError("expected evidence for a judgment")
        balance = self.preference.get(key, 0)
        if balance:
            yes = balance > 0
        else:
            yes = bool(sha256(repr((self.seed, key)).encode()).digest()[0] & 1)
        return Decision(key, 1 if yes else -10)

    def learn(self, decision: Decision, reward: Grade) -> None:
        """Correct the original answer, even if subsequent advice has changed."""
        if type(reward) is not int or reward not in (-1, 1):
            raise ValueError("expected a grade of +1 or -1")
        key, reply = decision
        if type(reply) is not int or reply not in (1, -10):
            raise ValueError("invalid critic reply")
        self.preference[key] = self.preference.get(key, 0) + (reward if reply == 1 else -reward)


def grade(reply: Reply, attained: bool) -> Grade:
    """For the external teacher. Grade the prediction after observing the result."""
    if type(attained) is not bool or type(reply) is not int or reply not in (1, -10):
        raise ValueError("expected a committed reply and a known outcome")
    return 1 if (reply == 1) == attained else -1


@dataclass(frozen=True)
class Advice:
    """The actor's current value and the critic's independent recommendation."""

    reply: Reply
    value: int


def practice(value: int, reply: Reply) -> int:
    """The actor hears this reply even if the teacher later corrects it."""
    if type(reply) is not int or reply not in (1, -10):
        raise ValueError("invalid critic reply")
    return value + 1 if reply == 1 else -10


def appraise(
    evidence: Sequence[torch.Tensor],
    history: Iterable[tuple[Reply, Grade | None]],
    *,
    seed: int,
) -> Advice:
    """Rebuild one context from chronological, followed judgments in ordinary memory.

    An ungraded action still paid its original utility. Delayed grades correct
    the critic against the reply given then, never against a new prediction.
    """
    critic = Critic(seed)
    key = tuple(content_digest(state) for state in evidence)
    value = 0
    for reply, reward in history:
        value = practice(value, reply)
        if reward is not None:
            critic.learn(Decision(key, reply), reward)
    return Advice(critic._judge(key).reply, value)


def ranked(menu: Sequence[Option], value: Callable[[Option], int], *, seed: int) -> list[Option]:
    """Prioritize the actor's values. Use the same seeded tie order on a repeated menu."""
    options = list(menu)
    Random(seed + 75).shuffle(options)
    return sorted(options, key=value, reverse=True)
