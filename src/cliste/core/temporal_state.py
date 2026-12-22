"""Occurrence time in the ordinary state space.

The role binds an occurrence coordinate without creating another vector width.
For intact memory it can be one ordinary constituent. Equal-norm packed traces
also support reconstruction when their clock direction and scale are identifiable.
The continuing-memory checkpoint and replay defaults are unchanged by this module.
"""

from __future__ import annotations

import math

import torch

from cliste.core.context import Context
from cliste.core.recall import when_of_context
from cliste.core.similarity import unit
from cliste.core.vsa import bind, unbind


class TemporalStateCodec:
    """Use a learner's existing clock and coordinate width for occurrence states."""

    def __init__(self, context: Context) -> None:
        self.context = context
        settings = context.givens
        if settings.dim % settings.time_dim:
            raise ValueError("state width must be a multiple of the clock width")
        self.repetitions = settings.dim // settings.time_dim
        self.role = context.occurrence_role

    def encode(self, ticks: int | torch.Tensor) -> torch.Tensor:
        """Encode nonnegative integer occurrence coordinates with the historical time role."""
        if isinstance(ticks, torch.Tensor):
            if (
                ticks.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                or (ticks < 0).any()
            ):
                raise ValueError("expected nonnegative integer clock coordinates")
        elif type(ticks) is not int or ticks < 0:
            raise ValueError("expected nonnegative integer clock coordinates")
        turns = self.context.ahead(ticks)
        repeated = turns.repeat(*([1] * (turns.ndim - 1)), self.repetitions)
        return bind(repeated, self.role)

    def _states(self, states: torch.Tensor) -> torch.Tensor:
        if (
            states.ndim != 2
            or states.shape[1] != self.context.givens.dim
            or states.dtype != torch.complex64
            or not torch.isfinite(states).all()
        ):
            raise ValueError("expected finite complex64 state rows")
        return states.to(self.context.device)

    def _estimate(self, states: torch.Tensor, upper: int) -> torch.Tensor:
        if type(upper) is not int or upper < 0:
            raise ValueError("expected a nonnegative clock search bound")
        raw = unbind(states, self.role)
        raw = raw.reshape(len(raw), self.repetitions, self.context.givens.time_dim).mean(1)
        if not len(raw):
            return torch.empty(0, dtype=torch.long, device=self.context.device)
        return torch.cat(
            [when_of_context(self.context, chunk, 0, upper) for chunk in raw.split(64)]
        )

    def match(self, states: torch.Tensor, *, upper: int) -> torch.Tensor:
        """Read qualified occurrence states, returning -1 for nonmatching rows.

        The existing clock search proposes a coordinate. Verify its full vector
        before treating an arbitrary constituent as an occurrence time.
        """
        states = self._states(states)
        ticks = self._estimate(states, upper)
        score = (unit(states) * unit(self.encode(ticks)).conj()).real.sum(-1)
        return ticks.masked_fill(score < 1 - 1e-6, -1)

    def pack(self, states: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
        """Superpose a clock term of the same norm as each content state."""
        states = self._states(states)
        if not isinstance(ticks, torch.Tensor) or ticks.ndim != 1 or len(states) != len(ticks):
            raise ValueError("expected one clock coordinate per state")
        scale = states.norm(dim=1, keepdim=True) / math.sqrt(states.shape[1])
        if (scale == 0).any():
            raise ValueError("zero content cannot carry an equal-norm clock term")
        return states + scale * self.encode(ticks.to(self.context.device))

    def unpack(self, packed: torch.Tensor, *, upper: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate turns and recover content from known equal-norm packed traces.

        A nonpositive projection cannot identify the gain. The result otherwise
        remains a numerical estimate, requiring fidelity checks for its input domain.
        """
        packed = self._states(packed)
        ticks = self._estimate(packed, upper)
        term = self.encode(ticks)
        numerator = packed.abs().square().sum(-1, keepdim=True, dtype=torch.float64)
        denominator = 2 * (term.conj() * packed).real.sum(-1, keepdim=True, dtype=torch.float64)
        if (denominator <= 0).any():
            raise ValueError("packed state has no identifiable positive clock gain")
        content = packed - (numerator / denominator).to(packed.real.dtype) * term
        return ticks, content

    def replay_contexts(self, states: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
        """Rebuild the slow context from decoded states in admission order."""
        states = self._states(states)
        if (
            ticks.ndim != 1
            or ticks.dtype != torch.long
            or len(states) != len(ticks)
            or (ticks < 0).any()
            or (ticks.diff() < 0).any()
        ):
            raise ValueError("expected nondecreasing clock coordinates for the states")
        clock = Context(self.context.givens, self.context.device)
        contexts = []
        previous = 0
        for state, tick in zip(states, ticks.tolist(), strict=True):
            contexts.append(clock.encounter(state, tick - previous))
            previous = tick
        return (
            torch.stack(contexts) if contexts else clock.vector.new_empty((0, clock.vector.numel()))
        )
