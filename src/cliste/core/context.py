"""Cliste's clock is a phasor vector advanced by the world's ticks.

The context is split into bands (givens.bands). Band b's base phases are uniform in
[-pi/tau_b, pi/tau_b], so contexts about tau_b ticks apart are unrelated in that band. Bands
start at phase 0 and turn with the clock. New lives advance every band independently of
content. Historical lives may specify a nonzero blend scale, in which case bands with
tau >= blend_from also retain their original small content-dependent update.
Cliste keeps no tick count: the world turns the context, and timing is read by comparing
contexts.

The historical time column still supports existing replay and snapshot readers. The optional
historical blend reads the content's phases at fixed places (the first time_dim of a fixed
shuffle of the content's dimensions, repeated if time_dim > dim).
"""

from __future__ import annotations

import math
from copy import copy
from typing import Protocol

import torch

from cliste.core.host import to_host
from cliste.core.vsa import bind, coordinate_key


SLOW_TAUS = (
    3,
    10,
    30,
    100,
    300,
    1_000,
    3_000,
    10_000,
    30_000,
    100_000,
    300_000,
    1_000_000,
    3_000_000,
)


def default_bands(dim: int) -> tuple[tuple[int, int], ...]:
    """The fast band (tau 1 tick) on about half of D; the 13 slower bands share the rest
    equally (78 dimensions each at D = 2048)."""
    slow = max(1, dim * 78 // 2048)
    fast = dim - slow * len(SLOW_TAUS)
    if fast < 1:
        raise ValueError(f"dim {dim} is too small for {len(SLOW_TAUS) + 1} bands")
    return ((1, fast),) + tuple((t, slow) for t in SLOW_TAUS)


class ContextSettings(Protocol):
    """Only the settings used by the temporal mechanism, read without modification."""

    @property
    def seed(self) -> int: ...

    @property
    def dim(self) -> int: ...

    @property
    def time_dim(self) -> int: ...

    @property
    def bands(self) -> tuple[tuple[int, int], ...] | None: ...

    @property
    def blend_from(self) -> int: ...

    @property
    def blend_scale(self) -> float: ...

    @property
    def now_from(self) -> int: ...


def valid_context_vector(value: torch.Tensor, width: int, dtype: torch.dtype) -> bool:
    """Check a retained context against the clock and encounter row precisions."""
    return (
        isinstance(value, torch.Tensor)
        and value.layout == torch.strided
        and value.shape == (width,)
        and value.dtype == dtype
        and bool(torch.isfinite(value.to(torch.complex64)).all())
    )


class Context:
    def __init__(
        self,
        givens: ContextSettings,
        device: torch.device | str = "cpu",
        vector: torch.Tensor | None = None,
    ) -> None:
        assert givens.bands is not None
        self.givens = givens
        self.device = torch.device(device)
        g = torch.Generator().manual_seed(givens.seed * 1_000_003 + 11)
        taus = torch.cat([torch.full((d,), float(t), dtype=torch.float64) for t, d in givens.bands])
        n = givens.time_dim
        base = (torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1) * math.pi / taus
        # Keep the historical time role immediately after the base draws,
        # leaving the existing seed sequence for the blend shuffle unchanged.
        self._time_role: torch.Tensor | None = None
        if givens.dim % n == 0:
            angle = torch.rand(givens.dim, generator=g.clone_state()) * (2 * math.pi)
            self._time_role = torch.polar(torch.ones_like(angle), angle).to(self.device)
        self.taus = taus.to(self.device)
        self.base = base.to(self.device)  # float64, so turning by millions of ticks stays exact
        self.clock = self.taus < givens.blend_from
        self.now_dims = self.taus >= givens.now_from
        beta = torch.where(
            taus < givens.blend_from, torch.zeros_like(taus), givens.blend_scale / taus.sqrt()
        )
        self.beta = beta.to(self.device, torch.float64)
        order = torch.randperm(givens.dim, generator=g)
        self.places = order.repeat(-(-n // givens.dim))[:n].to(self.device)
        # held at double precision: a turn's rounding is the same at every tick, so in single
        # precision it would add up over millions of ticks
        if vector is None:
            self._v = torch.ones(n, dtype=torch.complex128, device=self.device)
        else:
            self._v = vector.detach().to(self.device, torch.complex128).clone()

    @property
    def vector(self) -> torch.Tensor:
        """Cliste's current context, (time_dim,) complex64."""
        return self._v.to(torch.complex64)

    def as_state(self) -> torch.Tensor:
        """Read this clock as a constituent without changing its stored coordinates.

        Equal widths preserve the original learner's vectors. For shorter clock
        blocks use the existing time codec's spread and role, as in the December
        combined-trace reader. The role uses the same seed and follows the base
        draws. It never advances this clock or a learner's identity generator.
        """
        if self.givens.dim == self.givens.time_dim:
            return self.vector
        return bind(
            self.vector.repeat(self.givens.dim // self.givens.time_dim), self.occurrence_role
        )

    @property
    def occurrence_role(self) -> torch.Tensor:
        """The same state-space role used to qualify occurrence coordinates."""
        if self._time_role is None:
            raise ValueError("a time cue needs a state width divisible by the clock width")
        return self._time_role

    def fork(self) -> Context:
        """A prospective context with independent state and shared fixed clock parameters.

        Tick and blend only replace `_v`. Sharing the immutable bases avoids regenerating
        the clock and content-dimension shuffle for every transactional observation.
        """
        prospective = copy(self)
        prospective._v = self._v.clone()
        return prospective

    def _commit(self, prospective: Context) -> None:
        """Publish a successful encounter without replacing the shared clock object."""
        if prospective.base is not self.base:
            raise ValueError("expected a fork of this context")
        self._v = prospective._v

    def ahead(self, n: int | torch.Tensor, dims: torch.Tensor | None = None) -> torch.Tensor:
        """The turn of n ticks: (time_dim,) for an int, (len(n), time_dim) for a 1-D tensor of
        ticks; on the given dimensions only, if any (much less work when only some bands are
        compared)."""
        base = self.base if dims is None else self.base[dims]
        ticks = torch.as_tensor(n, device=self.device, dtype=torch.float64)
        return coordinate_key(ticks[..., None], base[None])

    def tick(self, n: int) -> None:
        """Time passes: turn Cliste's context by n ticks."""
        if n < 0:
            raise ValueError(f"time does not run backwards: {n} ticks")
        if n == 0:
            return
        turn = coordinate_key(self.base.new_tensor([n]), self.base[None], dtype=torch.complex128)
        c = bind(self._v, turn)
        self._v = c / c.abs().clamp_min(1e-12)

    def encounter(self, content: torch.Tensor, ticks: int) -> torch.Tensor:
        """Record when content arrived, then let it influence later encounters."""
        self.tick(ticks)
        when = self.vector
        self.blend(content)
        return when

    def blend(self, content: torch.Tensor) -> None:
        """Continue a historical content-blended clock when explicitly configured."""
        if self.givens.blend_scale == 0:
            return
        x = content.to(self.device, torch.complex128)[self.places]
        x = x / x.abs().clamp_min(1e-12)
        c = self._v + self.beta * x
        self._v = c / c.abs().clamp_min(1e-12)

    def state(self) -> dict[str, torch.Tensor]:
        return {"vector": to_host(self._v)}
