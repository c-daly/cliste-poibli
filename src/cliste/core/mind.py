"""Cliste's mind: the givens, appearances, units, episodes, beliefs and the RNG.
Cliste represents experience with vectors. Nothing here knows about files, the observer or the viewer."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from cliste.core.appearances import Appearances
from cliste.core.beliefs import Beliefs
from cliste.core.context import Context
from cliste.core.episodes import Episodes
from cliste.core.givens import Atoms, Givens
from cliste.core.memory import Memory
from cliste.core.text import Units

if TYPE_CHECKING:
    from cliste.codecs.innate import Innate
    from cliste.codecs.patches import Encoder


@dataclass
class PhotoMoment:
    row: int
    read: list[list[int]]  # the units each description (with letters) was read as


class Mind:
    def __init__(
        self,
        givens: Givens,
        atoms: Atoms,
        appearances: Appearances,
        units: Units,
        episodes: Episodes,
        beliefs: Beliefs,
        *,
        rng: torch.Generator,
        context: Context | None = None,
        memory: Memory | None = None,
        device: torch.device | str = "cpu",
        innate: Innate | None = None,
    ) -> None:
        self.givens = givens
        self.innate = innate
        self.device = torch.device(device)
        if memory is not None and context is not None:
            raise ValueError("a memory already owns its context")
        if memory is None:
            memory = Memory._with_context(context or Context(givens, self.device))
        if memory.context.givens != givens:
            raise ValueError("memory and mind must have the same settings")
        self.memory = memory
        episodes.connect(memory)
        self.atoms = atoms
        self.appearances = appearances
        self.units = units
        self.episodes = episodes
        self.beliefs = beliefs
        self.rng = rng

    @property
    def context(self) -> Context:
        return self.memory.context

    @classmethod
    def from_memory(cls, memory: Memory) -> Mind:
        """Start replay and learning on an intact history without re-admitting any event."""
        settings = memory.context.givens
        if not isinstance(settings, Givens):
            raise ValueError("expected core temporal settings")
        return cls.born(settings, memory.context.device, memory=memory)

    @classmethod
    def born(
        cls,
        givens: Givens,
        device: torch.device | str = "cpu",
        innate: Innate | None = None,
        *,
        memory: Memory | None = None,
    ) -> Mind:
        if (givens.innate_vision is None) != (innate is None):
            raise ValueError("innate vision is given at birth exactly when the givens name it")
        atoms = Atoms(givens, device)
        return cls(
            givens,
            atoms,
            Appearances(givens, atoms, device),
            Units(givens, atoms, device),
            Episodes(givens.dim, device, givens.time_dim, meanings=innate is not None),
            Beliefs(
                givens.dim,
                atoms.presence,
                device,
                givens.second_weight,
                givens.belief_baseline,
                givens.distinctiveness_by,
            ),
            rng=torch.Generator().manual_seed(givens.seed + 1),
            memory=memory,
            device=device,
            innate=innate,
        )

    def set_dials(self, **changes: Any) -> None:
        """Cliste's dials (fields of the givens) changed in place, as if originally configured:
        for measuring a stored mind under another rule. A measurement never saves the altered mind.
        """
        self.givens = dataclasses.replace(self.givens, **changes)
        self.beliefs.baseline = self.givens.belief_baseline
        self.beliefs.distinctiveness_by = self.givens.distinctiveness_by

    @cached_property
    def encoder(self) -> Encoder:
        """Only callers providing image patches need the historical patch codec."""
        from cliste.codecs.patches import Encoder

        return Encoder(self.givens, self.device)

    def meaning_of(self, patches: torch.Tensor) -> torch.Tensor | None:
        """What Cliste sees through innate vision: the square behind the patches, as 2,048
        phases (norm sqrt(D), a scene scale). None without innate vision."""
        if self.innate is None:
            return None
        g = self.givens
        from cliste.codecs.frames import picture

        square = picture(patches.to(self.device, torch.float32), g.grid, g.patch, g.channels)
        return self.innate.meanings(square[None])[0].to(self.device)

    def _meaning_none(self) -> torch.Tensor | None:
        if self.innate is None:
            return None
        return torch.zeros(self.givens.dim, dtype=torch.complex64, device=self.device)

    @torch.no_grad()
    def paint_units(self, unit_ids: list[int]) -> torch.Tensor:
        """Render learned units' mean scenes through the innate visual decoder."""
        if self.innate is None:
            raise ValueError("cannot paint units without an innate visual decoder")
        scenes = self.beliefs.mean_scenes()[unit_ids]
        return self.innate.paint(torch.polar(torch.ones_like(scenes.real), torch.angle(scenes)))

    def _see(self, patches: torch.Tensor) -> torch.Tensor:
        expected = (self.givens.sensors, self.givens.features)
        if tuple(patches.shape) != expected:
            raise ValueError(f"expected patches of shape {expected}, got {tuple(patches.shape)}")
        pixels = patches.to(self.device, torch.float32)
        sensors = torch.arange(self.givens.sensors, device=self.device)
        codes = self.encoder.encode(pixels, sensors)
        self.appearances.observe(codes)
        return codes.sum(0)

    def _scene(self, vision: torch.Tensor) -> torch.Tensor:
        return vision / vision.norm().clamp_min(1e-9) * math.sqrt(self.givens.dim)

    def tick(self, ticks: int) -> None:
        """Time passes: the world turns Cliste's context by this many ticks (10 ms each)."""
        self.context.tick(ticks)

    def now_tick(self) -> int:
        """Cliste's elapsed time, in ticks, read from the clock bands (they are exactly
        Cliste's clock turned by the ticks since birth), searching ranges four times longer until
        the clock fits. Nothing is kept: it is read from the vector each time."""
        from cliste.core.recall import when_of

        ctx = self.context
        probe = ctx.vector[None]
        hi = 1024
        while True:
            t = int(when_of(self, probe, 0, hi)[0])
            fit = (ctx.vector[ctx.clock] * ctx.ahead(t, ctx.clock).conj()).real.mean()
            if float(fit) > 0.9 or hi >= 2**40:
                return t
            hi *= 4

    def _write(
        self,
        content: torch.Tensor,
        stored: torch.Tensor | None,
        meaning: torch.Tensor | None = None,
        *,
        observation: dict | None = None,
        advance: bool = False,
    ) -> int:
        """Record the moment with its context, then blend content into the slow bands."""
        return self.episodes.add(
            content, stored, meaning=meaning, observation=observation, ticks=int(advance)
        )

    def perceive_state(self, state: torch.Tensor, *, observation: dict | None = None) -> int:
        """Admit one encoded moment with its optional constituent regions.

        Preserve the single tick and scene norm of the sensor replay writer.
        Regional sharing happens only at snapshot time.
        """
        if (
            state.shape != (self.givens.dim,)
            or state.dtype != torch.complex64
            or not torch.isfinite(state).all()
        ):
            raise ValueError("invalid encoded state")
        state = state.to(self.device)
        content = state / state.norm().clamp_min(1e-12)
        content = content * math.sqrt(self.givens.dim * self.givens.sensors)
        return self._write(
            content, None, self._meaning_none(), observation=observation, advance=True
        )

    def reading_content(self, unit: int) -> torch.Tensor:
        """A unit read in plain text, as a moment's content: its text part at the norm a vision
        part has, so reading weighs as much as seeing."""
        return self.units.bundle([unit]) * math.sqrt(self.givens.sensors)

    def perceive_reading(self, unit: int) -> int:
        """One unit read in plain text is one moment, with no vision part and no scene."""
        return self._write(self.reading_content(unit), None, self._meaning_none())

    def perceive_frame(self, patches: torch.Tensor) -> int:
        vision = self._see(patches)
        meaning = self.meaning_of(patches)
        row = self._write(vision, None, meaning)
        self.beliefs.add_average(meaning if meaning is not None else self._scene(vision))
        return row

    def perceive_photo(self, patches: torch.Tensor, descriptions: list[str]) -> PhotoMoment:
        vision = self._see(patches)
        meaning = self.meaning_of(patches)
        read = [r for r in (self.units.read_text(t) for t in descriptions) if r]
        space = self.units.space
        ids = [u for r in read for u in r if u != space]
        trace = vision
        if ids:
            text = self.units.bundle(ids)
            trace = vision + text * (vision.norm() / text.norm().clamp_min(1e-9))
        stored = self.units.describe_many(read) if read else None
        row = self._write(trace, stored, meaning)
        scene = meaning if meaning is not None else self._scene(vision)
        self.beliefs.grow_to(self.units.size)
        if ids:
            self.beliefs.add(scene, torch.unique(torch.tensor(ids, device=self.device)))
        self.beliefs.add_average(scene)
        return PhotoMoment(row, read)
