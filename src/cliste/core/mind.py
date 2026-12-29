"""One continuing learner, its memory and working state.

Representations supply encoded encounters, reconstructed working content and
learned component state. The ordinary replay/patch learner is optional.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from threading import RLock
from typing import TYPE_CHECKING, Any, Protocol

import torch

from cliste.core.appearances import Appearances
from cliste.core.beliefs import Beliefs
from cliste.core.context import Context
from cliste.core.episodes import Episodes
from cliste.core.givens import Atoms, Givens
from cliste.core.host import to_host
from cliste.core.membership import Member
from cliste.core.memory import Memory
from cliste.core.origin import Origin, OriginSettings, origin_codes, origin_label
from cliste.core.tensors import byte_equal
from cliste.core.text import Units
from cliste.core.vector_storage import State
from cliste.core.working import WorkingState, Workspace, snapshot_working, working_state

if TYPE_CHECKING:
    from cliste.codecs.innate import Innate
    from cliste.codecs.patches import Encoder


@dataclass
class PhotoMoment:
    row: int
    read: list[list[int]]  # the units each description (with letters) was read as


@dataclass
class ReplayLearning:
    """Acquired state of the ordinary patch, language and replay mechanisms."""

    atoms: Atoms
    appearances: Appearances
    units: Units
    episodes: Episodes
    beliefs: Beliefs
    rng: torch.Generator
    innate: Innate | None


@dataclass(frozen=True)
class PreparedAdmission:
    """Owned encoded encounters and a prepared learning update.

    The representation has finished validation and allocations before returning
    this batch. Publication installs only its prepared component state.
    """

    encounters: Sequence[torch.Tensor | Sequence[Member]]
    projections: Sequence[State | None]
    working_content: Any
    publish: Callable[[], None]


class Perception(Protocol):
    """A representation's acquisition, readback and checkpoint boundary."""

    @property
    def mind(self) -> Mind: ...

    @property
    def default_ticks(self) -> int: ...

    def ready(self) -> None: ...

    def prepare_batch(
        self, sequence: Any, *, start: int, held: bool, **settings: Any
    ) -> PreparedAdmission: ...

    def read_working(self, row: int) -> Any: ...

    def on_hold(self) -> None: ...

    def export_checkpoint(self, *, history: dict, copy: bool) -> dict: ...


class Mind:
    def __init__(
        self,
        givens: Givens,
        atoms: Atoms | None = None,
        appearances: Appearances | None = None,
        units: Units | None = None,
        episodes: Episodes | None = None,
        beliefs: Beliefs | None = None,
        *,
        rng: torch.Generator | None = None,
        context: Context | None = None,
        memory: Memory | None = None,
        device: torch.device | str = "cpu",
        innate: Innate | None = None,
        origin_settings: OriginSettings | None = None,
    ) -> None:
        self.givens = givens
        self.device = torch.device(device)
        if memory is not None and context is not None:
            raise ValueError("a memory already owns its context")
        if memory is None:
            memory = Memory._with_context(context or Context(givens, self.device))
        if memory.context.givens != givens:
            raise ValueError("memory and mind must have the same settings")
        self.memory = memory
        self._replay: ReplayLearning | None = None
        if (
            atoms is not None
            and appearances is not None
            and units is not None
            and episodes is not None
            and beliefs is not None
            and rng is not None
        ):
            episodes.connect(memory)
            self._replay = ReplayLearning(atoms, appearances, units, episodes, beliefs, rng, innate)
        elif any(
            value is not None
            for value in (atoms, appearances, units, episodes, beliefs, rng, innate)
        ):
            raise ValueError("ordinary replay learning requires its complete component state")
        self._origin_settings = givens if origin_settings is None else origin_settings
        self.origin_codes = origin_codes(self._origin_settings)
        self.workspace: Workspace[Any] = Workspace()
        self._perception: Perception | None = None
        self._writer_lock = RLock()

    @property
    def perception(self) -> Perception | None:
        return self._perception

    @perception.setter
    def perception(self, component: Perception | None) -> None:
        with self._writer_lock:
            if component is not None and component.mind is not self:
                raise ValueError("perception belongs to a different Mind")
            self._perception = component

    @property
    def replay_learning(self) -> ReplayLearning | None:
        return self._replay

    def _require_replay(self) -> ReplayLearning:
        if self._replay is None:
            raise ValueError("ordinary replay learning is not configured")
        return self._replay

    @property
    def atoms(self) -> Atoms:
        return self._require_replay().atoms

    @property
    def appearances(self) -> Appearances:
        return self._require_replay().appearances

    @property
    def units(self) -> Units:
        return self._require_replay().units

    @property
    def episodes(self) -> Episodes:
        return self._require_replay().episodes

    @property
    def beliefs(self) -> Beliefs:
        return self._require_replay().beliefs

    @property
    def rng(self) -> torch.Generator:
        return self._require_replay().rng

    @property
    def innate(self) -> Innate | None:
        return None if self._replay is None else self._replay.innate

    @property
    def context(self) -> Context:
        return self.memory.context

    @property
    def size(self) -> int:
        return len(self.memory)

    @property
    def contexts(self) -> torch.Tensor:
        """An owned CPU copy of retained encounter contexts."""
        return self.memory.times.cpu()

    def time_at(self, row: int) -> torch.Tensor:
        """The actual retained time of one encounter."""
        return to_host(self.memory.time_at(row))

    def _ready(self) -> None:
        if self.perception is not None:
            self._require_perception().ready()

    def _require_perception(self) -> Perception:
        component = self.perception
        if component is None:
            raise ValueError("perception is not configured")
        if component.mind is not self:
            raise ValueError("perception belongs to a different Mind")
        return component

    @property
    def working(self) -> WorkingState[Any] | None:
        return self.workspace.current

    @working.setter
    def working(self, state: WorkingState[Any] | None) -> None:
        with self._writer_lock:
            self.workspace.select(state)

    @property
    def working_held(self) -> bool:
        return self.workspace.held

    @working_held.setter
    def working_held(self, held: bool) -> None:
        with self._writer_lock:
            self.workspace.restore(self.workspace.current, held)
            if held and self.perception is not None:
                self.perception.on_hold()

    @property
    def working_origin(self) -> Origin | None:
        work = self.working
        return (
            None
            if work is None
            else work.origin_label(self.origin_codes, spec=self._origin_settings)
        )

    def _working_at(self, row: int, origin: int, *, content: Any = ...) -> WorkingState[Any]:
        if type(row) is not int or not 0 <= row < self.size:
            raise ValueError("working episode outside retained memory")
        if content is ...:
            # The ordinary representation is its replay projection. A
            # configured representation reconstructs its own retained members.
            content = (
                to_host(self.memory.projection_at(row).to(torch.complex64))
                if self.perception is None
                else self.perception.read_working(row)
            )
        return WorkingState(
            content,
            self.time_at(row),
            to_host(self.origin_codes[origin]),
            row,
        )

    @torch.no_grad()
    def recall_episode(self, row: int) -> WorkingState[Any]:
        """Select one actual retained encounter explicitly for working use."""
        with self._writer_lock:
            self._ready()
            work = self._working_at(row, 1)
            self.workspace.select(work)
            return work

    def hold(self) -> None:
        """Keep the current working state across new observations."""
        with self._writer_lock:
            self._ready()
            self.workspace.hold()
            if self.perception is not None:
                self.perception.on_hold()

    def release(self) -> None:
        """Allow subsequent intake to replace the selected working state."""
        with self._writer_lock:
            self._ready()
            self.workspace.release()

    @torch.no_grad()
    def observe_batch(self, sequence: Any, ticks: int | None = None, **settings: Any) -> list[int]:
        """Stage representation work and publish one ordered Memory admission."""
        with self._writer_lock:
            perception = self._require_perception()
            perception.ready()
            elapsed = perception.default_ticks if ticks is None else ticks
            if type(elapsed) is not int or elapsed < 0:
                raise ValueError("ticks must be an integer >= 0")
            memory = self.memory
            start, held = len(memory), self.working_held
            prepared = perception.prepare_batch(sequence, start=start, held=held, **settings)
            if self.memory is not memory or self.perception is not perception:
                raise ValueError("learner owner changed during admission preparation")
            if self.working_held != held:
                raise ValueError("working hold changed during admission preparation")
            count = len(prepared.encounters)
            if not count:
                return []
            if len(prepared.projections) != count or not callable(prepared.publish):
                raise ValueError("invalid prepared admission")
            if not held and prepared.working_content is None:
                raise ValueError("released admission requires prepared working content")
            identifiers = list(range(start, start + count))
            origin = None if held else to_host(self.origin_codes[0])
            _, times = memory.observe_many(
                prepared.encounters,
                ticks=elapsed,
                projections=prepared.projections,
                expected_start=start,
                return_times=True,
            )
            prepared.publish()
            if origin is not None:
                # Memory supplied the owned time rows before publication. Do
                # not allocate a new retained payload after committing history.
                self.workspace.observe(
                    WorkingState(prepared.working_content, times[-1], origin, identifiers[-1])
                )
            return identifiers

    @torch.no_grad()
    def observe(
        self,
        pixels: Any,
        ticks: int | None = None,
        *,
        acquire: bool = True,
        source_id: str | None = None,
    ) -> int:
        return self.observe_batch([pixels], ticks, acquire=acquire, source_ids=[source_id])[0]

    @torch.no_grad()
    def admit_encoded(
        self,
        parts: torch.Tensor | Sequence[Member],
        *,
        ticks: int = 1,
        projection: State | None = None,
        select_working: bool = True,
        expected_start: int | None = None,
    ) -> int:
        """Retain an encoded encounter and optionally select its actual projection.

        The caller supplies the encoded members and their realized relationship.
        The common owner assigns the occurrence and clock regardless of which
        perception or learning components are configured.
        A caller that prepared evidence from a captured prefix may supply its
        watermark as the expected starting ordinal.
        """
        if type(select_working) is not bool:
            raise ValueError("select_working must be boolean")
        with self._writer_lock:
            self._ready()
            memory = self.memory
            row = len(memory) if expected_start is None else expected_start
            staged = None
            origin = None
            if select_working and not self.working_held:
                staged = (
                    torch.empty(self.givens.dim, dtype=torch.complex64),
                    torch.empty(self.givens.time_dim, dtype=torch.complex64),
                )
                origin = to_host(self.origin_codes[0])
            memory.observe_many(
                [parts],
                ticks=ticks,
                projections=[projection],
                expected_start=row,
                last_replay_out=staged,
            )
            if staged is not None:
                assert origin is not None
                self.workspace.observe(WorkingState(staged[0], staged[1], origin, row))
            return row

    def state(self, *, copy: bool = True) -> dict:
        """Capture the common Memory and the configured representation state."""
        if type(copy) is not bool:
            raise ValueError("state copy must be boolean")
        with self._writer_lock:
            perception = self._require_perception()
            perception.ready()
            return perception.export_checkpoint(history=self.memory.state(), copy=copy)

    @staticmethod
    def _working_snapshot(work: WorkingState[torch.Tensor]) -> dict:
        return snapshot_working(work, to_host)

    def working_state(self) -> dict:
        """Return the ordinary replay representation's checked working payload."""
        with self._writer_lock:
            state = dict(
                schema=1,
                working=working_state(self.working, self._working_snapshot),
                held=self.working_held,
            )
            # Publish only selected work that still agrees with the actual encounter.
            self._validate_working_state(state)
            return state

    def _validate_working_state(self, state: Any) -> tuple[WorkingState[torch.Tensor] | None, bool]:
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "working", "held"}
            or type(state["schema"]) is not int
            or state["schema"] != 1
            or type(state["held"]) is not bool
        ):
            raise ValueError("invalid core working state")
        held, work = state["held"], state["working"]
        if work is None:
            if held:
                raise ValueError("invalid working hold")
            return None, held
        if (
            not isinstance(work, dict)
            or set(work) != {"content", "context", "origin", "episode", "provenance", "history"}
            or work["provenance"] is not None
            or not isinstance(work["history"], list)
            or bool(work["history"])
        ):
            raise ValueError("invalid selected core working state")
        for name, width in (
            ("content", self.givens.dim),
            ("context", self.givens.time_dim),
            ("origin", self._origin_settings.origin_dim),
        ):
            value = work[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != (width,)
                or value.dtype != torch.complex64
                or value.device.type != "cpu"
                or value.layout != torch.strided
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid working {name}")
        label = origin_label(work["origin"], self.origin_codes)
        row = work["episode"]
        if type(row) is not int or not 0 <= row < self.size:
            raise ValueError("working episode outside retained memory")
        content = to_host(self.memory.projection_at(row).to(torch.complex64))
        expected = self._working_at(row, 0 if label == "observed" else 1, content=content)
        for name in ("content", "context"):
            if not byte_equal(work[name], getattr(expected, name)):
                raise ValueError(f"working {name} differs from retained encounter")
        return expected, held

    def restore_working(self, state: Any) -> None:
        """Restore a checked current selection and its hold atomically."""
        with self._writer_lock:
            work, held = self._validate_working_state(state)
            self.workspace.restore(work, held)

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
        self.memory._set_min_pair(self.givens.min_pair)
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
        self.advance(ticks)

    @torch.no_grad()
    def advance(self, ticks: int) -> None:
        """Advance the one live clock without admitting experience."""
        with self._writer_lock:
            self._ready()
            self.memory.advance(ticks)

    @torch.no_grad()
    def temporal_neighbor(
        self,
        direction: int = 1,
        *,
        reference: str = "working",
        horizon_ticks: int = 20_000,
        max_comparisons: int = 4_000_000,
    ) -> dict[str, Any]:
        """Recall an encounter selected only by its retained temporal context."""
        from cliste.core.temporal import _integer, select_temporal, selection_result

        self._ready()
        if reference not in ("working", "now"):
            raise ValueError("temporal reference must be working or now")
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        _integer(horizon_ticks, "horizon_ticks")
        _integer(max_comparisons, "max_comparisons")
        current = self.working
        if reference == "working" and current is None:
            return dict(selection_result("missing_working"), reference=reference)
        if reference == "working":
            assert current is not None
            anchor, excluded = current.context, current.episode
        else:
            anchor, excluded = self.context.vector, None
        result = select_temporal(
            self.contexts,
            anchor,
            self.context,
            direction=direction,
            exclude=excluded,
            include_zero=reference == "now" and direction == -1,
            horizon_ticks=horizon_ticks,
            max_comparisons=max_comparisons,
        )
        result["reference"] = reference
        if result["status"] == "accepted":
            self.recall_episode(result["episode"])
        return result

    @torch.no_grad()
    def replay(
        self,
        steps: int,
        direction: int = 1,
        *,
        reference: str = "working",
        horizon_ticks: int = 20_000,
        max_comparisons: int = 4_000_000,
        on_step: Callable[[int, WorkingState[Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        """Perform a finite sequence of internal selections; work is its durable cursor."""
        from cliste.core.temporal import _integer

        self._ready()
        _integer(steps, "replay steps", 1)
        if on_step is not None and not callable(on_step):
            raise ValueError("on_step must be callable")
        trace = []
        completed = 0
        for index in range(steps):
            result = self.temporal_neighbor(
                direction,
                reference=reference if index == 0 else "working",
                horizon_ticks=horizon_ticks,
                max_comparisons=max_comparisons,
            )
            trace.append(result)
            if result["status"] != "accepted":
                break
            completed += 1
            if on_step is not None:
                on_step(completed, self.working)
        current = self.working
        return dict(
            steps_requested=steps,
            steps_completed=completed,
            trace=trace,
            stop_reason="completed" if completed == steps else trace[-1]["status"],
            final_episode=None if current is None else current.episode,
            comparisons_executed=sum(row["search"].get("comparisons_executed", 0) for row in trace),
            max_comparisons_per_selection=max_comparisons,
        )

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
        """Record the moment on the shared clock and update released work."""
        with self._writer_lock:
            staged = None
            if not self.workspace.held:
                # Memory fills these buffers with the actual replay projection and
                # occurrence context before publishing the history transaction.
                staged = (
                    torch.empty(self.givens.dim, dtype=torch.complex64),
                    torch.empty(self.givens.time_dim, dtype=torch.complex64),
                    to_host(self.origin_codes[0]),
                )
            row = self.episodes.add(
                content,
                stored,
                meaning=meaning,
                observation=observation,
                ticks=int(advance),
                replay_out=None if staged is None else (staged[0], staged[1]),
            )
            if staged is not None:
                observed, when, origin = staged
                self.workspace.observe(WorkingState(observed, when, origin, row))
            return row

    def perceive_state(self, state: torch.Tensor, *, observation: dict | None = None) -> int:
        """Admit one encoded moment with its optional constituent regions.

        Preserve the single tick and scene norm of the sensor replay writer.
        Regional evidence is retained as actual members of the same occurrence.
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
        with self._writer_lock:
            return self._write(self.reading_content(unit), None, self._meaning_none())

    def perceive_frame(self, patches: torch.Tensor) -> int:
        with self._writer_lock:
            vision = self._see(patches)
            meaning = self.meaning_of(patches)
            row = self._write(vision, None, meaning)
            self.beliefs.add_average(meaning if meaning is not None else self._scene(vision))
            return row

    def perceive_photo(self, patches: torch.Tensor, descriptions: list[str]) -> PhotoMoment:
        with self._writer_lock:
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
