"""Memory of independent vectors and the occasions they shared.

Storage indices express membership only. Cosine sees every stored vector.
Nothing here knows which cues are sounds, images, actions or other memories.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
import math
from pathlib import Path
from typing import ClassVar, Self

import torch

from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.rows import Rows
from cliste.core.similarity import cosine
from cliste.core.snapshot_io import atomic_save
from cliste.core.tensors import byte_equal, content_digest


# Bound each temporary complex128 candidate block to 256 MiB for wide recordings.
_SCORE_ELEMENTS = 2**24


class Memory:
    """One space. Each encounter adds one whole and links it to its actual parts."""

    _width: ClassVar[int | None] = Givens.dim

    def __init__(self, dim: int = Givens.dim, *, seed: int = 1) -> None:
        self._initialize(Context(self._settings(dim, seed)))

    @classmethod
    def _settings(cls, dim: int, seed: int) -> Givens:
        if cls._width is not None and dim != cls._width:
            raise ValueError(f"expected width {cls._width}")
        if type(dim) is not int or dim < 14 or type(seed) is not int or not 0 <= seed < 2**40:
            raise ValueError("invalid clock width or seed")
        return Givens(dim=dim, time_dim=dim, seed=seed, blend_scale=0.0)

    @classmethod
    def _with_context(cls, context: Context) -> Self:
        """Keep the original width, device and temporal representation of an existing life."""
        memory = cls.__new__(cls)
        memory._initialize(context)
        return memory

    def _initialize(self, context: Context) -> None:
        self._clock = context
        self._config = context.givens
        dim, seed = self._config.dim, self._config.seed
        self._rng = torch.Generator().manual_seed(seed * 1_000_003 + 173)
        self._states = Rows(dim)
        self._flat: Rows | None = None
        self._times = Rows(self._config.time_dim, context.device)
        self._slots: dict[str, int] = {}
        self._links: dict[int, tuple[int, ...]] = {}

    @property
    def dim(self) -> int:
        return self._config.dim

    def __len__(self) -> int:
        return len(self._times)

    def _replay_rows(self, bank: Rows, times: Rows) -> tuple[Rows, Rows]:
        """Attach a replay view, taking ownership of flat rows on first use."""
        if (bank.dim, times.dim, bank.device, times.device) != (
            self.dim,
            self._config.time_dim,
            self._clock.device,
            self._clock.device,
        ) or len(bank) != len(times):
            raise ValueError("incompatible episode representation")
        if len(bank) and (len(self) or self._flat is not None):
            raise ValueError("cannot combine two recorded histories")
        if not len(self) and self._flat is None:
            self._flat, self._times = bank, times
        return self._flat if self._flat is not None else bank, self._times

    def _index(self) -> None:
        """Index an existing one-vector history only when exact associations are needed.

        A historical life can be several gigabytes. Its replay rows and times are
        already complete. Assign the same deterministic wholes in admission order,
        without writing new occurrences or touching the clock.
        """
        # Inspecting or saving an empty memory must keep attached replay views
        # on the same columns until the first successful admission.
        if self._flat is None or not len(self._flat):
            return
        self._states.reserve(2 * len(self._flat))
        for trace in self._flat.rows[len(self._links) :]:
            self._record(trace[None].cpu(), None)
        self._flat = None

    @property
    def states(self) -> torch.Tensor:
        """Every distinct state, including the wholes. A detached copy."""
        self._index()
        return self._states.rows.clone()

    @property
    def wholes(self) -> torch.Tensor:
        self._index()
        return self._states.rows.index_select(0, torch.tensor(list(self._links), dtype=torch.long))

    @property
    def times(self) -> torch.Tensor:
        return self._times.rows.clone()

    @property
    def context(self) -> Context:
        """The single live context, including any slow bands affected by experience."""
        return self._clock

    def whole_at(self, row: int) -> torch.Tensor:
        """Resolve a replay row to the same identity returned by associative recall."""
        if type(row) is not int or not 0 <= row < len(self):
            raise IndexError("unknown occurrence")
        self._index()
        return self._states.rows[list(self._links)[row]].clone()

    def future(self, ticks: int) -> torch.Tensor:
        """A future time cue at the memory width, without advancing the clock."""
        if type(ticks) is not int or ticks <= 0:
            raise ValueError("expected a positive tick count")
        later = self._clock.fork()
        later.tick(ticks)
        return later.as_state()

    def goal(
        self,
        wanted: torch.Tensor,
        future: torch.Tensor,
        *context: torch.Tensor,
        need: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bundle a target and time with ordinary cues. Keep legacy need= calls readable."""
        if need is not None:
            context = (*context, need)
        rows = [self._rows(v).cpu() for v in (wanted, future, *context)]
        if any(len(x) != 1 for x in rows):
            raise ValueError("expected a single state for each goal constituent")
        return self.observe(torch.cat(rows), ticks=0)

    def _rows(self, x: torch.Tensor, *, allow_empty: bool = False) -> torch.Tensor:
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.complex64
            or x.layout != torch.strided
            or x.ndim not in (1, 2)
            or x.shape[-1] != self.dim
            or (not allow_empty and not x.numel())
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"expected finite complex64 vectors of width {self.dim}")
        return x.detach().reshape(-1, self.dim).contiguous().resolve_conj().resolve_neg()

    def observe(self, parts: torch.Tensor, *, ticks: int = 1) -> torch.Tensor:
        """Give this occurrence a fresh phasor. Share only byte-identical members.

        A member can be another whole. Preserve multiplicity and order for later
        use, but give neither any extra vote when ranking an occurrence.
        """
        whole = self._admit(parts, ticks, identify=True)
        assert whole is not None
        return whole

    def _admit(self, parts: torch.Tensor, ticks: int, *, identify: bool) -> torch.Tensor | None:
        """One transaction for both an ordinary memory write and a timed replay row."""
        rows = self._rows(parts)
        if type(ticks) is not int or ticks < 0:
            raise ValueError("expected a nonnegative tick count")
        future = self._clock.fork()
        if self._config.blend_scale:
            from cliste.core.vsa import bundle

            content = rows[0] if len(rows) == 1 else bundle(rows)
            when = future.encounter(content, ticks)
        else:
            future.tick(ticks)
            when = future.vector
        if self._flat is not None and not identify and len(rows) == 1:
            # This very column is also the replay view. Publish both lengths together.
            n = self._flat.stage(rows, 1)
            t = self._times.stage(when[None], 1)
            self._flat.n, self._times.n = n, t
            whole = None
        else:
            self._index()
            whole = self._record(rows.cpu(), when)
            self._flat = None
        self._clock._commit(future)
        return whole

    def _record(self, rows: torch.Tensor, when: torch.Tensor | None) -> torch.Tensor:
        """Index one whole. An existing flat row already has a time in this memory."""
        new: dict[str, int] = {}
        added: list[torch.Tensor] = []
        members = []
        for row in rows:
            key = content_digest(row)
            index = self._slots.get(key, new.get(key))
            if index is None:
                index = len(self._states) + len(added)
                new[key] = index
                added.append(row)
            else:
                old = (
                    self._states.rows[index]
                    if index < len(self._states)
                    else added[index - len(self._states)]
                )
                if not byte_equal(old, row):
                    raise ValueError("different vectors with one digest")
            members.append(index)
        rng = self._rng.clone_state()
        # A vector from another life may be exactly the phasor we would draw
        # next, particularly after a shared seed. Preserve the input and draw a
        # fresh local identity. Publish the advanced RNG only on a successful write.
        for _ in range(len(self._slots) + len(new) + 1):
            phase = torch.rand(self.dim, generator=rng) * (2 * math.pi)
            whole = torch.polar(torch.ones_like(phase), phase)
            key = content_digest(whole)
            if key not in self._slots and key not in new:
                break
        else:
            raise ValueError("no fresh whole identity")
        position = len(self._states) + len(added)
        new[key] = position
        # Publish all columns together. A failed stage cannot change a previous row.
        n = self._states.stage(torch.stack([*added, whole]), len(added) + 1)
        t = len(self._times) if when is None else self._times.stage(when[None], 1)
        self._states.n, self._times.n = n, t
        self._rng = rng
        self._slots.update(new)
        self._links[position] = tuple(members)
        return whole

    def _traces(self, first: int) -> Iterator[torch.Tensor]:
        """Project actual members for episodic calculations without changing their identities.

        Group adjacent equal-sized encounters so the existing VSA operation can run
        in bounded batches. Identifiers are never substituted for sensory content.
        """
        from itertools import groupby, islice

        from cliste.core.vsa import bundle

        pending = islice(self._links.values(), first, None)
        for width, group in groupby(pending, key=len):
            count = max(1, 2**20 // (self.dim * width))
            while batch := list(islice(group, count)):
                slots = torch.tensor(batch, dtype=torch.long)
                members = self._states.rows.index_select(0, slots.flatten())
                yield members if width == 1 else bundle(members.view(len(batch), width, self.dim))

    def _whole(self, whole: torch.Tensor) -> int | None:
        x = self._rows(whole).cpu()
        self._index()
        slot = self._slots.get(content_digest(x[0]))
        if len(x) != 1 or slot is None or slot not in self._links:
            return None
        return slot if byte_equal(self._states.rows[slot], x[0]) else None

    def parts(self, whole: torch.Tensor) -> torch.Tensor:
        """Open one exact whole identity. This operation does no nearest-neighbour cleanup."""
        slot = self._whole(whole)
        if slot is None:
            raise ValueError("unknown whole")
        return self._states.rows.index_select(0, torch.tensor(self._links[slot]))

    def nested(self, wholes: torch.Tensor) -> Iterator[torch.Tensor]:
        """Open every whole directly inside a recalled experience, wherever it occurs."""
        for whole in self._rows(wholes, allow_empty=True):
            slot = self._whole(whole)
            if slot is None:
                raise ValueError("unknown whole")
            for part in self._links[slot]:
                if part in self._links:
                    yield self._states.rows.index_select(0, torch.tensor(self._links[part]))

    def scores(self, cues: torch.Tensor, *, experiences: bool = False) -> torch.Tensor:
        """One score per cue and candidate. No order, modality, time or metadata prior.

        A part can give evidence for each of its occurrences. Use a maximum
        within each occurrence so a repeated part cannot drown out another.
        """
        x = self._rows(cues)
        if (x.abs().amax(1) == 0).any():
            raise ValueError("a zero cue has no direction")
        if not len(self):
            return torch.empty((len(x), 0), dtype=torch.float64)
        # Use the input device for the dense multiplication. Stored and
        # returned states always retain their original CPU bits.
        self._index()
        query = x.to(cues.device, torch.complex128)
        width = max(1, _SCORE_ELEMENTS // self.dim)
        blocks = [
            cosine(query, block.to(query)).clamp_(-1, 1).cpu()
            for block in self._states.rows.split(width)
        ]
        raw = blocks[0] if len(blocks) == 1 else torch.cat(blocks, 1)
        if not experiences:
            return raw
        groups = [(w, *members) for w, members in self._links.items()]
        slots = torch.tensor([i for row in groups for i in row])
        owners = torch.arange(len(groups)).repeat_interleave(
            torch.tensor([len(row) for row in groups])
        )
        out = raw.new_full((len(x), len(self)), -torch.inf)
        return out.scatter_reduce_(
            1, owners.expand(len(x), -1), raw.index_select(1, slots), reduce="amax"
        )

    def recall(
        self,
        cues: torch.Tensor,
        *,
        experiences: bool = False,
        minimum: float = -1.0,
        tolerance: float = 1e-6,
    ) -> torch.Tensor:
        """Return independent copies of *all* equally good answers in unspecified order.

        One cue is sufficient. Multiple cues explicitly ask a joint question and
        contribute equal scalar evidence. The caller can impose a minimum score.
        """
        x = self._rows(cues)
        return self.recall_many(
            x[None], experiences=experiences, minimum=minimum, tolerance=tolerance
        )[0]

    def recall_many(
        self,
        questions: torch.Tensor,
        *,
        experiences: bool = False,
        minimum: float = -1.0,
        tolerance: float = 1e-6,
    ) -> list[torch.Tensor]:
        """Batch independent questions [batch, cues, dim] without choosing among ties."""
        if not isinstance(questions, torch.Tensor) or questions.ndim != 3 or not questions.numel():
            raise ValueError("expected one or more cues per question")
        if not -1 <= minimum <= 1 or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("invalid minimum or tie tolerance")
        n, k, _ = questions.shape
        raw = self.scores(questions.flatten(0, 1), experiences=experiences)
        if not raw.numel():
            return [self._states.rows.clone() for _ in range(n)]
        scores = raw.view(n, k, -1).mean(1)
        keep = (scores >= scores.amax(1, keepdim=True) - tolerance) & (scores >= minimum)
        indices = keep.nonzero()[:, 1]
        if experiences:
            indices = torch.tensor(list(self._links))[indices]
        answers = self._states.rows.index_select(0, indices)
        return [a.clone() for a in answers.split(keep.sum(1).tolist())]

    def lookup(
        self,
        questions: Sequence[torch.Tensor],
        *,
        device: str | torch.device = "cpu",
        minimum: float = 1 - 1e-6,
    ) -> list[torch.Tensor]:
        """Ask for matching experiences in bounded batches, without recording the questions."""
        groups: dict[int, list[int]] = defaultdict(list)
        queries = [self._rows(q) for q in questions]
        for i, q in enumerate(queries):
            groups[len(q)].append(i)
        answers: dict[int, torch.Tensor] = {}
        for width, indices in groups.items():
            size = max(1, 256 // width)
            for start in range(0, len(indices), size):
                which = indices[start : start + size]
                batch = torch.stack([queries[i] for i in which]).to(device)
                found = self.recall_many(batch, experiences=True, minimum=minimum)
                answers.update(zip(which, found, strict=True))
        return [answers[i] for i in range(len(queries))]

    def follow(
        self,
        answers: Sequence[torch.Tensor],
        contexts: Sequence[torch.Tensor],
        *,
        device: str | torch.device = "cpu",
        minimum: float = 1 - 1e-6,
    ) -> list[torch.Tensor]:
        """Ask again with each returned member and the supplied context, preserving ties."""
        cues = [self._rows(c, allow_empty=True).cpu() for c in contexts]
        calls = [
            (i, torch.vstack((context, part)))
            for i, (rows, context) in enumerate(zip(answers, cues, strict=True))
            for w in self._rows(rows, allow_empty=True)
            for part in self.parts(w)
        ]
        hits = self.lookup([q for _, q in calls], device=device, minimum=minimum)
        groups: list[list[torch.Tensor]] = [[] for _ in answers]
        for (i, _), group in zip(calls, hits, strict=True):
            groups[i].append(group)
        return [torch.cat(g) if g else self._states.rows[:0].clone() for g in groups]

    def remember(
        self, questions: Sequence[torch.Tensor], answers: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Record questions and link each to its actual returns from a common earlier read."""
        pairs = [
            (self._rows(q), self._rows(rows, allow_empty=True))
            for q, rows in zip(questions, answers, strict=True)
        ]
        for _, rows in pairs:
            if any(self._whole(w) is None for w in rows):
                raise ValueError("unknown whole")
        log = []
        for q, rows in pairs:
            asked = self.observe(q)
            for w in rows:
                self.observe(torch.stack((asked, w.cpu())), ticks=0)
            log.append(asked)
        return log

    def ask(
        self, cues: torch.Tensor, *, minimum: float = 1 - 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recall before writing. Return the question whole and all matching experiences."""
        found = self.recall(cues, experiences=True, minimum=minimum)
        return self.remember([cues], [found])[0], found

    def _association_state(self) -> dict:
        """The only durable content for a multipart encounter. Time is stored once per row."""
        self._index()
        return dict(rng=self._rng.get_state(), vectors=self.states, links=self._links.copy())

    def save(self, path: Path) -> None:
        """Write one self-contained checkpoint, never over an existing one."""
        state = dict(
            dim=self.dim,
            seed=self._config.seed,
            clock=self._clock.state()["vector"],
            times=self.times.cpu(),
            **self._association_state(),
        )
        # Preserve the original format whenever it can describe the live clock.
        # Slow bands can change after an encounter, and time can pass without a write.
        settings = self._config
        if not isinstance(settings, Givens):
            raise ValueError("expected core temporal settings")
        try:
            standard = settings == self._settings(self.dim, settings.seed)
        except ValueError:
            # Existing Mind snapshots can have a width outside the public constructor.
            standard = False
        if not standard or (len(self) and not byte_equal(self._times.rows[-1], self._clock.vector)):
            state["givens"] = settings.to_json()
        schema = 2 if "givens" in state else 1
        atomic_save(
            path, dict(schema=schema, state=state, digest=content_digest(state)), replace=False
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("schema") not in (1, 2)
            or not isinstance(payload.get("state"), dict)
            or content_digest(payload["state"]) != payload.get("digest")
        ):
            raise ValueError("invalid independent memory checkpoint")
        state = payload["state"]
        fields = {"dim", "seed", "clock", "rng", "vectors", "links", "times"}
        extended = payload["schema"] == 2
        if extended:
            fields.add("givens")
        if set(state) != fields:
            raise ValueError("invalid independent memory fields")
        if extended:
            settings = Givens.from_json(state["givens"])
            if settings.dim != state["dim"] or settings.seed != state["seed"]:
                raise ValueError("inconsistent memory settings")
        else:
            settings = cls._settings(state["dim"], state["seed"])
        clock = state["clock"]
        if (
            not isinstance(clock, torch.Tensor)
            or clock.shape != (settings.time_dim,)
            or clock.dtype != torch.complex128
            or not torch.isfinite(clock).all()
        ):
            raise ValueError("invalid clock")
        memory = cls._with_context(Context(settings, vector=clock))
        memory._restore(state)
        if (
            not extended
            and len(memory)
            and not byte_equal(memory._times.rows[-1], memory._clock.vector)
        ):
            raise ValueError("clock disagrees with last encounter")
        return memory

    def _restore(self, state: dict) -> None:
        links = state["links"]
        # The tensor digest sorts mapping keys. Separately protect the encounter
        # order that aligns each whole with its clock row.
        if (
            not isinstance(links, dict)
            or any(type(w) is not int for w in links)
            or list(links) != sorted(links)
        ):
            raise ValueError("invalid associations")
        for column, name in ((self._states, "vectors"), (self._times, "times")):
            values = state[name]
            if not isinstance(values, torch.Tensor) or values.ndim != 2:
                raise ValueError("invalid memory column")
            for block in values.split(max(1, 2**20 // column.dim)):
                if not torch.isfinite(block).all():
                    raise ValueError("nonfinite state")
            column.n = column.stage(values, len(links) if name == "times" else None)
        slots = {content_digest(row): i for i, row in enumerate(self._states.rows)}
        if len(slots) != len(self._states):
            raise ValueError("duplicate state")
        used: set[int] = set()
        for whole, members in links.items():
            if (
                whole in used
                or not isinstance(members, tuple)
                or not members
                or any(type(i) is not int or not 0 <= i < whole for i in members)
            ):
                raise ValueError("invalid membership")
            used.update((whole, *members))
        if used != set(range(len(slots))):
            raise ValueError("unlinked or missing state")
        self._rng.set_state(state["rng"])
        self._slots, self._links = slots, links
