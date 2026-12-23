"""Measured track movements in the learner's common encounter history."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from cliste.codecs.track_pairs import TrackPairs
from cliste.codecs.tracks import TRACK_LEVELS, TRACKS, spatial_frequencies
from cliste.core.history import MemoryView
from cliste.core.membership import Member
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember, VectorMemberMetadata
from cliste.core.vsa import unbind

if TYPE_CHECKING:
    from cliste.core.mind import Mind


_WIDTH = 2048
_BATCH = 256
_MOTION = "cliste.track.transition.motion.v1"
_ACTION = "cliste.track.transition.action.v1"
_POSITION = "cliste.track.position.xy.v1"
_EFFECT = "cliste.track.displacement.xy.v1"
_ATTEMPT = (_MOTION, _ACTION, _POSITION)
_MEASURED = (*_ATTEMPT, _POSITION, _EFFECT)


def _xy(values: Any) -> torch.Tensor:
    pair = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    if pair.shape != (2,) or not torch.isfinite(pair).all():
        raise ValueError("expected two finite values")
    return pair


@dataclass(frozen=True)
class TrackOccurrence:
    """The actual common record and its optional earlier ending encounter."""

    index: int
    target: int | None
    observed: bool
    _reader: TrackMotion = field(repr=False, compare=False)

    def _check_view(self, view: MemoryView) -> None:
        if not view.belongs_to(self._reader.history) or self.index >= len(view):
            raise ValueError("track occurrence is outside this captured history")

    def values(self, view: MemoryView) -> tuple[torch.Tensor, ...]:
        """Read motion, action, before, and (when measured) after and effect."""
        self._check_view(view)
        members = view.members(view.whole_at(self.index), stop=5 if self.observed else 3)
        tensors = []
        for member in members:
            if not isinstance(member, VectorMember) or not isinstance(member.value, torch.Tensor):
                raise ValueError("expected an actual dense track member")
            tensors.append(member.value)
        result = tuple(tensors)
        self._reader._validate_record(self, view, result)
        return result

    def effect(self, view: MemoryView) -> torch.Tensor | None:
        """Return the actual measured effect, with absence distinct from zero movement."""
        values = self.values(view)
        return values[4] if self.observed else None


class TrackMotion:
    """The fixed track representation and a derived reader of one common Mind."""

    def __init__(self, mind: Mind) -> None:
        self.mind = mind
        self.history = mind.memory
        self.motor = TrackPairs(spatial_frequencies())
        self.levels = torch.tensor(TRACK_LEVELS, dtype=torch.float64)
        self._producer = self._identity()
        self._offered = self.levels.new_tensor(TRACKS)
        self._actions = {content_digest(self.motor.action(tracks)) for tracks in self._offered}

    def _identity(self) -> tuple[str, str]:
        return (
            "cliste.codecs.track_pairs.v1",
            content_digest(
                (
                    self.motor.spatial,
                    self.motor.roles,
                    self.motor.permutation,
                    self.motor.slots,
                    self.motor.motion_basis,
                    self.motor.speed_basis,
                    self.levels,
                    TRACKS,
                )
            ),
        )

    def _ready(self) -> None:
        if self.mind.memory is not self.history:
            raise ValueError("track reader belongs to a different learner history")
        if self._identity() != self._producer:
            raise ValueError("track representation changed during retained life")

    def _member(self, value: torch.Tensor, representation: str) -> VectorMember:
        return VectorMember(value, representation, self._producer)

    def _compatible(self, field: VectorMemberMetadata | None) -> bool:
        return (
            field is not None
            and field.width == _WIDTH
            and field.dtype == torch.complex64
            and field.producer == self._producer
            and field.packed_bits is None
            and not field.residual
        )

    def _layout(
        self, metadata: tuple[VectorMemberMetadata | None, ...]
    ) -> tuple[bool, bool] | None:
        """Recognize the track layout within arbitrarily composed ordinary memory."""
        if not self._compatible(metadata[0]):
            raise ValueError("incompatible track encounter representation")
        linked = metadata[-1] is None
        fields = metadata[:-1] if linked else metadata
        if any(field is None for field in fields):
            return None
        names = tuple(field.representation for field in fields if field is not None)
        if names not in (_ATTEMPT, _MEASURED):
            # Individual members are also usable in other ordinary encounters.
            return None
        if not all(self._compatible(field) for field in fields):
            raise ValueError("incompatible track encounter representation")
        return names == _MEASURED, linked

    def records(self, view: MemoryView | None = None) -> tuple[TrackOccurrence, ...]:
        """Find claimed movement occurrences from a coherent retained prefix."""
        self._ready()
        view = self.history.read_view() if view is None else view
        if not view.belongs_to(self.history):
            raise ValueError("track read belongs to a different learner history")
        result = []
        targets: set[int] = set()
        for row in range(len(view)):
            first = view.occurrence_member_metadata(row, stop=1)[0]
            if first is None or first.representation != _MOTION:
                continue
            layout = self._layout(view.occurrence_member_metadata(row))
            if layout is None:
                continue
            observed, linked = layout
            target = None
            if linked:
                (reference,) = view.members(view.whole_at(row), start=5 if observed else 3)
                if not isinstance(reference, torch.Tensor):
                    raise ValueError("expected an earlier track encounter reference")
                target = view.occurrence_index(reference)
                if target is None:
                    # An ordinary literal can also accompany these vectors.
                    continue
                if target >= row or target in targets:
                    raise ValueError("invalid or duplicate earlier track encounter reference")
                targets.add(target)
            elif view.dim != _WIDTH:
                raise ValueError("independent track memory requires the actual learner width")
            result.append(TrackOccurrence(row, target, observed, self))
        return tuple(result)

    def _command(self, tracks: Any) -> torch.Tensor:
        offered = torch.isclose(self._offered, _xy(tracks), rtol=0, atol=1e-7).all(dim=1)
        if not offered.any():
            raise ValueError("track pair outside the learned command set")
        return self.motor.action(self._offered[offered][0])

    @torch.no_grad()
    def remember(
        self,
        motion: Any,
        tracks: Any,
        before: Any,
        after: Any = None,
        *,
        episode: int | None = None,
        ticks: int = 0,
    ) -> int:
        """Admit the actual attempt, keeping optional measured feedback independently readable."""
        self._ready()
        motion_member = self._member(self.motor.state(_xy(motion)), _MOTION)
        before_vector = self.motor.translation(_xy(before))
        members: list[Member] = [
            motion_member,
            self._member(self._command(tracks), _ACTION),
            self._member(before_vector, _POSITION),
        ]
        if after is not None:
            after_vector = self.motor.translation(_xy(after))
            members.extend(
                (
                    self._member(after_vector, _POSITION),
                    self._member(unbind(after_vector, before_vector), _EFFECT),
                )
            )
        with self.mind._writer_lock:
            self._ready()
            projection: torch.Tensor | VectorMember = motion_member
            if episode is None:
                if self.history.dim != _WIDTH:
                    raise ValueError("independent track memory requires the actual learner width")
                start = len(self.history)
            else:
                view = self.history.read_view()
                if type(episode) is not int or not 0 <= episode < len(view):
                    raise ValueError("expected an observed episode")
                if any(record.target == episode for record in self.records(view)):
                    raise ValueError("this encounter already has a movement")
                earlier = view.whole_at(episode)
                members.append(earlier)
                if self.history.dim != _WIDTH:
                    projection = earlier
                start = view.watermark
            return self.mind.admit_encoded(
                members,
                ticks=ticks,
                projection=projection,
                select_working=False,
                expected_start=start,
            )

    def _transitions(self, view: MemoryView, chunk: tuple[TrackOccurrence, ...]) -> torch.Tensor:
        """Reconstruct one bounded scoring bank; absent effects retain zero role slots."""
        values = [record.values(view) for record in chunk]
        motions = torch.stack([value[0] for value in values])
        actions = torch.stack([value[1] for value in values])
        pairs = self.motor.pair(motions, actions)
        measured = [i for i, record in enumerate(chunk) if record.observed]
        if measured:
            effects = torch.stack([values[i][4] for i in measured])
            pairs[measured] = self.motor.with_effect(pairs[measured], effects)
        return pairs

    @torch.no_grad()
    def movement(
        self, motion: Any, *, displacement: Any = None, episode: int | None = None
    ) -> dict | None:
        """Select tracks using existing matching policy and actual common record ordinals."""
        if (episode is None) == (displacement is None):
            raise ValueError("supply one displacement or one remembered episode")
        view = self.history.read_view()
        records = self.records(view)
        if episode is None:
            goal = self.motor.translation(_xy(displacement))
        else:
            if type(episode) is not int or not 0 <= episode < len(view):
                raise ValueError("expected an observed episode")
            reference = next((record for record in records if record.index == episode), None)
            if reference is None:
                reference = next((record for record in records if record.target == episode), None)
            if reference is None:
                return None
            goal = reference.effect(view)
            if goal is None:
                return None
        state = self.motor.state(_xy(motion))
        best = None
        count = 0
        for start in range(0, len(records), _BATCH):
            chunk = records[start : start + _BATCH]
            result = self.motor.recall_tracks(
                self._transitions(view, chunk), state=state, effect=goal, levels=self.levels
            )
            if result is None:
                continue
            count += result["matches"]
            if best is None or result["effect_similarity"] > best["effect_similarity"]:
                result["occurrence"] = chunk[result["occurrence"]].index
                best = result
        if best is None or tuple(best["tracks"]) not in TRACKS:
            return None
        best["matches"] = count
        return best

    @torch.no_grad()
    def evidence(self, motion: Any, tracks: Any, displacement: Any) -> dict[str, list[int]]:
        """Inspect real attempts and successes, without counting missing feedback as a vote."""
        view = self.history.read_view()
        records = self.records(view)
        state = self.motor.state(_xy(motion))
        action = self._command(tracks)
        goal = self.motor.translation(_xy(displacement))
        result: dict[str, list[int]] = dict(attempts=[], successes=[], matched_attempts=[])
        for start in range(0, len(records), _BATCH):
            chunk = records[start : start + _BATCH]
            transitions = self._transitions(view, chunk)
            attempts, successes = self.motor.evidence(
                transitions, state=state, action=action, effect=goal
            )
            matched = self.motor.matches(transitions, state=state, action=action)
            for name, selected in (
                ("attempts", attempts),
                ("successes", successes),
                ("matched_attempts", matched),
            ):
                result[name].extend(chunk[i].index for i in selected.tolist())
        return result

    def _validate_values(self, values: tuple[torch.Tensor, ...]) -> None:
        if any(
            value.shape != (_WIDTH,)
            or value.dtype != torch.complex64
            or not torch.isfinite(value).all()
            for value in values
        ):
            raise ValueError("invalid retained track member")
        motion, action, before = values[:3]
        if content_digest(action) not in self._actions:
            raise ValueError("invalid retained track action")
        coordinates = (motion, before, *values[3:])
        tolerance = 32 * torch.finfo(torch.float32).eps
        if any(not bool((value.abs() - 1).abs().le(tolerance).all()) for value in coordinates):
            raise ValueError("invalid retained track coordinate vector")
        if len(values) == 5:
            after, effect = values[3:]
            if not byte_equal(unbind(after, before), effect):
                raise ValueError("retained track effect differs from the measured endpoints")

    def _validate_record(
        self, record: TrackOccurrence, view: MemoryView, values: tuple[torch.Tensor, ...]
    ) -> None:
        self._validate_values(values)
        expected = values[0]
        if view.dim != _WIDTH:
            assert record.target is not None
            expected = view.whole_at(record.target)
        if not byte_equal(view.projection_at(record.index), expected):
            raise ValueError("invalid retained track projection")

    def validate(self) -> None:
        """Validate restored claimed movement occurrences against the common history."""
        view = self.history.read_view()
        for record in self.records(view):
            record.values(view)

    def validate_checkpoint(self, history: dict) -> None:
        """Validate captured movement members without reconstructing a second history."""
        self._ready()
        state = history["state"]
        typed = state.get("typed", {})
        occurrences = state.get("occurrences", ())
        timed = set(occurrences)
        targets: set[int] = set()
        width = state["dim"]
        for root in occurrences:
            slots = state["links"][root]
            first = typed.get(slots[0])
            if first is None or first["representation"] != _MOTION:
                continue
            metadata = tuple(
                VectorMemberMetadata.from_state(typed[slot]) if slot in typed else None
                for slot in slots
            )
            layout = self._layout(metadata)
            if layout is None:
                continue
            observed, linked = layout
            target = None
            if linked:
                target = slots[-1]
                if target not in timed:
                    continue
                if target >= root or target in targets:
                    raise ValueError("invalid or duplicate earlier track encounter reference")
                targets.add(target)
            elif width != _WIDTH:
                raise ValueError("independent track memory requires the actual learner width")
            values = tuple(typed[slot]["value"] for slot in slots[: 5 if observed else 3])
            self._validate_values(values)
            expected = slots[0] if width == _WIDTH else target
            if state["projections"].get(root) != expected:
                raise ValueError("invalid retained track projection")
