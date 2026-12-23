"""Planar scan encoding and association over retained common encounters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch

from cliste.codecs.lidar import ScanGeometry, decode_scan, encode_scan
from cliste.core.history import MemoryView
from cliste.core.linked import LinkedOccurrence, checkpoint_linked_members, linked_occurrences
from cliste.core.memory import Memory
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember
from cliste.codecs.visual_cues import exact_matches
from cliste.life.visual.perception import VisualPerception

if TYPE_CHECKING:
    from cliste.core.mind import Mind
    from cliste.life.visual.history import NativeHistoryRead


def answer(indices):
    if len(indices) == 1:
        return dict(status="accepted", episode=int(indices[0]))
    return dict(status="ambiguous" if len(indices) else "unrecognized", episode=None)


def _visual(mind: Mind) -> VisualPerception:
    visual = mind.perception
    if not isinstance(visual, VisualPerception) or visual.mind is not mind:
        raise ValueError("LiDAR integration requires a configured visual component")
    return visual


@dataclass(frozen=True, eq=False)
class LidarMemory:
    """A scan representation and derived lookup bound to the learner's actual Memory."""

    geometry: ScanGeometry
    history: Memory
    width: int

    def __post_init__(self) -> None:
        if self.geometry.beams > self.width:
            raise ValueError("scan exceeds the configured width")

    @property
    def representation(self) -> str:
        return f"cliste.lidar.scan.v1:{content_digest(asdict(self.geometry))}"

    @property
    def producer(self) -> tuple[str, str]:
        return "cliste.codecs.lidar.fft.v1", content_digest(asdict(self.geometry))

    def _member(self, vector: torch.Tensor) -> VectorMember:
        return VectorMember(vector, self.representation, self.producer)

    def records(self, view: MemoryView | None = None) -> tuple[LinkedOccurrence, ...]:
        """Resolve the eligible scan records in chronological acquisition order."""
        view = self.history.read_view() if view is None else view
        if not view.belongs_to(self.history):
            raise ValueError("LiDAR read belongs to a different learner history")
        return linked_occurrences(
            view,
            representation=self.representation,
            producer=self.producer,
            width=self.width,
        )

    def __len__(self) -> int:
        return len(self.records())

    def _decode(self, vector: torch.Tensor) -> dict:
        try:
            scan = decode_scan(self.geometry, vector)
            _, reconstructed, _ = encode_scan(scan, self.width)
        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError("invalid retained LiDAR scan encoding") from error
        if len(exact_matches(vector, reconstructed[None])) != 1:
            raise ValueError("invalid retained LiDAR scan encoding")
        return scan

    def _validate(self) -> None:
        view = self.history.read_view()
        records = self.records(view)
        if not records:
            raise ValueError("LiDAR component has no retained scan occurrences")
        for record in records:
            self._decode(record.member(view).decoded())

    def validate_checkpoint(self, history: dict) -> None:
        """Verify the captured common payload before saving the codec configuration."""
        count = 0
        for vector in checkpoint_linked_members(
            history,
            representation=self.representation,
            producer=self.producer,
            width=self.width,
        ):
            self._decode(vector)
            count += 1
        if not count:
            raise ValueError("LiDAR component has no retained scan occurrences")

    @classmethod
    def _configured(cls, mind: Mind, geometry: ScanGeometry) -> LidarMemory:
        visual = _visual(mind)
        if visual._codec_trial is not None:
            raise ValueError("LiDAR image cues require a single visual codec")
        current = visual.lidar
        if current is None:
            return cls(geometry, mind.memory, visual.spec.time_dim)
        if current.history is not mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        if current.geometry != geometry:
            raise ValueError("LiDAR sensor frame or beam geometry changed")
        return current

    @staticmethod
    def _require_target(mind: Mind, episode: int) -> None:
        history = _visual(mind).history.read_view()
        if (
            type(episode) is not int
            or not 0 <= episode < len(history)
            or not history.is_visual(episode)
        ):
            raise ValueError("LiDAR pairing requires a retained visual encounter")

    @classmethod
    def remember(cls, mind: Mind, scan: dict, episode: int) -> dict:
        """Record a scan and a reference to its explicitly supplied earlier sight."""
        geometry, vector, _ = encode_scan(scan, _visual(mind).spec.time_dim)
        with mind._writer_lock:
            return cls._configured(mind, geometry)._pair(mind, episode, vector)

    def _pair(self, mind: Mind, episode: int, vector: torch.Tensor) -> dict:
        self._require_target(mind, episode)
        view = self.history.read_view()
        records = self.records(view)
        matching = [record for record in records if record.target == episode]
        if matching:
            if len(matching) != 1 or not byte_equal(matching[0].member(view).decoded(), vector):
                raise ValueError("episode already has a different scan")
            return dict(episode=episode, records=len(records))

        member = self._member(vector)
        target = view.whole_at(episode)
        # Variable-width numerical fixtures can refer to an existing life-width
        # phasor. A current-width scan supplies its own actual projection.
        projection = member if member.width == self.history.dim else target
        mind.admit_encoded(
            [member, target],
            ticks=0,
            projection=projection,
            select_working=False,
            expected_start=view.watermark,
        )
        _visual(mind).lidar = self
        return dict(episode=episode, records=len(records) + 1)

    @classmethod
    def observe(
        cls, mind: Mind, scan: dict, *, ticks: int | None = None, select_working: bool = True
    ) -> dict:
        """Admit an independent scan with its own occurrence time and identity."""
        visual = _visual(mind)
        geometry, vector, _ = encode_scan(scan, visual.spec.time_dim)
        with mind._writer_lock:
            current = cls._configured(mind, geometry)
            member = current._member(vector)
            if member.width != mind.memory.dim:
                raise ValueError("independent scans require the actual learner width")
            view = mind.memory.read_view()
            records = len(current.records(view))
            elapsed = visual.default_ticks if ticks is None else ticks
            row = mind.admit_encoded(
                [member],
                ticks=elapsed,
                projection=member,
                select_working=select_working,
                expected_start=view.watermark,
            )
            visual.lidar = current
            return dict(episode=row, records=records + 1)

    def replay_pair(self, mind: Mind, episode: int, *, source_episode: int | None = None) -> dict:
        """Replay an actual paired scan using its source encounter reference."""
        source = episode if source_episode is None else source_episode
        view = self.history.read_view()
        matching = [record for record in self.records(view) if record.target == source]
        with mind._writer_lock:
            self._require_target(mind, episode)
            if len(matching) != 1 or not byte_equal(
                view.time_at(source).cpu(), mind.time_at(episode).cpu()
            ):
                raise ValueError("recorded LiDAR context differs from replay")
            current = self._configured(mind, self.geometry)
            return current._pair(mind, episode, matching[0].member(view).decoded())

    @staticmethod
    def _paired_images(
        visual: NativeHistoryRead, matches: list[LinkedOccurrence]
    ) -> list[list[int]]:
        """Group actual linked visual occurrences by exact retained content."""
        targets = {record.target for record in matches if record.target is not None}
        groups: dict[str, list[int]] = {}
        for episode in visual.eligible_indices:
            if episode in targets:
                digest = content_digest(visual.packed_record_at(episode))
                groups.setdefault(digest, []).append(episode)
        return list(groups.values())

    def _matches(
        self, view: MemoryView, records: tuple[LinkedOccurrence, ...], vector: torch.Tensor
    ) -> list[LinkedOccurrence]:
        matches: list[LinkedOccurrence] = []
        for start in range(0, len(records), 256):
            batch = records[start : start + 256]
            values = torch.stack([record.member(view).decoded() for record in batch])
            matches.extend(batch[index] for index in exact_matches(vector, values).tolist())
        return matches

    def query(self, mind: Mind, scan: dict, *, include_images: bool = False) -> dict:
        """Find exact encoded scans, using their explicit occurrence references."""
        geometry, vector, hits = encode_scan(scan, self.width)
        if self.geometry != geometry:
            raise ValueError("LiDAR sensor frame or beam geometry changed")
        if not hits:
            result = dict(status="insufficient_returns", episode=None)
            return {**result, "image_groups": []} if include_images else result
        if self.history is not mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        visual = _visual(mind).history.read_view()
        records = self.records(visual.view)
        matches = self._matches(visual.view, records, vector)
        result = answer([r.index if r.target is None else r.target for r in matches])
        if include_images:
            result["image_groups"] = self._paired_images(visual, matches)
        return result

    def from_episode(self, episode: int) -> dict:
        """Read a scan associated with an explicitly selected occurrence."""
        view = self.history.read_view()
        if type(episode) is not int or not 0 <= episode < len(view):
            raise ValueError("expected a retained encounter")
        return self._read_episode(view, episode, standalone=True)

    def _read_episode(self, view: MemoryView, episode: int, *, standalone=False) -> dict:
        matches = [
            record
            for record in self.records(view)
            if record.target == episode
            or (standalone and record.target is None and record.index == episode)
        ]
        if not matches:
            return dict(status="unpaired", episode=episode)
        if len(matches) != 1:
            return dict(status="ambiguous", episode=None)
        record = matches[0]
        return dict(
            status="accepted",
            episode=episode,
            scan=self._decode(record.member(view).decoded()),
        )

    def from_image(self, mind: Mind, frame: torch.Tensor) -> dict:
        if self.history is not mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        visual = _visual(mind)
        history = visual.history.read_view()
        cue = visual.codec.envelope(frame)["overview"].cpu()
        choice = answer(history.match_overview(cue))
        if choice["episode"] is None:
            return choice
        # Resolve from the same prefix used for the visual cue.
        return self._read_episode(history.view, choice["episode"])

    def state(self, *, history: dict | None = None) -> dict:
        """Retain only codec geometry. The scans and links live in common Memory."""
        if history is None:
            self._validate()
        else:
            self.validate_checkpoint(history)
        return dict(schema=2, geometry=asdict(self.geometry))

    @classmethod
    def from_state(cls, state: dict[str, Any], mind: Mind) -> LidarMemory:
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "geometry"}
            or type(state["schema"]) is not int
            or state["schema"] != 2
            or not isinstance(state["geometry"], dict)
        ):
            raise ValueError("invalid LiDAR component schema")
        try:
            geometry = ScanGeometry(**state["geometry"])
        except TypeError as error:
            raise ValueError("invalid LiDAR geometry") from error
        result = cls(geometry, mind.memory, _visual(mind).spec.time_dim)
        result._validate()
        return result
