"""Calibrated acoustic experience and recall over common retained encounters."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import TYPE_CHECKING, Any

import torch

from cliste.codecs.audio import AudioCodec
from cliste.codecs.audio_candidates import RobustAudioCodec
from cliste.core.history import MemoryView
from cliste.core.linked import LinkedOccurrence, checkpoint_linked_members, linked_occurrences
from cliste.core.memory import Memory
from cliste.core.similarity import cosine
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember
from cliste.life.visual.perception import VisualPerception

if TYPE_CHECKING:
    from cliste.core.mind import Mind


_BANK_BATCH = 256


def _visual(mind: Mind) -> VisualPerception:
    visual = mind.perception
    if not isinstance(visual, VisualPerception) or visual.mind is not mind:
        raise ValueError("audio integration requires a configured visual component")
    return visual


@dataclass(frozen=True, eq=False)
class AudioMemory:
    """A calibrated acoustic representation and derived reader of actual Memory."""

    codec: AudioCodec | RobustAudioCodec
    history: Memory
    _identity: str = field(init=False, repr=False)
    _basis_versions: tuple[tuple[tuple[int, int | str], ...], int | None] = field(
        init=False, repr=False
    )
    _basis_digest: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_identity", self.codec.identity)
        object.__setattr__(self, "_basis_versions", self._versions())
        self.ready()
        # Public callers may supply an already-used codec. A config-only
        # checkpoint can reconstruct only the actual deterministic basis.
        reference = AudioCodec.from_configuration(self.codec.configuration(), self.codec.device)
        if getattr(reference, "level_dimensions", None) != getattr(
            self.codec, "level_dimensions", None
        ) or any(
            not byte_equal(actual, expected)
            for actual, expected in zip(
                self._basis(self.codec), self._basis(reference), strict=True
            )
        ):
            raise ValueError("audio encoder basis differs from its configuration")
        object.__setattr__(self, "_basis_digest", content_digest(self._basis(self.codec)))

    @staticmethod
    def _basis(codec: AudioCodec | RobustAudioCodec) -> list[torch.Tensor]:
        vectors = [codec.projection, codec.positions]
        if isinstance(codec, RobustAudioCodec):
            vectors.append(codec.level_frequencies)
        return vectors

    def _versions(self) -> tuple[tuple[tuple[int, int | str], ...], int | None]:
        """Track the realized encoder basis without cloning it on each query."""
        versions: list[tuple[int, int | str]] = []
        for vector in self._basis(self.codec):
            version: int | str
            try:
                version = vector._version
            except RuntimeError:
                # Tensors created with inference mode have no version counter.
                version = content_digest(vector)
            versions.append((id(vector), version))
        return tuple(versions), getattr(self.codec, "level_dimensions", None)

    def ready(self) -> None:
        """Require the fixed calibration and basis used to identify retained audio."""
        configuration = self.codec.configuration()
        identity = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        if identity != self._identity or self.codec.identity != self._identity:
            raise ValueError("invalid audio encoder identity")
        if self._versions() != self._basis_versions:
            raise ValueError("audio encoder basis changed during retained life")

    @property
    def representation(self) -> str:
        return f"cliste.audio.event.v1:{self.codec.identity}"

    @property
    def producer(self) -> tuple[str, str]:
        return "cliste.codecs.audio.event.v1", self.codec.identity

    def validate_vector(self, sound: torch.Tensor) -> None:
        if (
            not isinstance(sound, torch.Tensor)
            or sound.shape != (self.codec.spec.dim,)
            or sound.dtype != torch.complex64
            or not torch.isfinite(sound).all()
        ):
            raise ValueError("invalid auditory content vector")
        norm = sound.norm()
        if not torch.isfinite(norm) or float(norm) < 1e-8:
            raise ValueError("invalid auditory content norm")

    def member(self, sound: torch.Tensor) -> VectorMember:
        """Describe the exact encoded acoustic vector for common admission."""
        self.ready()
        self.validate_vector(sound)
        return VectorMember(sound, self.representation, self.producer)

    def records(self, view: MemoryView | None = None) -> tuple[LinkedOccurrence, ...]:
        """Resolve acoustic records by actual occurrence identity in acquisition order."""
        self.ready()
        view = self.history.read_view() if view is None else view
        if not view.belongs_to(self.history):
            raise ValueError("audio view belongs to a different learner history")
        return linked_occurrences(
            view,
            representation=self.representation,
            producer=self.producer,
            width=self.codec.spec.dim,
        )

    def __len__(self) -> int:
        return len(self.records())

    def encode(self, samples: Any) -> torch.Tensor:
        self.ready()
        return self.codec.encode(samples)

    def _rank_batch(
        self,
        sounds: torch.Tensor,
        view: MemoryView,
        records: tuple[LinkedOccurrence, ...],
        *,
        include_scores: bool = False,
    ) -> list[dict]:
        best: list[list[tuple[float, int]]] = [[] for _ in sounds]
        scores: list[float | None] | None = [None] * len(view) if include_scores else None
        for start in range(0, len(records), _BANK_BATCH):
            chunk = records[start : start + _BANK_BATCH]
            bank = []
            for record in chunk:
                sound = record.member(view).decoded()
                self.validate_vector(sound)
                bank.append(sound)
            similarity = cosine(sounds, torch.stack(bank))
            order = similarity.argsort(descending=True, stable=True)[:, :2]
            competing = similarity.gather(1, order)
            for i, (indices, values) in enumerate(
                zip(order.tolist(), competing.tolist(), strict=True)
            ):
                candidates = [
                    (value, start + index) for index, value in zip(indices, values, strict=True)
                ]
                best[i] = sorted(best[i] + candidates, key=lambda pair: (-pair[0], pair[1]))[:2]
            if scores is not None:
                for record, score in zip(chunk, similarity[0].tolist(), strict=True):
                    scores[record.index] = score

        results = []
        policy = self.codec.spec
        for ranking in best:
            result: dict[str, Any]
            if not ranking:
                result = dict(
                    status="empty",
                    episode=None,
                    candidate=None,
                    audio_row=None,
                    score=0.0,
                    margin=0.0,
                )
            else:
                score, index = ranking[0]
                margin = score - (ranking[1][0] if len(ranking) > 1 else 0.0)
                record = records[index]
                candidate = record.index if record.target is None else record.target
                if score < policy.score_threshold:
                    status = "below_threshold"
                elif margin <= 0.0 or margin < policy.margin_threshold:
                    status = "ambiguous"
                else:
                    status = "accepted"
                result = dict(
                    status=status,
                    episode=candidate if status == "accepted" else None,
                    candidate=candidate,
                    audio_row=record.index,
                    score=score,
                    margin=margin,
                )
            if include_scores:
                result["scores"] = scores if ranking else []
            results.append(result)
        return results

    def query(self, sound: torch.Tensor, *, view: MemoryView | None = None) -> dict:
        """Score compatible raw acoustic members and return their actual referents."""
        self.validate_vector(sound)
        view = self.history.read_view() if view is None else view
        return self._rank_batch(sound.cpu()[None], view, self.records(view), include_scores=True)[0]

    def query_many(
        self, sounds: torch.Tensor, *, batch_size: int = 32, view: MemoryView | None = None
    ) -> list[dict]:
        """Evaluate bounded query and memory chunks against one captured prefix."""
        if (
            not isinstance(sounds, torch.Tensor)
            or sounds.ndim != 2
            or sounds.shape[1] != self.codec.spec.dim
            or sounds.dtype != torch.complex64
            or type(batch_size) is not int
            or not 1 <= batch_size <= 64
        ):
            raise ValueError("invalid batched auditory queries")
        for sound in sounds:
            self.validate_vector(sound)
        view = self.history.read_view() if view is None else view
        records = self.records(view)
        results = []
        for start in range(0, len(sounds), batch_size):
            results.extend(
                self._rank_batch(sounds[start : start + batch_size].cpu(), view, records)
            )
        return results

    def sounds_at(self, episode: int, *, view: MemoryView | None = None) -> list[torch.Tensor]:
        """Read the exact acoustic members linked to or retained by an encounter."""
        view = self.history.read_view() if view is None else view
        if type(episode) is not int or not 0 <= episode < len(view):
            raise ValueError("expected a retained encounter")
        sounds = [
            record.member(view).decoded()
            for record in self.records(view)
            if record.target == episode or record.index == episode
        ]
        for sound in sounds:
            self.validate_vector(sound)
        return sounds

    def _validate(self) -> None:
        view = self.history.read_view()
        for record in self.records(view):
            self.validate_vector(record.member(view).decoded())

    def validate_checkpoint(self, history: dict) -> None:
        """Verify the captured common payload before publishing encoder configuration."""
        for vector in checkpoint_linked_members(
            history,
            representation=self.representation,
            producer=self.producer,
            width=self.codec.spec.dim,
        ):
            self.validate_vector(vector)

    def state(self, *, history: dict | None = None) -> dict:
        """Retain the encoder configuration. Acoustic evidence lives in common Memory."""
        self.ready()
        if content_digest(self._basis(self.codec)) != self._basis_digest:
            raise ValueError("audio encoder basis changed during retained life")
        if history is None:
            self._validate()
        else:
            self.validate_checkpoint(history)
        configuration = self.codec.configuration()
        return dict(schema=2, encoder=configuration, identity=self._identity)

    @classmethod
    def from_state(cls, state: dict, mind: Mind) -> AudioMemory:
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "encoder", "identity"}
            or type(state["schema"]) is not int
            or state["schema"] != 2
        ):
            raise ValueError("unsupported auditory component state")
        result = cls(AudioCodec.from_configuration(state["encoder"], mind.device), mind.memory)
        if state["identity"] != result.codec.identity:
            raise ValueError("invalid audio encoder identity")
        result._validate()
        return result


def _audio(mind: Mind) -> AudioMemory:
    visual = _visual(mind)
    if visual.audio is None:
        raise ValueError("experimental audio is not enabled")
    if visual.audio.history is not mind.memory:
        raise ValueError("audio view belongs to a different learner history")
    return visual.audio


def enable_audio(mind: Mind, configuration: dict) -> dict:
    with mind._writer_lock:
        mind._ready()
        visual = _visual(mind)
        if visual._codec_trial is not None:
            raise ValueError("audio qualification requires a single frozen visual codec")
        if visual.audio is not None:
            raise ValueError("audio is already enabled; encoder migration is not implicit")
        audio = AudioMemory(AudioCodec.from_configuration(configuration, mind.device), mind.memory)
        audio._validate()
        count = len(audio)
        visual.audio = audio
        return dict(
            experimental=True,
            encoder_identity=audio.codec.identity,
            records=count,
        )


def remember_audio(mind: Mind, samples: Any, episode: int) -> dict:
    """Admit an acoustic encounter explicitly referring to a retained sight."""
    with mind._writer_lock:
        mind._ready()
        audio = _audio(mind)
        history = _visual(mind).history.read_view()
        if (
            type(episode) is not int
            or not 0 <= episode < len(history)
            or not history.is_visual(episode)
        ):
            raise ValueError("sound must accompany an existing native visual encounter")
        member = audio.member(audio.encode(samples))
        target = history.view.whole_at(episode)
        projection = member if member.width == mind.memory.dim else target
        count = len(audio.records(history.view))
        row = mind.admit_encoded(
            [member, target],
            ticks=0,
            projection=projection,
            select_working=False,
            expected_start=history.view.watermark,
        )
        return dict(status="remembered", audio_row=row, records=count + 1)


def observe_audio(
    mind: Mind, samples: Any, *, ticks: int | None = None, select_working: bool = True
) -> dict:
    """Admit an independent acoustic experience in the learner's actual width."""
    with mind._writer_lock:
        mind._ready()
        audio = _audio(mind)
        member = audio.member(audio.encode(samples))
        if member.width != mind.memory.dim:
            raise ValueError("independent sound requires the actual learner width")
        elapsed = _visual(mind).default_ticks if ticks is None else ticks
        view = mind.memory.read_view()
        count = len(audio.records(view))
        row = mind.admit_encoded(
            [member],
            ticks=elapsed,
            projection=member,
            select_working=select_working,
            expected_start=view.watermark,
        )
        return dict(status="remembered", episode=row, audio_row=row, records=count + 1)


def recall_audio(mind: Mind, samples: Any, *, install: bool = False) -> dict:
    with mind._writer_lock:
        mind._ready()
        audio = _audio(mind)
        view = mind.memory.read_view()
        result = audio.query(audio.encode(samples), view=view)
        if result["status"] == "accepted" and install:
            if not view.is_current(mind.memory):
                raise ValueError("retained memory changed during audio recall")
            mind.recall_episode(result["episode"])
        return result
