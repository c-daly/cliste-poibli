"""Visual acquisition, recognition and construction components for a core Mind."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
from typing import TYPE_CHECKING, Any

import torch

from cliste.core.context import default_bands
from cliste.core.host import to_host
from cliste.core.memory import Memory
from cliste.core.patterns import PatternBank, VocabularyConfig
from cliste.core.mind import Mind, PreparedAdmission
from cliste.life.visual.acquisition import acquire_frame, validate_inputs
from cliste.codecs.vision import place_codes
from cliste.codecs.visual_cues import compose_visible, eligible_features
from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.life.visual.history import NativeHistoryStore, native_history_settings
from cliste.life.visual.recall_cache import MemoryView, RecallCache
from cliste.life.visual.region_search import (
    empty_result,
    ranked_result,
    recall_vector_norm,
    region_chunks,
    result_status,
    scan,
    scan_vector,
    score_cues,
)

if TYPE_CHECKING:
    from cliste.life.acoustic_memory import AudioMemory
    from cliste.life.lidar_memory import LidarMemory
from cliste.core.packing import dequantize

KIND = "cliste-native-life-mind"


class UnsupportedVisualSnapshotSchema(ValueError):
    """A version mismatch must not be treated as ordinary snapshot corruption."""


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _tensor(value, shape, dtype, label):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != dtype
        or value.device.type != "cpu"
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"invalid {label}")
    return value


@dataclass(frozen=True)
class NativeSpec:
    dim: int
    seed: int = 1
    max_patterns: int = 512
    score_threshold: float = 0.40
    margin_threshold: float = 0.02
    time_dim: int = 2048
    tick_ms: int = 10
    photo_ticks: int = 200
    bands: tuple[tuple[int, int], ...] = field(default_factory=lambda: default_bands(2048))
    blend_from: int = 100
    blend_scale: float = 0.0
    now_from: int = 10_000
    origin_dim: int = 2048

    def __post_init__(self):
        _integer(self.dim, "dimension", 64)
        _integer(self.seed, "seed")
        _integer(self.max_patterns, "max_patterns", 1)
        if self.seed * 1_000_003 + 29 >= 2**64:
            raise ValueError("seed exceeds declared generators")
        for name, low, high in (("score_threshold", -1, 1), ("margin_threshold", 0, 2)):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, float(value))
        fixed = dict(
            time_dim=2048,
            tick_ms=10,
            photo_ticks=200,
            bands=default_bands(2048),
            blend_from=100,
            now_from=10_000,
            origin_dim=2048,
        )
        if not isinstance(self.bands, tuple) or any(
            not isinstance(band, tuple)
            or len(band) != 2
            or any(type(item) is not int for item in band)
            for band in self.bands
        ):
            raise ValueError("invalid temporal band representation")
        for name, expected in fixed.items():
            value = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"unsupported native temporal setting: {name}")
        if type(self.blend_scale) is not float or self.blend_scale not in (0.0, 1.0):
            raise ValueError("unsupported native temporal setting: blend_scale")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.keys() != {f.name for f in fields(cls)}:
            raise ValueError("invalid native specification fields")
        raw = dict(value)
        if not isinstance(raw["bands"], (list, tuple)) or any(
            not isinstance(band, (list, tuple)) for band in raw["bands"]
        ):
            raise ValueError("invalid temporal bands")
        raw["bands"] = tuple(tuple(band) for band in raw["bands"])
        return cls(**raw)


@dataclass(frozen=True)
class NativeQuerySearch:
    """Transient search evidence; sharing it never installs a recalled answer.

    Retained records are immutable in normal use. Owner references and byte fingerprints
    reject reuse after admission or content mutation without copying retained vectors.
    Context-only interventions may reuse the content search deliberately.
    """

    raw: dict
    vector: torch.Tensor | None
    view: MemoryView = field(repr=False, compare=False)


class VisualPerception:
    """Visual codec state and operations bound to one continuing Mind."""

    def __init__(
        self,
        mind: Mind,
        codec: FeatureCodec,
        spec: NativeSpec,
        *,
        allowed_identities: tuple[tuple[str, str], ...] | None = None,
    ):
        codec.ready()
        if codec.dim != mind.memory.dim or mind.givens != native_history_settings(spec):
            raise ValueError("visual codec and learner history settings differ")
        self.mind = mind
        self.codec, self.spec = codec, spec
        self.identity = tuple(codec.identity)
        self.default_ticks = spec.photo_ticks
        self.history = NativeHistoryStore(codec, mind.memory, allowed_identities=allowed_identities)
        if len(self.history):
            reader = self.history.read_view()
            reader.validate_retained()
            if not reader.view.is_current(mind.memory):
                raise ValueError("retained memory changed during visual attachment")
        self.bank = PatternBank(
            codec.dim,
            VocabularyConfig(
                max_entries=spec.max_patterns, threshold=0.95, margin=0.0, position_restricted=False
            ),
            mind.device,
        )
        self._last_query_vector = None
        self.last_observation = None
        self._recall_cache = RecallCache()
        self._codec_trial = None
        self._active_acquisition = "original"
        self._acquisition_generation = 0
        self._frozen_bank_signature = None
        self._scene_recall = None
        self._scene_owned_working = None
        self.recurrence = None
        self.audio: AudioMemory | None = None
        self.lidar: LidarMemory | None = None

    def on_hold(self) -> None:
        """Explicit retention revokes provisional visual recall ownership."""
        self._scene_owned_working = None

    def read_working(self, row: int) -> DensePercept | torch.Tensor:
        """Materialize the retained visual content or ordinary occurrence projection."""
        view = self.history.read_view()
        if view.is_visual(row):
            return view.dense_percept_at(row)
        return view.view.projection_at(row).to(device="cpu", dtype=torch.complex64)

    @torch.no_grad()
    def prepare_batch(
        self,
        sequence: Any,
        *,
        start: int,
        held: bool,
        acquire: bool = True,
        source_ids: Any = None,
        **settings: Any,
    ) -> PreparedAdmission:
        """Prepare visual encounters and acquired banks without publishing history."""
        if settings:
            raise TypeError(f"unknown visual acquisition settings: {sorted(settings)}")
        self.ready()
        source_ids = validate_inputs(sequence, acquire, source_ids)
        if not sequence:
            return PreparedAdmission([], [], None, lambda: None)
        acquisition = self.acquisition_codec
        if self._codec_trial is not None:
            self._codec_trial.validate_bank(
                self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n]
            )
        bank = self.bank.fork()
        recurrence = None if self.recurrence is None else self.recurrence.fork()
        records, reports = [], []
        for offset, (pixels, source_id) in enumerate(zip(sequence, source_ids, strict=True)):
            dense, report = acquire_frame(
                acquisition,
                pixels,
                bank,
                recurrence,
                episode=start + offset,
                acquire=acquire,
                learn_patterns=acquire and self._codec_trial is None,
                source_id=source_id,
            )
            records.append(self.history.pack_record(dense))
            reports.append(report)
        encounters, projections = self.history.prepare_records(records)
        if recurrence is not None:
            recurrence.bind_occurrences(start, encounters)
        content = None if held else self.history.dense_percept(records[-1])

        def publish():
            self.bank = bank
            self.recurrence = recurrence
            self.last_observation = reports

        return PreparedAdmission(encounters, projections, content, publish)

    def export_checkpoint(self, *, history: dict, copy: bool) -> dict:
        """Serialize visual component state alongside the shared learner history."""
        from cliste.life.visual.snapshot import export

        return export(self.mind, history=history, copy=copy)

    def remember_lidar(self, scan, episode):
        """Pair a planar scan with the native temporal context of a visual episode."""
        from cliste.life.lidar_memory import LidarMemory

        with self.mind._writer_lock:
            self.ready()
            return LidarMemory.remember(self.mind, scan, episode)

    def observe_scan(self, scan, *, ticks=None, select_working=True):
        """Admit an independent scan encounter through the shared Mind."""
        from cliste.life.lidar_memory import LidarMemory

        with self.mind._writer_lock:
            self.ready()
            return LidarMemory.observe(self.mind, scan, ticks=ticks, select_working=select_working)

    def query_lidar(self, scan, *, include_images=False):
        self.ready()
        if self.lidar is None:
            result = dict(status="unpaired", episode=None)
            return {**result, "image_groups": []} if include_images else result
        return self.lidar.query(self.mind, scan, include_images=include_images)

    def lidar_from_image(self, frame):
        self.ready()
        if self.lidar is None:
            return dict(status="unpaired", episode=None)
        return self.lidar.from_image(self.mind, frame)

    def lidar_from_episode(self, episode):
        self.ready()
        if self.lidar is None:
            return dict(status="unpaired", episode=None)
        if self.lidar.history is not self.mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        return self.lidar.from_episode(episode)

    def enable_audio(self, configuration):
        from cliste.life.acoustic_memory import enable_audio

        with self.mind._writer_lock:
            return enable_audio(self.mind, configuration)

    def remember_audio(self, samples, episode):
        from cliste.life.acoustic_memory import remember_audio

        with self.mind._writer_lock:
            return remember_audio(self.mind, samples, episode)

    def observe_audio(self, samples, *, ticks=None, select_working=True):
        """Admit an independent acoustic encounter through the shared Mind."""
        from cliste.life.acoustic_memory import observe_audio

        return observe_audio(self.mind, samples, ticks=ticks, select_working=select_working)

    def sounds_at(self, episode):
        """Read the actual sound members at or linked to an earlier occurrence."""
        self.ready()
        if type(episode) is not int or not 0 <= episode < self.mind.size:
            raise ValueError("expected a retained encounter")
        return [] if self.audio is None else self.audio.sounds_at(episode)

    def audio_from_image(self, frame):
        """Resolve a familiar visual cue and return its linked acoustic members."""
        self.ready()
        history = self.history.read_view()
        cue = self.codec.envelope(frame)["overview"].cpu()
        rows = history.match_overview(cue)
        if len(rows) != 1:
            return dict(
                status="ambiguous" if rows else "unrecognized",
                episode=None,
                candidates=rows,
                sounds=[],
            )
        episode = rows[0]
        sounds = [] if self.audio is None else self.audio.sounds_at(episode, view=history.view)
        return dict(
            status="accepted" if sounds else "unpaired",
            episode=episode,
            candidates=rows,
            sounds=sounds,
        )

    def recall_audio(self, samples, *, install=False):
        from cliste.life.acoustic_memory import recall_audio

        return recall_audio(self.mind, samples, install=install)

    def recall_audio_sequence(self, samples, policy=None, *, install=False):
        from cliste.life.audio_sequence import recall_audio_sequence

        return recall_audio_sequence(self.mind, samples, policy, install=install)

    def enable_recurrence(self, config=None):
        """Opt in without fabricating constituent history for existing memories."""
        from cliste.life.visual.recurrence import NativeRecurrence, RecurrenceConfig

        with self.mind._writer_lock:
            self.ready()
            if self.recurrence is not None:
                raise ValueError("visual recurrence is already enabled")
            if self._codec_trial is not None:
                raise ValueError("visual recurrence requires a single acquisition codec")
            if config is not None and not isinstance(config, RecurrenceConfig):
                raise ValueError("expected RecurrenceConfig")
            self.recurrence = NativeRecurrence(
                self.codec, self.spec.max_patterns, config, history=self.mind.memory
            )
            return self.recurrence.status()

    def associate_recurrence(self, pixels, visibility=None, *, min_support=None, limit=10):
        self.ready()
        if self.recurrence is None:
            raise ValueError("visual recurrence is not enabled")
        return self.recurrence.query(
            self.mind, pixels, visibility, min_support=min_support, limit=limit
        )

    def associate_recurrence_alignment(
        self, pixels, visibility=None, *, min_support=None, limit=10, progress=None
    ):
        """Explicit slow visual association; never learns or installs working content."""
        from cliste.life.visual.recurrence_alignment import associate_pieces_aligned

        return associate_pieces_aligned(
            self.mind,
            pixels,
            visibility,
            min_support=min_support,
            limit=limit,
            progress=progress,
        )

    def fork_recurrence_vocabulary(self):
        """Fresh evaluation memory with frozen historical vocabulary/support."""
        with self.mind._writer_lock:
            self.ready()
            if self.recurrence is None:
                raise ValueError("visual recurrence is not enabled")
            result = create_visual_mind(
                self.codec,
                self.spec.seed,
                self.spec.max_patterns,
                self.spec.score_threshold,
                self.spec.margin_threshold,
                blend_scale=self.spec.blend_scale,
            )
            result.perception.bank.copy_from(self.bank)
            result.perception.recurrence = self.recurrence.vocabulary_fork(result.memory)
            return result

    def _bank_signature(self):
        return (
            self.bank.n,
            self.bank.vectors.data_ptr(),
            self.bank.vectors._version,
            self.bank.slots.data_ptr(),
            self.bank.slots._version,
        )

    @property
    def codec_trial_manifest(self):
        return None if self._codec_trial is None else self._codec_trial.manifest

    @property
    def active_acquisition(self):
        return self._active_acquisition

    @property
    def acquisition_codec(self):
        return (
            self.codec
            if self._codec_trial is None
            else self._codec_trial.codec(self._active_acquisition)
        )

    def _codec_namespace(self):
        return (
            self.identity,
            None if self._codec_trial is None else self._codec_trial.digest,
            self._active_acquisition,
            self._acquisition_generation,
        )

    def _install_codec_trial(self, trial, active):
        trial.codec(active)
        self._codec_trial = trial
        self._active_acquisition = active
        self.history.allowed_identities = trial.identities
        self._acquisition_generation += 1
        self._frozen_bank_signature = self._bank_signature()
        self.clear_recall_cache()
        self._last_query_vector = None

    def enable_codec_trial(self, candidate_codec, manifest, active="candidate"):
        """Explicitly enable a frozen-bank trial without changing any old producer."""
        from cliste.codecs.codec_versions import CodecTrial

        with self.mind._writer_lock:
            self.ready()
            if self.recurrence is not None:
                raise ValueError("recurrence namespace does not support codec trials")
            if self.audio is not None:
                raise ValueError("audio qualification requires a single frozen visual codec")
            if self.lidar is not None:
                raise ValueError("LiDAR image recall requires a single visual codec")
            if self._codec_trial is not None:
                raise ValueError("codec trial already registered; third versions are unsupported")
            if self._scene_recall is not None:
                raise ValueError(
                    "end pending scene evidence before changing its acquisition namespace"
                )
            trial = CodecTrial(self.codec, candidate_codec, manifest)
            trial.validate_bank(self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n])
            # Validate the original namespace before widening its permitted producers.
            for record in self.history.iter_records():
                self.history.validate_record(record)
            self._install_codec_trial(trial, active)

    def select_acquisition(self, active):
        """Select a retained producer; neither re-encode nor relabel earlier memory."""
        with self.mind._writer_lock:
            self.ready()
            if self._scene_recall is not None and active != self._active_acquisition:
                raise ValueError(
                    "end pending scene evidence before changing its acquisition namespace"
                )
            if self._codec_trial is None:
                if active != "original":
                    raise ValueError("candidate acquisition requires an explicit codec trial")
            else:
                self._codec_trial.codec(active)
                if active == "candidate":
                    self._codec_trial.require("candidate_acquisition")
            if self._active_acquisition != active:
                self._active_acquisition = active
                self._acquisition_generation += 1
                self.clear_recall_cache()
                self._last_query_vector = None

    def codec_for_content(self, content):
        """Resolve the actual registered producer; never rewrite percept metadata."""
        self.ready()
        if not isinstance(content, DensePercept):
            raise ValueError("current working content is not a visual percept")
        identity = (content.state_sha256, content.checkpoint_sha256)
        if self._codec_trial is not None:
            return self._codec_trial.producer(identity)
        if identity != self.identity:
            raise ValueError("unregistered codec producer")
        return self.codec

    def require_trial_permission(self, permission, content=None):
        if content is not None and self.codec_for_content(content).identity == self.identity:
            return
        if self._codec_trial is None:
            raise ValueError("operation requires an explicit codec trial")
        self._codec_trial.require(permission)

    def configure_recall_cache(self, cap_bytes=0):
        """Opt into an empty transient cache; zero disables it and releases entries."""
        with self.mind._writer_lock:
            self.ready()
            self._recall_cache = RecallCache(cap_bytes)

    def recall_cache_info(self):
        """Owned scalar diagnostics only; cache tensors never leave their private owner."""
        return self._recall_cache.info()

    def clear_recall_cache(self):
        """Release cached tensors and reset counters, preserving the selected byte cap."""
        self._recall_cache.clear()

    def ready(self) -> None:
        self.codec.ready()
        if self.history.history is not self.mind.memory:
            raise ValueError("visual history differs from the learner's Memory")
        if self.audio is not None:
            if self.audio.history is not self.mind.memory:
                raise ValueError("audio view belongs to a different learner history")
            self.audio.ready()
        if self.lidar is not None and self.lidar.history is not self.mind.memory:
            raise ValueError("LiDAR view belongs to a different learner history")
        if self.recurrence is not None and self.recurrence.history is not self.mind.memory:
            raise ValueError("recurrence belongs to a different learner history")
        if self.history.codec is not self.codec:
            raise ValueError("visual history codec differs from the configured codec")
        if tuple(self.codec.identity) != self.identity:
            raise ValueError("native life codec identity changed")
        if self._codec_trial is None:
            if self.history.allowed_identities != (self.identity,):
                raise ValueError("single-codec visual memory registry changed")
        else:
            self._codec_trial.ready()
            if self.history.allowed_identities != self._codec_trial.identities:
                raise ValueError("native trial memory registry changed")
            if self._active_acquisition not in ("original", "candidate"):
                raise ValueError("invalid active acquisition version")
            if self._bank_signature() != self._frozen_bank_signature:
                self._codec_trial.validate_bank(
                    self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n]
                )
                self._frozen_bank_signature = self._bank_signature()

    @property
    def last_query_vector(self):
        """Owned observer-only output, excluded from acquired state and persistence."""
        return None if self._last_query_vector is None else to_host(self._last_query_vector)

    def scene_recall_state(self):
        if self._scene_recall is None:
            return None
        from cliste.life.visual.revisable import state

        return state(self.mind)

    @torch.no_grad()
    def render_working(self):
        self.ready()
        if self.mind.working is None:
            raise ValueError("no native working content")
        codec = self.codec_for_content(self.mind.working.content)
        return codec.model.decode(codec.materialize_dense(self.mind.working.content))

    @staticmethod
    def _empty(status):
        return empty_result(status)

    @torch.no_grad()
    def search_vector(self, vector):
        """Return baseline search evidence without changing working or acquired state."""
        result, view = self._search_vector(vector)
        view.verify(self.mind, "native vector search")
        return result

    def associate_image(self, pixels, *, top_k=3, aggregation="max"):
        """Return similar retained content without recognition or relevance gates."""
        from cliste.life.visual.association import associate_image

        return associate_image(self.mind, pixels, top_k=top_k, aggregation=aggregation)

    def associate_vectors(
        self,
        vectors,
        *,
        codec_identity,
        top_k=3,
        region_origins=None,
        aggregation="max",
        heterogeneity=None,
    ):
        """Associate compatible regional VSA input without changing working content."""
        from cliste.life.visual.association import associate_vectors

        return associate_vectors(
            self.mind,
            vectors,
            codec_identity=codec_identity,
            top_k=top_k,
            region_origins=region_origins,
            aggregation=aggregation,
            heterogeneity=heterogeneity,
        )

    def _region_chunks(self, record, fingerprint):
        return region_chunks(
            record,
            fingerprint,
            cache=self._recall_cache,
            device=self.mind.device,
            dim=self.codec.dim,
            decode=dequantize,
        )

    @torch.no_grad()
    def _search_vector(self, vector, *, view=None):
        """Share one content fingerprint between cache validation and saved search."""
        self.ready()
        norm = recall_vector_norm(vector, self.codec.dim)
        if view is None:
            view = MemoryView.capture(self.mind)
        if float(norm) == 0:
            return self._empty("insufficient"), view
        if not view.records:
            return self._empty("empty"), view
        query = vector.to(self.mind.device)
        qnorm = query.norm().clamp_min(1e-20)
        scores, regions = scan_vector(
            self._region_chunks, query, qnorm, view.records, view.fingerprints
        )
        return self._ranked_result(scores, regions, view=view), view

    def _status(self, top, margin):
        return result_status(top, margin, self.spec.score_threshold, self.spec.margin_threshold)

    def _ranked_result(self, scores, regions, *, view=None):
        """Use the same stable episode ordering and thresholds for either scan path."""
        return ranked_result(
            scores,
            regions,
            self.spec.score_threshold,
            self.spec.margin_threshold,
            indices=None if view is None else view.indices,
            row_count=None if view is None else view.row_count,
        )

    @torch.no_grad()
    def recall_vector(self, vector):
        """Search content without evaluator labels; only accepted recall changes work."""
        result, view = self._search_vector(vector)
        work = (
            self.mind._working_at(
                result["episode"], 1, content=view.history.dense_percept_at(result["episode"])
            )
            if result["status"] == "accepted"
            else None
        )
        query = to_host(vector)
        with self.mind._writer_lock:
            view.verify(self.mind, "native vector recall")
            self._last_query_vector = query
            if work is not None:
                self.mind.working = work
        return result

    @torch.no_grad()
    def search_query(
        self,
        local80,
        visibility,
        cleanup="none",
        *,
        diagnostic_codec=None,
        replacement_vectors=None,
    ):
        """Encode and search once, leaving acceptance and working commit to the caller.

        ``diagnostic_codec`` explicitly measures a saved candidate encoder against
        this acquisition namespace. It does not migrate memory or permit intake
        with new weights. Default queries continue to use the acquisition codec.
        """
        self.ready()
        view = MemoryView.capture(self.mind, patterns=cleanup == "acquired")
        vector, info = self._encode_query(
            local80, visibility, cleanup, diagnostic_codec, replacement_vectors
        )
        return self._search_cue(vector, info, view=view)

    def _search_cue(self, vector, info, *, view=None):
        if vector is None:
            raw = self._empty("insufficient")
            if view is None:
                view = MemoryView.capture(self.mind)
        else:
            raw, view = self._search_vector(vector, view=view)
        return NativeQuerySearch(
            dict(raw, **info), None if vector is None else to_host(vector), view
        )

    def _encode_query(
        self, local80, visibility, cleanup, diagnostic_codec, replacement_vectors=None
    ):
        """Preserve the single-cue encoder and cleanup arithmetic for both query APIs."""
        self.ready()
        codec = self.acquisition_codec if diagnostic_codec is None else diagnostic_codec
        if diagnostic_codec is not None:
            if not isinstance(codec, FeatureCodec):
                raise ValueError("diagnostic queries require an immutable feature codec")
            codec.ready()
            if self._codec_trial is not None:
                self._codec_trial.producer(codec.identity)
            if (
                codec.dim != self.codec.dim
                or codec.device != self.mind.device
                or not byte_equal(place_codes(codec.model), place_codes(self.codec.model))
            ):
                raise ValueError(
                    "diagnostic query requires identical dimension, device and place codes"
                )
        _tensor(local80, (3, 80, 80), torch.uint8, "presented local RGB")
        if cleanup not in ("none", "acquired"):
            raise ValueError("unknown cleanup mode")
        if replacement_vectors is not None and cleanup != "acquired":
            raise ValueError("replacement vectors require acquired-prototype cleanup")
        from cliste.life.visual.blending import prototype_vectors

        replacements = prototype_vectors(self.bank, replacement_vectors)
        if not isinstance(visibility, torch.Tensor) or visibility.dtype not in (
            torch.bool,
            torch.uint8,
        ):
            raise ValueError("visibility must be a boolean or uint8 field")
        _tensor(visibility, (3, 80, 80), visibility.dtype, "visibility")
        eligible = eligible_features(visibility[None])
        info = dict(
            cleanup=cleanup,
            visible_features=int(eligible.sum()),
            cleanup_matches=0,
            bank_patterns=self.bank.n,
        )
        if not eligible.any():
            return None, info
        observed = local80.masked_fill(~visibility.bool(), 128)
        features = codec.features(observed[None].to(self.mind.device, torch.float32) / 255)
        if cleanup != "none" and self.bank.n:
            selected = eligible[0].nonzero().flatten().to(self.mind.device)
            handles, _ = self.bank.match(features[0, selected])
            accepted = handles >= 0
            info["cleanup_matches"] = int(accepted.sum())
            if accepted.any():
                features = features.clone()
                features[0, selected[accepted]] = replacements[handles[accepted]]
        vector = compose_visible(codec, features, eligible.to(self.mind.device))[0]
        return vector, info

    @staticmethod
    def _acceptance(acceptance):
        if acceptance not in ("baseline", "support_scaled"):
            raise ValueError("acceptance must be baseline or support_scaled")

    @torch.no_grad()
    def apply_query(self, search, acceptance="baseline"):
        """Apply one explicit policy before materializing its accepted working content."""
        with self.mind._writer_lock:
            self.ready()
            self._acceptance(acceptance)
            if not isinstance(search, NativeQuerySearch) or not search.view.current(self.mind):
                raise ValueError("query search does not belong to the current retained memory")
            result = self._query_result(search.raw, acceptance)
            query_vector = None if search.vector is None else to_host(search.vector)
            if result["status"] == "accepted":
                self.mind.working = self.mind._working_at(
                    result["episode"],
                    1,
                    content=search.view.history.dense_percept_at(result["episode"]),
                )
            self._last_query_vector = query_vector
            return result

    def _query_result(self, raw, acceptance):
        """Pure acceptance calculation, shared by checked individual and batch queries."""
        support = raw["visible_features"]
        scale = (
            math.sqrt(64 / support) if acceptance == "support_scaled" and 0 < support < 64 else 1.0
        )
        top = None if raw["top_score"] is None else raw["top_score"] * scale
        margin = None if raw["margin"] is None else raw["margin"] * scale
        status = raw["status"]
        if (
            acceptance == "support_scaled"
            and 0 < support < 64
            and status not in ("empty", "insufficient")
        ):
            status = self._status(top, margin)
        return dict(
            raw,
            acceptance=acceptance,
            support_scale=scale,
            adjusted_top_score=top,
            adjusted_margin=margin,
            baseline_status=raw["status"],
            baseline_episode=raw["episode"],
            status=status,
            episode=raw["candidate"] if status == "accepted" else None,
        )

    @torch.no_grad()
    def query_batch(
        self,
        local80,
        visibility,
        cleanup="none",
        *,
        diagnostic_codec=None,
        replacement_vectors=None,
        acceptances=("baseline", "support_scaled"),
    ):
        """Evaluate at most 16 cues against one checked synchronous memory view.

        Returns one ``{vector, policies}`` record per cue. Cues and policies have
        their supplied sequential order; only the final accepted work is installed.
        Encoding keeps batch-one arithmetic to preserve exact query vectors. The
        expensive retained-memory scan uses bounded query-by-region matrices and
        two full byte fingerprints, independent of the number of cues/policies.
        Matrix scores may differ by floating-point rounding from single-row scans.

        There are no callbacks or reusable unchecked search receipts. Concurrent
        mutation is unsupported; changed ownership, producer namespace or retained
        bytes at the closing check reject the whole call before working is changed.
        Existing individual search/apply APIs retain their original checks.
        """
        self.ready()
        if (
            not isinstance(local80, torch.Tensor)
            or local80.ndim != 4
            or not 1 <= len(local80) <= 16
        ):
            raise ValueError("query batch requires 1..16 native local cues")
        count = len(local80)
        _tensor(local80, (count, 3, 80, 80), torch.uint8, "batched local RGB")
        if not isinstance(visibility, torch.Tensor) or visibility.dtype not in (
            torch.bool,
            torch.uint8,
        ):
            raise ValueError("visibility must be a boolean or uint8 field")
        _tensor(visibility, (count, 3, 80, 80), visibility.dtype, "batched visibility")
        if (
            not isinstance(acceptances, (tuple, list))
            or not acceptances
            or len(set(acceptances)) != len(acceptances)
        ):
            raise ValueError("batch acceptance policies must be a nonempty distinct sequence")
        for policy in acceptances:
            self._acceptance(policy)
        view = MemoryView.capture(self.mind, patterns=cleanup == "acquired")
        encoded = [
            self._encode_query(
                local80[i], visibility[i], cleanup, diagnostic_codec, replacement_vectors
            )
            for i in range(count)
        ]
        return self._query_cues(view, encoded, acceptances, apply=True)

    def _query_cues(self, view, encoded, acceptances, *, apply):
        results, last_accepted = score_cues(self.mind, view, encoded, acceptances)
        with self.mind._writer_lock:
            view.verify(self.mind, "native query batch")
            if apply:
                # Refusals preserve work. The final cue always owns query evidence.
                vector = results[-1]["vector"]
                query_vector = None if vector is None else to_host(vector)
                if last_accepted is not None:
                    self.mind.working = self.mind._working_at(
                        last_accepted, 1, content=view.history.dense_percept_at(last_accepted)
                    )
                self._last_query_vector = query_vector
        return results

    def begin_scene_recall(self, *, max_fields=8):
        from cliste.life.visual.revisable import begin

        return begin(self.mind, max_fields=max_fields)

    def observe_scene(self, pixels, visibility, *, max_fields=4):
        from cliste.life.visual.revisable import observe

        return observe(self.mind, pixels, visibility, max_fields=max_fields)

    def end_scene_recall(self):
        from cliste.life.visual.revisable import end

        return end(self.mind)

    def query_scene(self, pixels, visibility, *, max_fields=4):
        """Recall an arbitrary-size partial scene using consistent selected fields."""
        from cliste.life.visual.scene import query_scene

        return query_scene(self.mind, pixels, visibility, max_fields=max_fields)

    def query_placements(
        self,
        local80,
        visibility,
        cleanup="none",
        *,
        offsets=None,
        replacement_vectors=None,
        acceptances=("baseline",),
    ):
        """Opt in to bounded local-role search; ordinary queries remain unchanged."""
        from cliste.life.visual.placement import OFFSETS, query_placements

        return query_placements(
            self.mind,
            local80,
            visibility,
            cleanup,
            offsets=OFFSETS if offsets is None else offsets,
            replacement_vectors=replacement_vectors,
            acceptances=acceptances,
        )

    def _install_selected(self, evidence, view, selected, acceptance):
        arm = evidence["arms"][selected]
        result = arm["policies"][acceptance]
        query_vector = None if arm["vector"] is None else to_host(arm["vector"])
        with self.mind._writer_lock:
            view.verify(self.mind, "sampling search")
            if result["status"] == "accepted":
                episode = result["episode"]
                self.mind.working = self.mind._working_at(
                    episode, 1, content=evidence["responses"][episode]
                )
            self._last_query_vector = query_vector
        return arm, result

    def query_sampling(
        self, local80, visibility, *, acceptance="baseline", encode_batch=4, query_batch=72
    ):
        """Explicit ordinary-first sampling fallback; install only accepted retained work."""
        from cliste.life.visual.sampling import _sampling_search

        evidence, view = _sampling_search(
            self.mind,
            local80,
            visibility,
            acceptances=(acceptance,),
            encode_batch=encode_batch,
            query_batch=query_batch,
            fallback_only=True,
        )
        selected = evidence["arms"]["fallback"]["selected_arms"][acceptance]
        arm, result = self._install_selected(evidence, view, selected, acceptance)
        return dict(
            result,
            sampling_search=True,
            selected_arm=selected,
            ordinary_result=evidence["arms"]["ordinary"]["policies"][acceptance],
            placement=arm["placement"],
            sampling_phases=evidence["phases"],
            placement_offsets=evidence["offsets"],
            timing=evidence["timing"],
            statistics=evidence["statistics"],
        )

    def query_cooperative(
        self, local80, visibility, *, acceptance="baseline", encode_batch=4, query_batch=72
    ):
        """Explicit ordinary/position/sampling recall; commit only the final accepted work."""
        from cliste.life.visual.sampling import _sampling_search

        evidence, view = _sampling_search(
            self.mind,
            local80,
            visibility,
            acceptances=(acceptance,),
            encode_batch=encode_batch,
            query_batch=query_batch,
            fallback_only=True,
            cooperative=True,
        )
        selected = evidence["selected_stage"]
        arm, result = self._install_selected(evidence, view, selected, acceptance)
        return dict(
            result,
            cooperative_search=True,
            selected_stage=selected,
            stages_executed=evidence["stages_executed"],
            stage_results={
                stage: evidence["arms"][stage]["policies"][acceptance]
                for stage in evidence["stages_executed"]
            },
            placement=arm["placement"],
            sampling_phases=evidence["phases"],
            placement_offsets=evidence["offsets"],
            timing=evidence["timing"],
            statistics=evidence["statistics"],
        )

    def _scan_query_matrix(self, vectors, qnorms, records, fingerprints, *, query_batch=None):
        return scan(self._region_chunks, vectors, qnorms, records, fingerprints, query_batch)

    @torch.no_grad()
    def query(
        self,
        local80,
        visibility,
        cleanup="none",
        *,
        acceptance="baseline",
        replacement_vectors=None,
    ):
        self._acceptance(acceptance)
        return self.apply_query(
            self.search_query(
                local80, visibility, cleanup, replacement_vectors=replacement_vectors
            ),
            acceptance,
        )

    @staticmethod
    def _continuation_settings(steps, direction, horizon_ticks, max_comparisons, on_working):
        _integer(steps, "continuation steps", 1)
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        _integer(horizon_ticks, "horizon_ticks")
        _integer(max_comparisons, "max_comparisons")
        if on_working is not None and not callable(on_working):
            raise ValueError("on_working must be callable")

    def _continue_query(self, query, steps, direction, horizon_ticks, max_comparisons, on_working):
        previous, held, owner = self.mind.working, self.mind.working_held, self._scene_owned_working
        try:
            recall = query()
            if recall["status"] != "accepted":
                continuation = dict(
                    steps_requested=steps,
                    steps_completed=0,
                    trace=[],
                    stop_reason="cue_rejected",
                    final_episode=None,
                    comparisons_executed=0,
                    max_comparisons_per_selection=max_comparisons,
                )
            else:
                if on_working is not None:
                    on_working("anchor", 0, self.mind.working)
                continuation = self.mind.replay(
                    steps,
                    direction,
                    horizon_ticks=horizon_ticks,
                    max_comparisons=max_comparisons,
                    on_step=(
                        None
                        if on_working is None
                        else lambda step, working: on_working("continuation", step, working)
                    ),
                )
            return dict(recall=recall, continuation=continuation)
        except BaseException:
            self.mind.workspace.restore(previous, held)
            self._scene_owned_working = owner
            self._last_query_vector = None
            raise

    @torch.no_grad()
    def continue_from_cue(
        self,
        local80,
        visibility,
        steps=2,
        direction=1,
        *,
        cleanup="none",
        replacement_vectors=None,
        acceptance="baseline",
        horizon_ticks=20_000,
        max_comparisons=4_000_000,
        on_working=None,
    ):
        """Recall this cue and replay only its accepted anchor; exceptions roll back work.

        Observer callbacks receive the actual immutable working references. Their
        captures are provisional until this operation returns successfully.
        """
        self.ready()
        self._acceptance(acceptance)
        self._continuation_settings(steps, direction, horizon_ticks, max_comparisons, on_working)
        return self._continue_query(
            lambda: self.query(
                local80,
                visibility,
                cleanup,
                acceptance=acceptance,
                replacement_vectors=replacement_vectors,
            ),
            steps,
            direction,
            horizon_ticks,
            max_comparisons,
            on_working,
        )

    @torch.no_grad()
    def continue_from_search(
        self,
        search,
        steps=2,
        direction=1,
        *,
        acceptance="baseline",
        horizon_ticks=20_000,
        max_comparisons=4_000_000,
        on_working=None,
    ):
        """Reuse immutable raw search while exercising the same acceptance/replay path."""
        self.ready()
        self._acceptance(acceptance)
        self._continuation_settings(steps, direction, horizon_ticks, max_comparisons, on_working)
        return self._continue_query(
            lambda: self.apply_query(search, acceptance),
            steps,
            direction,
            horizon_ticks,
            max_comparisons,
            on_working,
        )

    def exchange_features(self, region, slots, **settings):
        from cliste.life.visual.workspace import exchange_features

        return exchange_features(self.mind, region, slots, **settings)

    def propose_regional_transfer(self, source_episode, source_box, destination_origin, *, readout):
        from cliste.life.visual.regional_transfer import propose_regional_transfer

        return propose_regional_transfer(
            self.mind, source_episode, source_box, destination_origin, readout=readout
        )

    def install_regional_transfer(self, proposal, **settings):
        from cliste.life.visual.regional_transfer import install_regional_transfer

        return install_regional_transfer(self.mind, proposal, **settings)

    def transfer_region(
        self, source_episode, source_box, destination_origin, *, readout, **settings
    ):
        proposal = self.propose_regional_transfer(
            source_episode, source_box, destination_origin, readout=readout
        )
        return self.install_regional_transfer(proposal, **settings)

    def blend_working(self, episode, weight, **settings):
        from cliste.life.visual.workspace import blend_working

        return blend_working(self.mind, episode, weight, **settings)

    def undo_working(self):
        from cliste.life.visual.workspace import undo_working

        return undo_working(self.mind)


def create_visual_mind(
    codec: FeatureCodec,
    seed: int = 1,
    max_patterns: int = 512,
    score_threshold: float = 0.40,
    margin_threshold: float = 0.02,
    *,
    blend_scale: float = 0.0,
    memory: Memory | None = None,
) -> Mind:
    """Configure visual operations on an actual Mind and its sole Memory.

    A supplied Memory must contain only encounters of this visual codec, as
    regional visual readback currently addresses every retained occurrence.
    """
    spec = NativeSpec(
        codec.dim, seed, max_patterns, score_threshold, margin_threshold, blend_scale=blend_scale
    )
    return _configure_visual_mind(codec, spec, memory)


def _configure_visual_mind(
    codec: FeatureCodec,
    spec: NativeSpec,
    memory: Memory | None,
    *,
    allowed_identities: tuple[tuple[str, str], ...] | None = None,
) -> Mind:
    """Attach the verified producer registry when restoring an existing visual learner."""
    mind = Mind(
        native_history_settings(spec), memory=memory, device=codec.device, origin_settings=spec
    )
    mind.perception = VisualPerception(mind, codec, spec, allowed_identities=allowed_identities)
    return mind
