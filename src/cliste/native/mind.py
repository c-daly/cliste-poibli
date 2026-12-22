"""One native learner for acquisition, recall, working operations and replay."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math

import torch

from cliste.core.context import Context, default_bands
from cliste.core.host import to_host
from cliste.core.origin import origin_codes
from cliste.native.acquisition import acquire_frame, validate_inputs
from cliste.codecs.vision import place_codes
from cliste.native.cues import compose_visible, eligible_features
from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.native.patterns import PatternBank, VocabularyConfig
from cliste.native.recall_cache import MemoryView, RecallCache
from cliste.native.region_search import region_chunks, scan, scan_vector, score_cues
from cliste.native.storage import PackedLife
from cliste.core.packing import dequantize

KIND = "cliste-native-life-mind"


class UnsupportedNativeMindSchema(ValueError):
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
    blend_scale: float = 1.0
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
            blend_scale=1.0,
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
class NativeWorking:
    content: DensePercept
    context: torch.Tensor
    origin: torch.Tensor
    episode: int
    provenance: dict | None = None
    history: tuple = ()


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


class NativeMind:
    """Own the encounters, temporal context and working state of one learner."""

    def __init__(
        self, codec, seed=1, max_patterns=512, score_threshold=0.40, margin_threshold=0.02
    ):
        codec.ready()
        self.codec, self.device = codec, codec.device
        self.spec = NativeSpec(codec.dim, seed, max_patterns, score_threshold, margin_threshold)
        self.identity = tuple(codec.identity)
        self.memory = PackedLife(codec, 8)
        self.bank = PatternBank(
            codec.dim,
            VocabularyConfig(
                max_entries=max_patterns, threshold=0.95, margin=0.0, position_restricted=False
            ),
            self.device,
        )
        self.context = Context(self.spec, self.device)
        self.contexts = torch.empty((0, self.spec.time_dim), dtype=torch.complex64)
        self.origin_codes = origin_codes(self.spec)
        self.working: NativeWorking | None = None
        self.working_held = False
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
        self.audio = None
        self.lidar = None
        # Measured action records can predate the first visual encounter.
        self.actions = torch.empty((0, self.spec.time_dim), dtype=torch.complex64)
        self.outcomes: dict[int, torch.Tensor] = {}
        self.sound_occurrences: dict[int, list[int]] = {}

    def remember_lidar(self, scan, episode):
        """Pair a planar scan with the native temporal context of a visual episode."""
        from cliste.native.lidar import LidarMemory

        self._ready()
        return LidarMemory.remember(self, scan, episode)

    def query_lidar(self, scan, *, include_images=False):
        self._ready()
        if self.lidar is None:
            result = dict(status="unpaired", episode=None)
            return {**result, "image_groups": []} if include_images else result
        return self.lidar.query(self, scan, include_images=include_images)

    def lidar_from_image(self, frame):
        self._ready()
        if self.lidar is None:
            return dict(status="unpaired", episode=None)
        return self.lidar.from_image(self, frame)

    def enable_audio(self, configuration):
        from cliste.native.audio import enable_audio

        return enable_audio(self, configuration)

    def remember_audio(self, samples, episode):
        from cliste.native.audio import remember_audio

        return remember_audio(self, samples, episode)

    def recall_audio(self, samples, *, install=False):
        from cliste.native.audio import recall_audio

        return recall_audio(self, samples, install=install)

    def recall_audio_sequence(self, samples, policy=None, *, install=False):
        from cliste.native.audio_sequence import recall_audio_sequence

        return recall_audio_sequence(self, samples, policy, install=install)

    def enable_recurrence(self, config=None):
        """Opt in without fabricating constituent history for existing memories."""
        from cliste.native.recurrence import NativeRecurrence, RecurrenceConfig

        self._ready()
        if self.recurrence is not None:
            raise ValueError("visual recurrence is already enabled")
        if self._codec_trial is not None:
            raise ValueError("visual recurrence requires a single acquisition codec")
        if config is not None and not isinstance(config, RecurrenceConfig):
            raise ValueError("expected RecurrenceConfig")
        self.recurrence = NativeRecurrence(self.codec, self.spec.max_patterns, config)
        return self.recurrence.status()

    def associate_recurrence(self, pixels, visibility=None, *, min_support=None, limit=10):
        self._ready()
        if self.recurrence is None:
            raise ValueError("visual recurrence is not enabled")
        return self.recurrence.query(self, pixels, visibility, min_support=min_support, limit=limit)

    def associate_recurrence_alignment(
        self, pixels, visibility=None, *, min_support=None, limit=10, progress=None
    ):
        """Explicit slow visual association; never learns or installs working content."""
        from cliste.native.recurrence_alignment import associate_pieces_aligned

        return associate_pieces_aligned(
            self,
            pixels,
            visibility,
            min_support=min_support,
            limit=limit,
            progress=progress,
        )

    def fork_recurrence_vocabulary(self):
        """Fresh evaluation memory with frozen historical vocabulary/support."""
        self._ready()
        if self.recurrence is None:
            raise ValueError("visual recurrence is not enabled")
        result = NativeMind(
            self.codec,
            self.spec.seed,
            self.spec.max_patterns,
            self.spec.score_threshold,
            self.spec.margin_threshold,
        )
        result.bank.n = self.bank.n
        result.bank.vectors[: self.bank.n].copy_(self.bank.vectors[: self.bank.n])
        result.bank.slots[: self.bank.n].copy_(self.bank.slots[: self.bank.n])
        result.recurrence = self.recurrence.vocabulary_fork()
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
        self.memory.allowed_identities = trial.identities
        self._acquisition_generation += 1
        self._frozen_bank_signature = self._bank_signature()
        self.clear_recall_cache()
        self._last_query_vector = None

    def enable_codec_trial(self, candidate_codec, manifest, active="candidate"):
        """Explicitly enable a frozen-bank trial without changing any old producer."""
        from cliste.native.versions import CodecTrial

        self._ready()
        if self.recurrence is not None:
            raise ValueError("recurrence namespace does not support codec trials")
        if self.audio is not None:
            raise ValueError("audio qualification requires a single frozen visual codec")
        if self.lidar is not None:
            raise ValueError("LiDAR image recall requires a single visual codec")
        if self._codec_trial is not None:
            raise ValueError("codec trial already registered; third versions are unsupported")
        if self._scene_recall is not None:
            raise ValueError("end pending scene evidence before changing its acquisition namespace")
        trial = CodecTrial(self.codec, candidate_codec, manifest)
        trial.validate_bank(self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n])
        # Validate the original namespace before widening its permitted producers.
        for record in self.memory.episodes:
            self.memory.validate_record(record)
        self._install_codec_trial(trial, active)

    def select_acquisition(self, active):
        """Select a retained producer; neither re-encode nor relabel earlier memory."""
        self._ready()
        if self._scene_recall is not None and active != self._active_acquisition:
            raise ValueError("end pending scene evidence before changing its acquisition namespace")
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
        self._ready()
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
        self._ready()
        self._recall_cache = RecallCache(cap_bytes)

    def recall_cache_info(self):
        """Owned scalar diagnostics only; cache tensors never leave their private owner."""
        return self._recall_cache.info()

    def clear_recall_cache(self):
        """Release cached tensors and reset counters, preserving the selected byte cap."""
        self._recall_cache.clear()

    @property
    def size(self):
        return len(self.memory.episodes)

    def _ready(self):
        self.codec.ready()
        if tuple(self.codec.identity) != self.identity:
            raise ValueError("native life codec identity changed")
        if self._codec_trial is not None:
            self._codec_trial.ready()
            if self.memory.allowed_identities != self._codec_trial.identities:
                raise ValueError("native trial memory registry changed")
            if self._active_acquisition not in ("original", "candidate"):
                raise ValueError("invalid active acquisition version")
            if self._bank_signature() != self._frozen_bank_signature:
                self._codec_trial.validate_bank(
                    self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n]
                )
                self._frozen_bank_signature = self._bank_signature()
        if type(self.working_held) is not bool or (self.working_held and self.working is None):
            raise ValueError("invalid native working hold")

    def _working(self, memory, contexts, index, origin):
        percept = memory.dense_percept(memory.episodes[index])
        return NativeWorking(
            percept,
            to_host(contexts[index]),
            to_host(self.origin_codes[origin]),
            index,
        )

    @property
    def working_origin(self):
        from cliste.native.workspace import working_origin

        return working_origin(self)

    @property
    def last_query_vector(self):
        """Owned observer-only output, excluded from acquired state and persistence."""
        return None if self._last_query_vector is None else to_host(self._last_query_vector)

    def hold(self):
        """Keep current working content across observations; change no vectors."""
        self._ready()
        if self.working is None:
            raise ValueError("cannot hold without native working content")
        self.working_held = True
        # Explicit retention transfers ownership away from a provisional recall.
        self._scene_owned_working = None

    def release(self):
        """Allow the next observation to replace work, without selecting anything now."""
        self._ready()
        self.working_held = False

    @torch.no_grad()
    def observe(self, pixels, ticks=200, *, acquire=True, source_id=None):
        return self.observe_batch([pixels], ticks, acquire=acquire, source_ids=[source_id])[0]

    @torch.no_grad()
    def observe_batch(self, sequence, ticks=200, *, acquire=True, source_ids=None):
        """Stage only newly encoded content and a prospective bounded pattern bank."""
        self._ready()
        _integer(ticks, "ticks")
        source_ids = validate_inputs(sequence, acquire, source_ids)
        if not sequence:
            return []
        acquisition = self.acquisition_codec
        if self._codec_trial is not None:
            self._codec_trial.validate_bank(
                self.bank.vectors[: self.bank.n], self.bank.slots[: self.bank.n]
            )
        bank = PatternBank(self.codec.dim, self.bank.config, self.device)
        bank.n = self.bank.n
        bank.vectors[: bank.n].copy_(self.bank.vectors[: bank.n])
        bank.slots[: bank.n].copy_(self.bank.slots[: bank.n])
        memory = PackedLife(self.codec, 8, allowed_identities=self.memory.allowed_identities)
        # Old records are immutable-in-use; copying their references costs no vector copy.
        memory.episodes = list(self.memory.episodes)
        context = self.context.fork()
        recurrence = None if self.recurrence is None else self.recurrence.fork()
        encounters, reports = [], []
        for pixels, source_id in zip(sequence, source_ids):
            dense, report = acquire_frame(
                acquisition,
                pixels,
                bank,
                recurrence,
                episode=len(memory.episodes),
                acquire=acquire,
                learn_patterns=acquire and self._codec_trial is None,
                source_id=source_id,
            )
            memory.append(dense)
            encounters.append(to_host(context.encounter(dense.overview, ticks)))
            reports.append(report)
        contexts = torch.cat((self.contexts, torch.stack(encounters)))
        working = (
            self.working
            if self.working_held
            else self._working(memory, contexts, len(memory.episodes) - 1, 0)
        )
        identifiers = list(range(self.size, len(memory.episodes)))
        self.memory, self.bank, self.context, self.contexts, self.working = (
            memory,
            bank,
            context,
            contexts,
            working,
        )
        self.last_observation = reports
        self.recurrence = recurrence
        return identifiers

    @torch.no_grad()
    def advance(self, ticks):
        self._ready()
        _integer(ticks, "ticks")
        context = self.context.fork()
        context.tick(ticks)
        self.context = context

    def scene_recall_state(self):
        if self._scene_recall is None:
            return None
        from cliste.native.revisable import state

        return state(self)

    @torch.no_grad()
    def recall_episode(self, index):
        self._ready()
        _integer(index, "episode")
        if index >= self.size:
            raise ValueError("episode outside native memory")
        self.working = self._working(self.memory, self.contexts, index, 1)

    @torch.no_grad()
    def temporal_neighbor(
        self,
        direction=1,
        *,
        reference="working",
        horizon_ticks=20_000,
        max_comparisons=4_000_000,
    ):
        """Recall an encounter selected only by its retained temporal context."""
        from cliste.native.temporal import select_temporal, selection_result

        self._ready()
        if reference not in ("working", "now"):
            raise ValueError("temporal reference must be working or now")
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        _integer(horizon_ticks, "horizon_ticks")
        _integer(max_comparisons, "max_comparisons")
        if reference == "working" and self.working is None:
            return dict(selection_result("missing_working"), reference=reference)
        if reference == "working":
            assert self.working is not None
            anchor, excluded = self.working.context, self.working.episode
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
            self.working = self._working(self.memory, self.contexts, result["episode"], 1)
        return result

    @torch.no_grad()
    def replay(
        self,
        steps,
        direction=1,
        *,
        reference="working",
        horizon_ticks=20_000,
        max_comparisons=4_000_000,
        on_step=None,
    ):
        """Perform a finite sequence of internal selections; work is its durable cursor."""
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
        return dict(
            steps_requested=steps,
            steps_completed=completed,
            trace=trace,
            stop_reason="completed" if completed == steps else trace[-1]["status"],
            final_episode=None if self.working is None else self.working.episode,
            comparisons_executed=sum(row["search"].get("comparisons_executed", 0) for row in trace),
            max_comparisons_per_selection=max_comparisons,
        )

    @torch.no_grad()
    def render_working(self):
        self._ready()
        if self.working is None:
            raise ValueError("no native working content")
        codec = self.codec_for_content(self.working.content)
        return codec.model.decode(codec.materialize_dense(self.working.content))

    def state(self, *, copy=True):
        """Export an owned CPU snapshot, or borrow state for synchronous saving.

        ``copy=False`` requires exclusive access to this mind. Neither the mind
        nor the returned tree may be mutated until synchronous ``torch.save``
        finishes; it must not be used for concurrent/background serialization.
        Episodic content, contexts and recurrence occurrences/support are borrowed.
        Active bank prefixes are compact owned CPU copies so unused capacity is
        not written. The default remains an independent CPU snapshot.
        """
        from cliste.native.snapshot import export

        return export(self, copy=copy)

    @staticmethod
    def from_state(codec, state, *, candidate_codec=None):
        from cliste.native.snapshot import restore

        return restore(codec, state, candidate_codec=candidate_codec)

    @staticmethod
    def _empty(status):
        return dict(
            status=status,
            candidate=None,
            episode=None,
            top_score=None,
            margin=None,
            scores=[],
            regions=[],
        )

    @torch.no_grad()
    def search_vector(self, vector):
        """Return baseline search evidence without changing working or acquired state."""
        return self._search_vector(vector)[0]

    def associate_image(self, pixels, *, top_k=3, aggregation="max"):
        """Return similar retained content without recognition or relevance gates."""
        from cliste.native.association import associate_image

        return associate_image(self, pixels, top_k=top_k, aggregation=aggregation)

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
        from cliste.native.association import associate_vectors

        return associate_vectors(
            self,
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
            device=self.device,
            dim=self.codec.dim,
            decode=dequantize,
        )

    @torch.no_grad()
    def _search_vector(self, vector):
        """Share one content fingerprint between cache validation and saved search."""
        self._ready()
        if (
            not isinstance(vector, torch.Tensor)
            or vector.shape != (self.codec.dim,)
            or vector.dtype != torch.complex64
            or not torch.isfinite(vector).all()
        ):
            raise ValueError("recall requires finite complex64[D]")
        norm = vector.norm()
        if not torch.isfinite(norm):
            raise ValueError("nonfinite recall norm")
        view = MemoryView.capture(self)
        if float(norm) == 0:
            return self._empty("insufficient"), view
        if not self.size:
            return self._empty("empty"), view
        query = vector.to(self.device)
        qnorm = query.norm().clamp_min(1e-20)
        scores, regions = scan_vector(
            self._region_chunks, query, qnorm, view.records, view.fingerprints
        )
        return self._ranked_result(scores, regions), view

    def _status(self, top, margin):
        if top is None or not math.isfinite(top) or top < self.spec.score_threshold:
            return "below_threshold"
        if margin is not None and (margin <= 0 or margin < self.spec.margin_threshold):
            return "ambiguous"
        return "accepted"

    def _ranked_result(self, scores, regions):
        """Use the same stable episode ordering and thresholds for either scan path."""
        ranking = sorted(range(self.size), key=lambda index: (-scores[index], index))
        candidate = ranking[0]
        top = scores[candidate]
        margin = top - scores[ranking[1]] if len(ranking) > 1 else None
        status = self._status(top, margin)
        return dict(
            status=status,
            candidate=candidate,
            episode=candidate if status == "accepted" else None,
            top_score=top if math.isfinite(top) else None,
            margin=margin if margin is None or math.isfinite(margin) else None,
            scores=[value if math.isfinite(value) else None for value in scores],
            regions=regions,
        )

    @torch.no_grad()
    def recall_vector(self, vector):
        """Search content without evaluator labels; only accepted recall changes work."""
        result = self.search_vector(vector)
        self._last_query_vector = to_host(vector)
        if result["status"] == "accepted":
            self.working = self._working(self.memory, self.contexts, result["episode"], 1)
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
        vector, info = self._encode_query(
            local80, visibility, cleanup, diagnostic_codec, replacement_vectors
        )
        return self._search_cue(vector, info)

    def _search_cue(self, vector, info):
        if vector is None:
            raw, view = self._empty("insufficient"), MemoryView.capture(self)
        else:
            raw, view = self._search_vector(vector)
        return NativeQuerySearch(
            dict(raw, **info), None if vector is None else to_host(vector), view
        )

    def _encode_query(
        self, local80, visibility, cleanup, diagnostic_codec, replacement_vectors=None
    ):
        """Preserve the single-cue encoder and cleanup arithmetic for both query APIs."""
        self._ready()
        codec = self.acquisition_codec if diagnostic_codec is None else diagnostic_codec
        if diagnostic_codec is not None:
            if not isinstance(codec, FeatureCodec):
                raise ValueError("diagnostic queries require an immutable feature codec")
            codec.ready()
            if self._codec_trial is not None:
                self._codec_trial.producer(codec.identity)
            if (
                codec.dim != self.codec.dim
                or codec.device != self.device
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
        from cliste.native.blending import prototype_vectors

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
        features = codec.features(observed[None].to(self.device, torch.float32) / 255)
        if cleanup != "none" and self.bank.n:
            selected = eligible[0].nonzero().flatten().to(self.device)
            handles, _ = self.bank.match(features[0, selected])
            accepted = handles >= 0
            info["cleanup_matches"] = int(accepted.sum())
            if accepted.any():
                features = features.clone()
                features[0, selected[accepted]] = replacements[handles[accepted]]
        vector = compose_visible(codec, features, eligible.to(self.device))[0]
        return vector, info

    @staticmethod
    def _acceptance(acceptance):
        if acceptance not in ("baseline", "support_scaled"):
            raise ValueError("acceptance must be baseline or support_scaled")

    @torch.no_grad()
    def apply_query(self, search, acceptance="baseline"):
        """Apply one explicit policy before materializing its accepted working content."""
        self._ready()
        self._acceptance(acceptance)
        if not isinstance(search, NativeQuerySearch) or not search.view.current(self):
            raise ValueError("query search does not belong to the current retained memory")
        result = self._query_result(search.raw, acceptance)
        self._last_query_vector = None if search.vector is None else to_host(search.vector)
        if result["status"] == "accepted":
            self.working = self._working(self.memory, self.contexts, result["episode"], 1)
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
        self._ready()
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
        view = MemoryView.capture(self)
        encoded = [
            self._encode_query(
                local80[i], visibility[i], cleanup, diagnostic_codec, replacement_vectors
            )
            for i in range(count)
        ]
        return self._query_cues(view, encoded, acceptances, apply=True)

    def _query_cues(self, view, encoded, acceptances, *, apply):
        results, last_accepted = score_cues(self, view, encoded, acceptances)
        view.verify(self, "native query batch")
        if apply:
            # Refusals preserve work. The final cue always owns query evidence.
            if last_accepted is not None:
                self.working = self._working(view.memory, self.contexts, last_accepted, 1)
            vector = results[-1]["vector"]
            self._last_query_vector = None if vector is None else to_host(vector)
        return results

    def begin_scene_recall(self, *, max_fields=8):
        from cliste.native.revisable import begin

        return begin(self, max_fields=max_fields)

    def observe_scene(self, pixels, visibility, *, max_fields=4):
        from cliste.native.revisable import observe

        return observe(self, pixels, visibility, max_fields=max_fields)

    def end_scene_recall(self):
        from cliste.native.revisable import end

        return end(self)

    def query_scene(self, pixels, visibility, *, max_fields=4):
        """Recall an arbitrary-size partial scene using consistent selected fields."""
        from cliste.native.scene import query_scene

        return query_scene(self, pixels, visibility, max_fields=max_fields)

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
        from cliste.native.placement import OFFSETS, query_placements

        return query_placements(
            self,
            local80,
            visibility,
            cleanup,
            offsets=OFFSETS if offsets is None else offsets,
            replacement_vectors=replacement_vectors,
            acceptances=acceptances,
        )

    def _install_selected(self, evidence, selected, acceptance):
        arm = evidence["arms"][selected]
        result = arm["policies"][acceptance]
        if result["status"] == "accepted":
            episode = result["episode"]
            self.working = NativeWorking(
                evidence["responses"][episode],
                to_host(self.contexts[episode]),
                to_host(self.origin_codes[1]),
                episode,
            )
        self._last_query_vector = None if arm["vector"] is None else to_host(arm["vector"])
        return arm, result

    def query_sampling(
        self, local80, visibility, *, acceptance="baseline", encode_batch=4, query_batch=72
    ):
        """Explicit ordinary-first sampling fallback; install only accepted retained work."""
        from cliste.native.sampling import sampling_search

        evidence = sampling_search(
            self,
            local80,
            visibility,
            acceptances=(acceptance,),
            encode_batch=encode_batch,
            query_batch=query_batch,
            fallback_only=True,
        )
        selected = evidence["arms"]["fallback"]["selected_arms"][acceptance]
        arm, result = self._install_selected(evidence, selected, acceptance)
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
        from cliste.native.sampling import cooperative_search

        evidence = cooperative_search(
            self,
            local80,
            visibility,
            acceptance=acceptance,
            encode_batch=encode_batch,
            query_batch=query_batch,
        )
        selected = evidence["selected_stage"]
        arm, result = self._install_selected(evidence, selected, acceptance)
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
        previous = self.working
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
                    on_working("anchor", 0, self.working)
                continuation = self.replay(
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
            self.working = previous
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
        self._ready()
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
        self._ready()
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
        from cliste.native.workspace import exchange_features

        return exchange_features(self, region, slots, **settings)

    def propose_regional_transfer(self, source_episode, source_box, destination_origin, *, readout):
        from cliste.native.regional_transfer import propose_regional_transfer

        return propose_regional_transfer(
            self, source_episode, source_box, destination_origin, readout=readout
        )

    def install_regional_transfer(self, proposal, **settings):
        from cliste.native.regional_transfer import install_regional_transfer

        return install_regional_transfer(self, proposal, **settings)

    def transfer_region(
        self, source_episode, source_box, destination_origin, *, readout, **settings
    ):
        proposal = self.propose_regional_transfer(
            source_episode, source_box, destination_origin, readout=readout
        )
        return self.install_regional_transfer(proposal, **settings)

    def blend_working(self, episode, weight, **settings):
        from cliste.native.workspace import blend_working

        return blend_working(self, episode, weight, **settings)

    def undo_working(self):
        from cliste.native.workspace import undo_working

        return undo_working(self)
