"""Bounded sound-sequence recall through acquired native temporal content.

Four disjoint half-second blocks supply evidence. Three overlapping alignments are
alternative explanations, never independent votes. Derived paths are rebuilt from
the actual encounter clocks of retained acoustic evidence, including any exact
earlier encounter references.
"""

from dataclasses import asdict, dataclass
from itertools import permutations
import math
from pathlib import Path
import wave

import numpy as np
import torch

from cliste.codecs.audio import _wave
from cliste.core.tensors import content_digest

BLOCK = 8000
PRELUDE = 1280
SAMPLES = PRELUDE + 4 * BLOCK
LOOKBACKS = (0, 640, 1280)
_CLOCK_CHUNK = 128
_PATH_PAYLOAD_ELEMENTS = 2**20


@dataclass(frozen=True)
class SequencePolicy:
    score: float = 0.30
    margin: float = 0.03
    order_advantage: float = 0.005
    minimum_match: float = 0.10

    def __post_init__(self):
        for value in asdict(self).values():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid sound-sequence policy")


def read_sequence_wave(path):
    if Path(path).stat().st_size > 70000:
        raise ValueError("sequence WAV exceeds 70 kB")
    with wave.open(str(path), "rb") as stream:
        if (
            stream.getnchannels(),
            stream.getsampwidth(),
            stream.getframerate(),
            stream.getnframes(),
        ) != (1, 2, 16000, SAMPLES):
            raise ValueError("expected 2.08 seconds of mono 16 kHz PCM16")
        return (
            torch.from_numpy(np.frombuffer(stream.readframes(SAMPLES), dtype="<i2").copy()).float()
            / 32768
        )


def aligned_blocks(samples):
    samples = _wave(samples)
    if len(samples) != SAMPLES:
        raise ValueError("sequence query requires 80 ms prelude and four half-second blocks")
    starts = (
        torch.tensor([PRELUDE - lag for lag in LOOKBACKS])[:, None] + torch.arange(4)[None] * BLOCK
    )
    return samples[starts[..., None] + torch.arange(BLOCK)]


def decide(measurement, policy):
    result = dict(measurement)
    reasons = []
    for name in ("score", "margin", "order_advantage", "minimum_match"):
        if (
            result[name] < getattr(policy, name)
            or (name == "order_advantage" and result[name] <= 1e-6)
            or (name == "margin" and result[name] <= 0)
        ):
            reasons.append(name)
    if result["candidate"] is None:
        reasons.append("no_temporal_path")
    result.update(
        status="uncertain" if reasons else "accepted",
        episode=None if reasons else result["candidate"],
        reasons=reasons,
    )
    return result


class AudioSequenceIndex:
    """A disposable derived index over a captured common history.

    Paired recordings use the referenced encounter's actual clock; independent
    recordings use their own. Paths require four distinct acoustic occurrences
    with unique matching clock coordinates 50 ticks apart. Clock comparisons
    use the pure-clock block and bounded temporary matrices.
    """

    def __init__(self, memory):
        if getattr(memory.codec, "frontend", None) != "relative_logmel":
            raise ValueError("sequence encoding requires the relative-logmel encoder")
        self.memory = memory
        self.view = memory.history.read_view()
        self.records = memory.records(self.view)
        self.device = memory.codec.device
        context = memory.history.context
        self.episodes = torch.tensor(
            [record.index if record.target is None else record.target for record in self.records],
            dtype=torch.long,
            device=self.device,
        )
        self.acoustic_rows = torch.tensor(
            [record.index for record in self.records], dtype=torch.long, device=self.device
        )
        dim = memory.codec.spec.dim
        retained = []
        for record in self.records:
            sound = record.member(self.view).decoded()
            memory.validate_vector(sound)
            retained.append(sound)
        raw = torch.stack(retained) if retained else torch.empty((0, dim), dtype=torch.complex64)
        clocks = (
            torch.stack([self.view.time_at(row) for row in self.episodes.tolist()])
            if self.records
            else torch.empty((0, context.givens.time_dim), dtype=torch.complex64)
        )
        self.signature = content_digest(
            dict(
                raw=raw,
                clocks=clocks,
                episodes=self.episodes,
                acoustic_rows=self.acoustic_rows,
                references=[
                    content_digest(
                        (
                            self.view.whole_at(record.index),
                            self.view.time_at(record.index),
                            None if record.target is None else self.view.whole_at(record.target),
                            (
                                None
                                if record.target is None
                                else self.view.projection_at(record.target)
                            ),
                        )
                    )
                    for record in self.records
                ],
                watermark=self.view.watermark,
                clock_base=context.base[context.clock],
                clock_dims=context.clock,
                encoder=memory.codec.identity,
            )
        )
        self.sounds = raw.to(self.device)
        self.sounds /= self.sounds.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        clock = context.clock.to(clocks.device)
        if not bool(clock.any()):
            raise ValueError("audio sequence recall requires pure-clock dimensions")
        clocks = clocks[:, clock].to(self.device)
        ticks = torch.arange(-150, 1, 50, device=context.device)
        turns = context.ahead(ticks, context.clock).to(self.device)
        self.paths = self._paths(clocks, turns)
        self.path_episodes = self.episodes[self.paths]
        self.alternatives = torch.tensor(list(permutations(range(4)))[1:], device=self.device)

    @torch.no_grad()
    def _paths(self, clocks, turns):
        paths = []
        for anchors in clocks.split(_CLOCK_CHUNK):
            expected = anchors[:, None] * turns[None]
            counts = torch.zeros((len(anchors), 4), dtype=torch.long, device=self.device)
            found = torch.zeros_like(counts)
            for start in range(0, len(clocks), _CLOCK_CHUNK):
                candidates = clocks[start : start + _CLOCK_CHUNK]
                similarities = (
                    torch.einsum("nkd,md->nkm", expected, candidates.conj()).real / clocks.shape[-1]
                )
                matched = similarities >= 0.999
                counts += matched.sum(-1)
                found = torch.where(matched.any(-1), similarities.argmax(-1) + start, found)
            distinct = (found.sort(-1).values.diff(dim=-1) > 0).all(-1)
            paths.append(found[(counts == 1).all(-1) & distinct])
        if not paths:
            return torch.empty((0, 4), dtype=torch.long, device=self.device)
        return torch.cat(paths)

    def encode(self, samples):
        self.memory.ready()
        blocks = aligned_blocks(samples).flatten(0, 1)
        codec = self.memory.codec
        features = torch.stack([codec.event_features(w) for w in blocks])
        levels = torch.stack([codec.level(w) for w in blocks])
        # Bound the large frame-by-VSA intermediate; share the maintained encoder.
        return torch.cat(
            [
                codec.encode_features(features[i : i + 8], levels[i : i + 8])
                for i in range(0, len(blocks), 8)
            ]
        ).reshape(3, 4, -1)

    @torch.no_grad()
    def measure(self, vectors, *, alignment=True, ordered=True):
        """Batch up to 16 queries; one selected alignment contributes four blocks."""
        self.memory.ready()
        if (
            vectors.ndim != 4
            or vectors.shape[1:] != (3, 4, self.memory.codec.spec.dim)
            or not 1 <= len(vectors) <= 16
            or vectors.dtype != torch.complex64
            or not torch.isfinite(vectors).all()
        ):
            raise ValueError("invalid bounded sequence vector batch")
        query = vectors.to(self.device)
        if not alignment:
            query = query[:, :1]
        query = query / query.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if not len(self.paths):
            return [
                dict(
                    candidate=None,
                    score=0.0,
                    margin=0.0,
                    order_advantage=0.0,
                    minimum_match=0.0,
                    path=[],
                    acoustic_path=[],
                    alignment_lookback_ms=0,
                    support_blocks=4,
                )
                for _ in vectors
            ]
        # Bound the temporary query-by-path matrices independently of retained count.
        endpoint_scores, phase_scores, advantages, minimums = [], [], [], []
        batch = torch.arange(len(vectors), device=self.device)
        path_chunk = min(_CLOCK_CHUNK, max(1, _PATH_PAYLOAD_ELEMENTS // (4 * query.shape[-1])))
        for paths in self.paths.split(path_chunk):
            matrix = torch.einsum("bvkd,njd->bvnkj", query, self.sounds[paths].conj()).real
            diagonal = matrix.diagonal(dim1=-2, dim2=-1)
            means = diagonal.mean(-1)
            alternative_matches = matrix[
                ..., torch.arange(4, device=self.device), self.alternatives
            ]
            alternatives, permutation = alternative_matches.mean(-1).max(-1)
            objective = means if ordered else torch.maximum(means, alternatives)
            matches = diagonal
            if not ordered:
                best_alternative = alternative_matches.gather(
                    -2, permutation[..., None, None].expand(*permutation.shape, 1, 4)
                ).squeeze(-2)
                matches = torch.where((alternatives > means)[..., None], best_alternative, diagonal)
            # Competing phase choices for the same endpoint are not different episodes.
            by_endpoint, phase = objective.max(1)
            selection = (batch[:, None], phase, torch.arange(len(paths), device=self.device)[None])
            endpoint_scores.append(by_endpoint)
            phase_scores.append(phase)
            advantages.append((means - alternatives)[selection])
            minimums.append(matches[selection].amin(-1))

        by_endpoint = torch.cat(endpoint_scores, dim=-1)
        best, ends = by_endpoint.topk(min(2, by_endpoint.shape[-1]), dim=-1)
        endpoint = ends[:, 0]
        table = (
            torch.stack(
                (
                    self.path_episodes[endpoint, -1].double(),
                    best[:, 0].double(),
                    (best[:, 0] - (best[:, 1] if best.shape[-1] > 1 else 0)).double(),
                    torch.cat(advantages, dim=-1)[batch, endpoint].double(),
                    torch.cat(minimums, dim=-1)[batch, endpoint].double(),
                    torch.cat(phase_scores, dim=-1)[batch, endpoint].double(),
                ),
                -1,
            )
            .cpu()
            .tolist()
        )
        paths = self.path_episodes[endpoint].cpu().tolist()
        acoustic_paths = self.acoustic_rows[self.paths[endpoint]].cpu().tolist()
        return [
            dict(
                candidate=int(row[0]),
                score=row[1],
                margin=row[2],
                order_advantage=row[3] if ordered else 1.0,
                minimum_match=row[4],
                alignment_lookback_ms=LOOKBACKS[int(row[5])] / 16,
                path=path,
                acoustic_path=acoustic_path,
                support_blocks=4,
            )
            for row, path, acoustic_path in zip(table, paths, acoustic_paths)
        ]


class AudioSequenceStream:
    """One bounded live query with causal, restartable observation buffering.

    Prefixes expose similarity only. Recognition requires four disjoint blocks.
    This temporary input buffer is not admitted to autobiographical memory.
    """

    def __init__(self, index, policy=None):
        self.index = index
        self.policy = policy or SequencePolicy()
        self.pending = torch.empty(0)
        self.emitted = 0

    def push(self, samples):
        samples = _wave(samples)
        if len(self.pending) + len(samples) > SAMPLES:
            raise ValueError("bounded sequence query already complete or input too long")
        self.pending = torch.cat((self.pending, samples))
        updates = []
        while self.emitted < 4 and len(self.pending) >= PRELUDE + (self.emitted + 1) * BLOCK:
            self.emitted += 1
            if self.emitted == 4:
                result = decide(
                    self.index.measure(self.index.encode(self.pending[:SAMPLES])[None])[0],
                    self.policy,
                )
            else:
                stop = PRELUDE + self.emitted * BLOCK
                similar = self.index.memory.query(
                    self.index.memory.encode(self.pending[stop - BLOCK : stop]),
                    view=self.index.view,
                )
                result = dict(
                    status="uncertain",
                    episode=None,
                    candidate=similar["candidate"],
                    score=similar["score"],
                    reasons=["insufficient_nonoverlapping_evidence"],
                    support_blocks=self.emitted,
                )
            result["observed_seconds"] = (PRELUDE + self.emitted * BLOCK) / 16000
            updates.append(result)
        return updates

    def state(self):
        return dict(
            schema=1,
            index=self.index.signature,
            policy=asdict(self.policy),
            pending=self.pending.clone(),
            emitted=self.emitted,
        )

    @classmethod
    def from_state(cls, index, state):
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "index", "policy", "pending", "emitted"}
            or state["schema"] != 1
            or state["index"] != index.signature
        ):
            raise ValueError("sequence stream snapshot is incompatible with retained memory")
        stream = cls(index, SequencePolicy(**state["policy"]))
        pending = _wave(state["pending"])
        expected = min(4, max(0, (len(pending) - PRELUDE) // BLOCK))
        if (
            len(pending) > SAMPLES
            or type(state["emitted"]) is not int
            or state["emitted"] != expected
        ):
            raise ValueError("invalid sequence stream progress")
        stream.pending, stream.emitted = pending.clone(), expected
        return stream


def recall_audio_sequence(mind, samples, policy=None, *, install=False):
    with mind._writer_lock:
        mind._ready()
        perception = mind.perception
        if perception.audio is None:
            raise ValueError("experimental audio is not enabled")
        index = AudioSequenceIndex(perception.audio)
        updates = AudioSequenceStream(index, policy).push(samples)
        if not updates or updates[-1]["support_blocks"] != 4:
            raise ValueError("complete sequence query required")
        result = dict(updates[-1], updates=updates)
        if install and result["status"] == "accepted":
            if not index.view.is_current(mind.memory):
                raise ValueError("retained memory changed during audio sequence recall")
            if mind.perception is not perception or perception.audio is not index.memory:
                raise ValueError("audio configuration changed during audio sequence recall")
            index.memory.ready()
            mind.recall_episode(result["episode"])
        return result
