"""Bounded sound-sequence recall through acquired native temporal content.

Four disjoint half-second blocks supply evidence. Three overlapping alignments are
alternative explanations, never independent votes. Derived paths are rebuilt from
unbound context vectors, not saved row numbers, source timestamps or event labels.
"""

from dataclasses import asdict, dataclass
from itertools import permutations
import math
from pathlib import Path
import wave

import numpy as np
import torch

from cliste.core.vsa import unbind
from cliste.core.similarity import cosine
from cliste.codecs.audio import _wave
from cliste.core.tensors import content_digest

BLOCK = 8000
PRELUDE = 1280
SAMPLES = PRELUDE + 4 * BLOCK
LOOKBACKS = (0, 640, 1280)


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
        if result[name] < getattr(policy, name) or (
            name == "order_advantage" and result[name] <= 1e-6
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
    """A disposable derived index over a fixed native memory snapshot.

    Rebuild after admission or pairing changes. Paths require four distinct retained
    contexts 50 ticks apart. The pure-clock block carries that relation; slow blended
    dimensions are not assumed to translate exactly. No new retained store is added.
    """

    def __init__(self, memory, contexts, context):
        if getattr(memory.codec, "frontend", None) != "relative_logmel":
            raise ValueError("sequence encoding requires the relative-logmel encoder")
        if not 1 <= len(memory.rows) <= 512 or not 1 <= len(contexts) <= 1024:
            raise ValueError("sequence index exceeds its bounded memory scope")
        self.memory, self.contexts, self.context = memory, contexts, context
        self.device = memory.codec.device
        self.signature = content_digest(
            dict(rows=memory.rows, contexts=contexts, encoder=memory.codec.identity)
        )
        self.sounds = memory.recovered_sounds().to(self.device)
        self.sounds /= self.sounds.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # Cleanup reads the actual stored time term independently of the query.
        lifted = memory.lift_context(contexts).to(self.device)
        dimensions = torch.linspace(0, 2047, memory.codec.spec.dim).round().long()
        clock = context.clock.cpu()[dimensions].to(self.device)
        raw = unbind(memory.rows.to(self.device), memory.roles[1].to(self.device))
        temporal = cosine(raw[:, clock], lifted[:, clock])
        values, indices = temporal.topk(min(2, len(contexts)), dim=-1)
        valid = (values[:, 0] >= 0.5) & (
            values[:, 0] - (values[:, 1] if len(contexts) > 1 else 0) >= 0.1
        )
        self.episodes = indices[:, 0]
        self.context_valid = valid
        native_clock = context.clock.to(self.device)
        clocks = contexts.to(self.device)[self.episodes][:, native_clock]
        ticks = torch.arange(-150, 1, 50, device=context.device)
        turns = context.ahead(ticks, context.clock).to(self.device)
        expected = clocks[:, None] * turns[None]
        similarities = torch.einsum("nkd,md->nkm", expected, clocks.conj()).real / clocks.shape[-1]
        similarities = similarities.masked_fill(~valid[None, None], -1)
        matched = similarities >= 0.999
        paths = similarities.argmax(-1)
        complete = valid & (matched.sum(-1) == 1).all(-1)
        self.paths = paths[complete]
        self.path_episodes = self.episodes[self.paths]
        self.alternatives = torch.tensor(list(permutations(range(4)))[1:], device=self.device)

    def encode(self, samples):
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
        scores = torch.einsum("bvkd,nd->bvkn", query, self.sounds.conj()).real
        if not len(self.paths):
            return [
                dict(
                    candidate=None,
                    score=0.0,
                    margin=0.0,
                    order_advantage=0.0,
                    minimum_match=0.0,
                    path=[],
                    alignment_lookback_ms=0,
                    support_blocks=4,
                )
                for _ in vectors
            ]
        # Every query block against every member of a clock-derived candidate path.
        matrix = scores[..., self.paths].permute(0, 1, 3, 2, 4)
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        means = diagonal.mean(-1)
        alternative_matches = matrix[..., torch.arange(4, device=self.device), self.alternatives]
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
        best, ends = by_endpoint.topk(min(2, by_endpoint.shape[-1]), dim=-1)
        endpoint = ends[:, 0]
        batch = torch.arange(len(vectors), device=self.device)
        chosen_phase = phase[batch, endpoint]
        selected = matches[batch, chosen_phase, endpoint]
        table = (
            torch.stack(
                (
                    self.path_episodes[endpoint, -1].double(),
                    best[:, 0].double(),
                    (best[:, 0] - (best[:, 1] if best.shape[-1] > 1 else 0)).double(),
                    (means - alternatives)[batch, chosen_phase, endpoint].double(),
                    selected.amin(-1).double(),
                    chosen_phase.double(),
                ),
                -1,
            )
            .cpu()
            .tolist()
        )
        paths = self.path_episodes[endpoint].cpu().tolist()
        return [
            dict(
                candidate=int(row[0]),
                score=row[1],
                margin=row[2],
                order_advantage=row[3] if ordered else 1.0,
                minimum_match=row[4],
                alignment_lookback_ms=LOOKBACKS[int(row[5])] / 16,
                path=path,
                support_blocks=4,
            )
            for row, path in zip(table, paths)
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
                    self.index.memory.codec.encode(self.pending[stop - BLOCK : stop]),
                    self.index.contexts,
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
    mind._ready()
    if mind.audio is None:
        raise ValueError("experimental audio is not enabled")
    index = AudioSequenceIndex(mind.audio, mind.contexts, mind.context)
    updates = AudioSequenceStream(index, policy).push(samples)
    if not updates or updates[-1]["support_blocks"] != 4:
        raise ValueError("complete sequence query required")
    result = dict(updates[-1], updates=updates)
    if install and result["status"] == "accepted":
        mind.working = mind._working(mind.memory, mind.contexts, result["episode"], 1)
    return result
