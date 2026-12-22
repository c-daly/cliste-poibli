"""Historical native audio records, encoded with the shared acoustic codec."""

from __future__ import annotations

import math

import torch

from cliste.core.similarity import cosine
from cliste.core.vsa import bind, bundle, unbind
from cliste.codecs.audio import AudioCodec, _rms_unit


class AudioMemory:
    """One optional component of NativeMind, using its existing encounter context."""

    def __init__(self, codec):
        self.codec = codec
        self.rows = torch.empty((0, codec.spec.dim), dtype=torch.complex64)
        g = torch.Generator().manual_seed(codec.spec.seed + 2)
        angles = torch.rand(2, codec.spec.dim, generator=g) * (2 * math.pi)
        self.roles = torch.polar(torch.ones_like(angles), angles)

    def lift_context(self, context):
        if (
            context.shape[-1] != 2048
            or context.dtype != torch.complex64
            or not torch.isfinite(context).all()
        ):
            raise ValueError("audio needs the native 2048-dimensional temporal context")
        indices = torch.linspace(0, 2047, self.codec.spec.dim).round().long()
        return context.cpu()[..., indices]

    def append(self, sound, context):
        if len(self.rows) >= self.codec.spec.max_records:
            raise ValueError("experimental audio memory is full; no implicit eviction")
        if (
            sound.shape != (self.codec.spec.dim,)
            or sound.dtype != torch.complex64
            or not torch.isfinite(sound).all()
        ):
            raise ValueError("invalid auditory content vector")
        if float(sound.norm()) < 1e-8:
            raise ValueError("empty auditory content")
        terms = torch.stack(
            (
                bind(_rms_unit(sound.cpu()), self.roles[0]),
                bind(self.lift_context(context), self.roles[1]),
            )
        )
        row = bundle(terms)
        self.rows = torch.cat((self.rows, row[None]))
        return len(self.rows) - 1

    def recovered_sounds(self):
        return unbind(self.rows, self.roles[0])

    def query(self, sound, contexts):
        if (
            sound.shape != (self.codec.spec.dim,)
            or sound.dtype != torch.complex64
            or not torch.isfinite(sound).all()
        ):
            raise ValueError("invalid auditory query")
        if not len(self.rows) or not len(contexts):
            return dict(status="empty", episode=None, candidate=None, scores=[], temporal_scores=[])
        scores = cosine(sound[None].cpu(), self.recovered_sounds())[0]
        order = scores.argsort(descending=True)
        index = int(order[0])
        score = float(scores[index])
        margin = score - (float(scores[order[1]]) if len(order) > 1 else 0)
        # Retained vector content supplies the context. No row-index pairing table.
        temporal = unbind(
            self.rows[index] - bind(_rms_unit(sound.cpu()), self.roles[0]), self.roles[1]
        )
        temporal_scores = cosine(temporal[None], self.lift_context(contexts))[0]
        ranked = temporal_scores.argsort(descending=True)
        candidate = int(ranked[0])
        context_score = float(temporal_scores[candidate])
        context_margin = context_score - (
            float(temporal_scores[ranked[1]]) if len(ranked) > 1 else 0
        )
        spec = self.codec.spec
        status = "accepted"
        if score < spec.score_threshold or context_score < spec.context_threshold:
            status = "below_threshold"
        elif margin < spec.margin_threshold or context_margin < spec.context_margin:
            status = "ambiguous"
        return dict(
            status=status,
            episode=candidate if status == "accepted" else None,
            candidate=candidate,
            audio_row=index,
            score=score,
            margin=margin,
            context_score=context_score,
            context_margin=context_margin,
            scores=scores.tolist(),
            temporal_scores=temporal_scores.tolist(),
        )

    def state(self):
        return dict(
            schema=1,
            encoder=self.codec.configuration(),
            identity=self.codec.identity,
            rows=self.rows.clone(),
        )

    def query_many(self, sounds, contexts, *, batch_size=32):
        """Bounded batched parity path for calibration/evaluation of fixed memory."""
        if (
            sounds.ndim != 2
            or sounds.shape[1] != self.codec.spec.dim
            or sounds.dtype != torch.complex64
            or not torch.isfinite(sounds).all()
            or type(batch_size) is not int
            or not 1 <= batch_size <= 64
        ):
            raise ValueError("invalid batched auditory queries")
        if not len(self.rows) or not len(contexts):
            return [self.query(sound, contexts) for sound in sounds]
        recovered = self.recovered_sounds()
        clocks = self.lift_context(contexts)
        results = []
        spec = self.codec.spec
        for start in range(0, len(sounds), batch_size):
            query = sounds[start : start + batch_size].cpu()
            scores = cosine(query, recovered)
            values, indices = scores.topk(min(2, len(self.rows)), dim=-1)
            margins = values[:, 0] - (values[:, 1] if len(self.rows) > 1 else 0)
            temporal = unbind(
                self.rows[indices[:, 0]] - bind(_rms_unit(query), self.roles[0]), self.roles[1]
            )
            temporal_scores = cosine(temporal, clocks)
            tv, ti = temporal_scores.topk(min(2, len(contexts)), dim=-1)
            tm = tv[:, 0] - (tv[:, 1] if len(contexts) > 1 else 0)
            table = torch.stack(
                (indices[:, 0], values[:, 0], margins, ti[:, 0], tv[:, 0], tm), -1
            ).tolist()
            for index, score, margin, candidate, context_score, context_margin in table:
                status = "accepted"
                if score < spec.score_threshold or context_score < spec.context_threshold:
                    status = "below_threshold"
                elif margin < spec.margin_threshold or context_margin < spec.context_margin:
                    status = "ambiguous"
                results.append(
                    dict(
                        status=status,
                        episode=int(candidate) if status == "accepted" else None,
                        candidate=int(candidate),
                        audio_row=int(index),
                        score=score,
                        margin=margin,
                        context_score=context_score,
                        context_margin=context_margin,
                    )
                )
        return results

    @classmethod
    def from_state(cls, state, device="cpu"):
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "encoder", "identity", "rows"}
            or state["schema"] != 1
        ):
            raise ValueError("unsupported auditory memory state")
        result = cls(AudioCodec.from_configuration(state["encoder"], device))
        rows = state["rows"]
        if (
            state["identity"] != result.codec.identity
            or not isinstance(rows, torch.Tensor)
            or rows.ndim != 2
            or rows.shape[1] != result.codec.spec.dim
            or len(rows) > result.codec.spec.max_records
            or rows.dtype != torch.complex64
            or not torch.isfinite(rows).all()
        ):
            raise ValueError("auditory memory identity, capacity or vector state is invalid")
        result.rows = rows.cpu().clone()
        return result


def enable_audio(mind, configuration):
    mind._ready()
    if mind._codec_trial is not None:
        raise ValueError("audio qualification requires a single frozen visual codec")
    if mind.audio is not None:
        raise ValueError("audio is already enabled; encoder migration is not implicit")
    mind.audio = AudioMemory(AudioCodec.from_configuration(configuration, mind.device))
    return dict(experimental=True, encoder_identity=mind.audio.codec.identity, records=0)


def remember_audio(mind, samples, episode):
    """Explicitly experience sound with one retained visual encounter's context."""
    mind._ready()
    if mind.audio is None:
        raise ValueError("experimental audio is not enabled")
    if type(episode) is not int or not 0 <= episode < mind.size:
        raise ValueError("sound must accompany an existing native visual encounter")
    sound = mind.audio.codec.encode(samples)
    index = mind.audio.append(sound, mind.contexts[episode])
    return dict(status="remembered", audio_row=index, records=len(mind.audio.rows))


def recall_audio(mind, samples, *, install=False):
    mind._ready()
    if mind.audio is None:
        raise ValueError("experimental audio is not enabled")
    result = mind.audio.query(mind.audio.codec.encode(samples), mind.contexts)
    if result["status"] == "accepted" and install:
        mind.working = mind._working(mind.memory, mind.contexts, result["episode"], 1)
    return result
