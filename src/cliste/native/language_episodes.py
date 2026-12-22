"""Episodic word grounding that retains the experiences behind its averages.

The supplied lexical indices identify acquired word forms; this module does not
read spellings, captions or image files at query time. A boolean incidence row
is the union of the words accompanying one photograph, so five captions are
not five independent visual observations. Segmentation and those pairings are
supplied scaffolding. These associations are unordered and do not infer roles.

Visuals live in one immutable learned-model namespace. Weighted complex bundles
are normalized to length sqrt(D), not projected to unit phase; they are semantic
attachments, never interchangeable with native percepts or decoder inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import torch

from cliste.core.snapshot_io import atomic_save
from cliste.codecs.representation import valid_digest

FORMAT = "cliste-language-episodes-v1"
CONTEXT_TEMPERATURE = 0.1
MODES = ("direct", "company", "context")


def _normalize(value: torch.Tensor, length: float = 1.0) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    # Do not turn float32 cancellation residue into a full-strength concept.
    return torch.where(norm > 1e-6 * length, value / norm.clamp_min(1e-12) * length, 0)


@dataclass(frozen=True)
class EpisodicQuery:
    """Coverage is lexical evidence, not confidence or proof of correct meaning."""

    vectors: torch.Tensor
    covered: torch.Tensor
    observation_counts: torch.Tensor
    effective_occurrences: torch.Tensor
    maximum_occurrence_weight: torch.Tensor


class EpisodicLexicon:
    """Persistent observations with revisable direct and contextual prototypes.

    PPMI(i,j) = max(0, log(N * cooccurrences(i,j)/(count(i)*count(j)))).
    Its diagonal is zero: a word is not evidence of its own company. For each
    query constituent t, sum the PPMI rows of the *other* query constituents,
    zero coordinate t, and L2-normalize. Score each retained occurrence of t
    against its normalized lexical-incidence row with t removed. Scores lie in
    [0,1]. Softmax(score/0.1) weights the visual observations before centering
    against the global visual mean. Normalize each constituent, then bundle.
    Zero context gives the ordinary uniform word mean. No literal query-pair
    occurrence is required: learned neighboring words can supply the context.

    """

    def __init__(
        self,
        namespace: str,
        *,
        dim: int = 16384,
        vocabulary_size: int,
        device: torch.device | str = "cpu",
    ):
        if not valid_digest(namespace):
            raise ValueError("namespace must be the learned-model SHA-256")
        if type(dim) is not int or dim < 64:
            raise ValueError("visual semantic dimension must be an integer at least 64")
        if type(vocabulary_size) is not int or vocabulary_size < 1:
            raise ValueError("vocabulary_size must be a positive integer")
        self._namespace = namespace
        self.dim, self.vocabulary_size = dim, vocabulary_size
        self.device = torch.device(device)
        self.visuals = torch.empty((0, dim), dtype=torch.complex64, device=self.device)
        self.incidence = torch.empty((0, vocabulary_size), dtype=torch.bool, device=self.device)
        self.episode_keys: tuple[str, ...] = ()
        self.history: list[dict[str, Any]] = []
        self.word_counts = torch.zeros(vocabulary_size, dtype=torch.int64, device=self.device)
        self._visual_sum = torch.zeros(dim, dtype=torch.complex64, device=self.device)
        self._word_sums = torch.zeros(
            (vocabulary_size, dim), dtype=torch.complex64, device=self.device
        )
        self._cooccurrences = torch.zeros(
            (vocabulary_size, vocabulary_size), dtype=torch.float32, device=self.device
        )
        self._cache: dict[str, torch.Tensor] = {}

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def count(self) -> int:
        return len(self.episode_keys)

    def append(
        self,
        episode_keys: Sequence[str],
        visuals: torch.Tensor,
        incidence: torch.Tensor,
        *,
        update_label: str = "",
    ) -> None:
        """Own one observation per new episode; reject accidental caption repeats.

        Boolean rows aggregate the supplied word occurrences within each episode.
        The vocabulary is fixed within this state; acquiring new forms
        requires a larger vocabulary in a separately declared state version.
        Updates retain their ranges and labels for inspection and restart.
        """
        if (
            isinstance(episode_keys, (str, bytes))
            or not isinstance(episode_keys, Sequence)
            or not len(episode_keys)
            or not all(isinstance(key, str) and key for key in episode_keys)
            or len(set(episode_keys)) != len(episode_keys)
            or set(episode_keys).intersection(self.episode_keys)
        ):
            raise ValueError("episode keys must be new unique nonempty identifiers")
        count = len(episode_keys)
        if (
            not isinstance(visuals, torch.Tensor)
            or visuals.dtype != torch.complex64
            or visuals.shape != (count, self.dim)
            or not torch.isfinite(visuals).all()
            or not isinstance(incidence, torch.Tensor)
            or incidence.dtype != torch.bool
            or incidence.shape != (count, self.vocabulary_size)
            or not isinstance(update_label, str)
        ):
            raise ValueError("append requires finite complex64[N,D] and boolean[N,V] evidence")
        # Detach and own input storage, including views of larger extraction caches.
        owned_visuals = visuals.detach().to(self.device).clone()
        owned_incidence = incidence.detach().to(self.device).clone()
        counts = owned_incidence.sum(0)
        cooccurrences = owned_incidence.float().T @ owned_incidence.float()
        # Bound the temporary complex incidence conversion; do not create [V,N,D].
        sums = torch.empty_like(self._word_sums)
        for start in range(0, self.vocabulary_size, 64):
            stop = start + 64
            sums[start:stop] = owned_incidence[:, start:stop].T.to(torch.complex64) @ owned_visuals
        start = self.count
        self.visuals = torch.cat((self.visuals, owned_visuals))
        self.incidence = torch.cat((self.incidence, owned_incidence))
        self.episode_keys += tuple(episode_keys)
        self.word_counts += counts
        self._visual_sum += owned_visuals.sum(0)
        self._word_sums += sums
        self._cooccurrences += cooccurrences
        self.history.append(dict(start=start, stop=self.count, label=update_label))
        self._cache.clear()

    @property
    def global_mean(self) -> torch.Tensor:
        return self._visual_sum / max(1, self.count)

    @property
    def direct(self) -> torch.Tensor:
        if "direct" not in self._cache:
            means = self._word_sums / self.word_counts[:, None].clamp_min(1)
            informative = (self.word_counts > 0) & (self.word_counts < self.count)
            centered = (means - self.global_mean) * informative[:, None]
            self._cache["direct"] = _normalize(centered, math.sqrt(self.dim))
        return self._cache["direct"]

    @property
    def ppmi(self) -> torch.Tensor:
        if "ppmi" not in self._cache:
            counts = self.word_counts.float()
            denominator = (counts[:, None] * counts[None]).clamp_min(1)
            pmi = ((self.count * self._cooccurrences / denominator).clamp_min(1e-12)).log()
            value = pmi.clamp_min(0)
            value.fill_diagonal_(0)
            self._cache["ppmi"] = value
        return self._cache["ppmi"]

    @property
    def company(self) -> torch.Tensor:
        if "company" not in self._cache:
            indirect = torch.empty_like(self.direct)
            for start in range(0, self.vocabulary_size, 64):
                indirect[start : start + 64] = (
                    self.ppmi[start : start + 64].to(torch.complex64) @ self.direct
                )
            indirect = _normalize(indirect, math.sqrt(self.dim))
            self._cache["company"] = _normalize(
                0.5 * self.direct + 0.5 * indirect, math.sqrt(self.dim)
            )
        return self._cache["company"]

    def query(
        self,
        word_ids: torch.Tensor,
        *,
        mode: str = "direct",
        context_incidence: torch.Tensor | None = None,
        batch_size: int = 8,
    ) -> EpisodicQuery:
        """Return semantic bundles and explicit per-constituent coverage.

        Input is int64[B,L]; -1 and indices outside the acquired vocabulary are
        uncovered and contribute zero. Unknown words never silently substitute
        another form. Bounded query batches avoid a [B,L,N,D] temporary. The
        context diagnostic 1/sum(weights**2) is the effective occurrence count;
        compare it with observation_counts to see whether context selected any
        experience. These queries remain bags. An optional independent
        context-incidence matrix supplies contextual evidence aligned by
        observation and vocabulary position. It does not alter stored
        target-word incidence, visuals or learned co-occurrences.
        """
        if (
            not isinstance(word_ids, torch.Tensor)
            or word_ids.dtype != torch.int64
            or word_ids.ndim != 2
            or min(word_ids.shape) < 1
            or (word_ids < -1).any()
            or mode not in MODES
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("query requires int64[B,L], a supported mode and valid batching")
        if context_incidence is not None and (
            mode != "context"
            or not isinstance(context_incidence, torch.Tensor)
            or context_incidence.shape != self.incidence.shape
            or context_incidence.dtype != torch.bool
        ):
            raise ValueError("context evidence requires bool[N,V] in contextual mode")
        word_ids = word_ids.to(self.device)
        known = (word_ids >= 0) & (word_ids < self.vocabulary_size)
        safe = word_ids.clamp(0, self.vocabulary_size - 1)
        counts = self.word_counts[safe] * known
        covered = counts > 0
        effective = counts.float()
        maximum = torch.where(covered, 1 / counts.clamp_min(1), 0.0)
        vectors = torch.zeros((len(word_ids), self.dim), dtype=torch.complex64, device=self.device)
        if not self.count:
            return EpisodicQuery(vectors, covered, counts, effective, maximum)
        if mode in ("direct", "company"):
            bank = self.direct if mode == "direct" else self.company
            for start in range(0, len(word_ids), batch_size):
                stop = start + batch_size
                values = bank[safe[start:stop]] * covered[start:stop, :, None]
                vectors[start:stop] = _normalize(values.sum(1), math.sqrt(self.dim))
            return EpisodicQuery(vectors, covered, counts, effective, maximum)
        context_incidence = (
            self.incidence if context_incidence is None else context_incidence.to(self.device)
        ).float()
        context_lengths = context_incidence.sum(1)
        for start in range(0, len(word_ids), batch_size):
            stop = start + batch_size
            ids, active = safe[start:stop], covered[start:stop]
            rows = self.ppmi[ids] * active[..., None]
            contexts = rows.sum(1, keepdim=True) - rows
            contexts.scatter_(-1, ids[..., None], 0)
            contexts = _normalize(contexts)
            scores = contexts @ context_incidence.T
            removed = context_incidence[:, ids].permute(1, 2, 0)
            lengths = (context_lengths[None, None] - removed).clamp_min(1).sqrt()
            scores = (scores / lengths).clamp(0, 1)
            occurrences = self.incidence[:, ids].permute(1, 2, 0) & active[..., None]
            # Every unseen constituent has no occurrence. Masking after softmax
            # prevents the all-masked case from yielding NaN or a false mean.
            logits = (scores / CONTEXT_TEMPERATURE).masked_fill(~occurrences, -1e9)
            weights = logits.softmax(-1) * occurrences
            flattened = weights.flatten(0, 1).to(torch.complex64)
            means = (flattened @ self.visuals).reshape(*ids.shape, self.dim)
            centered = (means - self.global_mean) * active[..., None]
            constituents = _normalize(centered, math.sqrt(self.dim))
            vectors[start:stop] = _normalize(constituents.sum(1), math.sqrt(self.dim))
            effective[start:stop] = torch.where(
                active, 1 / weights.square().sum(-1).clamp_min(1e-12), 0.0
            )
            maximum[start:stop] = weights.amax(-1)
        return EpisodicQuery(vectors, covered, counts, effective, maximum)

    def save(self, path: Path | str) -> str:
        """Keep observations and update history; derived caches are reproducible."""
        return atomic_save(
            path,
            dict(
                format=FORMAT,
                namespace=self.namespace,
                dim=self.dim,
                vocabulary_size=self.vocabulary_size,
                episode_keys=list(self.episode_keys),
                history=[dict(item) for item in self.history],
                visuals=self.visuals.detach().cpu().clone(),
                incidence=self.incidence.detach().cpu().clone(),
            ),
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_namespace: str,
        expected_sha256: str | None = None,
        device: torch.device | str = "cpu",
    ) -> EpisodicLexicon:
        with Path(path).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256:
                raise ValueError("episodic lexicon checksum mismatch")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        required = {
            "format",
            "namespace",
            "dim",
            "vocabulary_size",
            "episode_keys",
            "history",
            "visuals",
            "incidence",
        }
        if (
            not isinstance(saved, dict)
            or saved.keys() != required
            or saved["format"] != FORMAT
            or saved["namespace"] != expected_namespace
        ):
            raise ValueError("unsupported episodic lexicon or incompatible model namespace")
        lexicon = cls(
            saved["namespace"],
            dim=saved["dim"],
            vocabulary_size=saved["vocabulary_size"],
            device=device,
        )
        keys, history = saved["episode_keys"], saved["history"]
        if not isinstance(keys, list) or not isinstance(history, list):
            raise ValueError("invalid episodic update history")
        if (
            not isinstance(saved["visuals"], torch.Tensor)
            or saved["visuals"].dtype != torch.complex64
            or saved["visuals"].shape != (len(keys), lexicon.dim)
            or not torch.isfinite(saved["visuals"]).all()
            or not isinstance(saved["incidence"], torch.Tensor)
            or saved["incidence"].dtype != torch.bool
            or saved["incidence"].shape != (len(keys), lexicon.vocabulary_size)
        ):
            raise ValueError("invalid persisted episodic evidence")
        end = 0
        for item in history:
            if (
                not isinstance(item, dict)
                or item.keys() != {"start", "stop", "label"}
                or type(item["start"]) is not int
                or type(item["stop"]) is not int
                or item["start"] != end
                or not end < item["stop"] <= len(keys)
                or not isinstance(item["label"], str)
            ):
                raise ValueError("invalid episodic update history")
            end = item["stop"]
        if end != len(keys):
            raise ValueError("episodic update history does not cover retained observations")
        if keys:
            # Restore the original bounded updates, preserving summation order.
            for item in history:
                first, last = item["start"], item["stop"]
                lexicon.append(
                    keys[first:last],
                    saved["visuals"][first:last],
                    saved["incidence"][first:last],
                    update_label=item["label"],
                )
        return lexicon
