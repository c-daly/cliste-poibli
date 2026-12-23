"""Contextual co-occurrence learning from encoded members of common Memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from threading import RLock

import torch

from cliste.core.givens import Givens
from cliste.core.history import MemoryView
from cliste.core.memory import Memory
from cliste.core.snapshot_io import atomic_save
from cliste.core.tensors import byte_equal, content_digest, valid_digest
from cliste.core.vector_storage import VectorMember
from cliste.core.vsa import coordinate_key

FORMAT = "cliste-cooccurrence-v2"
CONTEXT_TEMPERATURE = 0.1
MODES = ("direct", "company", "context")


def _normalize(value: torch.Tensor, length: float = 1.0) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    # Do not turn float32 cancellation residue into a full-strength concept.
    return torch.where(norm > 1e-6 * length, value / norm.clamp_min(1e-12) * length, 0)


@dataclass(frozen=True)
class CooccurrenceQuery:
    """Coverage measures support for each supplied feature."""

    vectors: torch.Tensor
    covered: torch.Tensor
    observation_counts: torch.Tensor
    effective_occurrences: torch.Tensor
    maximum_occurrence_weight: torch.Tensor


class CooccurrenceView:
    """Detached evidence and derived statistics from one committed history prefix.

    The learner transfers ownership of the newly materialized content and
    incidence arrays. Public tensor access returns independent copies.
    """

    def __init__(self, contents: torch.Tensor, incidence: torch.Tensor, batches: Sequence[dict]):
        self._contents, self._incidence = contents, incidence
        self.count, self.dim = contents.shape
        self.feature_count = incidence.shape[1]
        self.device = contents.device
        self._feature_counts = torch.zeros(
            self.feature_count, dtype=torch.int64, device=self.device
        )
        self._content_sum = torch.zeros(self.dim, dtype=torch.complex64, device=self.device)
        self._feature_sums = torch.zeros(
            (self.feature_count, self.dim), dtype=torch.complex64, device=self.device
        )
        self._cooccurrences = torch.zeros(
            (self.feature_count, self.feature_count), dtype=torch.float32, device=self.device
        )
        self._cache: dict[str, torch.Tensor] = {}
        # Use the original update boundaries to preserve the reduction order.
        for batch in batches:
            start, stop = batch["start"], batch["stop"]
            values, forms = contents[start:stop], incidence[start:stop]
            self._feature_counts += forms.sum(0)
            self._cooccurrences += forms.float().T @ forms.float()
            self._content_sum += values.sum(0)
            for first in range(0, self.feature_count, 64):
                last = first + 64
                self._feature_sums[first:last] += (
                    forms[:, first:last].T.to(torch.complex64) @ values
                )

    @property
    def contents(self) -> torch.Tensor:
        return self._contents.clone()

    @property
    def incidence(self) -> torch.Tensor:
        return self._incidence.clone()

    @property
    def feature_counts(self) -> torch.Tensor:
        return self._feature_counts.clone()

    @property
    def global_mean(self) -> torch.Tensor:
        return self._content_sum / max(1, self.count)

    @property
    def direct(self) -> torch.Tensor:
        return self._direct().clone()

    def _direct(self) -> torch.Tensor:
        if "direct" not in self._cache:
            means = self._feature_sums / self._feature_counts[:, None].clamp_min(1)
            informative = (self._feature_counts > 0) & (self._feature_counts < self.count)
            centered = (means - self.global_mean) * informative[:, None]
            self._cache["direct"] = _normalize(centered, math.sqrt(self.dim))
        return self._cache["direct"]

    @property
    def ppmi(self) -> torch.Tensor:
        return self._ppmi().clone()

    def _ppmi(self) -> torch.Tensor:
        if "ppmi" not in self._cache:
            counts = self._feature_counts.float()
            denominator = (counts[:, None] * counts[None]).clamp_min(1)
            pmi = ((self.count * self._cooccurrences / denominator).clamp_min(1e-12)).log()
            value = pmi.clamp_min(0)
            value.fill_diagonal_(0)
            self._cache["ppmi"] = value
        return self._cache["ppmi"]

    @property
    def company(self) -> torch.Tensor:
        return self._company().clone()

    def _company(self) -> torch.Tensor:
        if "company" not in self._cache:
            direct = self._direct()
            ppmi = self._ppmi()
            indirect = torch.empty_like(direct)
            for start in range(0, self.feature_count, 64):
                indirect[start : start + 64] = ppmi[start : start + 64].to(torch.complex64) @ direct
            indirect = _normalize(indirect, math.sqrt(self.dim))
            self._cache["company"] = _normalize(0.5 * direct + 0.5 * indirect, math.sqrt(self.dim))
        return self._cache["company"]

    def query(
        self,
        feature_ids: torch.Tensor,
        *,
        mode: str = "direct",
        context_incidence: torch.Tensor | None = None,
        batch_size: int = 8,
    ) -> CooccurrenceQuery:
        """Return semantic bundles and explicit per-constituent coverage.

        Input is int64[B,L]; -1 and indices outside the acquired vocabulary are
        uncovered and contribute zero. Unknown features never silently substitute
        another form. Bounded query batches avoid a [B,L,N,D] temporary. The
        context diagnostic 1/sum(weights**2) is the effective occurrence count;
        compare it with observation_counts to see whether context selected any
        experience. These queries remain bags. An optional independent
        context-incidence matrix supplies contextual evidence aligned by
        observation and vocabulary position. It does not alter stored
        target-feature incidence, content or learned co-occurrences.
        """
        if (
            not isinstance(feature_ids, torch.Tensor)
            or feature_ids.dtype != torch.int64
            or feature_ids.ndim != 2
            or min(feature_ids.shape) < 1
            or (feature_ids < -1).any()
            or mode not in MODES
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("query requires int64[B,L], a supported mode and valid batching")
        if context_incidence is not None and (
            mode != "context"
            or not isinstance(context_incidence, torch.Tensor)
            or context_incidence.shape != self._incidence.shape
            or context_incidence.dtype != torch.bool
        ):
            raise ValueError("context evidence requires bool[N,V] in contextual mode")
        feature_ids = feature_ids.to(self.device)
        known = (feature_ids >= 0) & (feature_ids < self.feature_count)
        safe = feature_ids.clamp(0, self.feature_count - 1)
        counts = self._feature_counts[safe] * known
        covered = counts > 0
        effective = counts.float()
        maximum = torch.where(covered, 1 / counts.clamp_min(1), 0.0)
        vectors = torch.zeros(
            (len(feature_ids), self.dim), dtype=torch.complex64, device=self.device
        )
        if not self.count:
            return CooccurrenceQuery(vectors, covered, counts, effective, maximum)
        if mode in ("direct", "company"):
            bank = self._direct() if mode == "direct" else self._company()
            for start in range(0, len(feature_ids), batch_size):
                stop = start + batch_size
                values = bank[safe[start:stop]] * covered[start:stop, :, None]
                vectors[start:stop] = _normalize(values.sum(1), math.sqrt(self.dim))
            return CooccurrenceQuery(vectors, covered, counts, effective, maximum)
        context_incidence = (
            self._incidence if context_incidence is None else context_incidence.to(self.device)
        ).float()
        context_lengths = context_incidence.sum(1)
        for start in range(0, len(feature_ids), batch_size):
            stop = start + batch_size
            ids, active = safe[start:stop], covered[start:stop]
            rows = self._ppmi()[ids] * active[..., None]
            contexts = rows.sum(1, keepdim=True) - rows
            contexts.scatter_(-1, ids[..., None], 0)
            contexts = _normalize(contexts)
            scores = contexts @ context_incidence.T
            removed = context_incidence[:, ids].permute(1, 2, 0)
            lengths = (context_lengths[None, None] - removed).clamp_min(1).sqrt()
            scores = (scores / lengths).clamp(0, 1)
            occurrences = self._incidence[:, ids].permute(1, 2, 0) & active[..., None]
            # Every unseen constituent has no occurrence. Masking after softmax
            # prevents the all-masked case from yielding NaN or a false mean.
            logits = (scores / CONTEXT_TEMPERATURE).masked_fill(~occurrences, -1e9)
            weights = logits.softmax(-1) * occurrences
            flattened = weights.flatten(0, 1).to(torch.complex64)
            means = (flattened @ self._contents).reshape(*ids.shape, self.dim)
            centered = (means - self.global_mean) * active[..., None]
            constituents = _normalize(centered, math.sqrt(self.dim))
            vectors[start:stop] = _normalize(constituents.sum(1), math.sqrt(self.dim))
            effective[start:stop] = torch.where(
                active, 1 / weights.square().sum(-1).clamp_min(1e-12), 0.0
            )
            maximum[start:stop] = weights.amax(-1)
        return CooccurrenceQuery(vectors, covered, counts, effective, maximum)


class CooccurrenceLearner:
    """Admit content and indexed features to common Memory and learn from them.

    The caller declares the coordinate namespace. Source keys and update
    ranges are acquisition receipts; Memory retains the encoded evidence.
    """

    def __init__(
        self,
        namespace: str,
        *,
        feature_count: int,
        feature_namespace: str | None = None,
        dim: int = Givens.dim,
        device: torch.device | str = "cpu",
        memory: Memory | None = None,
    ):
        if not valid_digest(namespace):
            raise ValueError("namespace must be the content producer SHA-256")
        feature_namespace = namespace if feature_namespace is None else feature_namespace
        if not valid_digest(feature_namespace):
            raise ValueError("feature_namespace must be a SHA-256")
        if type(dim) is not int or dim < 64:
            raise ValueError("dimension must be an integer at least 64")
        if type(feature_count) is not int or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        if memory is not None and memory.dim != dim:
            raise ValueError("memory and content require the same width")
        self._namespace = namespace
        self._feature_namespace = feature_namespace
        self.dim, self.feature_count = dim, feature_count
        self.device = torch.device(device)
        self._memory = memory if memory is not None else Memory(dim=dim)
        self._lock = RLock()
        self._episode_keys: tuple[str, ...] = ()
        self._history: list[dict] = []
        self._occurrences: tuple[int, ...] = ()
        self._digests: tuple[str, ...] = ()
        self._content_space = f"cliste.cooccurrence.content-v1:{namespace}:{feature_namespace}"
        self._feature_space = f"cliste.cooccurrence.feature-v1:{feature_namespace}"
        generator = torch.Generator().manual_seed(int(feature_namespace[:16], 16))
        frequencies = torch.rand((1, dim), generator=generator, dtype=torch.float64) * math.tau
        codes = coordinate_key(
            torch.arange(1, feature_count + 1, dtype=torch.float64)[:, None], frequencies
        )
        self._features = tuple(
            VectorMember(code, self._feature_space, (feature_namespace,)) for code in codes
        )
        self._feature_indices = {content_digest(code): index for index, code in enumerate(codes)}
        if len(self._feature_indices) != feature_count:
            raise ValueError("feature identities must be distinct")

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def feature_namespace(self) -> str:
        return self._feature_namespace

    @property
    def memory(self) -> Memory:
        return self._memory

    @property
    def episode_keys(self) -> tuple[str, ...]:
        return self._episode_keys

    @property
    def history(self) -> list[dict]:
        return [dict(item) for item in self._history]

    @property
    def count(self) -> int:
        return len(self.episode_keys)

    def _check_rows(self, view: MemoryView) -> None:
        rows = []
        for row in range(len(view)):
            first = view.occurrence_member_metadata(row, stop=1)
            if first and first[0] is not None and first[0].representation == self._content_space:
                rows.append(row)
        if tuple(rows) != self._occurrences:
            raise ValueError("co-occurrence receipts disagree with the retained history")

    def append(
        self,
        episode_keys: Sequence[str],
        contents: torch.Tensor,
        incidence: torch.Tensor,
        *,
        update_label: str = "",
        ticks: int | Sequence[int] = 1,
    ) -> None:
        """Record one occurrence for each supplied content and feature set."""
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
            not isinstance(contents, torch.Tensor)
            or contents.dtype != torch.complex64
            or contents.shape != (count, self.dim)
            or not torch.isfinite(contents).all()
            or not isinstance(incidence, torch.Tensor)
            or incidence.dtype != torch.bool
            or incidence.shape != (count, self.feature_count)
            or not isinstance(update_label, str)
        ):
            raise ValueError("append requires finite complex64[N,D] and boolean[N,F] evidence")
        with self._lock:
            if set(episode_keys).intersection(self.episode_keys):
                raise ValueError("episode keys must be new unique nonempty identifiers")
            view = self.memory.read_view()
            self._check_rows(view)
            start = len(view)
            records, projections, digests = [], [], []
            for key, value, row in zip(
                episode_keys, contents.detach().cpu(), incidence.detach().cpu(), strict=True
            ):
                content = VectorMember(value.clone(), self._content_space, (self.namespace,))
                features = [self._features[index] for index in row.nonzero().flatten().tolist()]
                records.append([content, *features])
                projections.append(content)
                digests.append(content_digest((key, tuple(member.value for member in records[-1]))))
            keys = self.episode_keys + tuple(episode_keys)
            occurrences = self._occurrences + tuple(range(start, start + count))
            receipts = self._digests + tuple(digests)
            history = [*self._history, dict(start=self.count, stop=len(keys), label=update_label)]
            self.memory.observe_many(
                records, ticks=ticks, projections=projections, expected_start=start
            )
            self._episode_keys, self._occurrences = keys, occurrences
            self._history, self._digests = history, receipts

    def read_view(self) -> CooccurrenceView:
        """Decode actual eligible members from one committed Memory view."""
        with self._lock:
            return self._read_view(self.memory.read_view())

    def _read_view(self, view: MemoryView) -> CooccurrenceView:
        self._check_rows(view)
        contents = torch.empty((self.count, self.dim), dtype=torch.complex64, device=self.device)
        incidence = torch.zeros(
            (self.count, self.feature_count), dtype=torch.bool, device=self.device
        )
        for index, row in enumerate(self._occurrences):
            content, *features = view.members(view.whole_at(row))
            if (
                not isinstance(content, VectorMember)
                or content.producer != (self.namespace,)
                or not isinstance(content.value, torch.Tensor)
                or content.dtype != torch.complex64
                or content.width != self.dim
                or not byte_equal(content.value, view.projection_at(row))
            ):
                raise ValueError("invalid retained co-occurrence content")
            contents[index].copy_(content.value)
            values = [content.value]
            previous = -1
            for feature in features:
                if (
                    not isinstance(feature, VectorMember)
                    or feature.representation != self._feature_space
                    or feature.producer != (self.feature_namespace,)
                    or not isinstance(feature.value, torch.Tensor)
                ):
                    raise ValueError("invalid retained co-occurrence feature")
                member_index = self._feature_indices.get(content_digest(feature.value), -1)
                if member_index <= previous or not byte_equal(
                    feature.value, self._features[member_index].decoded()
                ):
                    raise ValueError("invalid retained feature identity or ordering")
                incidence[index, member_index] = True
                values.append(feature.value)
                previous = member_index
            if content_digest((self.episode_keys[index], tuple(values))) != self._digests[index]:
                raise ValueError("co-occurrence receipt differs from its encoded evidence")
        return CooccurrenceView(contents, incidence, self._history)

    def query(
        self,
        feature_ids: torch.Tensor,
        *,
        mode: str = "direct",
        context_incidence: torch.Tensor | None = None,
        batch_size: int = 8,
    ) -> CooccurrenceQuery:
        return self.read_view().query(
            feature_ids, mode=mode, context_incidence=context_incidence, batch_size=batch_size
        )

    def save(self, path: Path | str) -> str:
        """Persist the actual Memory once, with source and update receipts."""
        with self._lock:
            view = self.memory.read_view()
            self._read_view(view)
            memory = self.memory.state()
            if not view.is_current(self.memory):
                raise ValueError("retained history changed during co-occurrence capture")
            state = dict(
                format=FORMAT,
                namespace=self.namespace,
                feature_namespace=self.feature_namespace,
                dim=self.dim,
                feature_count=self.feature_count,
                episode_keys=list(self.episode_keys),
                occurrences=list(self._occurrences),
                digests=list(self._digests),
                history=self.history,
                memory=memory,
            )
        return atomic_save(path, state)

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        expected_namespace: str,
        expected_sha256: str | None = None,
        device: torch.device | str = "cpu",
    ) -> CooccurrenceLearner:
        with Path(path).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256:
                raise ValueError("co-occurrence checksum mismatch")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        required = {
            "format",
            "namespace",
            "feature_namespace",
            "dim",
            "feature_count",
            "episode_keys",
            "occurrences",
            "digests",
            "history",
            "memory",
        }
        if (
            not isinstance(saved, dict)
            or saved.keys() != required
            or saved["format"] != FORMAT
            or saved["namespace"] != expected_namespace
        ):
            raise ValueError("unsupported co-occurrence checkpoint or incompatible model namespace")
        learner = cls(
            saved["namespace"],
            feature_namespace=saved["feature_namespace"],
            dim=saved["dim"],
            feature_count=saved["feature_count"],
            device=device,
            memory=Memory.from_state(saved["memory"]),
        )
        keys, rows, history = saved["episode_keys"], saved["occurrences"], saved["history"]
        digests = saved["digests"]
        if (
            not isinstance(keys, list)
            or not all(isinstance(key, str) and key for key in keys)
            or len(set(keys)) != len(keys)
            or not isinstance(rows, list)
            or len(rows) != len(keys)
            or any(type(row) is not int or not 0 <= row < len(learner.memory) for row in rows)
            or rows != sorted(set(rows))
            or not isinstance(digests, list)
            or len(digests) != len(keys)
            or any(not valid_digest(digest) for digest in digests)
            or not isinstance(history, list)
        ):
            raise ValueError("invalid co-occurrence receipts")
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
                raise ValueError("invalid co-occurrence update history")
            end = item["stop"]
        if end != len(keys):
            raise ValueError("update history does not cover retained evidence")
        learner._episode_keys = tuple(keys)
        learner._occurrences = tuple(rows)
        learner._history = history
        learner._digests = tuple(digests)
        learner.read_view()
        return learner
