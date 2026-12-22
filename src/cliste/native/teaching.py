"""Revisable exemplar associations in native visual VSA space.

Teaching changes content-derived retrieval scores, never an episode-ID lookup.
Whole-image cue pooling is an explicit approximation, not semantic recognition.
Candidate-centered scoring removes a shared component of the current remembered
image cues. The sensory codec and ordinary association path remain unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from cliste.codecs.features import DensePercept
from cliste.codecs.representation import (
    decode_dimensions,
    region_count,
    region_origins,
    valid_digest,
)

KIND = "cliste-native-teaching-memory"
DESCRIPTOR = "normalized-regional-bundle-v1"
BATCH_SIZE = 64
SCORE_SPACES = ("raw", "candidate_centered")


def _identity(value: object) -> tuple[str, str]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(valid_digest(item) for item in value)
    ):
        raise ValueError("teaching requires an exact codec identity pair")
    return value[0], value[1]


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError(f"{name} must be a nonempty string of at most 512 characters")
    return value


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return number


def _percept(
    percept: DensePercept, *, dim: int | None = None, identity: tuple[str, str] | None = None
) -> tuple[int, int]:
    if not isinstance(percept, DensePercept):
        raise ValueError("teaching requires a native DensePercept")
    producer = _identity((percept.state_sha256, percept.checkpoint_sha256))
    raw = percept.raw
    if (
        not isinstance(raw, torch.Tensor)
        or raw.layout != torch.strided
        or raw.dtype != torch.complex64
        or raw.ndim != 2
        or raw.shape[0] < 1
        or raw.shape[1] < 64
        or not torch.isfinite(raw).all()
        or (dim is not None and raw.shape[1] != dim)
    ):
        raise ValueError("teaching requires finite complex64[regions,D] native vectors")
    if identity is not None and producer != identity:
        raise ValueError("teaching codec identity mismatch")
    if (
        not isinstance(percept.dimensions, torch.Tensor)
        or percept.dimensions.shape != (2, raw.shape[1])
        or percept.dimensions.dtype != torch.complex128
        or not torch.isfinite(percept.dimensions).all()
        or not isinstance(percept.overview, torch.Tensor)
        or percept.overview.shape != (raw.shape[1],)
        or percept.overview.dtype != torch.complex128
        or not torch.isfinite(percept.overview).all()
    ):
        raise ValueError("invalid teaching percept geometry or overview")
    geometry = decode_dimensions(percept.dimensions)
    if region_count(*geometry) != len(raw):
        raise ValueError("teaching percept region count differs from its geometry")
    return geometry


def _normalized(values: torch.Tensor) -> torch.Tensor:
    """Double accumulation avoids float32 norm overflow on otherwise finite input."""
    values = values.detach().to(device="cpu", dtype=torch.complex128)
    norms = values.norm(dim=-1, keepdim=True)
    return values / norms.clamp_min(torch.finfo(torch.float64).tiny)


@torch.no_grad()
def cue(percept: DensePercept) -> torch.Tensor:
    """Owned CPU complex64[D] cue using every region; cancellation yields zero."""
    _percept(percept)
    total = torch.zeros(percept.raw.shape[1], dtype=torch.complex128)
    # Native inputs are already matrices; bounded reductions avoid an extra full
    # double-precision copy for large images. Region order is deterministic.
    for start in range(0, len(percept.raw), BATCH_SIZE):
        total += _normalized(percept.raw[start : start + BATCH_SIZE]).sum(dim=0)
    return _normalized(total).to(torch.complex64)


def _cue_state(value: object, dim: int) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.device.type != "cpu"
        or value.dtype != torch.complex64
        or value.shape != (dim,)
        or not torch.isfinite(value).all()
        or not math.isclose(float(value.to(torch.complex128).norm()), 1.0, abs_tol=2e-6)
    ):
        raise ValueError("saved teaching cues must be finite normalized CPU complex64[D]")
    return value.detach().clone()


def _metadata(lesson: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in lesson.items() if key not in ("source", "target")}


def _score_cues(values: torch.Tensor, center: torch.Tensor | None) -> torch.Tensor:
    values = values.to(torch.complex128)
    if center is None:
        return values  # Preserve the exact legacy normalized-cue arithmetic.
    present = (values != 0).any(dim=-1, keepdim=True)
    # A missing cue must not become the negative common component. An exact
    # residual cancellation also remains zero under _normalized().
    return torch.where(present, _normalized(values - center), torch.zeros_like(values))


def _candidate_cues(candidates: list[DensePercept]):
    for start in range(0, len(candidates), BATCH_SIZE):
        yield start, torch.stack([cue(p) for p in candidates[start : start + BATCH_SIZE]])


class TeachingMemory:
    """Directed, revocable examples; refs record provenance and never affect scores."""

    def __init__(self, dim, identity, *, exponent=4, gain=1.0, score_space="candidate_centered"):
        if type(dim) is not int or dim < 64:
            raise ValueError("teaching dimension must be an integer >= 64")
        if type(exponent) is not int or exponent < 1:
            raise ValueError("teaching activation exponent must be a positive integer")
        if not isinstance(score_space, str) or score_space not in SCORE_SPACES:
            raise ValueError("teaching score_space must be raw or candidate_centered")
        self.dim = dim
        self.identity = _identity(identity)
        self.exponent = exponent
        self.gain = _number(gain, "teaching gain")
        self.score_space = score_space
        self._lessons: list[dict[str, Any]] = []

    def teach(
        self,
        source: DensePercept,
        target: DensePercept,
        *,
        lesson_id: str,
        source_ref: str,
        target_ref: str,
        strength: float = 1.0,
    ) -> dict[str, Any]:
        lesson_id = _label(lesson_id, "lesson_id")
        source_ref, target_ref = _label(source_ref, "source_ref"), _label(target_ref, "target_ref")
        strength = _number(strength, "teaching strength", positive=True)
        if any(lesson["lesson_id"] == lesson_id for lesson in self._lessons):
            raise ValueError("teaching lesson_id already exists")
        for percept in (source, target):
            _percept(percept, dim=self.dim, identity=self.identity)
        x, y = cue(source), cue(target)
        if not bool(x.any()) or not bool(y.any()):
            raise ValueError("cannot teach a no-signal or canceled whole-image cue")
        lesson = dict(
            lesson_id=lesson_id,
            source_ref=source_ref,
            target_ref=target_ref,
            strength=strength,
            active=True,
            source=x,
            target=y,
        )
        self._lessons.append(lesson)
        return _metadata(lesson)

    def revoke(self, lesson_id: str) -> dict[str, Any]:
        _label(lesson_id, "lesson_id")
        for lesson in self._lessons:
            if lesson["lesson_id"] == lesson_id:
                lesson["active"] = False
                return _metadata(lesson)
        raise ValueError("unknown teaching lesson_id")

    def describe(self) -> dict[str, Any]:
        return dict(
            schema=1 if self.score_space == "raw" else 2,
            kind=KIND,
            descriptor=DESCRIPTOR,
            dim=self.dim,
            identity=list(self.identity),
            exponent=self.exponent,
            gain=self.gain,
            score_space=self.score_space,
            lesson_count=len(self._lessons),
            active_lesson_count=sum(lesson["active"] for lesson in self._lessons),
            vector_bytes=16 * self.dim * len(self._lessons),
            lessons=[_metadata(lesson) for lesson in self._lessons],
        )

    def state(self) -> dict[str, Any]:
        result = dict(
            schema=1 if self.score_space == "raw" else 2,
            kind=KIND,
            descriptor=DESCRIPTOR,
            dim=self.dim,
            identity=list(self.identity),
            exponent=self.exponent,
            gain=self.gain,
            lessons=[
                dict(
                    **_metadata(lesson),
                    source=lesson["source"].clone(),
                    target=lesson["target"].clone(),
                )
                for lesson in self._lessons
            ],
        )
        if self.score_space != "raw":
            result["score_space"] = self.score_space
        return result

    @classmethod
    def from_state(cls, state, *, dim, identity):
        if (
            not isinstance(state, dict)
            or set(state)
            != {"schema", "kind", "descriptor", "dim", "identity", "exponent", "gain", "lessons"}
            | ({"score_space"} if state.get("schema") == 2 else set())
            or type(state["schema"]) is not int
            or state["schema"] not in (1, 2)
            or (state["schema"] == 2 and state["score_space"] != "candidate_centered")
            or state["kind"] != KIND
            or state["descriptor"] != DESCRIPTOR
            or type(state["dim"]) is not int
            or state["dim"] != dim
            or _identity(state["identity"]) != _identity(identity)
            or not isinstance(state["lessons"], list)
        ):
            raise ValueError("unsupported teaching state or codec identity")
        memory = cls(
            dim,
            identity,
            exponent=state["exponent"],
            gain=state["gain"],
            score_space=state.get("score_space", "raw"),
        )
        identifiers = set()
        for lesson in state["lessons"]:
            if (
                not isinstance(lesson, dict)
                or set(lesson)
                != {
                    "lesson_id",
                    "source_ref",
                    "target_ref",
                    "strength",
                    "active",
                    "source",
                    "target",
                }
                or type(lesson["active"]) is not bool
            ):
                raise ValueError("invalid saved teaching lesson")
            restored = dict(lesson)
            for name in ("lesson_id", "source_ref", "target_ref"):
                restored[name] = _label(lesson[name], name)
            if restored["lesson_id"] in identifiers:
                raise ValueError("duplicate saved teaching lesson_id")
            identifiers.add(restored["lesson_id"])
            restored["strength"] = _number(lesson["strength"], "teaching strength", positive=True)
            restored["source"] = _cue_state(lesson["source"], dim)
            restored["target"] = _cue_state(lesson["target"], dim)
            memory._lessons.append(restored)
        return memory

    @torch.no_grad()
    def score(
        self, query: DensePercept, candidates: list[DensePercept], baseline: torch.Tensor
    ) -> dict[str, Any]:
        _percept(query, dim=self.dim, identity=self.identity)
        if (
            not isinstance(candidates, list)
            or not isinstance(baseline, torch.Tensor)
            or baseline.layout != torch.strided
            or baseline.dtype not in (torch.float32, torch.float64)
            or baseline.shape != (len(candidates),)
            or not torch.isfinite(baseline).all()
        ):
            raise ValueError("teaching scores require finite floating baseline[candidates]")
        for candidate in candidates:
            _percept(candidate, dim=self.dim, identity=self.identity)
        center = None
        if self.score_space == "candidate_centered" and len(candidates) >= 2:
            center = torch.zeros(self.dim, dtype=torch.complex128)
            # Two bounded passes retain only one chunk of candidate cues rather
            # than another full [memories,D] matrix. The center is derived from
            # candidate content, never refs, labels, query or teaching targets.
            for _, values in _candidate_cues(candidates):
                center += values.to(torch.complex128).sum(dim=0)
            center /= len(candidates)
        q = _score_cues(cue(query), center)
        bundle = torch.zeros(self.dim, dtype=torch.complex128)
        active = [lesson for lesson in self._lessons if lesson["active"]]
        activated = []
        total = 0.0
        for start in range(0, len(active), BATCH_SIZE):
            block = active[start : start + BATCH_SIZE]
            sources = _score_cues(torch.stack([lesson["source"] for lesson in block]), center)
            targets = _score_cues(torch.stack([lesson["target"] for lesson in block]), center)
            similarities = (sources.conj() @ q).real.clamp(-1, 1)
            activations = similarities.clamp_min(0).pow(self.exponent)
            strengths = torch.tensor([lesson["strength"] for lesson in block], dtype=torch.float64)
            weights = activations * strengths
            bundle += weights.to(torch.complex128) @ targets
            total += float(weights.sum())
            for lesson, similarity, activation, weight in zip(
                block, similarities.tolist(), activations.tolist(), weights.tolist(), strict=True
            ):
                if weight > 0:
                    activated.append(
                        dict(
                            **_metadata(lesson),
                            similarity=similarity,
                            activation=activation,
                            weighted_activation=weight,
                        )
                    )
        if not math.isfinite(total) or not torch.isfinite(bundle).all():
            raise ValueError("teaching strengths overflowed the association bundle")
        bundle /= max(1.0, total)
        contributions = torch.zeros(len(candidates), dtype=torch.float64)
        for start, values in _candidate_cues(candidates):
            contributions[start : start + len(values)] = (
                _score_cues(values, center).conj() @ bundle
            ).real
        base = baseline.detach().to(device="cpu", dtype=torch.float64)
        scores = base + self.gain * contributions
        if not torch.isfinite(scores).all():
            raise ValueError("teaching gain overflowed the combined score")
        return dict(
            baseline_scores=base.tolist(),
            teaching_contributions=contributions.tolist(),
            scores=scores.tolist(),
            ranking=torch.argsort(scores, descending=True, stable=True).tolist(),
            baseline_ranking=torch.argsort(base, descending=True, stable=True).tolist(),
            activated_lessons=activated,
            total_active_strength=total,
            exponent=self.exponent,
            gain=self.gain,
            descriptor=DESCRIPTOR,
            score_space=self.score_space,
            centering_applied=center is not None,
            candidate_count=len(candidates),
        )


def _real_cosines(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Bounded real Hermitian cosine; zero rows never manufacture a match."""
    a, b = _normalized(left), _normalized(right)
    result = (a @ b.conj().T).real.clamp(-1, 1)
    result.masked_fill_((a == 0).all(dim=1)[:, None], -float("inf"))
    result.masked_fill_((b == 0).all(dim=1)[None], -float("inf"))
    return result


@torch.no_grad()
def compare_percepts(left: DensePercept, right: DensePercept, limit=6) -> dict[str, Any]:
    """Whole-coverage regional correspondences, not semantic explanations."""
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("comparison limit must be an integer between 1 and 64")
    left_geometry = _percept(left)
    right_geometry = _percept(
        right, dim=left.raw.shape[1], identity=(left.state_sha256, left.checkpoint_sha256)
    )
    left_best = torch.full((len(left.raw),), -float("inf"), dtype=torch.float64)
    right_best = torch.full((len(right.raw),), -float("inf"), dtype=torch.float64)
    left_indices = torch.full((len(left.raw),), -1, dtype=torch.int64)
    right_indices = torch.full((len(right.raw),), -1, dtype=torch.int64)
    for lstart in range(0, len(left.raw), BATCH_SIZE):
        for rstart in range(0, len(right.raw), BATCH_SIZE):
            values = _real_cosines(
                left.raw[lstart : lstart + BATCH_SIZE], right.raw[rstart : rstart + BATCH_SIZE]
            )
            lvalues, lindices = values.max(dim=1)
            rvalues, rindices = values.max(dim=0)
            lslot = slice(lstart, lstart + len(lvalues))
            rslot = slice(rstart, rstart + len(rvalues))
            lbetter, rbetter = lvalues > left_best[lslot], rvalues > right_best[rslot]
            left_best[lslot] = torch.where(lbetter, lvalues, left_best[lslot])
            right_best[rslot] = torch.where(rbetter, rvalues, right_best[rslot])
            left_indices[lslot] = torch.where(lbetter, lindices + rstart, left_indices[lslot])
            right_indices[rslot] = torch.where(rbetter, rindices + lstart, right_indices[rslot])
    left_origins = region_origins(*left_geometry).tolist()
    right_origins = region_origins(*right_geometry).tolist()

    def records(scores, indices, reverse=False, descending=False):
        selected = torch.argsort(scores, descending=descending, stable=True)[:limit].tolist()
        result = []
        for index in selected:
            matched = int(indices[index])
            lindex, rindex = (matched, index) if reverse else (index, matched)
            result.append(
                dict(
                    left_region=lindex if lindex >= 0 else None,
                    right_region=rindex if rindex >= 0 else None,
                    left_origin=left_origins[lindex] if lindex >= 0 else None,
                    right_origin=right_origins[rindex] if rindex >= 0 else None,
                    score=float(scores[index]) if matched >= 0 else None,
                )
            )
        return result

    def mean(scores):
        finite = scores[torch.isfinite(scores)]
        return float(finite.mean()) if len(finite) else None

    return dict(
        status="compared" if (left_indices >= 0).any() else "no_signal",
        similarity="real cosine between native regional VSA sums",
        codec_identity=[left.state_sha256, left.checkpoint_sha256],
        left_geometry=list(left_geometry),
        right_geometry=list(right_geometry),
        left_region_count=len(left.raw),
        right_region_count=len(right.raw),
        left_mean_best=mean(left_best),
        right_mean_best=mean(right_best),
        strongest_matches=records(left_best, left_indices, descending=True),
        least_matched_left=records(left_best, left_indices),
        least_matched_right=records(right_best, right_indices, reverse=True),
        limit=limit,
    )
