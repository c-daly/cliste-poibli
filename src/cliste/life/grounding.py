"""Experimental, revisable grounding of perceived word forms in visual examples.

The supplied descriptor pools the fixed decoder lift's channel moments. A seeded
projection embeds those moments in VSA; it supplies no category meaning. Signed
examples fit a weighted VSA bundle by dual ridge regression. Neither inference
nor fitting accepts word labels, pixels, object IDs or evaluator answers.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.codecs.visual_operations import validate_percept
from cliste.codecs.representation import valid_digest
from cliste.core.history import MemoryView
from cliste.core.mind import Mind
from cliste.core.vector_storage import VectorMember
from cliste.life.lesson_evidence import LessonEvidence

KIND = "cliste-native-visual-grounding"
DESCRIPTOR = "decoder-channel-moments-v1"
CODEBOOK = "ascii-character-position-eos-17017-v1"
PROJECTION_SEED = 18018
BATCH_SIZE = 64
WORD_FORM = "cliste.grounding.word-form.v1"
POSITIVE = "cliste.grounding.positive-example.v1"
NEGATIVE = "cliste.grounding.negative-example.v1"


def _identity(value: Any) -> tuple[str, str]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(valid_digest(part) for part in value)
    ):
        raise ValueError("grounding requires two codec identity hashes")
    return value[0], value[1]


def _label(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError(f"{name} must be a nonempty string of at most 512 characters")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vectors(value: Any, dim: int, *, rows: bool, nonzero: bool = True) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.dtype != torch.complex64
        or value.ndim != (2 if rows else 1)
        or value.shape[-1] != dim
        or (rows and len(value) == 0)
        or not torch.isfinite(value).all()
    ):
        raise ValueError("grounding requires finite complex64 vectors of the declared dimension")
    result = value.detach().to(device="cpu", dtype=torch.complex128)
    norm = result.norm(dim=-1, keepdim=True)
    if nonzero and (norm == 0).any():
        raise ValueError("grounding cannot use a no-signal vector")
    return (result / norm.clamp_min(torch.finfo(torch.float64).tiny)).to(torch.complex64)


class RegionDescriptor:
    """Own one reproducible projection; consume saved regional VSA, never pixels.

    Pooling discards within-region layout. This is a candidate texture descriptor,
    not a semantic encoder or a demonstration of object recognition.
    """

    name = DESCRIPTOR

    def __init__(self, codec: FeatureCodec, *, seed: int = PROJECTION_SEED):
        codec.ready()
        if type(seed) is not int or seed < 0:
            raise ValueError("descriptor seed must be a nonnegative integer")
        self.codec = codec
        self.dim, self.identity = codec.dim, _identity(codec.identity)
        self.seed = seed
        if seed != PROJECTION_SEED:
            self.name = f"{DESCRIPTOR}:seed={seed}"
        generator = torch.Generator(device="cpu").manual_seed(seed)
        angles = torch.rand((512, self.dim), generator=generator) * (2 * math.pi)
        self.projection = torch.polar(torch.ones_like(angles), angles).to(codec.device)

    @torch.no_grad()
    def encode(self, percept: DensePercept) -> torch.Tensor:
        self.codec.ready()
        validate_percept(percept)
        if (
            self.codec.identity != self.identity
            or (
                percept.state_sha256,
                percept.checkpoint_sha256,
            )
            != self.identity
        ):
            raise ValueError("grounding descriptor codec identity mismatch")
        if percept.raw.shape[1] != self.dim or self.codec.dim != self.dim:
            raise ValueError("grounding descriptor dimension mismatch")
        outputs = []
        # Decoder lift has an explicit small microbatch to bound native memory.
        for start in range(0, len(percept.raw), self.codec.model.max_batch):
            raw = percept.raw[start : start + self.codec.model.max_batch].to(self.codec.device)
            with torch.autocast(device_type=self.codec.device.type, enabled=False):
                hidden = self.codec.model._net.hidden(raw, self.codec.model.scale)
                if hidden.shape != (len(raw), 256, 8, 8) or not torch.isfinite(hidden).all():
                    raise ValueError("grounding requires finite decoder lift [B,256,8,8]")
                moments = torch.cat(
                    (hidden.mean(dim=(-2, -1)), hidden.std(dim=(-2, -1), correction=0)), dim=1
                )
                projected = moments.to(torch.complex64) @ self.projection
                # Double accumulation only on the small projected regional batch.
                outputs.append(_vectors(projected, self.dim, rows=True, nonzero=False))
        return torch.cat(outputs)


class GroundingMemory:
    """Open enrollment of vector word forms and independently revisable concepts.

    The learner's common Memory owns word forms and signed visual examples.
    Provenance strings are display-only and cannot affect fitting, lexical
    resolution or region scores. One-sided examples remain explicitly
    unqualified until a contrast is taught.
    """

    def __init__(
        self,
        mind: Mind,
        identity,
        *,
        ridge: float = 0.1,
        lexical_threshold: float = 0.65,
        descriptor: str = DESCRIPTOR,
        codebook: str = CODEBOOK,
    ):
        if not isinstance(mind, Mind):
            raise ValueError("grounding requires a Mind")
        dim = mind.memory.dim
        if type(dim) is not int or dim < 64:
            raise ValueError("grounding dimension must be an integer at least 64")
        self.mind = mind
        self.history = mind.memory
        self.evidence = LessonEvidence(mind)
        self.dim, self.identity = dim, _identity(identity)
        self.ridge = _number(ridge, "ridge")
        self.lexical_threshold = _number(lexical_threshold, "lexical_threshold")
        if self.ridge <= 0 or not 0 < self.lexical_threshold <= 1:
            raise ValueError("ridge must be positive and lexical_threshold within (0,1]")
        self.descriptor = _label(descriptor, "descriptor")
        self.codebook = _label(codebook, "codebook")
        self._concepts: list[dict[str, Any]] = []
        self._lessons: list[dict[str, Any]] = []
        self._fits: dict[str, dict[str, Any]] = {}

    @property
    def _producer(self) -> tuple[str, ...]:
        return (KIND, *self.identity, self.descriptor, self.codebook)

    def _view(self) -> MemoryView:
        if self.mind.memory is not self.history:
            raise ValueError("grounding reader belongs to a different learner history")
        return self.history.read_view()

    def _lesson(self, lesson_id: str) -> dict[str, Any]:
        _label(lesson_id, "lesson_id")
        for lesson in self._lessons:
            if lesson["lesson_id"] == lesson_id:
                return lesson
        raise ValueError("unknown grounding lesson_id")

    def _read_lesson(
        self, lesson: dict[str, Any], view: MemoryView
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        members = self.evidence.read(lesson["evidence"], view=view)
        if len(members) < 2:
            raise ValueError("saved grounding requires a word form and signed examples")
        values = []
        signs = []
        for index, member in enumerate(members):
            if (
                not isinstance(member, VectorMember)
                or member.producer != self._producer
                or not isinstance(member.value, torch.Tensor)
                or member.value.device.type != "cpu"
                or member.value.dtype != torch.complex64
                or member.value.shape != (self.dim,)
                or not torch.isfinite(member.value).all()
            ):
                raise ValueError("invalid saved grounding evidence vector or producer")
            if index == 0:
                if member.representation != WORD_FORM:
                    raise ValueError("invalid saved grounding word form")
            else:
                if member.representation not in (POSITIVE, NEGATIVE):
                    raise ValueError("invalid saved grounding signs")
                signs.append(1 if member.representation == POSITIVE else -1)
            values.append(member.value)
        vectors = torch.stack(values)
        if not torch.allclose(
            vectors.to(torch.complex128).norm(dim=1),
            torch.ones(len(values), dtype=torch.float64),
            atol=2e-6,
            rtol=0,
        ):
            raise ValueError("saved grounding evidence must be normalized CPU vectors")
        if len(lesson["source_refs"]) != len(signs):
            raise ValueError("invalid saved grounding provenance")
        return vectors[0], vectors[1:], torch.tensor(signs, dtype=torch.float64)

    def lesson_evidence(self, lesson_id: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the exact word form, normalized examples and signs of a retained lesson."""
        with self.mind._writer_lock:
            return self._read_lesson(self._lesson(lesson_id), self._view())

    def _concept_keys(self, view: MemoryView) -> list[torch.Tensor]:
        lessons = {item["lesson_id"]: item for item in self._lessons}
        return [
            self._read_lesson(lessons[item["first_lesson"]], view)[0] for item in self._concepts
        ]

    @torch.no_grad()
    def teach(self, word_form, visual_vectors, signs, *, lesson_id, source_refs=None) -> dict:
        lesson_id = _label(lesson_id, "lesson_id")
        key = _vectors(word_form, self.dim, rows=False)
        vectors = _vectors(visual_vectors, self.dim, rows=True)
        if (
            not isinstance(signs, torch.Tensor)
            or signs.dtype not in (torch.float32, torch.float64, torch.int64, torch.int32)
            or signs.shape != (len(vectors),)
            or not ((signs == 1) | (signs == -1)).all()
        ):
            raise ValueError("grounding signs must be a vector containing only +1 and -1")
        if source_refs is None:
            source_refs = [f"{lesson_id}:{index}" for index in range(len(vectors))]
        if not isinstance(source_refs, (list, tuple)) or len(source_refs) != len(vectors):
            raise ValueError("grounding source_refs must match the visual examples")
        refs = [_label(ref, "source_ref") for ref in source_refs]
        return self._admit_normalized(key, vectors, signs, lesson_id=lesson_id, refs=refs)

    def _admit_normalized(
        self,
        key: torch.Tensor,
        vectors: torch.Tensor,
        signs: torch.Tensor,
        *,
        lesson_id: str,
        refs: list[str],
        expected_concept: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.mind._writer_lock:
            if any(lesson["lesson_id"] == lesson_id for lesson in self._lessons):
                raise ValueError("grounding lesson_id already exists")
            view = self._view()
            concept = next(
                (
                    item
                    for item, word in zip(self._concepts, self._concept_keys(view), strict=True)
                    if torch.equal(word, key)
                ),
                None,
            )
            new_concept = concept is None
            if new_concept:
                concept = dict(
                    concept_id=f"concept-{len(self._concepts) + 1:06d}",
                    first_lesson=lesson_id,
                )
            assert concept is not None
            if expected_concept is not None and concept != expected_concept:
                raise ValueError("grounding replay concept does not match its original enrollment")
            members = [VectorMember(key, WORD_FORM, self._producer)]
            members.extend(
                VectorMember(vector, POSITIVE if sign == 1 else NEGATIVE, self._producer)
                for vector, sign in zip(vectors, signs.tolist(), strict=True)
            )
            evidence = self.evidence.admit(members)
            identifier = concept["concept_id"]
            if new_concept:
                self._concepts.append(concept)
            self._lessons.append(
                dict(
                    lesson_id=lesson_id,
                    concept_id=identifier,
                    evidence=evidence,
                    source_refs=list(refs),
                    active=True,
                )
            )
            self._fits.pop(identifier, None)
            return dict(
                lesson_id=lesson_id, concept_id=identifier, examples=len(vectors), active=True
            )

    @torch.no_grad()
    def replay_lesson(self, source: GroundingMemory, lesson_id: str) -> dict[str, Any]:
        """Re-admit one retained lesson's exact normalized evidence in its event order."""
        if (
            not isinstance(source, GroundingMemory)
            or source.dim != self.dim
            or source._producer != self._producer
        ):
            raise ValueError("incompatible grounding lesson source")
        with source.mind._writer_lock:
            lesson = source._lesson(lesson_id)
            key, vectors, signs = source._read_lesson(lesson, source._view())
            refs = list(lesson["source_refs"])
            concept = next(
                dict(item)
                for item in source._concepts
                if item["concept_id"] == lesson["concept_id"]
            )
        return self._admit_normalized(
            key, vectors, signs, lesson_id=lesson_id, refs=refs, expected_concept=concept
        )

    def revoke(self, lesson_id: str) -> dict:
        with self.mind._writer_lock:
            lesson = self._lesson(lesson_id)
            self._read_lesson(lesson, self._view())
            lesson["active"] = False
            self._fits.pop(lesson["concept_id"], None)
            return dict(lesson_id=lesson_id, concept_id=lesson["concept_id"], active=False)

    def _fit(self, identifier: str, view: MemoryView) -> dict[str, Any]:
        if identifier in self._fits:
            return self._fits[identifier]
        lessons = [
            item for item in self._lessons if item["active"] and item["concept_id"] == identifier
        ]
        if not lessons:
            result: dict[str, Any] = dict(ready=False, examples=0)
        else:
            evidence = [self._read_lesson(item, view) for item in lessons]
            vectors = torch.cat([item[1] for item in evidence]).to(torch.complex128)
            signs = torch.cat([item[2] for item in evidence])
            provenance = [
                dict(lesson_id=item["lesson_id"], source_ref=ref, row=row)
                for item in lessons
                for row, ref in enumerate(item["source_refs"])
            ]
            ready = bool((signs == 1).any() and (signs == -1).any())
            result = dict(
                ready=ready, examples=len(signs), vectors=vectors, signs=signs, refs=provenance
            )
            if ready:
                center, target_mean = vectors.mean(0), signs.mean()
                centered = vectors - center
                kernel = (centered @ centered.conj().T).real
                kernel.diagonal().add_(self.ridge)
                coefficients = torch.linalg.solve(kernel, signs - target_mean)
                weight = coefficients.to(torch.complex128) @ centered
                bias = target_mean - (center @ weight.conj()).real
                result.update(weight=weight, bias=bias, coefficients=coefficients)
        self._fits[identifier] = result
        return result

    @staticmethod
    def _support(candidates: torch.Tensor, fit: dict, sign: int) -> list[dict | None]:
        if not fit["examples"]:
            return [None] * len(candidates)
        selected = torch.nonzero(fit["signs"] == sign, as_tuple=False).flatten()
        if not len(selected):
            return [None] * len(candidates)
        result: list[dict | None] = []
        for batch in candidates.split(BATCH_SIZE):
            similarities = (batch @ fit["vectors"][selected].conj().T).real
            scores, positions = similarities.max(dim=1)
            rows = selected[positions].tolist()
            # Only provenance JSON assembly is per example; scoring is batched.
            result.extend(
                dict(fit["refs"][row], similarity=score)
                for row, score in zip(rows, scores.tolist())
            )
        return result

    @torch.no_grad()
    def query(self, word_form, candidates) -> dict[str, Any]:
        with self.mind._writer_lock:
            return self._query(word_form, candidates, self._view())

    def _query(self, word_form, candidates, view: MemoryView) -> dict[str, Any]:
        key = _vectors(word_form, self.dim, rows=False, nonzero=False)
        visual = _vectors(candidates, self.dim, rows=True, nonzero=False).to(torch.complex128)
        no_signal = visual.eq(0).all(dim=1)
        result: dict[str, Any] = dict(
            status="empty",
            resolved=False,
            concept_id=None,
            lexical_similarity=None,
            lexical_matches=[],
            scores=[],
            positive_support=[],
            negative_support=[],
            no_signal_regions=no_signal.nonzero(as_tuple=False).flatten().tolist(),
        )
        if not key.any():
            result["status"] = "no_signal_word"
            return result
        if not self._concepts:
            return result
        keys = torch.stack(self._concept_keys(view)).to(torch.complex128)
        similarities = (keys @ key.to(torch.complex128).conj()).real
        order = torch.argsort(similarities, descending=True, stable=True)
        result["lexical_matches"] = [
            dict(
                concept_id=self._concepts[index]["concept_id"],
                similarity=float(similarities[index]),
            )
            for index in order.tolist()
        ]
        best = int(order[0])
        result["lexical_similarity"] = float(similarities[best])
        if result["lexical_similarity"] < self.lexical_threshold:
            result["status"] = "unknown_word"
            return result
        identifier = self._concepts[best]["concept_id"]
        fit = self._fit(identifier, view)
        result.update(
            status="resolved" if fit["ready"] else "needs_contrast",
            resolved=True,
            concept_id=identifier,
            examples=fit["examples"],
            positive_support=self._support(visual, fit, 1),
            negative_support=self._support(visual, fit, -1),
        )
        if fit["ready"]:
            scores = (visual @ fit["weight"].conj()).real + fit["bias"]
            result["scores"] = scores.masked_fill(no_signal, 0).tolist()
        for index in result["no_signal_regions"]:
            result["positive_support"][index] = None
            result["negative_support"][index] = None
        return result

    def describe(self) -> dict[str, Any]:
        return dict(
            schema=2,
            kind=KIND,
            dim=self.dim,
            identity=list(self.identity),
            descriptor=self.descriptor,
            codebook=self.codebook,
            ridge=self.ridge,
            lexical_threshold=self.lexical_threshold,
            concept_count=len(self._concepts),
            lesson_count=len(self._lessons),
            active_lesson_count=sum(item["active"] for item in self._lessons),
            retained_example_count=sum(len(item["source_refs"]) for item in self._lessons),
        )

    def state(self) -> dict[str, Any]:
        """Portable lesson metadata referring to evidence in the same Mind checkpoint."""
        with self.mind._writer_lock:
            self._view()
            metadata = self.describe()
            for field in (
                "concept_count",
                "lesson_count",
                "active_lesson_count",
                "retained_example_count",
            ):
                metadata.pop(field)
            return dict(
                **metadata,
                concepts=[dict(item) for item in self._concepts],
                lessons=[
                    dict(
                        item,
                        evidence=dict(item["evidence"]),
                        source_refs=list(item["source_refs"]),
                    )
                    for item in self._lessons
                ],
            )

    @classmethod
    def from_state(cls, state, *, mind: Mind, identity, descriptor=DESCRIPTOR, codebook=CODEBOOK):
        expected = {
            "schema",
            "kind",
            "dim",
            "identity",
            "descriptor",
            "codebook",
            "ridge",
            "lexical_threshold",
            "concepts",
            "lessons",
        }
        if (
            not isinstance(mind, Mind)
            or not isinstance(state, dict)
            or set(state) != expected
            or type(state["schema"]) is not int
            or state["schema"] != 2
            or state["kind"] != KIND
            or type(state["dim"]) is not int
            or state["dim"] != mind.memory.dim
            or _identity(state["identity"]) != _identity(identity)
            or state["descriptor"] != descriptor
            or state["codebook"] != codebook
            or not isinstance(state["concepts"], list)
            or not isinstance(state["lessons"], list)
        ):
            raise ValueError("unsupported grounding state, descriptor, codebook or codec identity")
        memory = cls(
            mind,
            identity,
            ridge=state["ridge"],
            lexical_threshold=state["lexical_threshold"],
            descriptor=descriptor,
            codebook=codebook,
        )
        for index, item in enumerate(state["concepts"]):
            if (
                not isinstance(item, dict)
                or set(item) != {"concept_id", "first_lesson"}
                or not isinstance(item["concept_id"], str)
                or item["concept_id"] != f"concept-{index + 1:06d}"
            ):
                raise ValueError("invalid saved grounding concept")
            _label(item["first_lesson"], "first_lesson")
        concepts = {item["concept_id"] for item in state["concepts"]}
        keys: list[torch.Tensor] = []
        seen = set()
        last_row = -1
        view = memory._view()
        for lesson in state["lessons"]:
            if (
                not isinstance(lesson, dict)
                or set(lesson) != {"lesson_id", "concept_id", "evidence", "source_refs", "active"}
                or not isinstance(lesson["concept_id"], str)
                or lesson["concept_id"] not in concepts
                or type(lesson["active"]) is not bool
            ):
                raise ValueError("invalid saved grounding lesson")
            identifier = _label(lesson["lesson_id"], "lesson_id")
            if identifier in seen:
                raise ValueError("duplicate saved grounding lesson_id")
            seen.add(identifier)
            refs = lesson["source_refs"]
            if not isinstance(refs, list):
                raise ValueError("invalid saved grounding provenance")
            refs = [_label(ref, "source_ref") for ref in refs]
            key, _, _ = memory._read_lesson(lesson, view)
            row = lesson["evidence"]["row"]
            if row <= last_row:
                raise ValueError("saved grounding evidence must be distinct and in admission order")
            last_row = row
            concept_index = next(
                (i for i, other in enumerate(keys) if torch.equal(other, key)), None
            )
            if concept_index is None:
                concept_index = len(keys)
                keys.append(key)
                memory._concepts.append(
                    dict(concept_id=f"concept-{concept_index + 1:06d}", first_lesson=identifier)
                )
            if memory._concepts[concept_index]["concept_id"] != lesson["concept_id"]:
                raise ValueError("saved grounding concept differs from its word form")
            memory._lessons.append(
                dict(lesson, evidence=dict(lesson["evidence"]), source_refs=refs)
            )
        if memory._concepts != state["concepts"]:
            raise ValueError("saved grounding concepts differ from their first lessons")
        return memory
