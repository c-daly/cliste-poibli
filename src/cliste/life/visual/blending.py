"""Opt-in feature blending and retained derived exemplars for cleanup.

Literal mixtures retain their amplitudes. They are neither normalized phasors nor
independent sensory observations. Nothing here changes the default native policy.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import math

import torch

from cliste.core.host import to_host
from cliste.life.visual.recall_cache import MemoryView
from cliste.codecs.visual_cues import compose_visible, eligible_features
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest, tensor_bytes
from cliste.core.patterns import PatternBank


def _alpha(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("blend coefficient must be finite and between zero and one")
    return float(value)


def _features(value, dim, label):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.complex64
        or value.ndim != 2
        or value.shape[1] != dim
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"invalid {label}: expected finite complex64[N,D]")


def prototype_vectors(bank, replacement_vectors=None):
    """Use an explicitly supplied vector for each acquired prototype handle."""
    if replacement_vectors is None:
        return bank.vectors[: bank.n]
    _features(replacement_vectors, bank.dim, "replacement prototypes")
    if len(replacement_vectors) != bank.n:
        raise ValueError("replacement prototypes must correspond to the acquired handles")
    return replacement_vectors.to(bank.device)


@torch.no_grad()
def blend_features(features, handles, bank_vectors, alpha):
    """Blend accepted rows without modifying either input; -1 means keep raw.

    Endpoint branches preserve the existing raw and hard-replacement arithmetic
    exactly. Intermediate coefficients use (1-alpha)*observed + alpha*prototype.
    """
    alpha = _alpha(alpha)
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError("invalid observed features")
    _features(features, features.shape[1], "observed features")
    _features(bank_vectors, features.shape[1], "bank vectors")
    if (
        not isinstance(handles, torch.Tensor)
        or handles.dtype != torch.int64
        or handles.shape != (len(features),)
        or ((handles < -1) | (handles >= len(bank_vectors))).any()
    ):
        raise ValueError("invalid prototype handles")
    result = features.clone()
    accepted = (handles >= 0).to(features.device)
    if alpha == 0 or not accepted.any():
        return result
    parents = bank_vectors.to(features.device)[handles.to(features.device)[accepted]]
    result[accepted] = parents if alpha == 1 else (1 - alpha) * features[accepted] + alpha * parents
    return result


@dataclass(frozen=True)
class EncodedCue:
    """Transient sensory features; no recalled or merged vector enters this record."""

    features: torch.Tensor
    eligible: torch.Tensor
    namespace: tuple


@torch.no_grad()
def encode_cue(mind, pixels, visibility):
    """Share one batch-one encoding across queries while hiding unseen pixels."""
    from cliste.life.visual.perception import _tensor

    mind._ready()
    _tensor(pixels, (3, 80, 80), torch.uint8, "presented local RGB")
    if not isinstance(visibility, torch.Tensor) or visibility.dtype not in (
        torch.bool,
        torch.uint8,
    ):
        raise ValueError("visibility must be a boolean or uint8 field")
    _tensor(visibility, (3, 80, 80), visibility.dtype, "visibility")
    eligible = eligible_features(visibility[None])[0].to(mind.device)
    features = torch.zeros(
        (64, mind.perception.codec.dim), dtype=torch.complex64, device=mind.device
    )
    if eligible.any():
        observed = pixels.masked_fill(~visibility.bool(), 128)
        features = mind.perception.acquisition_codec.features(
            observed[None].to(mind.device, torch.float32) / 255
        )[0]
    return EncodedCue(features, eligible, mind.perception._codec_namespace())


@torch.no_grad()
def compose_cue(mind, cue, alpha, *, bank=None, replacement_vectors=None):
    """Compose one acquired interpretation, keeping the raw EncodedCue unchanged."""
    mind._ready()
    alpha = _alpha(alpha)
    if not isinstance(cue, EncodedCue) or cue.namespace != mind.perception._codec_namespace():
        raise ValueError("encoded cue namespace does not match current codec")
    _features(cue.features, mind.perception.codec.dim, "encoded features")
    if (
        cue.features.shape[0] != 64
        or cue.eligible.dtype != torch.bool
        or cue.eligible.shape != (64,)
    ):
        raise ValueError("invalid encoded cue")
    bank = mind.perception.bank if bank is None else bank
    if not isinstance(bank, PatternBank) or bank.dim != mind.perception.codec.dim:
        raise ValueError("cleanup bank dimension mismatch")
    replacements = prototype_vectors(bank, replacement_vectors)
    slots = cue.eligible.nonzero().flatten().to(mind.device)
    info = dict(
        cleanup="blend",
        blend_alpha=alpha,
        visible_features=len(slots),
        cleanup_matches=0,
        candidate_matches=0,
        bank_patterns=bank.n,
        selected_slots=slots.cpu().tolist(),
        matched_handles=[],
    )
    if not len(slots):
        return None, info
    features = cue.features
    if alpha != 0 and bank.n:
        handles, _ = bank.match(features[slots])
        info["matched_handles"] = handles.cpu().tolist()
        info["cleanup_matches"] = int((handles >= 0).sum())
        info["candidate_matches"] = int((handles >= mind.perception.bank.n).sum())
        features = features.clone()
        features[slots] = blend_features(features[slots], handles, replacements, alpha)
    vector = compose_visible(mind.perception.acquisition_codec, features[None], cue.eligible[None])[
        0
    ]
    return vector, info


@torch.no_grad()
def query_blended(
    mind, pixels, visibility, alpha, *, bank=None, replacement_vectors=None, acceptance="baseline"
):
    """Compose and recall one cue with ordinary search/apply protections."""
    mind.perception._acceptance(acceptance)
    vector, info = compose_cue(
        mind,
        encode_cue(mind, pixels, visibility),
        alpha,
        bank=bank,
        replacement_vectors=replacement_vectors,
    )
    return mind.perception.apply_query(mind.perception._search_cue(vector, info), acceptance)


@torch.no_grad()
def search_composed_batch(mind, vectors, infos, *, acceptances=("baseline",), apply=False):
    """Scan up to 16 already-composed arms with one opening/closing integrity check.

    No working content is changed unless ``apply=True``. That option mirrors
    query_batch: the last accepted policy result supplies working content, while
    the final cue supplies last-query evidence. A read-only batch returns ordinary
    results, not reusable authorization receipts for a later working commit.
    """
    mind._ready()
    if (
        not isinstance(vectors, (list, tuple))
        or not 1 <= len(vectors) <= 16
        or not isinstance(infos, (list, tuple))
        or len(infos) != len(vectors)
        or type(apply) is not bool
        or not isinstance(acceptances, (tuple, list))
        or not acceptances
        or len(set(acceptances)) != len(acceptances)
    ):
        raise ValueError("batch requires 1..16 vectors, matching info and distinct policies")
    for policy in acceptances:
        mind.perception._acceptance(policy)
    for vector, info in zip(vectors, infos):
        if (
            not isinstance(info, dict)
            or type(info.get("visible_features")) is not int
            or not 0 <= info["visible_features"] <= 64
            or set(info).intersection(mind.perception._empty("insufficient"))
        ):
            raise ValueError("batch requires visible-feature counts and no answer overrides")
        if vector is not None:
            if not isinstance(vector, torch.Tensor) or vector.shape != (mind.perception.codec.dim,):
                raise ValueError("batch vector shape mismatch")
            _features(vector[None], mind.perception.codec.dim, "composed vector")
    view = MemoryView.capture(mind)
    return mind.perception._query_cues(view, list(zip(vectors, infos)), acceptances, apply=apply)


def _base_digest(bank):
    if (
        not isinstance(bank, PatternBank)
        or type(bank.n) is not int
        or not 0 <= bank.n <= bank.config.max_entries
        or bank.vectors.shape != (bank.config.max_entries, bank.dim)
        or bank.slots.shape != (bank.config.max_entries,)
        or bank.slots.dtype != torch.int64
    ):
        raise ValueError("invalid base pattern bank")
    _features(bank.vectors[: bank.n], bank.dim, "base patterns")
    return content_digest(
        dict(
            dim=bank.dim,
            n=bank.n,
            config=asdict(bank.config),
            vectors=bank.vectors[: bank.n],
            slots=bank.slots[: bank.n],
        )
    )


def _provenance(rows, count):
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("one sensory provenance record is required per feature")
    keys = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("evidence_kind") != "sensory"
            or not isinstance(row.get("observation_id"), str)
            or not row["observation_id"]
            or type(row.get("feature_slot")) is not int
            or not 0 <= row["feature_slot"] < 64
            or not isinstance(row.get("region_origin"), list)
            or len(row["region_origin"]) != 2
            or any(type(value) is not int or value < 0 for value in row["region_origin"])
        ):
            raise ValueError(
                "candidate requires identified sensory evidence, not recall or derivation"
            )
        keys.append((row["observation_id"], tuple(row["region_origin"]), row["feature_slot"]))
    try:
        copied = json.loads(json.dumps(rows, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("provenance must be finite JSON data") from error
    if copied != rows or len(set(keys)) != len(keys):
        raise ValueError("duplicate or noncanonical sensory provenance")
    return copied, keys


class CandidateFeatures:
    """Bounded immutable candidates with original parents and observed features.

    Observation identities are caller-supplied provenance, not proof that an input
    is new. Admission rejects declared derived evidence and repeat observation-slot
    pairs; queries never admit candidates or count reuse as sensory confirmation.
    """

    def __init__(self, base_bank, codec_namespace, *, max_candidates=128, alpha=0.5):
        if not isinstance(base_bank, PatternBank) or base_bank.config.position_restricted:
            raise ValueError("candidate bank requires position-unrestricted base patterns")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
            raise ValueError("candidate capacity must be between one and 128")
        if not isinstance(codec_namespace, tuple) or not codec_namespace:
            raise ValueError("candidate bank requires an explicit codec namespace")
        self._base = base_bank
        self._base_digest = _base_digest(base_bank)
        self._namespace = deepcopy(codec_namespace)
        self._capacity, self._alpha = max_candidates, _alpha(alpha)
        self._observed = torch.empty((0, base_bank.dim), dtype=torch.complex64)
        self._merged = self._observed.clone()
        self._parents = torch.empty(0, dtype=torch.int64)
        self._provenance = []

    @property
    def n(self):
        return len(self._parents)

    def _ready(self):
        if _base_digest(self._base) != self._base_digest:
            raise ValueError("candidate base bank changed")

    @torch.no_grad()
    def match_parents(self, observed):
        """Match original parents with fixed row counts during acquisition and reload.

        CUDA matrix shape can affect rounding at a similarity boundary. Padding
        each bounded query block prevents restored aggregate state from using a
        different matrix shape than the smaller original acquisition calls.
        Padding has no votes and is discarded before admission decisions.
        """
        self._ready()
        _features(observed, self._base.dim, "observed candidate features")
        batch = self._base.config.query_batch
        matched = []
        for start in range(0, len(observed), batch):
            part = observed[start : start + batch]
            padded = torch.zeros(
                (batch, self._base.dim), dtype=torch.complex64, device=self._base.device
            )
            padded[: len(part)].copy_(part)
            ids, _ = self._base.match(padded)
            matched.append(ids[: len(part)])
        return (
            torch.cat(matched)
            if matched
            else torch.empty(0, dtype=torch.int64, device=self._base.device)
        )

    @torch.no_grad()
    def admit(self, observed, parent_ids, provenance):
        """Append in caller order up to capacity; return stable IDs or -1 if full."""
        self._ready()
        _features(observed, self._base.dim, "observed candidate features")
        if (
            not isinstance(parent_ids, torch.Tensor)
            or parent_ids.dtype != torch.int64
            or parent_ids.shape != (len(observed),)
            or ((parent_ids < 0) | (parent_ids >= self._base.n)).any()
        ):
            raise ValueError("candidate parents must be original base-bank handles")
        records, keys = _provenance(provenance, len(observed))
        old_keys = {
            (row["observation_id"], tuple(row["region_origin"]), row["feature_slot"])
            for row in self._provenance
        }
        if old_keys.intersection(keys):
            raise ValueError("sensory observation already retained; reuse is not new evidence")
        matched = self.match_parents(observed)
        if not torch.equal(matched.cpu(), parent_ids.cpu()):
            raise ValueError("candidate parent does not match accepted original prototype")
        count = min(len(observed), self._capacity - self.n)
        ids = list(range(self._base.n + self.n, self._base.n + self.n + count))
        if count:
            raw, parents = to_host(observed[:count]), to_host(parent_ids[:count])
            merged = blend_features(
                raw, parents, self._base.vectors[: self._base.n].cpu(), self._alpha
            )
            self._observed = torch.cat((self._observed, raw))
            self._merged = torch.cat((self._merged, merged))
            self._parents = torch.cat((self._parents, parents))
            self._provenance.extend(records[:count])
        return ids + [-1] * (len(observed) - count)

    def combined_bank(self, kind="merged"):
        """Owned PatternBank with equal IDs/counts for merged and raw-exemplar arms."""
        self._ready()
        if kind not in ("merged", "raw"):
            raise ValueError("candidate kind must be merged or raw")
        config = replace(self._base.config, max_entries=max(1, self._base.n + self.n))
        bank = PatternBank(self._base.dim, config, self._base.device)
        bank.n = self._base.n + self.n
        bank.vectors[: self._base.n].copy_(self._base.vectors[: self._base.n])
        bank.slots[: self._base.n].copy_(self._base.slots[: self._base.n])
        bank.vectors[self._base.n : bank.n].copy_(
            self._merged if kind == "merged" else self._observed
        )
        return bank

    def state(self):
        self._ready()
        return dict(
            schema=1,
            base_digest=self._base_digest,
            codec_namespace=deepcopy(self._namespace),
            max_candidates=self._capacity,
            alpha=self._alpha,
            observed=self._observed.clone(),
            merged=self._merged.clone(),
            parent_ids=self._parents.clone(),
            provenance=deepcopy(self._provenance),
        )

    @classmethod
    def from_state(cls, base_bank, codec_namespace, state):
        keys = {
            "schema",
            "base_digest",
            "codec_namespace",
            "max_candidates",
            "alpha",
            "observed",
            "merged",
            "parent_ids",
            "provenance",
        }
        if (
            not isinstance(state, dict)
            or set(state) != keys
            or type(state["schema"]) is not int
            or state["schema"] != 1
        ):
            raise ValueError("invalid candidate state schema")
        if state["codec_namespace"] != codec_namespace or state["base_digest"] != _base_digest(
            base_bank
        ):
            raise ValueError("candidate state base bank or codec namespace mismatch")
        restored = cls(
            base_bank, codec_namespace, max_candidates=state["max_candidates"], alpha=state["alpha"]
        )
        _features(state["observed"], base_bank.dim, "saved observations")
        _features(state["merged"], base_bank.dim, "saved mixtures")
        if len(state["observed"]) > restored._capacity:
            raise ValueError("candidate state exceeds capacity")
        restored.admit(state["observed"], state["parent_ids"], state["provenance"])
        if not byte_equal(restored._merged, state["merged"].cpu()):
            raise ValueError("saved mixture does not equal its observed-parent derivation")
        return restored

    def storage(self):
        state = self.state()
        metadata = {
            key: value for key, value in state.items() if not isinstance(value, torch.Tensor)
        }
        per_vector = self._base.dim * torch.tensor([], dtype=torch.complex64).element_size()
        return dict(
            candidates=self.n,
            observed_bytes=self.n * per_vector,
            merged_bytes=self.n * per_vector,
            parent_bytes=self._parents.numel() * self._parents.element_size(),
            tensor_bytes=tensor_bytes(state),
            metadata_json_bytes=len(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()),
            shared_base_tensor_bytes=tensor_bytes(
                {
                    "vectors": self._base.vectors[: self._base.n],
                    "slots": self._base.slots[: self._base.n],
                }
            ),
        )
