"""Explicit, nontransitive compatibility permission for an encoder pair.

The manifest records permission to run a trial, not a successful qualification.
It never changes the acquisition identity carried by an existing percept.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from cliste.codecs.vision import ENCODER_NAMES
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.codecs.representation import valid_digest

KIND = "cliste-native-encoder-pair-trial"
PERMISSIONS = frozenset(
    {
        "candidate_acquisition",
        "candidate_query",
        "producer_rendering",
        "mixed_recall",
        "frozen_bank_cleanup",
        "candidate_exchange",
        "candidate_readout",
    }
)
REQUIRED_PERMISSIONS = PERMISSIONS - {"candidate_readout"}
FIXED_SETTINGS = (
    "dim",
    "scale",
    "source_sha256",
    "component",
    "device",
    "max_batch",
    "max_pixels",
    "max_vector_bytes",
)


class UnsupportedCodecTrial(ValueError):
    """An unregistered version/permission must not trigger older-state fallback."""


def _identity(value: Any) -> tuple[str, str]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(valid_digest(item) for item in value)
    ):
        raise UnsupportedCodecTrial("invalid codec producer identity")
    return tuple(value)


def validate_pair(original: FeatureCodec, candidate: FeatureCodec) -> None:
    """Check actual immutable tensors, rather than similar dimensions alone."""
    if not isinstance(original, FeatureCodec) or not isinstance(candidate, FeatureCodec):
        raise UnsupportedCodecTrial("codec trial requires two immutable feature codecs")
    original.ready()
    candidate.ready()
    if original is candidate or original.identity == candidate.identity:
        raise UnsupportedCodecTrial("codec trial requires two distinct producer identities")
    left, right = original.model, candidate.model
    for field in FIXED_SETTINGS:
        if getattr(left, field) != getattr(right, field):
            raise UnsupportedCodecTrial(f"codec trial changed fixed convention: {field}")
    if left.component != "none" or not left.integrity()["valid"] or not right.integrity()["valid"]:
        raise UnsupportedCodecTrial("codec trial requires immutable evaluation models")
    a, b = left._net.state_dict(), right._net.state_dict()
    if a.keys() != b.keys():
        raise UnsupportedCodecTrial("codec trial changed tensor schema")
    changed = []
    for key in a:
        if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
            raise UnsupportedCodecTrial("codec trial changed tensor shape or dtype")
        if not byte_equal(a[key].reshape(-1), b[key].reshape(-1)):
            changed.append(key)
    if not changed or set(changed) - set(ENCODER_NAMES):
        raise UnsupportedCodecTrial("codec trial may change only actual encoder parameters")


def make_trial_manifest(
    original: FeatureCodec,
    candidate: FeatureCodec,
    bank_vectors: torch.Tensor,
    bank_slots: torch.Tensor,
    *,
    protocol_sha256: str,
    permissions: Any = None,
) -> dict[str, Any]:
    validate_pair(original, candidate)
    manifest = dict(
        schema=1,
        kind=KIND,
        original=list(original.identity),
        candidate=list(candidate.identity),
        protocol_sha256=protocol_sha256,
        permissions=sorted(PERMISSIONS if permissions is None else permissions),
        frozen_bank=dict(
            count=len(bank_vectors),
            vectors_sha256=content_digest(bank_vectors),
            slots_sha256=content_digest(bank_slots),
            producer=list(original.identity),
        ),
    )
    trial = CodecTrial(original, candidate, manifest)
    trial.validate_bank(bank_vectors, bank_slots)
    return trial.manifest


class CodecTrial:
    """Exactly two retained codecs, with an owned immutable manifest."""

    def __init__(self, original: FeatureCodec, candidate: FeatureCodec, manifest: Any):
        validate_pair(original, candidate)
        if not isinstance(manifest, dict) or set(manifest) != {
            "schema",
            "kind",
            "original",
            "candidate",
            "protocol_sha256",
            "permissions",
            "frozen_bank",
        }:
            raise UnsupportedCodecTrial("invalid codec trial manifest fields")
        permissions, bank = manifest["permissions"], manifest["frozen_bank"]
        if (
            type(manifest["schema"]) is not int
            or manifest["schema"] != 1
            or manifest["kind"] != KIND
            or _identity(manifest["original"]) != original.identity
            or _identity(manifest["candidate"]) != candidate.identity
            or not valid_digest(manifest["protocol_sha256"])
            or not isinstance(permissions, list)
            or any(not isinstance(item, str) for item in permissions)
            or permissions != sorted(set(permissions))
            or not REQUIRED_PERMISSIONS <= set(permissions) <= PERMISSIONS
        ):
            raise UnsupportedCodecTrial("invalid codec trial pair or permissions")
        if (
            not isinstance(bank, dict)
            or set(bank) != {"count", "vectors_sha256", "slots_sha256", "producer"}
            or type(bank["count"]) is not int
            or bank["count"] < 0
            or _identity(bank["producer"]) != original.identity
            or not valid_digest(bank["vectors_sha256"])
            or not valid_digest(bank["slots_sha256"])
        ):
            raise UnsupportedCodecTrial("invalid frozen original bank provenance")
        # Strings and tuples prevent callers from widening a live permission by alias.
        self._serialized = json.dumps(manifest, sort_keys=True, allow_nan=False)
        self.digest = content_digest(manifest)
        self.original, self.candidate = original, candidate
        self.identities = (tuple(original.identity), tuple(candidate.identity))
        self.permissions = frozenset(permissions)
        self._settings = tuple(getattr(original.model, field) for field in FIXED_SETTINGS)

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self._serialized)

    def ready(self) -> None:
        self.original.ready()
        self.candidate.ready()
        if (self.original.identity, self.candidate.identity) != self.identities:
            raise UnsupportedCodecTrial("registered trial producer changed")
        for codec in (self.original, self.candidate):
            if tuple(
                getattr(codec.model, field) for field in FIXED_SETTINGS
            ) != self._settings or any(
                parameter.requires_grad for parameter in codec.model._net.parameters()
            ):
                raise UnsupportedCodecTrial(
                    "registered trial codec became mutable or changed configuration"
                )

    def codec(self, label: str) -> FeatureCodec:
        self.ready()
        if label not in ("original", "candidate"):
            raise ValueError("acquisition must be original or candidate")
        return self.original if label == "original" else self.candidate

    def producer(self, identity: Any) -> FeatureCodec:
        self.ready()
        pair = _identity(identity)
        if pair not in self.identities:
            raise UnsupportedCodecTrial("unregistered codec producer")
        return self.original if pair == self.identities[0] else self.candidate

    def require(self, permission: str) -> None:
        if permission not in self.permissions:
            raise UnsupportedCodecTrial(f"codec trial does not permit {permission}")

    def validate_bank(self, vectors: torch.Tensor, slots: torch.Tensor) -> None:
        bank = self.manifest["frozen_bank"]
        if (
            not isinstance(vectors, torch.Tensor)
            or vectors.shape != (bank["count"], self.original.dim)
            or vectors.dtype != torch.complex64
            or not isinstance(slots, torch.Tensor)
            or slots.shape != (bank["count"],)
            or slots.dtype != torch.int64
            or content_digest(vectors) != bank["vectors_sha256"]
            or content_digest(slots) != bank["slots_sha256"]
        ):
            raise ValueError("frozen original pattern bank changed")
