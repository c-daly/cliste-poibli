"""Request-driven access to one existing learner's perceptual VSA memory.

References distinguish incoming cards from retained, quantized memory content.
The workspace owns all learning state. This adapter owns no second mind, working
memory, or source-image fallback for recalled content.
"""

from __future__ import annotations

from copy import deepcopy
import io
import json

import numpy as np

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.codecs.visual_references import (
    content_reference as content_reference,
    validate_reference as validate_reference,
)
from cliste.codecs.representation import decode_dimensions, valid_digest


class PerceptualMemory:
    """Expose maintained operations without implicitly admitting every perception."""

    def __init__(self, workspace, learner_id):
        workspace.learner(learner_id)
        self.workspace, self.learner_id = workspace, learner_id

    def state(self):
        return dict(
            schema=1,
            learner=self.workspace.learner(self.learner_id),
            codec_identity=list(self.workspace.codec.identity),
            dimension=self.workspace.codec.dim,
        )

    def perceive(self, data: bytes, source_id: str):
        if not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 512:
            raise ValueError("source_id must contain 1–512 characters")
        card = self.workspace.add_card(
            data, "Incoming percept", annotation={"source_id": source_id}
        )
        content = self.workspace.percept_content(card["id"])
        return dict(
            schema=1,
            status="perceived",
            reference=content_reference(content, card_id=card["id"]),
            source_id=source_id,
            geometry=list(decode_dimensions(content.dimensions)),
        )

    def remember(self, reference: dict):
        return self.workspace.remember_reference(self.learner_id, reference)

    def associate(self, reference: dict, top_k=6, teaching=True):
        return self.workspace.associate_reference(
            self.learner_id, reference, top_k=top_k, teaching=teaching
        )

    def compare(self, left: dict, right: dict):
        return self.workspace.compare_references(self.learner_id, left, right)

    def teach(self, source: dict, target: dict, both=False, strength=1.0):
        return self.workspace.teach_references(
            self.learner_id, source, target, both=both, strength=strength
        )

    def revoke(self, lesson_id):
        learner = self.workspace.revoke(self.learner_id, lesson_id)
        return dict(schema=1, status="revoked", lesson_id=lesson_id, learner=learner)

    def content(self, reference: dict) -> DensePercept:
        return self.workspace.resolve_content(self.learner_id, reference)

    def render(self, reference: dict) -> bytes:
        from cliste.life.media import png_bytes

        content = self.content(reference)
        codec = self.workspace.codec
        return png_bytes(codec.model.decode(codec.materialize_dense(content)))

    def export_content(self, reference: dict) -> bytes:
        """Safe NPZ: complex arrays plus a UTF-8 JSON manifest; no object arrays."""
        content = self.content(reference)
        manifest = dict(
            schema=1,
            kind="cliste-native-dense-percept",
            reference=deepcopy(reference),
            representation="unplaced complex regional VSA sums with native overview and dimensions",
            codec_identity=[content.state_sha256, content.checkpoint_sha256],
            geometry=list(decode_dimensions(content.dimensions)),
            tensors={
                name: dict(dtype=str(value.numpy().dtype), shape=list(value.shape))
                for name, value in (
                    ("raw", content.raw),
                    ("overview", content.overview),
                    ("dimensions", content.dimensions),
                )
            },
        )
        output = io.BytesIO()
        np.savez(
            output,
            manifest=np.frombuffer(
                json.dumps(manifest, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8
            ),
            raw=content.raw.detach().cpu().numpy(),
            overview=content.overview.detach().cpu().numpy(),
            dimensions=content.dimensions.detach().cpu().numpy(),
        )
        return output.getvalue()


def open_perceptual_memory(root, model_path, expected_sha256, learner_id, device="cpu"):
    """Open a verified codec and an existing learner; never create a replacement."""
    from cliste.codecs.perception import configure_perceptual_execution
    from cliste.codecs.vision import NativeModel
    from cliste.life.teaching_workspace import TeachingWorkspace

    if not valid_digest(expected_sha256):
        raise ValueError("expected_sha256 must identify the configured model")
    TeachingWorkspace.require_learner(root, learner_id)
    configure_perceptual_execution()
    model = NativeModel.load(model_path, expected_sha256=expected_sha256, device=device)
    return PerceptualMemory(TeachingWorkspace(root, FeatureCodec(model)), learner_id)
