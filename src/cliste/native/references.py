"""Versioned identities for incoming and retained percepts."""

from cliste.core.tensors import content_digest
from cliste.codecs.representation import valid_digest


def content_reference(content, *, card_id=None, learner_id=None, episode=None):
    """Construct a versioned identity for actual content, independent of revisions."""
    reference = dict(
        schema=1,
        kind="percept" if card_id is not None else "memory",
        codec_identity=[content.state_sha256, content.checkpoint_sha256],
        content_digest=content_digest(content.state()),
    )
    if card_id is not None:
        reference["card_id"] = card_id
    else:
        reference.update(learner_id=learner_id, episode=episode)
    return reference


def validate_reference(reference, *, codec_identity, learner_id):
    """Validate the wire identity; the workspace also checks the resolved digest."""
    if not isinstance(reference, dict) or type(reference.get("schema")) is not int:
        raise ValueError("content reference must be a schema-1 object")
    if reference["schema"] != 1 or reference.get("kind") not in ("percept", "memory"):
        raise ValueError("unsupported content reference schema or kind")
    keys = {"schema", "kind", "codec_identity", "content_digest"}
    keys |= {"card_id"} if reference["kind"] == "percept" else {"learner_id", "episode"}
    if set(reference) != keys:
        raise ValueError("content reference has missing or unknown fields")
    if not isinstance(reference["codec_identity"], list) or reference["codec_identity"] != list(
        codec_identity
    ):
        raise ValueError("content reference codec identity mismatch")
    if not valid_digest(reference["content_digest"]):
        raise ValueError("content reference digest must be a SHA-256 value")
    if reference["kind"] == "percept":
        if not valid_digest(reference["card_id"]):
            raise ValueError("percept card identity must be a SHA-256 value")
    elif (
        reference["learner_id"] != learner_id
        or type(reference["episode"]) is not int
        or reference["episode"] < 0
    ):
        raise ValueError("memory reference has the wrong learner or an invalid episode")
