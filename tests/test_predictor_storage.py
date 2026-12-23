"""Exact dependent payloads with one immutable shared predictor bank."""

import pytest
import torch

from cliste.core.packing import dequantize, quantize
from cliste.core.predictor import PredictorBank
from cliste.core.tensors import byte_equal, content_digest, tensor_bytes
from cliste.core.vector_storage import (
    PackedVector,
    ResidualVector,
    StateStorage,
    VectorMember,
    state_digest,
    state_equal,
)


def operands():
    generator = torch.Generator().manual_seed(17)
    vectors = torch.randn(5, 97, generator=generator, dtype=torch.complex64)
    roles = torch.randn(7, 97, generator=generator, dtype=torch.complex64)
    source_indices = torch.tensor([3, 9, 4, 3, 6])
    return vectors, roles, source_indices


def packed(bits=8):
    raw = torch.randn(1, 97, generator=torch.Generator().manual_seed(33), dtype=torch.complex64)
    coordinates, scales = quantize(raw, bits)
    return PackedVector(coordinates[0], scales[0], bits)


def member(bank, residual, references):
    return VectorMember(ResidualVector(residual, bank, references), "shared space", ("producer",))


def publish(storage, records):
    start = len(storage)
    draft = storage.stage(records)
    storage.publish(*draft, {state_digest(value): start + i for i, value in enumerate(records)})


@pytest.mark.parametrize("bits", [4, 8])
def test_exact_retained_residual_and_fallback_readback(bits):
    vectors, roles, indices = operands()
    bank = PredictorBank(vectors, roles, indices)
    residual = packed(bits)
    refs = torch.tensor([4, 2, 2, 0, 4, 1, 3])
    fallback = torch.full_like(refs, -1)
    base = (vectors[refs] * roles).sum(0)
    decoded = dequantize(residual.coordinates[None], residual.scale[None], bits)[0]
    actual = member(bank, residual, refs)
    direct = member(bank, residual, fallback)
    assert byte_equal(actual.decoded(), decoded + base)
    assert byte_equal(direct.decoded(), decoded + torch.zeros_like(base))
    assert state_digest(actual) != state_digest(direct)

    original = actual.state()
    original_digest = content_digest(original)
    vectors.zero_()
    roles.zero_()
    indices.zero_()
    refs.zero_()
    residual.coordinates.zero_()
    residual.scale.zero_()
    # Every public view of the immutable dependency and residual is detached.
    actual.value.predictor.vectors.zero_()
    actual.value.predictor.roles.zero_()
    actual.value.predictor.source_indices.zero_()
    actual.value.references.zero_()
    actual.value.residual.coordinates.zero_()
    original["value"]["predictor"]["roles"].zero_()
    assert content_digest(actual.state()) == original_digest
    restored = VectorMember.from_state(actual.state())
    assert state_equal(actual, restored)
    assert byte_equal(restored.decoded(), decoded + base)


def test_one_dependency_in_memory_and_snapshot_without_recomposing_on_copies(monkeypatch):
    bank = PredictorBank(*operands())
    same = PredictorBank.from_state(bank.state())
    residual = packed()
    refs = torch.tensor([0, 1, 2, 3, 4, 0, 1])
    a = member(bank, residual, refs)
    b = member(same, residual, refs.roll(1))
    expected = torch.stack((a.decoded(), b.decoded()))
    ordinary = torch.ones(64, dtype=torch.complex64)
    storage = StateStorage(64)
    compose = PredictorBank.compose

    def fail_compose(*args):
        raise AssertionError("an immutable copy must not recompose a predictor")

    with monkeypatch.context() as patch:
        patch.setattr(PredictorBank, "compose", fail_compose)
        publish(storage, (a, ordinary))
        publish(storage, (b,))
        assert len(storage) == 3
        assert storage.typed[0].value.predictor is storage.typed[2].value.predictor
        # Export and readback own the payloads but do not decode them.
        fields = storage.snapshot_fields()
        first, last = storage.members((0, 2))
        assert state_equal(first, a) and state_equal(last, b)
    assert tuple(fields["predictors"]) == (bank.identity,)
    assert len(fields["vectors"]) == 1
    assert fields["typed"][0]["value"]["predictor"] == bank.identity
    assert fields["typed"][2]["value"]["predictor"] == bank.identity
    assert tensor_bytes(fields["predictors"]) == tensor_bytes(bank.state())
    monkeypatch.setattr(PredictorBank, "compose", compose)

    restored = StateStorage.from_state(64, **fields)
    assert restored.slots == storage.slots
    assert restored.typed[0].value.predictor is restored.typed[2].value.predictor
    assert byte_equal(torch.stack([restored.at(i).decoded() for i in (0, 2)]), expected)
    query = VectorMember(expected[0], a.representation)
    scores = restored.scores([query])
    assert scores[0, 0].item() == pytest.approx(1)
    assert torch.isneginf(scores[0, 1])
    assert scores[0, 2].item() < 1


@pytest.mark.parametrize("damage", ["missing", "changed", "unused", "inline", "partial", "range"])
def test_invalid_predictor_dependency_restore(damage):
    bank = PredictorBank(*operands())
    storage = StateStorage(64)
    publish(storage, (member(bank, packed(), torch.zeros(7, dtype=torch.int64)),))
    fields = storage.snapshot_fields()
    value = fields["typed"][0]["value"]
    if damage == "missing":
        del fields["predictors"]
    elif damage == "changed":
        fields["predictors"][bank.identity]["roles"][0].zero_()
    elif damage == "unused":
        unrelated = PredictorBank(bank.vectors, bank.roles, bank.source_indices + 1)
        fields["predictors"][unrelated.identity] = unrelated.state()
        fields["predictors"] = dict(sorted(fields["predictors"].items()))
    elif damage == "inline":
        value["predictor"] = bank.state()
    elif damage == "partial":
        value["references"][0] = -1
    elif damage == "range":
        value["references"][0] = len(bank.vectors)
    with pytest.raises(ValueError):
        StateStorage.from_state(64, **fields)
