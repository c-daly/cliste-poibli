"""Regional readback and provenance through bare Memory, independent of replay."""

import pytest
import torch

from cliste import regions
from cliste.core import Memory, PackedVector, VectorMember
from cliste.core.tensors import byte_equal, content_digest


def _example(dim):
    trace = torch.ones(dim, dtype=torch.complex64)
    local = torch.zeros(dim, dtype=torch.complex64)
    local[7] = 1j
    repeated = regions.part(trace, torch.stack([local, local]), stamps=[-3, 4])
    repeated["layout"] = {
        "size": torch.Size((2, 1)),
        "scalar": torch.tensor(-4, dtype=torch.int16),
        "empty": torch.empty(0, 2, dtype=torch.float64),
        "offsets": {(1, 2): [torch.arange(8).reshape(2, 4).T, None]},
        "confidence": torch.tensor([float("nan"), float("inf")]),
    }
    # The second part has equal packed coordinates at a different scale.
    changed_scale = regions.part(trace, (local * 2)[None], stamps=[4])
    event = {"end": 12, "label": "café", "parts": {"sensor β": repeated, "another": changed_scale}}
    return trace, event


def test_exact_members_and_source_metadata_from_bare_memory_at_live_width():
    dim = 2048
    trace, event = _example(dim)
    before = content_digest(event)
    history = Memory(dim=dim)
    history.observe(trace)
    members = regions.memory_members(event, dim)
    # Independently allocated input values yield the same represented members.
    _, equivalent = _example(dim)
    assert [content_digest(m.state()) for m in members] == [
        content_digest(m.state()) for m in regions.memory_members(equivalent, dim)
    ]
    whole = history.observe([trace, *members], projection=trace)
    unrelated = VectorMember(trace, "other-example")
    history.observe([trace, unrelated], projection=trace)
    restored = Memory.from_state(history.state())
    regions.validate_memory(restored)
    assert regions.detailed_count(restored) == 1
    assert regions.last_observation_end(restored) == 12
    assert regions.read_observation(restored, 0) is None
    assert regions.read_observation(restored, 2) is None
    recovered = regions.read_observation(restored, 1)
    assert recovered is not None
    assert list(recovered["parts"]) == ["sensor β", "another"]
    assert type(recovered["parts"]["sensor β"]["layout"]["size"]) is torch.Size
    assert content_digest(recovered) == before
    assert byte_equal(restored.projection(whole), trace)

    locals_in_storage = [
        m
        for m in restored.iter_states()
        if isinstance(m, VectorMember) and m.representation == regions.SENSOR_REGION_REPRESENTATION
    ]
    assert len(locals_in_storage) == 2
    first, other = locals_in_storage
    assert isinstance(first.value, PackedVector) and isinstance(other.value, PackedVector)
    assert byte_equal(first.value.coordinates, other.value.coordinates)
    assert not torch.equal(first.value.scale, other.value.scale)
    assert byte_equal(restored.lookup([[first]])[0], whole[None])
    actual, expected = regions.search_memory(restored, first.decoded()[None]), regions.search(
        [None, event, None], first.decoded()[None]
    )
    for (scores, sources), (reference, labels) in zip(actual, expected, strict=True):
        assert torch.equal(scores, reference)
        assert sources == labels
    # Even with tied direction after rescaling, acquisition order and local
    # offset determine the originating sensor.
    assert actual[1][1] == [("sensor β", 0)]
    recovered["parts"]["sensor β"]["layout"]["scalar"].zero_()
    event["parts"]["sensor β"]["packed"].zero_()
    assert content_digest(regions.read_observation(history, 1)) == before


@pytest.mark.parametrize(
    "damage", ["bad envelope", "missing local", "noncontiguous", "wrong precision", "order"]
)
def test_region_boundary_rejects_invalid_common_members(damage):
    dim = 64
    trace, event = _example(dim)
    members = list(regions.memory_members(event, dim))
    history = Memory(dim=dim)
    if damage == "bad envelope":
        first = members[0]
        assert isinstance(first.value, PackedVector)
        coordinates = first.value.coordinates.clone()
        coordinates[-1] = 16
        members[0] = VectorMember(
            PackedVector(coordinates, first.value.scale, 8), regions.SENSOR_METADATA_REPRESENTATION
        )
    elif damage == "missing local":
        members.pop()
    elif damage == "noncontiguous":
        members.insert(1, VectorMember(trace, "another-representation"))
    elif damage == "wrong precision":
        members[-1] = VectorMember(trace.to(torch.complex128), regions.SENSOR_REGION_REPRESENTATION)
    history.observe([trace, *members], projection=trace)
    if damage == "order":
        history.observe([trace, *members], projection=trace)
    with pytest.raises(ValueError, match="sensor"):
        regions.validate_memory(Memory.from_state(history.state()))
    if damage != "order":
        with pytest.raises(ValueError, match="sensor"):
            regions.detailed_count(history)


@pytest.mark.parametrize("dtype", [b"torch.bogus", b"torch.qint8"])
def test_metadata_tensor_dtype_rejected_without_interpreting_arbitrary_payload(dtype):
    dim = 2048
    trace = torch.ones(dim, dtype=torch.complex64)
    part = regions.part(trace, trace[None], stamps=[1], layout=torch.tensor(3, dtype=torch.int16))
    members = list(regions.memory_members(dict(end=1, parts={"input": part}), dim))
    first = members[0]
    assert isinstance(first.value, PackedVector)
    coordinates = first.value.coordinates.to(torch.uint8).reshape(-1, 2)
    raw = ((coordinates[:, 0] << 4) | coordinates[:, 1]).numpy().tobytes()
    assert raw.count(b"torch.int16") == 1
    malformed = raw.replace(b"torch.int16", dtype)
    assert len(raw) == len(malformed)
    octets = torch.frombuffer(bytearray(malformed), dtype=torch.uint8)
    packed = torch.stack((octets >> 4, octets & 15), -1).flatten().to(torch.int8)
    members[0] = VectorMember(
        PackedVector(packed, first.value.scale, 8), regions.SENSOR_METADATA_REPRESENTATION
    )
    memory = Memory(dim=dim)
    memory.observe([trace, *members], projection=trace)
    with pytest.raises(ValueError, match="sensor metadata"):
        regions.read_observation(memory, 0)


def test_validation_restores_chronological_source_stamp_from_only_new_suffix():
    dim = 64
    trace, event = _example(dim)
    history = Memory(dim=dim)
    history.observe([trace, *regions.memory_members(event, dim)], projection=trace)
    after = regions.validate_memory(history)
    assert after == event["end"]
    history.observe(trace)
    assert regions.validate_memory(history, start=1, after=after) == after
    later = dict(event, end=after + 10)
    history.observe([trace, *regions.memory_members(later, dim)], projection=trace)
    assert regions.validate_memory(history, start=1, after=after) == later["end"]
    with pytest.raises(ValueError, match="unordered"):
        regions.validate_memory(history, start=1, after=later["end"])
    with pytest.raises(ValueError, match="start"):
        regions.validate_memory(history, start=len(history) + 1)
