import pytest
import torch

from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core import Memory
from cliste.core.temporal_state import TemporalStateCodec


def test_occurrence_coordinate_is_an_ordinary_member_and_distinct_from_a_goal_reference(tmp_path):
    clock = Context(Givens(seed=419, blend_scale=0))
    codec = TemporalStateCodec(clock)
    learner = Memory(seed=419)
    states = torch.randn(2, 2048, dtype=torch.complex64, generator=torch.Generator().manual_seed(7))
    earlier = learner.observe(torch.stack((states[0], clock.ahead(5), codec.encode(1))), ticks=0)
    later = learner.observe(torch.stack((states[1], codec.encode(5))), ticks=0)
    checkpoint = tmp_path / "memory.pt"
    learner.save(checkpoint)
    restored = Memory.load(checkpoint)
    assert torch.equal(restored.lookup([codec.encode(5)])[0], later[None])
    assert torch.equal(restored.lookup([clock.ahead(5)])[0], earlier[None])
    assert torch.equal(restored.lookup([torch.stack((states[1], codec.encode(5)))])[0], later[None])
    assert not len(restored.lookup([codec.encode(4)])[0])
    assert codec.match(restored.parts(earlier).flip(0), upper=16).tolist() == [1, -1, -1]
    assert torch.equal(restored.times[0], restored.times[1])


@pytest.mark.parametrize("dim", [2048, 4096])
def test_equal_norm_packed_clock_recovers_contents_and_replays_context(dim):
    ctx = Context(Givens(dim=dim, time_dim=2048, seed=731))
    codec = TemporalStateCodec(ctx)
    ticks = torch.tensor([2, 2, 13, 77, 101, 328])
    gen = torch.Generator().manual_seed(61)
    states = torch.randn(len(ticks), dim, dtype=torch.complex64, generator=gen)
    packed = codec.pack(states, ticks)
    recovered_ticks, recovered = codec.unpack(packed.flip(0), upper=512)
    assert torch.equal(recovered_ticks, ticks.flip(0))
    assert torch.allclose(recovered.flip(0), states, atol=1e-5, rtol=1e-5)
    ref = Context(ctx.givens)
    records = []
    last = 0
    for state, tick in zip(states, ticks.tolist(), strict=True):
        records.append(ref.encounter(state, tick - last))
        last = tick
    assert torch.allclose(
        codec.replay_contexts(recovered.flip(0), ticks), torch.stack(records), atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError, match="nondecreasing"):
        codec.replay_contexts(recovered, recovered_ticks)
    with pytest.raises(ValueError, match="positive clock gain"):
        codec.unpack(torch.zeros_like(packed), upper=512)


@pytest.mark.parametrize("ticks", [torch.tensor([-5]), torch.tensor([12.5]), torch.tensor([True])])
def test_occurrence_time_rejects_coordinates_the_reader_cannot_recover(ticks):
    codec = TemporalStateCodec(Context(Givens(seed=3)))
    states = torch.ones((1, 2048), dtype=torch.complex64)
    with pytest.raises(ValueError, match="nonnegative integer"):
        codec.encode(ticks)
    with pytest.raises(ValueError, match="nonnegative integer"):
        codec.pack(states, ticks)
    with pytest.raises(ValueError, match="nonnegative integer"):
        codec.encode(-1)
