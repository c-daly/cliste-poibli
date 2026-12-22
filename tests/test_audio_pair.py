"""Check the codec contract with local weights. Trained output parity needs the real assets."""

import pytest
import torch

from cliste.codecs.audio import AudioCodec, AudioSpec
from cliste.codecs.audio_pair import AudioPair, contents, network
from cliste.core import Memory
from cliste.core.tensors import byte_equal


def test_pair_decodes_an_encoded_event_after_reload_and_rejects_mismatches(tmp_path):
    g = torch.Generator().manual_seed(472)
    ear = AudioCodec(AudioSpec(dim=2048), torch.zeros(40), torch.ones(40), 1.0)
    centers = torch.randn(6, 40, generator=g)
    basis = tmp_path / "centers.pt"
    decoder = tmp_path / "decoder.pt"
    projection = tmp_path / "projection.pt"
    torch.save(centers, basis)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        state = network().state_dict()
    torch.save(
        dict(encoder=contents(ear.projection), basis=contents(centers), state=state), decoder
    )
    args = dict(centers=basis, decoder=decoder)
    rng = torch.get_rng_state()
    pair = AudioPair(ear.configuration(), **args)
    assert torch.equal(rng, torch.get_rng_state())
    samples = torch.zeros(1, 8000, dtype=torch.int16)
    z = pair.encode(samples)
    assert byte_equal(z[0], ear.encode(samples[0]))
    memory = Memory()
    whole = memory.observe(z, ticks=50)
    memory.save(tmp_path / "life")
    recovered = Memory.load(tmp_path / "life").parts(whole)
    assert byte_equal(pair.decode(recovered), samples)
    with pytest.raises(ValueError, match="half-second"):
        pair.encode(samples.float())
    with pytest.raises(ValueError, match="acoustic event"):
        pair.decode(z[:, :-1])
    weights = -ear.projection
    data = dict(original=ear.identity, projection=weights, projection_sha256=contents(weights))
    torch.save(data, projection)
    with pytest.raises(ValueError, match="differ"):
        AudioPair(ear.configuration(), **args, projection=projection)
    torch.save({**data, "projection": ear.projection}, projection)
    with pytest.raises(ValueError, match="damaged"):
        AudioPair(ear.configuration(), **args, projection=projection)
    torch.save(-centers, basis)
    with pytest.raises(ValueError, match="differ"):
        AudioPair(ear.configuration(), **args)
