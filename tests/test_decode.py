import pytest
import torch

from cliste.codecs.decode import decode
from cliste.codecs.patches import Encoder
from cliste.core.givens import Givens


def test_a_patch_decodes_back_to_itself():
    enc = Encoder(Givens(seed=2))
    gen = torch.Generator().manual_seed(1)
    pix = 0.1 + 0.8 * torch.rand(32, 16, generator=gen)
    s = torch.arange(32)
    out = decode(enc, enc.encode(pix, s), s)
    assert out.shape == (32, 16)
    assert float((out - pix).abs().mean()) <= 0.05


@pytest.mark.parametrize(
    "givens",
    [Givens.colour(seed=2), Givens(seed=2, channels=3, length2=6.0)],
    ids=["opponent eyes", "rgb eyes of older minds"],
)
def test_colours_come_back_as_those_colours(givens):
    enc = Encoder(givens)
    colours = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9], [0.5, 0.5, 0.5]])
    pix = colours[:, None, :].expand(4, 16, 3).reshape(4, 48)  # 16 pixels, channels last
    s = torch.tensor([0, 5, 100, 255])
    out = decode(enc, enc.encode(pix, s), s).reshape(4, 16, 3).mean(1)
    assert float((out - colours).abs().max()) <= 0.05


def test_a_bundle_decodes_near_what_it_absorbed():
    enc = Encoder(Givens(seed=2))
    gen = torch.Generator().manual_seed(3)
    base = 0.2 + 0.6 * torch.rand(1, 16, generator=gen)
    noisy = (base + 0.03 * torch.randn(20, 16, generator=gen)).clamp(0, 1)
    bundle = enc.encode(noisy, torch.full((20,), 7)).sum(0, keepdim=True)
    out = decode(enc, bundle, torch.tensor([7]))
    assert float((out - base).abs().mean()) <= 0.07


def test_nothing_to_decode():
    enc = Encoder(Givens())
    out = decode(enc, torch.zeros(0, 2048, dtype=torch.complex64), torch.zeros(0, dtype=torch.long))
    assert out.shape == (0, 16)


def test_candidate_search_is_sliced_and_matches():
    enc = Encoder(Givens(seed=2))
    gen = torch.Generator().manual_seed(5)
    pix = 0.1 + 0.8 * torch.rand(8, 16, generator=gen)
    s = torch.arange(8)
    out = decode(enc, enc.encode(pix, s), s, candidates=512)  # eight slices of 64
    assert float((out - pix).abs().mean()) <= 0.05


def test_more_starts_than_one_slice_is_refused_plainly():
    enc = Encoder(Givens(seed=2))
    v = torch.zeros(1, 2048, dtype=torch.complex64)
    with pytest.raises(ValueError, match="at most 64"):
        decode(enc, v, torch.zeros(1, dtype=torch.long), starts=65, candidates=512)
