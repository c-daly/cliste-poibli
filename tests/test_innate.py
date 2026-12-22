import pytest
import torch

from cliste.codecs.innate import Innate, InnateNet, file_sha256


@pytest.fixture
def innate_file(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "innate-vision.pt"
    torch.save(InnateNet().state_dict(), path)
    return path


def test_meanings_are_unit_phasors_and_deterministic(innate_file):
    v = Innate.load(innate_file, file_sha256(innate_file), "cpu")
    squares = torch.rand(3, 64, 64, 3)
    a, b = v.meanings(squares), v.meanings(squares)
    assert a.shape == (3, 2048) and a.dtype == torch.complex64
    assert torch.allclose(a.abs(), torch.ones_like(a.abs()), atol=1e-5)
    assert torch.equal(a, b)


def test_innate_is_frozen(innate_file):
    v = Innate.load(innate_file, file_sha256(innate_file), "cpu")
    assert not any(p.requires_grad for p in v.net.parameters())
    before = {k: t.clone() for k, t in v.net.state_dict().items()}
    v.meanings(torch.rand(4, 64, 64, 3))  # batch norm must not update running statistics
    assert all(torch.equal(before[k], t) for k, t in v.net.state_dict().items())


def test_load_refuses_a_checksum_mismatch(innate_file):
    with pytest.raises(ValueError, match="checksum"):
        Innate.load(innate_file, "0" * 64, "cpu")


def test_paint_gives_pictures(innate_file):
    v = Innate.load(innate_file, file_sha256(innate_file), "cpu")
    pic = v.paint(v.meanings(torch.rand(2, 64, 64, 3)))
    assert pic.shape == (2, 64, 64, 3) and float(pic.min()) >= 0 and float(pic.max()) <= 1
