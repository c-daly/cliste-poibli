"""Direct digital input and readback are independent of visual character learning."""

import pytest
import torch

from cliste import cli
from cliste.codecs.text import read_utf8, utf8_vectors
from cliste.native.language import tokenize_texts


@pytest.mark.parametrize("dim", [2048, 16384])
def test_roundtrip_across_unicode_boundaries_preserves_order_and_space(dim):
    text = "\ufeffCat cat.\r\n猫 👩🏽‍💻\x00   café  e\u0301\n\t"
    for source in ("", text, text.encode(), "a" * 254 + "🐈" * 8, "z" * 255):
        rows = utf8_vectors(source, dim=dim)
        assert rows.dtype == torch.complex64 and rows.shape[-1] == dim
        expected = source.decode() if isinstance(source, bytes) else source
        assert read_utf8(rows) == expected
    assert not torch.equal(utf8_vectors("cat", dim=dim), utf8_vectors("act", dim=dim))


def test_digital_whitespace_distinct_while_old_supplied_units_match():
    compact, wide = "Cat cat", "Cat  cat"
    batch = tokenize_texts([compact, wide])
    assert torch.equal(batch.tokens[0], batch.tokens[1])
    assert batch.forms[0] != batch.forms[1]
    assert not torch.equal(utf8_vectors(compact), utf8_vectors(wide))


@pytest.mark.parametrize(
    "bad", [b"\x80", b"\xc0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82", "\ud800", 2]
)
def test_malformed_input_is_explicit(bad):
    with pytest.raises(ValueError):
        utf8_vectors(bad)


def test_lost_or_uncertain_characters_are_not_guessed():
    left, right = utf8_vectors("dog"), utf8_vectors("cat")
    for vectors in (left + right, left * 0, left * float("nan"), left.real, left[:0], left[0]):
        with pytest.raises(ValueError):
            read_utf8(vectors)


def test_cli_cold_read_from_vectors_alone(tmp_path, capsys):
    source = tmp_path / "message"
    output = tmp_path / "signals"
    # A four-byte scalar cannot fit in the last octet of the first row.
    first, second = "a" * 30, "🐈Chloë  読む!\r\n"
    text = first + second
    source.write_bytes(text.encode())
    assert cli.main(["utf8", "--file", str(source), "--save", str(output)]) == 0
    assert capsys.readouterr().out == text
    saved = torch.load(output, weights_only=True)
    assert saved.shape == (2, 2048)
    assert torch.equal(saved, utf8_vectors(text, dim=2048))
    assert read_utf8(saved[:1]) == first
    assert read_utf8(saved[1:]) == second
    source.write_bytes(b"\xc0")
    assert cli.main(["utf8", "--vectors", str(output)]) == 0
    assert capsys.readouterr().out == text
    assert cli.main(["utf8", "--file", str(source)]) == 2
    assert cli.main(["utf8", "--text", "changed", "--save", str(output)]) == 2
    assert read_utf8(torch.load(output, weights_only=True)) == text
    assert cli.main(["utf8", "--vectors", str(source)]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("dim", [1024, 16384])
def test_cli_rejects_other_widths_even_when_decodable(tmp_path, capsys, dim):
    path = tmp_path / "other-width"
    rows = utf8_vectors("猫", dim=dim)
    assert read_utf8(rows) == "猫"
    torch.save(rows, path)
    assert cli.main(["utf8", "--vectors", str(path)]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "2048" in result.err
