"""Public pattern queries remain read-only and export usable retained content."""

import json

from PIL import Image
import pytest
import torch

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.codecs.features import DensePercept
from cliste.core.tensors import content_digest
from cliste.life.media import load_native_image as load_image
from cliste.life.visual.perception import VisualPerception
from cliste.core.snapshot_io import digest
from test_native_association_cli import home_files, populated
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def acquired(tmp_path, codec):
    home = tmp_path / "life"
    checkpoint = tmp_path / "codec.pt"
    mind, _, _ = persistence.birth(home, checkpoint, digest(checkpoint), max_patterns=32)
    mind.perception.enable_recurrence()
    pixels = picture(7, 81, 93)
    mind.observe_batch([pixels, pixels])
    mind.recall_episode(0)
    mind.hold()
    snapshot = persistence.save(home, mind)
    query = tmp_path / "query.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(query)
    return home, query, snapshot


def test_explicit_enable_preserves_old_life_and_survives_restart(tmp_path, codec, capsys):
    home, _, _ = populated(tmp_path, codec)
    before, _, _ = persistence.load(home)
    frozen = content_digest(before.state())
    result = cli.main(["--home", str(home), "enable-recurrence"])
    assert json.loads(capsys.readouterr().out) == result
    after, _, name = persistence.load(home)
    assert content_digest(after.state()["base"]) == frozen
    assert after.perception.recurrence is not None and not after.perception.recurrence.occurrences
    assert result["earlier_memories_without_occurrences"] == 2
    assert result["snapshot"] == name
    files = home_files(home)
    with pytest.raises(ValueError, match="already enabled"):
        cli.main(["--home", str(home), "enable-recurrence"])
    assert home_files(home) == files


@pytest.mark.parametrize("slow", [False, True])
def test_query_preserves_snapshot_and_keeps_ordinary_results(
    tmp_path, codec, monkeypatch, capsys, slow
):
    home, query, snapshot = acquired(tmp_path, codec)
    files = home_files(home)

    def cannot_save(*args, **kwargs):
        raise AssertionError("read-only query tried to write its life")

    monkeypatch.setattr(persistence, "save", cannot_save)
    monkeypatch.setattr(persistence, "require_writable", cannot_save)
    if not slow:
        monkeypatch.setattr(VisualPerception, "associate_recurrence_alignment", cannot_save)
    arguments = ["--home", str(home), "associate-patterns", str(query), "--count", "1"]
    if slow:
        arguments.append("--sampling-search")
    result = cli.main(arguments)
    captured = capsys.readouterr()
    assert json.loads(captured.out) == result
    assert result["snapshot"] == snapshot
    assert result["methods"]["ordinary_pieces"]["scores"][0]["score"] > 0
    assert ("search_pieces" in result["methods"]) == slow
    if slow:
        assert result["alignment"]["query"]["phases"] == 64
        assert "64/64 alignments" in captured.err
    assert home_files(home) == files


def test_export_contains_actual_vectors_and_decodes_without_changing_home(tmp_path, codec, capsys):
    home, query, snapshot = acquired(tmp_path, codec)
    files = home_files(home)
    output = tmp_path / "results"
    result = cli.main(
        [
            "--home",
            str(home),
            "associate-patterns",
            str(query),
            "--sampling-search",
            "--count",
            "1",
            "--output",
            str(output),
        ]
    )
    assert json.loads(capsys.readouterr().out) == result
    assert json.loads((output / "result.json").read_text()) == result
    saved = torch.load(output / "candidates.pt", weights_only=True)
    assert saved["source_snapshot"] == snapshot
    assert saved["episodes"] and len(saved["episodes"]) == len(result["images"])
    mind, _, _ = persistence.load(home)
    for episode, raw, image in zip(
        saved["episodes"], saved["contents"], result["images"], strict=True
    ):
        content = DensePercept(**raw)
        expected = mind.perception.history.dense_percept(mind.perception.history.episodes[episode])
        assert content_digest(content.state()) == content_digest(expected.state())
        decoded = mind.perception.codec.model.decode(
            mind.perception.codec.materialize_dense(expected)
        )
        assert torch.equal(
            load_image(image["path"]), decoded.clamp(0, 1).mul(255).round().to(torch.uint8)
        )
    assert home_files(home) == files


@pytest.mark.parametrize("option", ["--count", "--min-support"])
def test_invalid_counts_fail_before_loading(tmp_path, option):
    with pytest.raises(SystemExit):
        cli.main(
            ["--home", str(tmp_path / "absent"), "associate-patterns", "input.png", option, "0"]
        )


@pytest.mark.parametrize("inside", [True, False])
def test_export_refuses_existing_or_home_paths(tmp_path, inside):
    home = tmp_path / "life"
    output = home / "results" if inside else tmp_path / "existing"
    if not inside:
        output.mkdir()
    with pytest.raises((ValueError, FileExistsError)):
        cli.main(["--home", str(home), "associate-patterns", "input.png", "--output", str(output)])


def test_export_failure_cleans_only_its_own_files(tmp_path, codec, monkeypatch):
    home, query, _ = acquired(tmp_path, codec)
    before = home_files(home)
    output = tmp_path / "failed"

    def fail(pixels, path):
        path.write_bytes(b"incomplete")
        raise RuntimeError("decode write failed")

    monkeypatch.setattr(cli, "write_image", fail)
    with pytest.raises(RuntimeError, match="decode write failed"):
        cli.main(["--home", str(home), "associate-patterns", str(query), "--output", str(output)])
    assert not output.exists()
    assert home_files(home) == before


def test_binary_mask_validation_preserves_life(tmp_path, codec):
    home, query, _ = acquired(tmp_path, codec)
    before = home_files(home)
    mask = tmp_path / "mask.png"
    Image.new("L", (93, 81), 127).save(mask)
    with pytest.raises(ValueError, match="black0"):
        cli.main(["--home", str(home), "associate-patterns", str(query), "--mask", str(mask)])
    assert home_files(home) == before


@pytest.mark.parametrize("size", [(1, 81), (93, 1), (1, 1), (94, 82)])
def test_mask_must_match_input_dimensions_without_broadcasting(tmp_path, codec, size):
    home, query, _ = acquired(tmp_path, codec)
    before = home_files(home)
    mask = tmp_path / "wrong-size.png"
    Image.new("L", size, 255).save(mask)
    with pytest.raises(ValueError, match="same dimensions"):
        cli.main(["--home", str(home), "associate-patterns", str(query), "--mask", str(mask)])
    assert home_files(home) == before


def test_export_keeps_supported_direct_association_with_negative_score(
    tmp_path, codec, monkeypatch
):
    home, query, _ = acquired(tmp_path, codec)
    before = home_files(home)

    def ranked(mind, *args, **kwargs):
        return dict(
            query={},
            direct=dict(status="matched", scores=[dict(episode=1, score=-0.25)]),
            pieces=dict(status="insufficient_support", scores=[dict(episode=0, score=0.0)]),
            arrangements=dict(status="insufficient_support", scores=[]),
        )

    monkeypatch.setattr(VisualPerception, "associate_recurrence", ranked)
    output = tmp_path / "negative"
    result = cli.main(
        ["--home", str(home), "associate-patterns", str(query), "--output", str(output)]
    )
    saved = torch.load(output / "candidates.pt", weights_only=True)
    assert saved["episodes"] == [1]
    assert [row["episode"] for row in result["images"]] == [1]
    assert home_files(home) == before
