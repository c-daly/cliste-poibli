"""Public association returns usable content without changing the continuing life."""

import json

from PIL import Image
import pytest
import torch

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.codecs.features import DensePercept
from cliste.core.tensors import content_digest
from cliste.core.snapshot_io import digest
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def populated(tmp_path, codec):
    home = tmp_path / "life"
    checkpoint = tmp_path / "codec.pt"
    mind, _, _ = persistence.birth(
        home,
        checkpoint,
        digest(checkpoint),
        max_patterns=8,
        score_threshold=1.0,
        margin_threshold=1.0,
    )
    mind.observe_batch([picture(1, 75, 93), picture(2, 96, 128)])
    mind.recall_episode(1)
    mind.hold()
    snapshot = persistence.save(home, mind)
    path = tmp_path / "unseen.png"
    Image.fromarray(picture(19, 101, 137).permute(1, 2, 0).numpy()).save(path)
    return home, snapshot, path


def home_files(home):
    return {str(path.relative_to(home)): digest(path) for path in home.rglob("*") if path.is_file()}


@pytest.mark.parametrize("aggregation", ["max", "mean", "heterogeneity"])
def test_unseen_native_input_returns_associations_without_changing_home(
    tmp_path, codec, monkeypatch, capsys, aggregation
):
    from cliste.life.visual import association

    home, snapshot, path = populated(tmp_path, codec)
    before = home_files(home)
    original = association.associate_image
    seen = []

    def inspect(mind, pixels, *, top_k, aggregation):
        seen.append((tuple(pixels.shape), top_k, aggregation))
        return original(mind, pixels, top_k=top_k, aggregation=aggregation)

    def fail(*args, **kwargs):
        raise AssertionError("a read-only association cannot save or require writable state")

    monkeypatch.setattr(association, "associate_image", inspect)
    monkeypatch.setattr(persistence, "require_writable", fail)
    monkeypatch.setattr(persistence, "save", fail)
    args = ["--home", str(home), "associate", str(path)]
    if aggregation != "max":
        args += ["--aggregation", aggregation]
    result = cli.main(args)
    assert json.loads(capsys.readouterr().out) == result
    assert seen == [((3, 101, 137), 3, aggregation)]
    assert result["aggregation"] == aggregation
    assert result["status"] == "associated"
    assert len(result["matches"]) == 2
    assert result["snapshot"] == snapshot
    assert result["input"] == str(path)
    assert "output" not in result
    assert home_files(home) == before


@pytest.mark.parametrize("aggregation", ["max", "mean", "heterogeneity"])
def test_export_is_reusable_vectors_and_actual_native_decodes(tmp_path, codec, capsys, aggregation):
    from cliste.life.visual.association import associate_image
    from cliste.life.media import load_native_image as load_image

    home, snapshot, path = populated(tmp_path, codec)
    mind, _, _ = persistence.load(home)
    before = home_files(home)
    expected = associate_image(mind, load_image(path), top_k=2, aggregation=aggregation)
    output = tmp_path / "outputs" / "associations"
    result = cli.main(
        [
            "--home",
            str(home),
            "associate",
            str(path),
            "--count",
            "2",
            "--output",
            str(output),
            "--aggregation",
            aggregation,
        ]
    )
    assert json.loads(capsys.readouterr().out) == result
    report = json.loads((output / "result.json").read_text())
    assert report.pop("episode_scores") == expected.metadata(include_scores=True)["episode_scores"]
    assert report == result
    state = torch.load(result["vectors"], weights_only=True)
    assert state["source_snapshot"] == snapshot
    assert state["source_home"] == str(home)
    assert state["association"] == expected.metadata(include_scores=True)
    assert len(state["contents"]) == len(result["images"]) == 2
    for saved, image, match in zip(state["contents"], result["images"], expected.matches):
        assert content_digest(saved) == content_digest(match.content.state())
        content = DensePercept(**saved)
        retained_codec = mind.perception.codec_for_content(content)
        pixels = retained_codec.model.decode(retained_codec.materialize_dense(content))
        expected_pixels = pixels.clamp(0, 1).mul(255).round().to(torch.uint8).cpu()
        assert torch.equal(load_image(image["path"]), expected_pixels)
        assert list(Image.open(image["path"]).size) in ([93, 75], [128, 96])
    assert home_files(home) == before


@pytest.mark.parametrize("count", ["0", "-1", "bad"])
def test_invalid_count_rejected_before_loading_home(tmp_path, count):
    with pytest.raises(SystemExit) as error:
        cli.main(["--home", str(tmp_path / "absent"), "associate", "input.png", "--count", count])
    assert error.value.code == 2


@pytest.mark.parametrize("existing", ["file", "directory", "dangling_symlink"])
def test_output_never_replaces_existing_path(tmp_path, existing):
    output = tmp_path / "answer"
    if existing == "file":
        output.write_text("preserved")
    elif existing == "directory":
        output.mkdir()
    else:
        output.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError, match="new directory"):
        cli.main(
            ["--home", str(tmp_path / "absent"), "associate", "input.png", "--output", str(output)]
        )
    if existing == "file":
        assert output.read_text() == "preserved"
    elif existing == "directory":
        assert output.is_dir() and not list(output.iterdir())
    else:
        assert output.is_symlink() and not output.exists()


def test_output_cannot_write_inside_home(tmp_path):
    home = tmp_path / "absent"
    with pytest.raises(ValueError, match="outside"):
        cli.main(["--home", str(home), "associate", "input.png", "--output", str(home / "answer")])
    assert not home.exists()


def test_export_failure_removes_partial_files_and_leaves_home_unchanged(
    tmp_path, codec, monkeypatch
):
    home, _, path = populated(tmp_path, codec)
    before = home_files(home)
    output = tmp_path / "failed"

    def fail(pixels, path):
        path.write_bytes(b"incomplete image")
        raise RuntimeError("injected export failure")

    monkeypatch.setattr(cli, "write_image", fail)
    with pytest.raises(RuntimeError, match="injected"):
        cli.main(["--home", str(home), "associate", str(path), "--output", str(output)])
    assert not output.exists()
    assert home_files(home) == before
