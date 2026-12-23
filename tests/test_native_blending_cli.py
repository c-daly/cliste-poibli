"""The explicit blending interface uses native recall and validates saved provenance."""

import pytest
import torch
from PIL import Image

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.life.visual.blending import CandidateFeatures, encode_cue, query_blended
from cliste.core.tensors import content_digest
from cliste.core.snapshot_io import digest
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


@pytest.mark.parametrize("kind", ["merged", "raw"])
def test_saved_candidates_reach_durable_query(tmp_path, codec, kind):
    home = tmp_path / "life"
    checkpoint = tmp_path / "codec.pt"
    mind, _, _ = persistence.birth(home, checkpoint, digest(checkpoint), max_patterns=8)
    pixels = picture(12)
    visibility = torch.ones_like(pixels, dtype=torch.bool)
    mind.observe(pixels)
    persistence.save(home, mind)
    before = content_digest(mind.memory.state())
    cue = encode_cue(mind, pixels, visibility)
    handles, _ = mind.perception.bank.match(cue.features)
    chosen = (handles >= 0).nonzero().flatten()[:2]
    assert len(chosen)
    candidates = CandidateFeatures(mind.perception.bank, mind.perception._codec_namespace())
    candidates.admit(
        cue.features[chosen],
        handles[chosen],
        [
            dict(
                evidence_kind="sensory",
                observation_id="fixture",
                region_origin=[0, 0],
                feature_slot=int(slot),
            )
            for slot in chosen
        ],
    )
    saved = tmp_path / "candidates.pt"
    torch.save(candidates.state(), saved)
    image_path, mask_path = tmp_path / "input.png", tmp_path / "mask.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(image_path)
    Image.fromarray((visibility[0].byte() * 255).numpy()).save(mask_path)
    expected = query_blended(mind, pixels, visibility, 0.5, bank=candidates.combined_bank(kind))
    result = cli.main(
        [
            "--home",
            str(home),
            "query",
            str(image_path),
            str(mask_path),
            "--blend-alpha",
            "0.5",
            "--candidate-features",
            str(saved),
            "--candidate-kind",
            kind,
        ]
    )
    assert result["snapshot"]
    for key in ("episode", "candidate", "status", "matched_handles"):
        assert result[key] == expected[key]
    restored, _, _ = persistence.load(home)
    assert content_digest(restored.memory.state()) == before
    assert content_digest(torch.load(saved, weights_only=True)) == content_digest(
        candidates.state()
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--blend-alpha", "nan"],
        ["--blend-alpha", "1.1"],
        ["--blend-alpha", ".5", "--placement-search"],
        ["--candidate-features", "missing.pt"],
        ["--candidate-kind", "raw"],
    ],
)
def test_invalid_options_fail_before_opening_home(tmp_path, flags):
    with pytest.raises(SystemExit) as error:
        cli.main(["--home", str(tmp_path / "absent"), "query", "input.png", "mask.png", *flags])
    assert error.value.code == 2
