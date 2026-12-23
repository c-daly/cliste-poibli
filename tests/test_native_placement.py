"""Bounded placement search semantics on synthetic fixtures, not research results."""

import json

from PIL import Image
import pytest
import torch

from native_fixtures import install_visual_records, replace_visual_record

from cliste.codecs.visual_cues import compose_visible, eligible_features
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.placement import OFFSETS, central_support, compose_placements
from cliste.core.packing import quantize
from test_native_working_operations import codec, execution, picture  # noqa: F401

# Imported fixture names intentionally appear as arguments.
# ruff: noqa: F811


def populated(codec):
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([picture(1), picture(2)])
    mind.recall_episode(0)
    return mind


def cue():
    pixels = picture(17)
    return pixels, torch.ones_like(pixels, dtype=torch.bool)


def nonworking(mind):
    return content_digest({key: value for key, value in mind.state().items() if key != "working"})


def test_explicit_rebinding_matches_scalar_formula_and_zero_native_sum(codec):
    pixels, visible = cue()
    features = codec.features(pixels[None].float() / 255)[0]
    codes = codec.model._net.codes()
    support = central_support(eligible_features(visible[None])[0])
    actual = compose_placements(features, codes, support)
    zero = compose_visible(codec, features[None], support[None])[0]
    assert byte_equal(actual[0], zero)
    # Independent summation deliberately uses individual row/column coordinates.
    for index, (dy, dx) in enumerate(OFFSETS):
        expected = torch.zeros(codec.dim, dtype=torch.complex128)
        for row in range(1, 7):
            for col in range(1, 7):
                expected += features[8 * row + col].to(torch.complex128) * codes[
                    8 * (row + dy) + col + dx
                ].to(torch.complex128)
        assert torch.allclose(actual[index].to(torch.complex128), expected, atol=8e-6, rtol=2e-6)
    assert int(support.sum()) == 36
    assert torch.equal(central_support(support), support)


@pytest.mark.parametrize("cleanup", ["none", "acquired", "caller_replacement"])
def test_zero_only_is_same_query_and_all_offsets_match_native_scalar_search(codec, cleanup):
    mind = populated(codec)
    pixels, visible = cue()
    before = nonworking(mind)
    mind.perception.configure_recall_cache(1024**2)
    replacement = None
    if cleanup == "caller_replacement":
        cleanup = "acquired"
        replacement = mind.perception.bank.vectors[: mind.perception.bank.n].roll(-1, 0)
    rows = mind.perception.query_placements(
        pixels[None],
        visible[None],
        cleanup,
        acceptances=("baseline", "support_scaled"),
        replacement_vectors=replacement,
    )
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    row = rows[0]
    for hypothesis, vector in enumerate(row["hypothesis_vectors"]):
        expected = mind.perception.search_vector(vector)
        assert expected["regions"] == row["hypothesis_regions"][hypothesis]
        for a, b in zip(expected["scores"], row["hypothesis_scores"][hypothesis]):
            assert a == pytest.approx(b, abs=1e-6)
    zero = mind.perception.query_placements(
        pixels[None], visible[None], cleanup, offsets=((0, 0),), replacement_vectors=replacement
    )[0]
    assert byte_equal(zero["vector"], row["hypothesis_vectors"][0])
    assert zero["policies"]["baseline"]["scores"] == pytest.approx(
        row["hypothesis_scores"][0], abs=1e-6
    )
    assert nonworking(mind) == before


def test_competing_episode_best_offsets_must_compete_before_acceptance(codec):
    mind = populated(codec)
    pixels, visible = cue()
    features = codec.features(pixels[None].float() / 255)[0]
    vectors = compose_placements(
        features, codec.model._net.codes(), central_support(torch.ones(64, dtype=torch.bool))
    )
    # Two different memories each match a different displacement almost perfectly.
    # Accepting either independently would conceal the ambiguity across memories.
    records = mind.perception.history.episodes
    for episode, offset in enumerate((1, 8)):
        record = records[episode]
        record["packed"], record["scales"] = quantize(
            vectors[offset][None].expand(len(record["packed"]), -1), 8
        )
    install_visual_records(mind, records)
    before = content_digest(mind.working.content.state())
    row = mind.perception.query_placements(pixels[None], visible[None])[0]
    result = row["policies"]["baseline"]
    assert row["episode_offsets"] == [1, 8]
    assert result["top_score"] > 0.999
    assert result["margin"] < 0.001
    assert result["status"] == "ambiguous" and result["episode"] is None
    assert content_digest(mind.working.content.state()) == before
    assert byte_equal(
        row["vector"], row["hypothesis_vectors"][row["episode_offsets"][result["candidate"]]]
    )


def test_stable_offset_region_and_episode_ties(codec, monkeypatch):
    mind = populated(codec)
    pixels, visible = cue()
    codes = torch.ones((64, codec.dim), dtype=torch.complex64)
    features = codes.clone()
    monkeypatch.setattr(codec.model._net, "codes", lambda: codes)
    monkeypatch.setattr(codec, "features", lambda _: features[None])
    records = mind.perception.history.episodes
    for record in records:
        record["packed"], record["scales"] = quantize(
            torch.full((len(record["packed"]), codec.dim), 36, dtype=torch.complex64), 8
        )
    install_visual_records(mind, records)
    row = mind.perception.query_placements(pixels[None], visible[None])[0]
    assert row["episode_offsets"] == [0, 0]
    assert row["policies"]["baseline"]["regions"] == [0, 0]
    assert row["placement"]["candidate_episode"] == 0
    assert row["placement"]["offset_slots"] == [0, 0]
    assert row["policies"]["baseline"]["status"] == "ambiguous"


def test_hidden_pixels_do_not_change_any_hypothesis(codec):
    mind = populated(codec)
    pixels, visible = cue()
    visible[:] = False
    visible[:, 9:71, 17:63] = True
    altered = pixels.masked_fill(~visible, 0)
    rows = mind.perception.query_placements(
        torch.stack([pixels, altered]), torch.stack([visible, visible])
    )
    assert rows[0]["support"].any()
    assert byte_equal(rows[0]["hypothesis_vectors"], rows[1]["hypothesis_vectors"])
    assert rows[0]["hypothesis_scores"] == rows[1]["hypothesis_scores"]
    assert rows[0]["placement"] == rows[1]["placement"]


def test_empty_support_and_empty_memory_have_explicit_no_answer(codec):
    mind = create_visual_mind(codec)
    pixels, visible = cue()
    rows = mind.perception.query_placements(
        torch.stack([pixels, pixels]), torch.stack([visible, torch.zeros_like(visible)])
    )
    assert rows[0]["policies"]["baseline"]["status"] == "empty"
    assert rows[0]["vector"] is not None and rows[0]["placement"] is None
    assert rows[1]["policies"]["baseline"]["status"] == "insufficient"
    assert rows[1]["hypothesis_vectors"] is None
    assert rows[1]["vector"] is None and mind.perception.last_query_vector is None
    assert mind.working is None


@pytest.mark.parametrize("mutation", ["append", "owner", "bank"])
def test_closing_check_rejects_mutation_before_working_commit(codec, monkeypatch, mutation):
    mind = populated(codec)
    pixels, visible = cue()
    before = content_digest(mind.working.content.state())
    original = mind.perception._scan_query_matrix

    def disturbed(*args):
        result = original(*args)
        if mutation == "append":
            mind.perception.history.append_records([mind.perception.history.record_at(0)])
        elif mutation == "owner":
            install_visual_records(mind, mind.perception.history.episodes)
        else:
            mind.perception.bank.vectors[0, 0] *= 1j
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", disturbed)
    with pytest.raises(ValueError, match="changed during placement"):
        mind.perception.query_placements(pixels[None], visible[None])
    assert content_digest(mind.working.content.state()) == before
    assert mind.perception.last_query_vector is None


def test_default_query_path_and_state_survive_opt_in_call(codec):
    mind = populated(codec)
    clone = restore_visual_mind(codec, mind.state())
    pixels, visible = cue()
    mind.perception.query_placements(pixels[None], visible[None])
    actual = mind.perception.query(pixels, visible)
    expected = clone.perception.query(pixels, visible)
    assert actual == expected
    assert byte_equal(mind.perception.last_query_vector, clone.perception.last_query_vector)
    assert nonworking(mind) == nonworking(clone)


@pytest.mark.parametrize("offsets", [(), ((2, 0),), ((0, 0), (0, 0)), ((True, 0),)])
def test_invalid_offsets_refuse_without_state_change(codec, offsets):
    mind = populated(codec)
    pixels, visible = cue()
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="offset"):
        mind.perception.query_placements(pixels[None], visible[None], offsets=offsets)
    assert content_digest(mind.state()) == before


def test_cli_opt_in_is_explicit_and_default_unchanged():
    from cliste.life.visual.cli import _parser

    args = ["--home", "/tmp/native", "query", "cue.png", "mask.png"]
    assert not _parser().parse_args(args).placement_search
    assert _parser().parse_args(args + ["--placement-search"]).placement_search


def test_accepted_placement_qualifies_offset_but_recalls_complete_original_episode(codec):
    mind = populated(codec)
    install_visual_records(mind, mind.perception.history.episodes[:1], times=mind.contexts[:1])
    pixels, visible = cue()
    features = codec.features(pixels[None].float() / 255)[0]
    vectors = compose_placements(
        features,
        codec.model._net.codes(),
        central_support(torch.ones(64, dtype=torch.bool)),
    )
    record = mind.perception.history.episodes[0]
    record["packed"], record["scales"] = quantize(
        vectors[8][None].expand(len(record["packed"]), -1), 8
    )
    replace_visual_record(mind, 0, record)
    before = nonworking(mind)
    mind.recall_episode(0)
    expected_content = content_digest(mind.working.content.state())
    result = mind.perception.query_placements(pixels[None], visible[None])[0]
    assert result["policies"]["baseline"]["status"] == "accepted"
    placement = result["placement"]
    assert placement["offset_slots"] == [1, 1]
    assert placement["query_core_origin_in_memory_pixels"] == [8, 8]
    assert placement["query_slots"][0] == 9 and placement["memory_slots"][0] == 18
    assert content_digest(mind.working.content.state()) == expected_content
    assert nonworking(mind) == before
    assert byte_equal(mind.perception.last_query_vector, vectors[8])


def test_real_cli_saves_opt_in_query_with_json_spatial_evidence(codec, tmp_path, capsys):
    from cliste.life.visual import cli
    from cliste.life.visual import persistence

    home = tmp_path / "native-home"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=16)
    mind.observe_batch([picture(1), picture(2)])
    persistence.save(home, mind, intake=None)
    pixels, visible = cue()
    source, mask = tmp_path / "query.png", tmp_path / "visibility.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(source)
    Image.fromarray(visible[0].byte().numpy() * 255).save(mask)
    result = cli.main(["--home", str(home), "query", str(source), str(mask), "--placement-search"])
    assert result["placement_offsets"] == [list(value) for value in OFFSETS]
    assert result["visible_features"] == 36
    assert result["original_visible_features"] == 64
    assert json.loads(capsys.readouterr().out) == result
    restored, _, snapshot = persistence.load(home)
    assert snapshot == result["snapshot"]
    assert nonworking(restored) == nonworking(mind)


def test_cuda_hypotheses_match_scalar_native_search(codec, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution binding")
    from cliste.codecs.vision import NativeModel
    from cliste.codecs.features import FeatureCodec

    cuda = FeatureCodec(
        NativeModel.load(tmp_path / "codec.pt", expected_sha256=codec.identity[1], device="cuda")
    )
    mind = populated(cuda)
    pixels, visible = cue()
    result = mind.perception.query_placements(pixels[None], visible[None])[0]
    for index, vector in enumerate(result["hypothesis_vectors"]):
        scalar = mind.perception.search_vector(vector)
        assert scalar["regions"] == result["hypothesis_regions"][index]
        assert scalar["scores"] == pytest.approx(result["hypothesis_scores"][index], abs=1e-6)


def test_cleanup_matches_original_eligible_rows_but_counts_only_common_support(codec, monkeypatch):
    mind = populated(codec)
    pixels, visible = cue()
    features = codec.features(pixels[None].float() / 255)[0]
    mind.perception.bank.vectors[:16].copy_(features[:16])
    mind.perception.bank.slots[:16].copy_(torch.arange(16))
    observed = []
    original = mind.perception.bank.match

    def recorded(features, *args):
        observed.append(len(features))
        return original(features, *args)

    monkeypatch.setattr(mind.perception.bank, "match", recorded)
    result = mind.perception.query_placements(pixels[None], visible[None], cleanup="acquired")[0]
    assert observed == [64]
    handles, _ = original(features)
    accepted = (handles >= 0) & result["support"]
    assert ((handles >= 0) & ~result["support"]).any()
    assert accepted.any()
    assert result["policies"]["baseline"]["cleanup_matches"] == int(accepted.sum())
    features[accepted] = mind.perception.bank.vectors[handles[accepted]]
    expected = compose_placements(features, codec.model._net.codes(), result["support"])
    assert byte_equal(expected, result["hypothesis_vectors"])
