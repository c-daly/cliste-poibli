"""Sampling geometry and real native search on synthetic, non-research fixtures."""

import json

from PIL import Image
import pytest
import torch

from native_fixtures import install_visual_records, replace_visual_record

from cliste.codecs.visual_cues import eligible_features
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.placement import OFFSETS, central_support, compose_placements
from cliste.life.visual.sampling import (
    PHASES,
    common_phase_support,
    sampling_search,
    translated_inputs,
)
from cliste.core.packing import quantize
from test_native_working_operations import codec, execution, picture  # noqa: F401

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def populated(codec):
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([picture(1), picture(2)])
    mind.recall_episode(0)
    mind.hold()
    return mind


def cue():
    pixels = picture(17)
    return pixels, torch.ones_like(pixels, dtype=torch.bool)


def test_all_residues_and_exact_gather_never_wrap_or_expose_hidden_pixels():
    pixels, visible = cue()
    visible[:, 28:42, 41:60] = False
    fields, masks = translated_inputs(pixels, visible)
    assert PHASES[0] == (0, 0)
    assert len(set((y % 8, x % 8) for y, x in PHASES)) == 64
    for index, (dy, dx) in enumerate(PHASES):
        expected = torch.full_like(pixels, 128)
        expected_mask = torch.zeros_like(visible)
        y0, y1, x0, x1 = max(0, -dy), min(80, 80 - dy), max(0, -dx), min(80, 80 - dx)
        expected[:, y0:y1, x0:x1] = pixels[:, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        expected_mask[:, y0:y1, x0:x1] = visible[:, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        expected.masked_fill_(~expected_mask, 128)
        assert byte_equal(fields[index], expected)
        assert torch.equal(masks[index], expected_mask)
    changed = pixels.masked_fill(~visible, 255)
    other, other_masks = translated_inputs(changed, visible)
    assert byte_equal(other, fields) and torch.equal(other_masks, masks)


@pytest.mark.parametrize(
    "shift,expected", [((-3, -5), 12), ((-3, 5), 8), ((3, -5), 15), ((3, 5), 10)]
)
def test_common_partial_support_matches_independent_receptive_fields(shift, expected):
    pixels, visible = cue()
    visible[:] = False
    dy, dx = shift
    visible[:, 9 + dy : 71 + dy, 17 + dx : 63 + dx] = True
    _, masks = translated_inputs(pixels, visible)
    eligibility = eligible_features(masks)
    independent = torch.tensor(
        [
            [
                bool(mask[0, 1 + 8 * y : 23 + 8 * y, 1 + 8 * x : 23 + 8 * x].all())
                for y in range(8)
                for x in range(8)
            ]
            for mask in masks
        ]
    )
    assert torch.equal(eligibility, independent)
    common = common_phase_support(eligibility)
    assert int(eligibility[0].sum()) == 15
    assert int(common.sum()) == expected
    assert torch.equal(common, central_support(independent.all(0)))


def test_full_support_keeps_36_terms_and_empty_common_can_have_visible_original_terms():
    pixels, visible = cue()
    _, masks = translated_inputs(pixels, visible)
    assert int(common_phase_support(eligible_features(masks)).sum()) == 36
    visible[:] = False
    visible[:, 17:39, 17:39] = True
    _, masks = translated_inputs(pixels, visible)
    eligibility = eligible_features(masks)
    assert int(eligibility[0].sum()) == 1
    assert not common_phase_support(eligibility).any()


@pytest.mark.parametrize("delta", [(-3, -5), (3, 5), (-4, 3), (4, -3), (-8, 8), (8, -8)])
def test_real_encoder_exact_correspondence_for_both_signs_boundaries_and_slots(codec, delta):
    large = picture(33, 112, 112)
    memory = large[:, 16:96, 16:96].contiguous()
    dy, dx = delta
    query = large[:, 16 - dy : 96 - dy, 16 - dx : 96 - dx].contiguous()
    phase = tuple((value + 4) % 8 - 4 for value in delta)
    offset = tuple((s - d) // 8 for s, d in zip(phase, delta))
    assert offset in OFFSETS
    field, masks = translated_inputs(query, torch.ones_like(query, dtype=torch.bool), (phase,))
    support = central_support(eligible_features(masks)[0])
    features = codec.features(field.float() / 255)[0]
    expected = codec.features(memory[None].float() / 255)[0]
    slots = support.nonzero().flatten()
    destinations = (slots // 8 + offset[0]) * 8 + slots % 8 + offset[1]
    assert support.sum() == 36
    assert torch.allclose(features[slots], expected[destinations], atol=3e-6, rtol=3e-6)
    # The original query origin is corrected for the input gather as well as roles.
    assert [8 * o - s for o, s in zip(offset, phase)] == [-dy, -dx]


def test_comparison_preserves_state_and_original_query_arithmetic(codec):
    mind = populated(codec)
    mind.perception.begin_scene_recall()
    pixels, visible = cue()
    original, _ = mind.perception._encode_query(pixels, visible, "none", None)
    placement = compose_placements(
        codec.features(pixels[None].float() / 255)[0],
        codec.model._net.codes(),
        central_support(torch.ones(64, dtype=torch.bool)),
    )
    mind.perception.configure_recall_cache(1024**2)
    before, last = content_digest(mind.state()), mind.perception.last_query_vector
    result = sampling_search(mind, pixels, visible)
    assert content_digest(mind.state()) == before and mind.perception.last_query_vector is last
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    assert result["hypothesis_vectors"].shape == (586, codec.dim)
    assert result["hypothesis_scores"].shape == (586, 2)
    assert byte_equal(result["hypothesis_vectors"][0], original.cpu())
    assert byte_equal(result["hypothesis_vectors"][1:10], placement.cpu())
    assert byte_equal(result["hypothesis_vectors"][1:10], result["hypothesis_vectors"][10:19])
    assert result["statistics"]["encoded_phases"] == 64
    assert result["statistics"]["encoder_batches"] == 17
    assert result["statistics"]["max_query_batch"] <= 72
    for index in (0, 1, 9, 10, 18, 100, 585):
        scalar = mind.perception.search_vector(result["hypothesis_vectors"][index])
        assert scalar["regions"] == result["hypothesis_regions"][index].tolist()
        assert scalar["scores"] == pytest.approx(
            result["hypothesis_scores"][index].tolist(), abs=1e-6
        )
    assert result["arms"]["placement"]["policies"] == result["arms"]["matched"]["policies"]
    for name in ("ordinary", "placement", "matched", "sampling"):
        arm = result["arms"][name]
        rows = arm["hypothesis_indices"]
        best, local = result["hypothesis_scores"][rows].max(0)
        assert arm["episode_hypotheses"] == torch.tensor(rows)[local].tolist()
        assert arm["policies"]["baseline"]["scores"] == best.tolist()
    assert result["timing"]["total_seconds"] >= result["timing"]["encode_seconds"]


def test_hidden_values_do_not_change_full_search_or_support(codec):
    mind = populated(codec)
    pixels, visible = cue()
    visible[:] = False
    visible[:, 12:74, 22:68] = True
    before = sampling_search(mind, pixels, visible)
    after = sampling_search(mind, pixels.masked_fill(~visible, 0), visible)
    assert byte_equal(before["hypothesis_vectors"], after["hypothesis_vectors"])
    assert torch.equal(before["hypothesis_scores"], after["hypothesis_scores"])
    assert before["arms"]["sampling"]["policies"] == after["arms"]["sampling"]["policies"]
    assert int(before["arms"]["ordinary"]["support"].sum()) == 15
    assert int(before["arms"]["sampling"]["support"].sum()) == 10


def test_query_batch_parity_and_competing_episodes_use_their_own_best_hypotheses(
    codec, monkeypatch
):
    mind = populated(codec)
    pixels, visible = cue()
    calls = []
    original = mind.perception._scan_query_matrix

    def recorded(vectors, *args, **kwargs):
        calls.append((len(vectors), kwargs.get("query_batch")))
        return original(vectors, *args, **kwargs)

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", recorded)
    first = sampling_search(mind, pixels, visible, query_batch=72)
    assert calls == [(1, 72), (585, 72)]
    calls.clear()
    second = sampling_search(mind, pixels, visible, query_batch=17)
    assert calls == [(1, 17), (585, 17)]
    assert byte_equal(first["hypothesis_vectors"], second["hypothesis_vectors"])
    assert torch.allclose(
        first["hypothesis_scores"], second["hypothesis_scores"], atol=1e-6, rtol=0
    )
    assert torch.equal(first["hypothesis_regions"], second["hypothesis_regions"])
    for name in first["arms"]:
        assert first["arms"][name]["policies"] == second["arms"][name]["policies"]
    chosen = (10 + 9 * 7 + 1, 10 + 9 * 39 + 8)
    records = mind.perception.history.episodes
    for episode, index in enumerate(chosen):
        record = records[episode]
        vector = first["hypothesis_vectors"][index]
        record["packed"], record["scales"] = quantize(
            vector[None].expand(len(record["packed"]), -1), 8
        )
    install_visual_records(mind, records)
    result = sampling_search(mind, pixels, visible)
    arm = result["arms"]["sampling"]
    assert arm["episode_hypotheses"] == list(chosen)
    assert arm["policies"]["baseline"]["status"] == "ambiguous"
    assert arm["policies"]["baseline"]["margin"] < 0.001


def test_stable_phase_slot_region_episode_ties(codec, monkeypatch):
    mind = populated(codec)
    codes = torch.ones((64, codec.dim), dtype=torch.complex64)
    monkeypatch.setattr(codec.model._net, "codes", lambda: codes)
    monkeypatch.setattr(codec, "features", lambda pixels: codes[None].expand(len(pixels), -1, -1))
    records = mind.perception.history.episodes
    for record in records:
        record["packed"], record["scales"] = quantize(
            torch.full((len(record["packed"]), codec.dim), 36, dtype=torch.complex64), 8
        )
    install_visual_records(mind, records)
    result = sampling_search(mind, *cue())
    arm = result["arms"]["sampling"]
    assert arm["episode_hypotheses"] == [10, 10]
    assert arm["policies"]["baseline"]["regions"] == [0, 0]
    assert arm["placement"]["candidate_episode"] == 0
    assert arm["placement"]["sampling_offset"] == [0, 0]
    assert arm["placement"]["offset_slots"] == [0, 0]
    assert arm["policies"]["baseline"]["status"] == "ambiguous"


def test_true_fallback_stops_after_ordinary_acceptance_and_owns_recalled_content(
    codec, monkeypatch
):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels, visible = cue()
    mind.observe(pixels)
    vector, _ = mind.perception._encode_query(pixels, visible, "none", None)
    record = mind.perception.history.episodes[0]
    record["packed"], record["scales"] = quantize(vector[None].expand(len(record["packed"]), -1), 8)
    replace_visual_record(mind, 0, record)
    calls = []
    original = codec.features

    def recorded(images):
        calls.append(len(images))
        return original(images)

    monkeypatch.setattr(codec, "features", recorded)
    before = content_digest(mind.state())
    result = sampling_search(mind, pixels, visible, fallback_only=True, acceptances=("baseline",))
    assert calls == [1]
    assert result["arms"]["fallback"]["selected_arms"] == {"baseline": "ordinary"}
    assert set(result["arms"]) == {"ordinary", "fallback"}
    assert result["hypothesis_vectors"].shape == (1, codec.dim)
    assert result["responses"][0].checkpoint_sha256 == codec.identity[1]
    for key in ("dimensions", "overview", "raw"):
        getattr(result["responses"][0], key).zero_()
    assert content_digest(mind.state()) == before


def test_fallback_executes_search_after_refusal_and_reports_sampling_origin(codec):
    mind = create_visual_mind(codec, max_patterns=16, score_threshold=0.99)
    pixels, visible = cue()
    mind.observe(pixels)
    diagnosis = sampling_search(mind, pixels, visible)
    index = 10 + 9 * PHASES.index((-3, 3)) + OFFSETS.index((-1, 1))
    vector = diagnosis["hypothesis_vectors"][index]
    record = mind.perception.history.episodes[0]
    record["packed"], record["scales"] = quantize(vector[None].expand(len(record["packed"]), -1), 8)
    replace_visual_record(mind, 0, record)
    result = sampling_search(mind, pixels, visible, fallback_only=True, acceptances=("baseline",))
    assert result["arms"]["ordinary"]["policies"]["baseline"]["status"] != "accepted"
    assert result["arms"]["fallback"]["selected_arms"] == {"baseline": "sampling"}
    assert result["arms"]["fallback"]["policies"]["baseline"]["status"] == "accepted"
    placement = result["arms"]["sampling"]["placement"]
    assert placement["sampling_offset"] == [-3, 3]
    assert placement["offset_slots"] == [-1, 1]
    assert placement["query_core_origin_in_memory_pixels"] == [-5, 5]
    assert result["statistics"]["encoded_phases"] == 64


@pytest.mark.parametrize("kind", ["hidden", "narrow", "no_memory"])
def test_insufficient_common_support_and_empty_memory_are_explicit(codec, kind):
    mind = create_visual_mind(codec, max_patterns=16) if kind == "no_memory" else populated(codec)
    pixels, visible = cue()
    if kind != "no_memory":
        visible[:] = False
        if kind == "narrow":
            visible[:, 17:39, 17:39] = True
    before = content_digest(mind.state())
    result = sampling_search(mind, pixels, visible)
    assert result["arms"]["sampling"]["policies"]["baseline"]["status"] == (
        "empty" if kind == "no_memory" else "insufficient"
    )
    assert content_digest(mind.state()) == before
    if kind != "no_memory":
        assert result["statistics"]["encoded_phases"] == (1 if kind == "narrow" else 0)


@pytest.mark.parametrize("mutation", ["append", "owner", "bank", "namespace"])
def test_closing_guard_rejects_changes_without_installing_work(codec, monkeypatch, mutation):
    mind = populated(codec)
    original = mind.perception._scan_query_matrix
    before = content_digest(mind.working.content.state())
    calls = 0

    def disturbed(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            if mutation == "append":
                mind.perception.history.append_records([mind.perception.history.record_at(0)])
            elif mutation == "owner":
                install_visual_records(mind, mind.perception.history.episodes)
            elif mutation == "bank":
                mind.perception.bank.vectors[0, 0] *= 1j
            else:
                mind.perception._acquisition_generation += 1
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", disturbed)
    with pytest.raises(ValueError, match="changed during sampling"):
        sampling_search(mind, *cue())
    assert content_digest(mind.working.content.state()) == before
    assert mind.perception.last_query_vector is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"encode_batch": 5},
        {"encode_batch": True},
        {"query_batch": 0},
        {"query_batch": 577},
        {"fallback_only": True},
        {"acceptances": ("other",)},
    ],
)
def test_invalid_configuration_does_not_change_state(codec, kwargs):
    mind = populated(codec)
    before = content_digest(mind.state())
    with pytest.raises(ValueError):
        sampling_search(mind, *cue(), **kwargs)
    assert content_digest(mind.state()) == before


def test_workspace_bound_prevents_allocating_large_hypothesis_evidence(codec):
    mind = populated(codec)
    codec.model.max_vector_bytes = 1
    with pytest.raises(ValueError, match="workspace"):
        sampling_search(mind, *cue())


def test_zero_features_are_insufficient_not_nan_results(codec, monkeypatch):
    mind = populated(codec)
    monkeypatch.setattr(
        codec,
        "features",
        lambda pixels: torch.zeros((len(pixels), 64, codec.dim), dtype=torch.complex64),
    )
    result = sampling_search(mind, *cue())
    assert result["arms"]["sampling"]["policies"]["baseline"]["status"] == "insufficient"
    assert not result["responses"] and not result["statistics"]["search_batches"]


def test_nonfinite_features_are_execution_errors(codec, monkeypatch):
    mind = populated(codec)
    monkeypatch.setattr(
        codec,
        "features",
        lambda pixels: torch.full(
            (len(pixels), 64, codec.dim), float("nan"), dtype=torch.complex64
        ),
    )
    with pytest.raises(ValueError, match="nonfinite"):
        sampling_search(mind, *cue())


def test_native_wrapper_installs_retained_content_and_preserves_default_query(codec):
    mind = create_visual_mind(codec, max_patterns=16, score_threshold=0.99)
    pixels, visible = cue()
    mind.observe(pixels)
    diagnosis = sampling_search(mind, pixels, visible)
    vector = diagnosis["hypothesis_vectors"][10 + 9 * 23 + 8]
    record = mind.perception.history.episodes[0]
    record["packed"], record["scales"] = quantize(vector[None].expand(len(record["packed"]), -1), 8)
    replace_visual_record(mind, 0, record)
    mind.recall_episode(0)
    baseline = restore_visual_mind(codec, mind.state())
    expected = content_digest(mind.perception.history.dense_percept(record).state())
    result = mind.perception.query_sampling(pixels, visible)
    assert result["status"] == "accepted" and result["selected_arm"] == "sampling"
    assert content_digest(mind.working.content.state()) == expected
    assert mind.working.episode == 0 and mind.working_origin == "recalled"
    assert mind.perception.last_query_vector is not None
    assert mind.perception.query(pixels, visible) == baseline.perception.query(pixels, visible)
    assert byte_equal(mind.perception.last_query_vector, baseline.perception.last_query_vector)


def test_cli_selection_is_explicit_exclusive_and_raw_only(tmp_path):
    from cliste.life.visual.cli import _parser, main

    args = ["--home", str(tmp_path / "missing"), "query", "cue.png", "mask.png"]
    assert not _parser().parse_args(args).sampling_search
    assert _parser().parse_args(args + ["--sampling-search"]).sampling_search
    with pytest.raises(SystemExit):
        _parser().parse_args(args + ["--sampling-search", "--placement-search"])
    with pytest.raises(SystemExit):
        main(args + ["--sampling-search", "--cleanup", "acquired"])
    with pytest.raises(SystemExit):
        main(args + ["--sampling-search", "--blend-alpha", "0.5"])


def test_real_cli_saves_and_renders_sampling_response(codec, tmp_path, capsys):
    from cliste.life.visual import cli
    from cliste.life.visual import persistence

    home = tmp_path / "native-home"
    mind, _, _ = persistence.birth(
        home,
        tmp_path / "codec.pt",
        codec.identity[1],
        max_patterns=16,
        score_threshold=0.99,
    )
    pixels, visible = cue()
    mind.observe(pixels)
    diagnosis = sampling_search(mind, pixels, visible)
    index = 10 + 9 * PHASES.index((-3, 3)) + OFFSETS.index((-1, 1))
    vector = diagnosis["hypothesis_vectors"][index]
    record = mind.perception.history.episodes[0]
    record["packed"], record["scales"] = quantize(vector[None].expand(len(record["packed"]), -1), 8)
    replace_visual_record(mind, 0, record)
    expected = content_digest(mind.perception.history.dense_percept(record).state())
    mind.recall_episode(0)
    persistence.save(home, mind, intake=None)
    source, mask, output = tmp_path / "cue.png", tmp_path / "mask.png", tmp_path / "response.png"
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(source)
    Image.fromarray(visible[0].byte().numpy() * 255).save(mask)
    result = cli.main(
        [
            "--home",
            str(home),
            "query",
            str(source),
            str(mask),
            "--sampling-search",
            "--render",
            str(output),
        ]
    )
    assert result["status"] == "accepted" and result["selected_arm"] == "sampling"
    assert result["placement"]["query_core_origin_in_memory_pixels"] == [-5, 5]
    assert json.loads(capsys.readouterr().out) == result
    assert output.is_file()
    restored, _, snapshot = persistence.load(home)
    assert snapshot == result["snapshot"]
    assert content_digest(restored.working.content.state()) == expected


def test_cuda_sampling_matches_native_scalar_search(codec, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution binding")
    from cliste.codecs.vision import NativeModel
    from cliste.codecs.features import FeatureCodec

    cuda = FeatureCodec(
        NativeModel.load(tmp_path / "codec.pt", expected_sha256=codec.identity[1], device="cuda")
    )
    mind = populated(cuda)
    result = sampling_search(mind, *cue())
    for index in (0, 1, 9, 10, 100, 585):
        scalar = mind.perception.search_vector(result["hypothesis_vectors"][index])
        assert scalar["regions"] == result["hypothesis_regions"][index].tolist()
        assert scalar["scores"] == pytest.approx(
            result["hypothesis_scores"][index].tolist(), abs=1e-6
        )


def test_inner_query_blocks_match_separate_scans_and_reconstruct_each_memory_once(
    codec, monkeypatch
):
    from cliste.life.visual.history import NativeRecordRef
    from cliste.life.visual.recall_cache import MemoryView

    mind = populated(codec)
    result = sampling_search(mind, *cue())
    vectors = result["hypothesis_vectors"][1:]
    norms = torch.stack([vector.norm() for vector in vectors])
    view = MemoryView.capture(mind)
    records, fingerprints = view.records, view.fingerprints
    reconstructed = []
    decode = NativeRecordRef.decoded_regions

    def counted(record, start, stop):
        reconstructed.append(stop - start)
        return decode(record, start, stop)

    monkeypatch.setattr(NativeRecordRef, "decoded_regions", counted)
    actual = mind.perception._scan_query_matrix(
        vectors, norms, records, fingerprints, query_batch=72
    )
    # Both episodes are refined, once each: one initial and one refinement pass.
    assert len(reconstructed) == 2 * len(records)
    reconstructed.clear()
    expected = ([], [], [])
    for start in range(0, len(vectors), 72):
        old = mind.perception._scan_query_matrix(
            vectors[start : start + 72], norms[start : start + 72], records, fingerprints
        )
        for output, values in zip(expected, old):
            output.extend(values)
    assert len(reconstructed) == 9 * 2 * len(records)
    assert actual == expected
