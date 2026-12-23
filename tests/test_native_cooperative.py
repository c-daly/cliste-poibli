"""Connected recall routes on synthetic native fixtures, without scientific claims."""

from concurrent.futures import ThreadPoolExecutor
import json

from PIL import Image
import pytest
import torch

from native_fixtures import install_visual_records, replace_visual_record

from cliste.life.visual.sampling import cooperative_search
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.placement import OFFSETS
from cliste.life.visual.sampling import PHASES, sampling_search
from cliste.core.packing import quantize
from test_native_working_operations import codec, execution, picture  # noqa: F401

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def cue(partial=False):
    pixels = picture(17)
    visible = torch.ones_like(pixels, dtype=torch.bool)
    if partial:
        visible.zero_()
        # Exactly one original central receptive field, but no all-phase support.
        visible[:, 17:39, 17:39] = True
    return pixels, visible


def install_vector(mind, episode, vector):
    record = mind.perception.history.episodes[episode]
    record["packed"], record["scales"] = quantize(vector[None].expand(len(record["packed"]), -1), 8)
    replace_visual_record(mind, episode, record)


def prepared(codec, stage, *, mind=None):
    # The small fixture encoder has very similar features across phases. This
    # synthetic threshold separates an exact quantized phase vector from nearby
    # position-only vectors; no research threshold is changed.
    mind = mind or create_visual_mind(codec, max_patterns=16, score_threshold=0.99997)
    pixels, visible = cue(partial=stage == "placement")
    mind.observe(pixels)
    original = sampling_search(mind, pixels, visible)
    index = {
        "ordinary": 0,
        "placement": 1 + OFFSETS.index((-1, 1)),
        "sampling": 10 + 9 * PHASES.index((-3, 3)) + OFFSETS.index((-1, 1)),
    }[stage]
    install_vector(mind, 0, original["hypothesis_vectors"][index])
    mind.recall_episode(0)
    mind.hold()
    return mind, pixels, visible


def decision(evidence, stage, acceptance="baseline"):
    return evidence["arms"][stage]["policies"][acceptance]


@pytest.mark.parametrize(
    "stage,rows,scans",
    [("ordinary", 1, [1]), ("placement", 10, [1, 9]), ("sampling", 586, [1, 9, 576])],
)
def test_actual_early_stops_reuse_phase_zero_and_return_owned_state(
    codec, monkeypatch, stage, rows, scans
):
    mind, pixels, visible = prepared(codec, stage)
    mind.perception.begin_scene_recall()
    mind.perception.configure_recall_cache(1024**2)
    before, last = content_digest(mind.state()), mind.perception.last_query_vector
    encode_calls, search_calls = [], []
    features, scan = codec.features, mind.perception._scan_query_matrix

    def encode(images):
        encode_calls.append(len(images))
        return features(images)

    def search(vectors, *args, **kwargs):
        search_calls.append(len(vectors))
        return scan(vectors, *args, **kwargs)

    monkeypatch.setattr(codec, "features", encode)
    monkeypatch.setattr(mind.perception, "_scan_query_matrix", search)
    result = cooperative_search(mind, pixels, visible)
    expected_stages = ["ordinary", "placement", "sampling"][: len(scans)]
    assert result["mode"] == "cooperative" and result["acceptance"] == "baseline"
    assert result["selected_stage"] == stage
    assert result["stages_executed"] == expected_stages
    assert set(result["arms"]) == {*expected_stages, "cooperative"}
    assert result["arms"]["cooperative"]["selected_arms"] == {"baseline": stage}
    assert decision(result, "cooperative")["status"] == "accepted"
    assert result["hypothesis_vectors"].shape == (rows, codec.dim)
    assert result["hypothesis_scores"].shape == (rows, 1)
    assert len(result["hypotheses"]) == len(result["numerical_refinement"]) == rows
    assert search_calls == scans
    assert encode_calls == ([1] + [4] * 15 + [3] if stage == "sampling" else [1])
    assert result["statistics"]["encoded_phases"] == sum(encode_calls)
    assert result["statistics"]["search_batches"] == len(scans)
    assert set(result["timing"]["stage_seconds"]) == set(expected_stages)
    assert all(value >= 0 for value in result["timing"]["stage_seconds"].values())
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    assert content_digest(mind.state()) == before and mind.perception.last_query_vector is last
    response = result["responses"][0]
    assert (response.state_sha256, response.checkpoint_sha256) == codec.identity
    for name in ("raw", "overview", "dimensions"):
        getattr(response, name).zero_()
    assert content_digest(mind.state()) == before


def test_position_keeps_original_partial_support_when_sampling_cannot_operate(codec):
    mind, pixels, visible = prepared(codec, "placement")
    original = mind.perception.query_placements(pixels[None], visible[None])[0]
    result = cooperative_search(mind, pixels, visible)
    assert not result["common_support"].any()
    assert result["arms"]["placement"]["support"].sum() == 1
    assert decision(result, "ordinary")["status"] != "accepted"
    assert decision(result, "cooperative")["status"] == "accepted"
    assert result["selected_stage"] == "placement"
    assert "sampling" not in result["arms"]
    assert byte_equal(result["hypothesis_vectors"][1:10], original["hypothesis_vectors"])
    assert (
        result["arms"]["placement"]["placement"]["query_core_origin_in_memory_pixels"]
        == original["placement"]["query_core_origin_in_memory_pixels"]
    )


@pytest.mark.parametrize("stage", ["ordinary", "placement", "sampling"])
@pytest.mark.parametrize("acceptance", ["baseline", "support_scaled"])
def test_executed_stages_match_existing_standalone_paths(codec, stage, acceptance):
    mind, pixels, visible = prepared(codec, stage)
    comparison = sampling_search(mind, pixels, visible)
    ordinary = mind.perception.query(pixels, visible, acceptance=acceptance)
    placement = mind.perception.query_placements(
        pixels[None], visible[None], acceptances=(acceptance,)
    )[0]
    result = cooperative_search(mind, pixels, visible, acceptance=acceptance)
    expected = next(
        (
            name
            for name in ("ordinary", "placement", "sampling")
            if decision(comparison, name, acceptance)["status"] == "accepted"
        ),
        "sampling",
    )
    assert result["selected_stage"] == expected
    for name in result["stages_executed"]:
        actual, old = decision(result, name, acceptance), decision(comparison, name, acceptance)
        assert actual == old
        assert byte_equal(result["arms"][name]["vector"], comparison["arms"][name]["vector"])
        assert result["arms"][name]["placement"] == comparison["arms"][name]["placement"]
    keys = (
        "status",
        "episode",
        "candidate",
        "scores",
        "regions",
        "visible_features",
        "adjusted_top_score",
        "adjusted_margin",
    )
    assert {key: decision(result, "ordinary", acceptance)[key] for key in keys} == {
        key: ordinary[key] for key in keys
    }
    if "placement" in result["arms"]:
        assert {key: decision(result, "placement", acceptance)[key] for key in keys} == {
            key: placement["policies"][acceptance][key] for key in keys
        }


def test_sampling_stage_reports_original_query_geometry(codec):
    mind, pixels, visible = prepared(codec, "sampling")
    result = cooperative_search(mind, pixels, visible)
    location = result["arms"]["sampling"]["placement"]
    assert result["selected_stage"] == "sampling"
    assert location["sampling_offset"] == [-3, 3]
    assert location["offset_slots"] == [-1, 1]
    assert location["query_core_origin_in_memory_pixels"] == [-5, 5]


def test_first_accepted_memory_is_preserved_even_when_an_observer_wants_another(codec):
    mind, pixels, visible = prepared(codec, "ordinary")
    # A different episode fits a later phase. No observer's desired episode is
    # supplied to the operation, so it must preserve the ordinary acceptance.
    mind.observe(picture(22))
    comparison = sampling_search(mind, pixels, visible)
    install_vector(mind, 1, comparison["hypothesis_vectors"][10 + 9 * 23 + 8])
    result = cooperative_search(mind, pixels, visible)
    assert decision(result, "cooperative")["episode"] == 0
    assert result["stages_executed"] == ["ordinary"]
    assert result["statistics"]["encoded_phases"] == 1


def test_canceled_ordinary_sum_does_not_discard_rebinding_information(codec, monkeypatch):
    mind = create_visual_mind(codec, max_patterns=16, score_threshold=0.99)
    pixels, visible = cue()
    mind.observe(pixels)
    codes = torch.ones((64, codec.dim), dtype=torch.complex64)
    codes[18] = -1
    features = torch.zeros_like(codes)
    value = torch.arange(1, codec.dim + 1, dtype=torch.float32).to(torch.complex64)
    features[10], features[11] = value, -value
    monkeypatch.setattr(codec.model._net, "codes", lambda: codes)
    monkeypatch.setattr(
        codec, "features", lambda images: features[None].expand(len(images), -1, -1)
    )
    install_vector(mind, 0, -2 * value)
    result = cooperative_search(mind, pixels, visible)
    assert result["hypothesis_vectors"][0].norm() == 0
    assert decision(result, "ordinary")["status"] == "insufficient"
    assert result["selected_stage"] == "placement"
    assert decision(result, "cooperative")["status"] == "accepted"
    assert result["statistics"]["search_batches"] == 1


def test_each_competing_episode_uses_its_own_best_hypothesis(codec):
    mind = create_visual_mind(codec, max_patterns=16, score_threshold=0.99)
    pixels, visible = cue()
    mind.observe_batch([picture(1), picture(2)])
    comparison = sampling_search(mind, pixels, visible)
    for episode, offset in enumerate((1, 8)):
        install_vector(mind, episode, comparison["hypothesis_vectors"][1 + offset])
    result = cooperative_search(mind, pixels, visible)
    assert decision(result, "placement")["status"] == "ambiguous"
    assert result["arms"]["placement"]["episode_hypotheses"] == [2, 9]
    assert decision(result, "cooperative")["status"] == "ambiguous"
    assert not result["responses"]


def test_ties_keep_stage_hypothesis_region_and_episode_order(codec, monkeypatch):
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([picture(1), picture(2)])
    values = torch.ones((64, codec.dim), dtype=torch.complex64)
    monkeypatch.setattr(codec.model._net, "codes", lambda: values)
    monkeypatch.setattr(codec, "features", lambda images: values[None].expand(len(images), -1, -1))
    for episode in range(2):
        install_vector(mind, episode, values[0])
    result = cooperative_search(mind, *cue())
    assert result["stages_executed"] == ["ordinary", "placement", "sampling"]
    for stage, index in (("ordinary", 0), ("placement", 1), ("sampling", 10)):
        assert decision(result, stage)["status"] == "ambiguous"
        assert decision(result, stage)["candidate"] == 0
        assert decision(result, stage)["regions"] == [0, 0]
        assert result["arms"][stage]["episode_hypotheses"] == [index, index]


def test_hidden_pixels_and_query_batch_do_not_change_decisions(codec):
    mind, pixels, visible = prepared(codec, "sampling")
    visible[:, :8, :] = False
    visible[:, :, :8] = False
    before = cooperative_search(mind, pixels, visible, query_batch=72)
    after = cooperative_search(mind, pixels.masked_fill(~visible, 255), visible, query_batch=36)
    assert byte_equal(before["hypothesis_vectors"], after["hypothesis_vectors"])
    assert torch.allclose(
        before["hypothesis_scores"], after["hypothesis_scores"], atol=1e-6, rtol=0
    )
    assert torch.equal(before["hypothesis_regions"], after["hypothesis_regions"])
    assert before["stages_executed"] == after["stages_executed"]
    for name in before["arms"]:
        assert before["arms"][name]["policies"] == after["arms"][name]["policies"]


@pytest.mark.parametrize("kind", ["hidden", "empty", "zero"])
def test_degenerate_inputs_are_explicit_and_preserve_work(codec, monkeypatch, kind):
    mind = create_visual_mind(codec, max_patterns=16)
    pixels, visible = cue()
    if kind != "empty":
        mind.observe(pixels)
        mind.recall_episode(0)
        mind.hold()
    if kind == "hidden":
        visible.zero_()
    if kind == "zero":
        monkeypatch.setattr(
            codec,
            "features",
            lambda images: torch.zeros((len(images), 64, codec.dim), dtype=torch.complex64),
        )
    before = content_digest(mind.state())
    result = cooperative_search(mind, pixels, visible)
    assert decision(result, "cooperative")["status"] == (
        "empty" if kind == "empty" else "insufficient"
    )
    assert not result["responses"]
    assert result["statistics"]["search_batches"] == 0
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize("mutation", ["append", "owner", "bank", "codec"])
def test_final_guard_rejects_mutation_before_wrapper_commits(codec, monkeypatch, mutation):
    mind, pixels, visible = prepared(codec, "sampling")
    before = content_digest(mind.working.content.state())
    held = mind.working_held
    scan = mind.perception._scan_query_matrix
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        value = scan(*args, **kwargs)
        calls += 1
        if calls == 2:
            if mutation == "append":
                mind.perception.history.append_records([mind.perception.history.record_at(0)])
            elif mutation == "owner":
                install_visual_records(mind, mind.perception.history.episodes)
            elif mutation == "bank":
                mind.perception.bank.vectors[0, 0] *= 1j
            else:
                mind.perception._acquisition_generation += 1
        return value

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", changed)
    with pytest.raises(ValueError, match="changed during sampling"):
        mind.perception.query_cooperative(pixels, visible)
    assert content_digest(mind.working.content.state()) == before
    assert mind.working_held == held
    assert mind.perception.last_query_vector is None


@pytest.mark.parametrize("method", ["query_sampling", "query_cooperative"])
def test_wrapper_rejects_observation_between_completed_search_and_install(
    codec, monkeypatch, method
):
    from cliste.life.visual import sampling

    mind, pixels, visible = prepared(codec, "ordinary")
    mind.release()
    original = sampling._sampling_search
    with ThreadPoolExecutor(max_workers=1) as pool:

        def search(*args, **kwargs):
            evidence, view = original(*args, **kwargs)
            assert pool.submit(mind.observe, picture(22)).result(timeout=10) == 1
            return evidence, view

        monkeypatch.setattr(sampling, "_sampling_search", search)
        with pytest.raises(ValueError, match="changed during sampling search"):
            getattr(mind.perception, method)(pixels, visible)

    assert mind.size == 2 and mind.working.episode == 1
    assert mind.working_origin == "observed"
    assert content_digest(mind.working.content.state()) == content_digest(
        mind.perception.history.dense_percept_at(1).state()
    )
    assert mind.perception.last_query_vector is None


@pytest.mark.parametrize("stage", ["ordinary", "placement", "sampling"])
def test_wrapper_uses_actual_retained_content_and_preserves_held_and_default_query(codec, stage):
    mind, pixels, visible = prepared(codec, stage)
    baseline = restore_visual_mind(codec, mind.state())
    expected = content_digest(
        mind.perception.history.dense_percept(mind.perception.history.episodes[0]).state()
    )
    held = mind.working_held
    result = mind.perception.query_cooperative(pixels, visible)
    assert result["status"] == "accepted" and result["selected_stage"] == stage
    assert set(result["stage_results"]) == set(result["stages_executed"])
    assert content_digest(mind.working.content.state()) == expected
    assert mind.working_held == held
    assert mind.working.episode == 0 and mind.working_origin == "recalled"
    assert mind.perception.last_query_vector is not None
    assert mind.perception.query(pixels, visible) == baseline.perception.query(pixels, visible)
    assert byte_equal(mind.perception.last_query_vector, baseline.perception.last_query_vector)


def test_refused_wrapper_preserves_work_and_hold_across_restart(codec):
    mind = create_visual_mind(codec, max_patterns=16, score_threshold=1.0)
    mind.observe(picture(1))
    mind.recall_episode(0)
    mind.hold()
    before = content_digest(mind.state())
    result = mind.perception.query_cooperative(*cue())
    assert result["status"] != "accepted"
    assert result["stages_executed"] == ["ordinary", "placement", "sampling"]
    assert content_digest(mind.state()) == before
    restored = restore_visual_mind(codec, mind.state())
    assert content_digest(restored.state()) == before
    assert mind.perception.last_query_vector is not None


@pytest.mark.parametrize(
    "kwargs", [{"acceptance": "other"}, {"query_batch": 0}, {"encode_batch": 5}]
)
def test_invalid_settings_do_not_commit_any_state(codec, kwargs):
    mind, pixels, visible = prepared(codec, "ordinary")
    before = content_digest(mind.state())
    with pytest.raises(ValueError):
        mind.perception.query_cooperative(pixels, visible, **kwargs)
    assert content_digest(mind.state()) == before
    assert mind.perception.last_query_vector is None


@pytest.mark.parametrize("stage", ["ordinary", "placement", "sampling"])
def test_cuda_stages_match_existing_comparison_and_batching(codec, tmp_path, stage):
    if not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution binding")
    from cliste.codecs.vision import NativeModel
    from cliste.codecs.features import FeatureCodec

    cuda = FeatureCodec(
        NativeModel.load(tmp_path / "codec.pt", expected_sha256=codec.identity[1], device="cuda")
    )
    mind, pixels, visible = prepared(cuda, stage)
    reference = sampling_search(mind, pixels, visible)
    result = cooperative_search(mind, pixels, visible)
    alternate = cooperative_search(mind, pixels, visible, query_batch=36)
    assert result["selected_stage"] == stage == alternate["selected_stage"]
    assert byte_equal(result["hypothesis_vectors"], alternate["hypothesis_vectors"])
    assert torch.allclose(
        result["hypothesis_scores"], alternate["hypothesis_scores"], atol=1e-6, rtol=0
    )
    for name in result["stages_executed"]:
        actual, expected = decision(result, name), decision(reference, name)
        assert actual == decision(alternate, name)
        assert actual["scores"] == pytest.approx(expected["scores"], abs=1e-6)
        for key in ("status", "episode", "candidate", "regions"):
            assert actual[key] == expected[key]
        assert byte_equal(result["arms"][name]["vector"], reference["arms"][name]["vector"])
        assert result["arms"][name]["placement"] == reference["arms"][name]["placement"]


def test_cli_option_is_explicit_exclusive_and_raw_only(tmp_path):
    from cliste.life.visual.cli import _parser, main

    args = ["--home", str(tmp_path / "missing"), "query", "cue.png", "mask.png"]
    assert not _parser().parse_args(args).cooperative_search
    assert _parser().parse_args(args + ["--cooperative-search"]).cooperative_search
    for flag in ("--sampling-search", "--placement-search"):
        with pytest.raises(SystemExit):
            _parser().parse_args(args + ["--cooperative-search", flag])
    for flags in (["--cleanup", "acquired"], ["--blend-alpha", "0.5"]):
        with pytest.raises(SystemExit):
            main(args + ["--cooperative-search", *flags])


@pytest.mark.parametrize("stage", ["ordinary", "placement", "sampling"])
def test_cli_saves_and_renders_selected_stage_without_changing_held(codec, tmp_path, capsys, stage):
    from cliste.life.visual import cli
    from cliste.life.visual import persistence

    home = tmp_path / "native-home"
    mind, _, _ = persistence.birth(
        home,
        tmp_path / "codec.pt",
        codec.identity[1],
        max_patterns=16,
        score_threshold=0.99997,
    )
    mind, pixels, visible = prepared(codec, stage, mind=mind)
    expected = content_digest(
        mind.perception.history.dense_percept(mind.perception.history.episodes[0]).state()
    )
    held = mind.working_held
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
            "--cooperative-search",
            "--render",
            str(output),
        ]
    )
    assert result["status"] == "accepted" and result["selected_stage"] == stage
    assert json.loads(capsys.readouterr().out) == result
    assert output.is_file()
    restored, _, snapshot = persistence.load(home)
    assert snapshot == result["snapshot"]
    assert content_digest(restored.working.content.state()) == expected
    assert restored.working_held == held
