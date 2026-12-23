"""Association mechanics: unfamiliar cues still return owned remembered vectors."""

import json

import pytest
import torch

from cliste.life.visual.association import associate_image, associate_vectors, rescore
from cliste.codecs.features import DensePercept
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.codecs.representation import dimension_vectors, region_origins
from native_fixtures import codec, execution  # noqa: F401
from native_fixtures import picture, replace_visual_record

# ruff: noqa: F811


def vector(index, value=1):
    result = torch.zeros(64, dtype=torch.complex64)
    result[index] = value
    return result


def retain(mind, raw):
    values = raw[None] if raw.ndim == 1 else raw
    width = 64 + (len(values) - 1) * 48
    content = DensePercept(
        dimensions=dimension_vectors(64, width, mind.perception.codec.dim),
        overview=torch.zeros(mind.perception.codec.dim, dtype=torch.complex128),
        raw=values,
        state_sha256=mind.perception.identity[0],
        checkpoint_sha256=mind.perception.identity[1],
    )
    history = mind.perception.history
    history.append_records([history.pack_record(content)])


def associate(mind, values, **kwargs):
    return associate_vectors(mind, values, codec_identity=mind.perception.identity, **kwargs)


def test_unfamiliar_negative_and_tied_scores_return_memories_without_recognition_gate(
    codec,
):
    mind = create_visual_mind(codec, score_threshold=1.0, margin_threshold=1.0)
    retain(mind, vector(0))
    retain(mind, vector(1))
    retain(mind, -vector(2))
    result = associate(mind, -vector(0) - vector(1), top_k=9)
    assert result.status == "associated"
    assert [match.episode for match in result.matches] == [2, 0, 1]
    assert result.matches[0].score == 0
    assert result.matches[1].score == pytest.approx(-(0.5**0.5))
    assert result.matches[1].score == result.matches[2].score
    assert len(result.matches) == mind.size  # Requested count is bounded by experience.
    assert mind.working is None and mind.perception.last_query_vector is None


def test_all_region_pairs_have_deterministic_episode_input_and_memory_ties(codec):
    mind = create_visual_mind(codec)
    retain(mind, torch.stack([vector(0), vector(1), vector(1)]))
    retain(mind, torch.stack([vector(1), vector(1), vector(0)]))
    retain(mind, torch.stack([vector(2), vector(3), vector(2)]))
    query = torch.stack([vector(1), vector(0), vector(1)])
    origins = torch.tensor([[10, 20], [30, 40], [50, 60]], dtype=torch.int64)
    result = associate(mind, query, region_origins=origins)
    assert [(m.episode, m.query_region, m.memory_region) for m in result.matches] == [
        (0, 0, 1),
        (1, 0, 0),
        (2, 0, 0),
    ]
    assert result.matches[0].query_origin == (10, 20)
    assert result.matches[0].memory_origin == (0, 48)
    assert result.episode_scores[0] == dict(episode=0, score=1, query_region=0, memory_region=1)
    json.dumps(result.metadata(include_scores=True), allow_nan=False)


def test_ranked_candidates_match_independent_exhaustive_cosine(codec):
    mind = create_visual_mind(codec)
    generator = torch.Generator().manual_seed(721)
    for _ in range(5):
        retain(mind, torch.randn((4, 64), generator=generator, dtype=torch.complex64))
    query = torch.randn((19, 64), generator=generator, dtype=torch.complex64)
    query[0].zero_()  # A zero row cannot displace a finite negative similarity.
    result = associate(mind, query, top_k=4)
    independent = []
    for episode, record in enumerate(mind.perception.history.episodes):
        memory = mind.perception.history.dense_percept(record).raw
        similarities = (query[1:] @ memory.conj().T).real
        similarities /= query[1:].norm(dim=1)[:, None] * memory.norm(dim=1)[None]
        flat = int(similarities.argmax())
        qindex, mindex = divmod(flat, len(memory))
        independent.append((float(similarities[qindex, mindex]), episode, qindex + 1, mindex))
    independent.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    assert [(m.episode, m.query_region, m.memory_region) for m in result.matches] == [
        (episode, qindex, mindex) for _, episode, qindex, mindex in independent[:4]
    ]
    assert [m.score for m in result.matches] == pytest.approx(
        [score for score, *_ in independent[:4]], abs=1e-6
    )


def test_search_batches_are_bounded_and_fingerprints_once_at_each_boundary(codec, monkeypatch):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    calls, original = [], mind.perception._scan_query_matrix

    def scan(vectors, *args):
        calls.append(len(vectors))
        return original(vectors, *args)

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", scan)
    query = torch.stack([vector(0)] * 35)
    result = associate(mind, query)
    assert calls == [16, 16, 3]
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    assert result.matches[0].query_region == 0
    assert len(result.numerical_refinement) == 35


def test_memory_regions_after_first_256_row_chunk_remain_available(codec):
    mind = create_visual_mind(codec)
    raw = vector(0).repeat(257, 1)
    raw[256] = vector(1)
    retain(mind, raw)
    result = associate(mind, vector(1))
    assert result.matches[0].score == 1
    assert result.matches[0].memory_region == 256
    assert result.matches[0].memory_origin == (0, 256 * 48)


def test_cached_search_uses_current_memory_and_preserves_result(codec):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    retain(mind, vector(1))
    uncached = associate(mind, vector(0))
    mind.perception.configure_recall_cache(1 << 20)
    first = associate(mind, vector(0))
    second = associate(mind, vector(0))
    assert first.metadata() == second.metadata() == uncached.metadata()
    assert mind.perception.recall_cache_info()["hits"] > 0
    record = mind.perception.history.record_at(0)
    record["packed"].neg_()
    replace_visual_record(mind, 0, record)
    updated = associate(mind, vector(0))
    assert [match.episode for match in updated.matches] == [1, 0]
    assert mind.perception.recall_cache_info()["invalidations"] > 0


def test_every_native_image_region_is_searched_and_exported(codec, monkeypatch):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    pixels = picture(131, 197, seed=8)
    original, seen = codec.regions, []

    def regions(value):
        assert value is pixels  # No caller-side resizing or selected crop.
        for where, features, raw in original(value):
            seen.append((where.clone(), raw.cpu().clone()))
            yield where, features, raw

    monkeypatch.setattr(codec, "regions", regions)
    result = associate_image(mind, pixels)
    assert result.geometry == (131, 197)
    assert result.query_origins == tuple(map(tuple, region_origins(131, 197).tolist()))
    assert byte_equal(result.query_vectors, torch.cat([raw for _, raw in seen]))
    assert len(result.query_vectors) == 12
    assert mind.size == 1 and mind.working is None


def test_results_own_all_tensors_and_metadata(codec):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    query = vector(0)
    origins = torch.tensor([[3, 7]], dtype=torch.int64)
    result = associate(mind, query, region_origins=origins)
    before = content_digest(mind.memory.state())
    query.zero_()
    origins.zero_()
    assert result.query_vectors[0, 0] == 1 and result.query_origins == ((3, 7),)
    info = result.metadata(include_scores=True)
    info["matches"][0]["memory_origin"][0] = 999
    info["episode_scores"][0]["score"] = -99
    assert result.matches[0].memory_origin == (0, 0)
    assert result.episode_scores[0]["score"] == 1
    for field in ("raw", "dimensions", "overview"):
        getattr(result.matches[0].content, field).zero_()
    assert content_digest(mind.memory.state()) == before


def test_association_preserves_work_hold_scene_query_and_durable_state(codec):
    mind = create_visual_mind(codec)
    mind.observe(picture(80, 80, seed=2))
    mind.perception.query(picture(80, 80, seed=3), torch.ones((3, 80, 80), dtype=torch.bool))
    mind.hold()
    mind.perception.begin_scene_recall()
    mind.perception.observe_scene(
        picture(80, 80, seed=4), torch.ones((3, 80, 80), dtype=torch.bool)
    )
    mind.perception.query(picture(80, 80, seed=6), torch.ones((3, 80, 80), dtype=torch.bool))
    before = content_digest(mind.state())
    query_before = mind.perception.last_query_vector
    scene_before = content_digest(mind.perception.scene_recall_state())
    working, scene, scene_work = (
        mind.working,
        mind.perception._scene_recall,
        mind.perception._scene_owned_working,
    )
    result = associate_image(mind, picture(93, 81, seed=5))
    assert result.status == "associated"
    assert content_digest(mind.state()) == before
    assert content_digest(mind.perception.scene_recall_state()) == scene_before
    assert byte_equal(mind.perception.last_query_vector, query_before)
    assert mind.working is working and mind.perception._scene_recall is scene
    assert mind.perception._scene_owned_working is scene_work and mind.working_held


@pytest.mark.parametrize("kind", ["empty", "zero_query", "zero_memory", "empty_query"])
def test_only_absent_signal_or_absent_memory_returns_empty(codec, kind):
    mind = create_visual_mind(codec)
    query = vector(0)
    if kind != "empty":
        retain(mind, vector(0) if kind != "zero_memory" else vector(0, 0))
    if kind == "zero_query":
        query.zero_()
    if kind == "empty_query":
        query = torch.empty((0, 64), dtype=torch.complex64)
    result = associate(mind, query)
    assert result.status == ("empty_memory" if kind == "empty" else "no_signal")
    assert not result.matches
    json.dumps(result.metadata(include_scores=True), allow_nan=False)
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
def test_invalid_requested_count_is_an_input_error(codec, top_k):
    with pytest.raises(ValueError, match="positive integer"):
        associate(create_visual_mind(codec), vector(0), top_k=top_k)


def test_finite_vector_with_overflowing_norm_is_error_not_empty_association(codec):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    query = torch.full((64,), 1e38, dtype=torch.complex64)
    assert torch.isfinite(query).all()
    with pytest.raises(ValueError, match="norm must be finite"):
        associate(mind, query)
    assert mind.working is None and mind.perception.last_query_vector is None


def test_nonzero_vector_with_underflowing_norm_is_error_not_absent_signal(codec):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    query = vector(0, 1e-30)
    assert query.any() and query.norm() == 0
    with pytest.raises(ValueError, match="norm underflowed"):
        associate(mind, query)
    assert mind.working is None and mind.perception.last_query_vector is None


@pytest.mark.parametrize("damage", ["dtype", "dimension", "nan", "namespace", "origin"])
def test_invalid_vector_producer_or_geometry_is_an_error(codec, damage):
    mind = create_visual_mind(codec)
    values, identity, kwargs = vector(0), mind.perception.identity, {}
    if damage == "dtype":
        values = values.to(torch.complex128)
    elif damage == "dimension":
        values = values[:63]
    elif damage == "nan":
        values[0] = float("nan")
    elif damage == "namespace":
        identity = ("0" * 64, "1" * 64)
    else:
        kwargs["region_origins"] = torch.tensor([[-1, 0]], dtype=torch.int64)
    with pytest.raises(ValueError):
        associate_vectors(mind, values, codec_identity=identity, **kwargs)


@pytest.mark.parametrize("change", ["append", "history", "namespace"])
def test_memory_mutation_during_scan_is_rejected_before_result_returns(codec, monkeypatch, change):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    original = mind.perception._scan_query_matrix

    def scan(*args):
        result = original(*args)
        if change == "append":
            retain(mind, vector(1))
        elif change == "history":
            record = mind.perception.history.record_at(0)
            replace_visual_record(mind, 0, record)
        else:
            mind.perception._acquisition_generation += 1
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", scan)
    with pytest.raises(ValueError, match="changed during native association"):
        associate(mind, vector(0))
    assert mind.working is None and mind.perception.last_query_vector is None


def coverage_case(codec):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    retain(mind, vector(0) + vector(1))
    return mind, torch.stack([vector(0), vector(1)])


def test_mean_covers_all_regions_and_bounded_heterogeneity_changes_their_influence(
    codec,
):
    mind, query = coverage_case(codec)
    weighted = associate(
        mind, query, aggregation="heterogeneity", heterogeneity=torch.tensor([1.0, 0.0])
    )
    maximum = rescore(mind, weighted, aggregation="max")
    mean = rescore(mind, weighted, aggregation="mean")
    assert maximum.matches[0].episode == weighted.matches[0].episode == 0
    assert mean.matches[0].episode == 1
    assert maximum.matches[0].score == 1 and maximum.region_weights is None
    assert mean.matches[0].score == pytest.approx(2**-0.5)
    assert weighted.matches[0].score == pytest.approx(0.8)
    assert weighted.region_weights.tolist() == pytest.approx([0.8, 0.2])
    assert mean.region_weights.tolist() == [0.5, 0.5]
    for result in (maximum, mean, weighted):
        for match in result.matches:
            assert sum(item["weighted_score"] for item in match.contributions) == pytest.approx(
                match.score
            )
            assert len(match.contributions) == len(query)
            assert match.regional_score == float(result.regional_scores[:, match.episode].max())
            assert match.query_region == int(result.regional_scores[:, match.episode].argmax())
        json.dumps(result.metadata(include_scores=True), allow_nan=False)


def test_rescoring_shares_one_scan_and_preserves_owned_state(codec, monkeypatch):
    mind, query = coverage_case(codec)
    before = content_digest(mind.state())
    result = associate(
        mind, query, aggregation="heterogeneity", heterogeneity=torch.tensor([0.2, 0.9])
    )

    def no_search(*args, **kwargs):
        raise AssertionError("rescoring must not search again")

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", no_search)
    mean = rescore(mind, result, aggregation="mean")
    maximum = rescore(mind, result, aggregation="max")
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 6
    assert content_digest(mind.state()) == before
    assert byte_equal(mean.query_vectors, result.query_vectors)
    assert byte_equal(maximum.regional_scores, result.regional_scores)
    mean.query_vectors.zero_()
    mean.regional_scores.zero_()
    mean.heterogeneity.zero_()
    assert byte_equal(result.query_vectors, query)
    assert result.regional_scores.any() and result.heterogeneity.any()


@pytest.mark.parametrize(
    "field",
    ["query_vectors", "regional_scores", "regional_memory_regions", "heterogeneity"],
)
def test_rescoring_rejects_changed_owned_evidence(codec, field):
    mind, query = coverage_case(codec)
    result = associate(
        mind, query, aggregation="heterogeneity", heterogeneity=torch.tensor([0.1, 0.5])
    )
    getattr(result, field).reshape(-1)[0] += 1
    with pytest.raises(ValueError, match="evidence changed"):
        rescore(mind, result, aggregation="mean")


def test_rescoring_rejects_changed_or_different_memory(codec):
    mind, query = coverage_case(codec)
    result = associate(mind, query)
    other, _ = coverage_case(codec)
    with pytest.raises(ValueError, match="retained memory changed"):
        rescore(other, result, aggregation="mean")
    record = mind.perception.history.record_at(0)
    record["packed"].neg_()
    replace_visual_record(mind, 0, record)
    with pytest.raises(ValueError, match="retained memory changed"):
        rescore(mind, result, aggregation="mean")


@pytest.mark.parametrize("values", [[0.0, 0.0], [1e-8, 1e-7], [1e-6, 0.0], [0.7, 0.7]])
def test_small_or_equal_heterogeneity_reduces_to_equal_mean(codec, values):
    mind, query = coverage_case(codec)
    weighted = associate(
        mind, query, aggregation="heterogeneity", heterogeneity=torch.tensor(values)
    )
    mean = rescore(mind, weighted, aggregation="mean")
    assert weighted.region_weights.tolist() == [0.5, 0.5]
    assert weighted.episode_scores == mean.episode_scores


@pytest.mark.parametrize(
    "bad",
    [
        None,
        torch.tensor([0.1]),
        torch.tensor([-0.1, 0.5]),
        torch.tensor([1.1, 0.5]),
        torch.tensor([float("nan"), 0.5]),
        torch.ones(2, dtype=torch.float64),
    ],
)
def test_weighted_vector_input_requires_explicit_valid_heterogeneity(codec, bad):
    mind, query = coverage_case(codec)
    with pytest.raises(ValueError, match="heterogeneity requires"):
        associate(mind, query, aggregation="heterogeneity", heterogeneity=bad)


def test_vector_sum_is_never_used_to_infer_missing_heterogeneity(codec):
    mind, query = coverage_case(codec)
    result = associate(mind, query)
    assert result.heterogeneity is None
    with pytest.raises(ValueError, match="unbound feature heterogeneity"):
        rescore(mind, result, aggregation="heterogeneity")
    with pytest.raises(ValueError, match="only for heterogeneity"):
        associate(mind, query, heterogeneity=torch.zeros(2))
    with pytest.raises(ValueError, match="aggregation must"):
        associate(mind, query, aggregation="attention")


def test_image_heterogeneity_measures_unbound_slots_before_place_binding(codec, monkeypatch):
    mind, _ = coverage_case(codec)
    features = torch.ones((2, 64, 64), dtype=torch.complex64)
    features[1, ::2] = -1
    raw = codec.compose(features)

    def regions(pixels):
        yield torch.tensor([[0, 0], [0, 48]]), features, raw

    monkeypatch.setattr(codec, "regions", regions)
    result = associate_image(mind, picture(64, 112, seed=12), aggregation="heterogeneity")
    assert result.heterogeneity.tolist() == [0.0, 1.0]
    assert result.region_weights.tolist() == pytest.approx([0.2, 0.8])
    assert byte_equal(result.query_vectors, raw)


def test_image_variance_matches_independent_complex_squared_deviations(codec, monkeypatch):
    mind, _ = coverage_case(codec)
    original, expected = codec.regions, []

    def regions(pixels):
        for where, features, raw in original(pixels):
            values = features.cdouble()
            differences = values - values.mean(dim=1, keepdim=True)
            expected.append(
                (differences.real.square() + differences.imag.square()).mean((1, 2)).cpu()
            )
            yield where, features, raw

    monkeypatch.setattr(codec, "regions", regions)
    result = associate_image(mind, picture(93, 112, seed=2), aggregation="heterogeneity")
    assert torch.allclose(result.heterogeneity.double(), torch.cat(expected), rtol=0, atol=2e-7)
    weights = result.region_weights
    assert float(weights.sum()) == pytest.approx(1)
    assert float(weights.max() / weights.min()) <= 4


@pytest.mark.parametrize("aggregation", ["mean", "heterogeneity"])
def test_zero_query_rows_do_not_contribute_or_create_nan_scores(codec, aggregation):
    mind, _ = coverage_case(codec)
    query = torch.stack([vector(0, 0), vector(0)])
    kwargs = dict(heterogeneity=torch.tensor([1.0, 0.1])) if aggregation == "heterogeneity" else {}
    result = associate(mind, query, aggregation=aggregation, **kwargs)
    assert result.region_weights.tolist() == [0.0, 1.0]
    assert result.matches[0].score == 1
    assert len(result.matches[0].contributions) == 1
    assert result.matches[0].contributions[0]["query_region"] == 1
    query.zero_()
    empty = associate(mind, query, aggregation=aggregation, **kwargs)
    assert empty.status == "no_signal" and not empty.matches
    assert empty.region_weights.tolist() == [0.0, 0.0]


def test_score_matrix_respects_existing_explicit_resource_budget(codec):
    mind, query = coverage_case(codec)
    codec.model.max_vector_bytes = 2 * 2 * 12 - 1
    with pytest.raises(ValueError, match="score matrix exceeds max_vector_bytes"):
        associate(mind, query)


@pytest.mark.parametrize("aggregation", ["max", "mean", "heterogeneity"])
def test_empty_query_and_empty_memory_remain_explicit_under_each_scoring_rule(codec, aggregation):
    mind = create_visual_mind(codec)
    query = torch.empty((0, 64), dtype=torch.complex64)
    kwargs = dict(heterogeneity=torch.empty(0)) if aggregation == "heterogeneity" else {}
    result = associate(mind, query, aggregation=aggregation, **kwargs)
    assert result.status == "no_signal" and not result.matches
    assert result.regional_scores.shape == (0, 0)
    if aggregation != "max":
        assert result.region_weights.shape == (0,)
    kwargs = dict(heterogeneity=torch.zeros(1)) if aggregation == "heterogeneity" else {}
    result = associate(mind, vector(0), aggregation=aggregation, **kwargs)
    assert result.status == "empty_memory" and not result.matches
    assert result.regional_scores.shape == (1, 0)


@pytest.mark.parametrize("aggregation", ["mean", "heterogeneity"])
def test_equal_aggregate_scores_keep_episode_ties_and_region_provenance(codec, aggregation):
    mind = create_visual_mind(codec)
    retain(mind, vector(0))
    retain(mind, vector(1))
    query = torch.stack([vector(0), vector(1)])
    kwargs = dict(heterogeneity=torch.tensor([0.5, 0.5])) if aggregation == "heterogeneity" else {}
    first = associate(mind, query, aggregation=aggregation, **kwargs)
    reversed_query = associate(mind, query.flip(0), aggregation=aggregation, **kwargs)
    assert [item.episode for item in first.matches] == [0, 1]
    assert [item.episode for item in reversed_query.matches] == [0, 1]
    assert [item.score for item in first.matches] == [0.5, 0.5]
    assert [item.query_region for item in first.matches] == [0, 1]
    assert [item.query_region for item in reversed_query.matches] == [1, 0]
