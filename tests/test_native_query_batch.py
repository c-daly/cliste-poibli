"""Bounded matrix recall parity, producer safety and synchronous mutation refusal."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from native_fixtures import install_visual_records, replace_visual_record
from cliste.life.visual.recall_cache import MemoryView

from cliste.codecs.vision import NativeModel
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.codecs.representation import dimension_vectors, region_count
from cliste.codecs.features import DensePercept
from cliste.codecs.codec_versions import make_trial_manifest
from test_native_codec_versions import codec, execution, saved_variant  # noqa: F401
from test_native_working_operations import picture


def on_device(source, path, device):
    return FeatureCodec(NativeModel.load(path, expected_sha256=source.identity[1], device=device))


def prepare(base_codec, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution binding")
    candidate = saved_variant(base_codec, tmp_path)
    original = on_device(base_codec, tmp_path / "codec.pt", device)
    candidate = on_device(candidate, tmp_path / "candidate.pt", device)
    # Exact acquired features ensure cleanup is exercised rather than merely requested.
    selected = original.features(picture(1)[None].to(original.device).float() / 255)[0]
    # The replacement is fixture setup before registering the frozen bank.
    initial = create_visual_mind(
        original,
        max_patterns=16,
        score_threshold=0.4,
        margin_threshold=0.02,
    )
    initial.observe_batch([picture(1), picture(2), picture(3, 73, 121)])
    initial.perception.bank.vectors[:16].copy_(selected[:16])
    initial.perception.bank.slots[:16].copy_(torch.arange(16, device=original.device))
    initial.perception.bank.n = 16
    manifest = make_trial_manifest(
        original,
        candidate,
        initial.perception.bank.vectors[:16],
        initial.perception.bank.slots[:16],
        protocol_sha256="a" * 64,
    )
    initial.perception.enable_codec_trial(candidate, manifest)
    initial.observe_batch([picture(4), picture(5)])
    initial.recall_episode(0)
    initial.hold()
    return initial, candidate


@pytest.fixture(params=["cpu", "cuda"])
def prepared(codec, tmp_path, request):  # noqa: F811
    return prepare(codec, tmp_path, request.param)


def inputs():
    pixels = torch.stack([picture(1), picture(4), picture(88), picture(5)])
    visibility = torch.ones_like(pixels, dtype=torch.bool)
    visibility[1, :, :, :40] = False
    visibility[3] = False
    return pixels, visibility


def rank(result):
    return sorted(
        range(len(result["scores"])),
        key=lambda i: (
            -(result["scores"][i] if result["scores"][i] is not None else -float("inf")),
            i,
        ),
    )


def equivalent(left, right, allowance=1e-6):
    assert left.keys() == right.keys()
    tolerant = {"scores", "top_score", "margin", "adjusted_top_score", "adjusted_margin"}
    for key in left.keys() - tolerant:
        assert left[key] == right[key], key
    for key in tolerant:
        a, b = left[key], right[key]
        if isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                assert (x is None) == (y is None)
                if x is not None:
                    assert abs(x - y) <= allowance, (key, x, y)
        elif a is None:
            assert b is None
        else:
            assert abs(a - b) <= allowance, (key, a, b)
    assert rank(left) == rank(right)


@pytest.mark.parametrize("cleanup", ["none", "acquired", "caller_replacement"])
@pytest.mark.parametrize("encoder", ["default", "original"])
@pytest.mark.parametrize("cache", [0, 1024**2])
def test_batch_matches_sequential_vectors_decisions_and_work(prepared, cleanup, encoder, cache):
    mind, candidate = prepared
    pixels, visibility = inputs()
    sequential = restore_visual_mind(mind.perception.codec, mind.state(), candidate_codec=candidate)
    selected = None if encoder == "default" else mind.perception.codec
    replacement = None
    if cleanup == "caller_replacement":
        cleanup = "acquired"
        replacement = mind.perception.bank.vectors[: mind.perception.bank.n].roll(-1, 0)
    expected = []
    for local, visible in zip(pixels, visibility):
        search = sequential.perception.search_query(
            local, visible, cleanup, diagnostic_codec=selected, replacement_vectors=replacement
        )
        expected.append(
            dict(
                vector=search.vector,
                policies={
                    p: sequential.perception.apply_query(search, p)
                    for p in ("baseline", "support_scaled")
                },
            )
        )
    mind.perception.configure_recall_cache(cache)
    actual = mind.perception.query_batch(
        pixels, visibility, cleanup, diagnostic_codec=selected, replacement_vectors=replacement
    )
    assert mind.perception.recall_cache_info()["fingerprint_calls"] == 2
    for a, b in zip(actual, expected):
        if a["vector"] is None:
            assert b["vector"] is None
        else:
            assert byte_equal(a["vector"], b["vector"])
        for policy in a["policies"]:
            equivalent(a["policies"][policy], b["policies"][policy])
    assert content_digest(mind.state()) == content_digest(sequential.state())
    assert (
        mind.perception.last_query_vector is None
        and sequential.perception.last_query_vector is None
    )
    if cleanup != "none" and encoder == "original":
        assert actual[0]["policies"]["baseline"]["cleanup_matches"] > 0


def test_empty_zero_support_and_policy_order(codec):  # noqa: F811
    mind = create_visual_mind(codec)
    pixels, visibility = inputs()
    rows = mind.perception.query_batch(
        pixels, visibility, acceptances=("support_scaled", "baseline")
    )
    assert list(rows[0]["policies"]) == ["support_scaled", "baseline"]
    assert rows[0]["policies"]["baseline"]["status"] == "empty"
    assert rows[-1]["policies"]["baseline"]["status"] == "insufficient"
    assert mind.working is None and mind.perception.last_query_vector is None


def test_identical_episode_ties_keep_earlier_stable_candidate(codec):  # noqa: F811
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe_batch([picture(1), picture(1)])
    local = picture(1)
    batch = mind.perception.query_batch(
        torch.stack([local, local]), torch.ones((2, 3, 80, 80), dtype=torch.bool)
    )
    for row in batch:
        for result in row["policies"].values():
            assert result["candidate"] == 0 and result["episode"] is None
            assert result["status"] == "ambiguous" and result["margin"] == 0


def test_matrix_scan_preserves_first_region_across_chunk_boundary(codec):  # noqa: F811
    mind = create_visual_mind(codec, max_patterns=16)
    height, width = 1, 64 * 260
    count = region_count(height, width)
    assert count >= 260
    gen = torch.Generator().manual_seed(445)
    row = torch.complex(
        torch.randn(codec.dim, generator=gen), torch.randn(codec.dim, generator=gen)
    )
    values = torch.zeros((count, codec.dim), dtype=torch.complex64)
    values[255] = row
    values[256] = row
    percept = DensePercept(
        dimension_vectors(height, width, codec.dim),
        torch.ones(codec.dim, dtype=torch.complex128),
        values,
        *codec.identity,
    )
    mind.perception.history.append_records([mind.perception.history.pack_record(percept)])
    view = MemoryView.capture(mind)
    expected = mind.perception.search_vector(row)
    scores, regions, refinement = mind.perception._scan_query_matrix(
        torch.stack([row, row]),
        torch.stack([row.norm(), row.norm()]),
        view.records,
        view.fingerprints,
    )
    assert expected["regions"] == [255] and regions == [[255], [255]]
    for actual in scores:
        assert abs(actual[0] - expected["scores"][0]) <= 1e-6


@pytest.mark.parametrize("change", ["append", "producer", "owner"])
def test_batch_rejects_mutation_before_work_commit(prepared, monkeypatch, change):
    mind, _ = prepared
    pixels, visibility = inputs()
    before = content_digest(mind.working.content.state())
    original = mind.perception._scan_query_matrix

    def disturbed(*args):
        result = original(*args)
        if change == "append":
            mind.perception.history.append_records([mind.perception.history.record_at(0)])
        elif change == "producer":
            mind.perception.select_acquisition("original")
        else:
            install_visual_records(mind, mind.perception.history.episodes)
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", disturbed)
    with pytest.raises(ValueError):
        mind.perception.query_batch(pixels, visibility)
    assert content_digest(mind.working.content.state()) == before
    assert mind.perception.last_query_vector is None


def test_batch_rejects_codec_switch_back_before_work_commit(prepared, monkeypatch):
    mind, _ = prepared
    pixels, visibility = inputs()
    before = content_digest(mind.working.content.state())
    original = mind.perception._scan_query_matrix

    def disturbed(*args):
        result = original(*args)
        mind.perception.select_acquisition("original")
        mind.perception.select_acquisition("candidate")
        return result

    monkeypatch.setattr(mind.perception, "_scan_query_matrix", disturbed)
    with pytest.raises(ValueError):
        mind.perception.query_batch(pixels, visibility)
    assert content_digest(mind.working.content.state()) == before
    assert mind.perception.last_query_vector is None


@pytest.mark.parametrize("configuration", ["recurrence", "trial"])
def test_configuration_serializes_with_pending_visual_admission(
    codec,  # noqa: F811
    tmp_path,
    monkeypatch,
    configuration,
):
    mind = create_visual_mind(codec, max_patterns=16)
    visual = mind.perception
    candidate = saved_variant(codec, tmp_path)
    manifest = make_trial_manifest(
        codec, candidate, visual.bank.vectors[:0], visual.bank.slots[:0], protocol_sha256="a" * 64
    )
    original = visual.prepare_batch
    staged, release, attempted = Event(), Event(), Event()

    def prepare(*args, **kwargs):
        admission = original(*args, **kwargs)
        staged.set()
        assert release.wait(10)
        return admission

    def configure():
        attempted.set()
        if configuration == "recurrence":
            return visual.enable_recurrence()
        return visual.enable_codec_trial(candidate, manifest)

    monkeypatch.setattr(visual, "prepare_batch", prepare)
    with ThreadPoolExecutor(max_workers=2) as pool:
        observation = pool.submit(mind.observe, picture(5))
        try:
            assert staged.wait(10)
            change = pool.submit(configure)
            assert attempted.wait(10)
            with pytest.raises(TimeoutError):
                change.result(timeout=0.2)
        finally:
            release.set()
        assert observation.result(timeout=10) == 0
        if configuration == "trial":
            # Admission acquired the first bank. The formerly valid empty-bank
            # trial is now stale and must be rejected before installing it.
            with pytest.raises(ValueError, match="frozen original pattern bank"):
                change.result(timeout=10)
            assert visual.codec_trial_manifest is None
        else:
            change.result(timeout=10)
            assert visual.recurrence is not None

    assert visual.bank.n > 0 and mind.size == 1
    assert mind.working.episode == 0
    assert content_digest(restore_visual_mind(codec, mind.state()).state()) == content_digest(
        mind.state()
    )


def test_batch_detects_history_replacement_even_with_warm_cache(prepared):
    mind, _ = prepared
    mind.perception.configure_recall_cache(1024**2)
    pixels, visibility = inputs()
    mind.perception.query_batch(pixels, visibility)
    record = mind.perception.history.record_at(0)
    record["packed"].numpy().flat[0] ^= 1
    replace_visual_record(mind, 0, record)
    rows = mind.perception.query_batch(pixels, visibility)
    assert mind.perception.recall_cache_info()["invalidations"] > 0
    search = mind.perception.search_query(pixels[0], visibility[0])
    equivalent(rows[0]["policies"]["baseline"], mind.perception.apply_query(search))


@pytest.mark.parametrize(
    "damage", ["empty", "too_large", "bad_shape", "visibility", "policy", "cleanup"]
)
def test_invalid_batch_preserves_work(codec, damage):  # noqa: F811
    mind = create_visual_mind(codec, max_patterns=16)
    mind.observe(picture(1))
    before = content_digest(mind.state())
    pixels, visibility = inputs()
    options = {}
    if damage == "empty":
        pixels, visibility = pixels[:0], visibility[:0]
    elif damage == "too_large":
        pixels, visibility = (
            pixels[:1].expand(17, -1, -1, -1),
            visibility[:1].expand(17, -1, -1, -1),
        )
    elif damage == "bad_shape":
        pixels = pixels[:, :, :79]
    elif damage == "visibility":
        visibility = visibility.float()
    elif damage == "policy":
        options["acceptances"] = ("baseline", "invalid")
    else:
        options["cleanup"] = "invalid"
    with pytest.raises(ValueError):
        mind.perception.query_batch(pixels, visibility, **options)
    assert content_digest(mind.state()) == before
