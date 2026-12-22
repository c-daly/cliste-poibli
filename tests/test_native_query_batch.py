"""Bounded matrix recall parity, producer safety and synchronous mutation refusal."""

from copy import deepcopy

import pytest
import torch

from cliste.codecs.vision import NativeModel
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.native.mind import NativeMind
from cliste.codecs.representation import dimension_vectors, region_count
from cliste.codecs.features import DensePercept
from cliste.native.versions import make_trial_manifest
from test_native_codec_versions import codec, execution, saved_variant  # noqa: F401
from test_native_working_operations import picture


def on_device(source, path, device):
    return FeatureCodec(NativeModel.load(path, expected_sha256=source.identity[1], device=device))


@pytest.fixture(params=["cpu", "cuda"])
def prepared(codec, tmp_path, request):  # noqa: F811
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA requires host execution binding")
    candidate = saved_variant(codec, tmp_path)
    original = on_device(codec, tmp_path / "codec.pt", request.param)
    candidate = on_device(candidate, tmp_path / "candidate.pt", request.param)
    # Exact acquired features ensure cleanup is exercised rather than merely requested.
    selected = original.features(picture(1)[None].to(original.device).float() / 255)[0]
    # The replacement is fixture setup before registering the frozen bank.
    initial = NativeMind(original, max_patterns=16, score_threshold=0.4, margin_threshold=0.02)
    initial.observe_batch([picture(1), picture(2), picture(3, 73, 121)])
    initial.bank.vectors[:16].copy_(selected[:16])
    initial.bank.slots[:16].copy_(torch.arange(16, device=original.device))
    initial.bank.n = 16
    manifest = make_trial_manifest(
        original,
        candidate,
        initial.bank.vectors[:16],
        initial.bank.slots[:16],
        protocol_sha256="a" * 64,
    )
    initial.enable_codec_trial(candidate, manifest)
    initial.observe_batch([picture(4), picture(5)])
    initial.recall_episode(0)
    initial.hold()
    return initial, candidate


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
    sequential = NativeMind.from_state(mind.codec, mind.state(), candidate_codec=candidate)
    selected = None if encoder == "default" else mind.codec
    replacement = None
    if cleanup == "caller_replacement":
        cleanup = "acquired"
        replacement = mind.bank.vectors[: mind.bank.n].roll(-1, 0)
    expected = []
    for local, visible in zip(pixels, visibility):
        search = sequential.search_query(
            local, visible, cleanup, diagnostic_codec=selected, replacement_vectors=replacement
        )
        expected.append(
            dict(
                vector=search.vector,
                policies={
                    p: sequential.apply_query(search, p) for p in ("baseline", "support_scaled")
                },
            )
        )
    mind.configure_recall_cache(cache)
    actual = mind.query_batch(
        pixels, visibility, cleanup, diagnostic_codec=selected, replacement_vectors=replacement
    )
    assert mind.recall_cache_info()["fingerprint_calls"] == 2
    for a, b in zip(actual, expected):
        if a["vector"] is None:
            assert b["vector"] is None
        else:
            assert byte_equal(a["vector"], b["vector"])
        for policy in a["policies"]:
            equivalent(a["policies"][policy], b["policies"][policy])
    assert content_digest(mind.state()) == content_digest(sequential.state())
    assert mind.last_query_vector is None and sequential.last_query_vector is None
    if cleanup != "none" and encoder == "original":
        assert actual[0]["policies"]["baseline"]["cleanup_matches"] > 0


def test_empty_zero_support_and_policy_order(codec):  # noqa: F811
    mind = NativeMind(codec)
    pixels, visibility = inputs()
    rows = mind.query_batch(pixels, visibility, acceptances=("support_scaled", "baseline"))
    assert list(rows[0]["policies"]) == ["support_scaled", "baseline"]
    assert rows[0]["policies"]["baseline"]["status"] == "empty"
    assert rows[-1]["policies"]["baseline"]["status"] == "insufficient"
    assert mind.working is None and mind.last_query_vector is None


def test_identical_episode_ties_keep_earlier_stable_candidate(codec):  # noqa: F811
    mind = NativeMind(codec, max_patterns=16)
    mind.observe_batch([picture(1), picture(1)])
    local = picture(1)
    batch = mind.query_batch(
        torch.stack([local, local]), torch.ones((2, 3, 80, 80), dtype=torch.bool)
    )
    for row in batch:
        for result in row["policies"].values():
            assert result["candidate"] == 0 and result["episode"] is None
            assert result["status"] == "ambiguous" and result["margin"] == 0


def test_matrix_scan_preserves_first_region_across_chunk_boundary(codec):  # noqa: F811
    mind = NativeMind(codec, max_patterns=16)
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
    mind.memory.append(percept)
    fingerprints = mind._recall_cache.fingerprint(mind.memory)
    expected = mind.search_vector(row)
    scores, regions, refinement = mind._scan_query_matrix(
        torch.stack([row, row]),
        torch.stack([row.norm(), row.norm()]),
        tuple(mind.memory.episodes),
        fingerprints,
    )
    assert expected["regions"] == [255] and regions == [[255], [255]]
    for actual in scores:
        assert abs(actual[0] - expected["scores"][0]) <= 1e-6


@pytest.mark.parametrize("change", ["numpy_alias", "producer", "replace_record", "switch_back"])
def test_batch_rejects_mutation_before_work_commit(prepared, monkeypatch, change):
    mind, _ = prepared
    pixels, visibility = inputs()
    before = content_digest(mind.working.content.state())
    original = mind._scan_query_matrix

    def disturbed(*args):
        result = original(*args)
        if change == "numpy_alias":
            alias = mind.memory.episodes[0]["packed"].numpy()
            alias.flat[0] = int(alias.flat[0]) ^ 1
        elif change == "producer":
            mind.memory.episodes[0]["checkpoint_sha256"] = "f" * 64
        elif change == "replace_record":
            mind.memory.episodes[0] = deepcopy(mind.memory.episodes[0])
        else:
            mind.select_acquisition("original")
            mind.select_acquisition("candidate")
        return result

    monkeypatch.setattr(mind, "_scan_query_matrix", disturbed)
    with pytest.raises(ValueError):
        mind.query_batch(pixels, visibility)
    assert content_digest(mind.working.content.state()) == before
    assert mind.last_query_vector is None


def test_batch_detects_mutation_before_call_even_with_warm_cache(prepared):
    mind, _ = prepared
    mind.configure_recall_cache(1024**2)
    pixels, visibility = inputs()
    mind.query_batch(pixels, visibility)
    mind.memory.episodes[0]["packed"].numpy().flat[0] ^= 1
    rows = mind.query_batch(pixels, visibility)
    assert mind.recall_cache_info()["invalidations"] > 0
    search = mind.search_query(pixels[0], visibility[0])
    equivalent(rows[0]["policies"]["baseline"], mind.apply_query(search))


@pytest.mark.parametrize(
    "damage", ["empty", "too_large", "bad_shape", "visibility", "policy", "cleanup"]
)
def test_invalid_batch_preserves_work(codec, damage):  # noqa: F811
    mind = NativeMind(codec, max_patterns=16)
    mind.observe(picture(1))
    before = content_digest(mind.state())
    pixels, visibility = inputs()
    options = {}
    if damage == "empty":
        pixels, visibility = pixels[:0], visibility[:0]
    elif damage == "too_large":
        pixels, visibility = pixels[:1].expand(17, -1, -1, -1), visibility[:1].expand(
            17, -1, -1, -1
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
        mind.query_batch(pixels, visibility, **options)
    assert content_digest(mind.state()) == before
