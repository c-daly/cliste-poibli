"""Direct packed native readback and numerical search over common history."""

import gc
import weakref

import pytest
import torch

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.codecs.representation import dimension_vectors, region_count
from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.core import Memory
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember
from cliste.life.visual.history import (
    NativeHistoryRead,
    NativeHistoryStore,
    admit_native_encounters,
    read_native_encounter,
)
from cliste.life.visual import persistence
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.recall_cache import MemoryView
from cliste.life.visual.region_search import search_history_vector, search_history_vectors
from cliste.codecs.visual_storage import ENVELOPE, PackedArchive, PackedPerceptCodec
from native_fixtures import assert_state, execution, picture  # noqa: F401
from perception_reference import checkpoint_state


DIM = 2048


@pytest.fixture(scope="module")
def codec2048(tmp_path_factory):
    """Deterministic, untrained saved model for numerical reader parity only."""
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(DIM).float()
        net.load_state_dict(checkpoint_state(DIM), strict=False)
        original = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path_factory.mktemp("native-history-codec") / "model.pt"
    checksum = original.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum, device="cpu"))


def search_options(source):
    return dict(
        device="cpu",
        score_threshold=source.perception.spec.score_threshold,
        margin_threshold=source.perception.spec.margin_threshold,
    )


def assert_result(actual, expected):
    assert actual.keys() == expected.keys()
    for name in ("status", "candidate", "episode", "regions"):
        assert actual[name] == expected[name]
    for name in ("top_score", "margin"):
        a, b = actual[name], expected[name]
        if b is None:
            assert a is None
        else:
            assert a == pytest.approx(b, abs=1e-7, rel=0)
    assert len(actual["scores"]) == len(expected["scores"])
    for a, b in zip(actual["scores"], expected["scores"], strict=True):
        if b is None:
            assert a is None
        else:
            assert a == pytest.approx(b, abs=1e-7, rel=0)


def assert_record(adapter, source, row):
    original = source.record_at(row)
    expected = source.dense_percept_at(row)
    assert adapter.region_count_at(row) == len(original["packed"])
    assert_state(adapter.envelope_at(row), {key: original[key] for key in ENVELOPE})
    assert_state(adapter.packed_record_at(row), original)
    assert_state(adapter.dense_percept_at(row).state(), expected.state())
    assert byte_equal(adapter.decoded_regions_at(row, 1, 3), expected.raw[1:3])


def test_common_native_reader_matches_packed_frames_search_refinement_and_render(
    codec2048,
):
    codec = codec2048
    native = create_visual_mind(
        codec,
        seed=19,
        max_patterns=8,
        score_threshold=0.5,
        margin_threshold=0.0,
    )
    first = picture(73, 97, seed=131)
    second = picture(81, 113, seed=132)
    native.observe_batch([first, second, first], ticks=7, acquire=False)
    frozen_source = content_digest(native.state())
    common = native.memory
    packer = PackedPerceptCodec(codec, 8)
    records = [packer.pack_record(codec.encode_dense(pixels)) for pixels in (first, second, first)]
    packed = PackedArchive.from_records(packer, records)
    history = NativeHistoryRead(common.read_view(), codec)
    assert history.dim == DIM and len(history) == 3
    assert byte_equal(common.times, native.contexts)
    assert byte_equal(common.context.state()["vector"], native.context.state()["vector"])
    for row in range(len(history)):
        assert byte_equal(history.whole_at(row), common.whole_at(row))
        assert_record(history, packed, row)

    left = packed.dense_percept_at(0).raw[0]
    middle = packed.dense_percept_at(1).raw[1]
    vectors = torch.stack((left, middle, -left, torch.zeros_like(left)))
    scalar = [native.perception.search_vector(vector) for vector in vectors]
    actual_scalar = [
        search_history_vector(history, vector, **search_options(native)) for vector in vectors
    ]
    for actual, expected in zip(actual_scalar, scalar, strict=True):
        assert_result(actual, expected)
    assert scalar[0]["candidate"] == 0 and scalar[0]["status"] == "ambiguous"
    assert scalar[0]["margin"] == 0 and scalar[-1]["status"] == "insufficient"
    assert scalar[-2]["status"] == "below_threshold"

    original_view = MemoryView.capture(native)
    norms = torch.stack([vector.norm() for vector in vectors[:-1]])
    scores, regions, receipts = native.perception._scan_query_matrix(
        vectors[:-1],
        norms,
        original_view.records,
        original_view.fingerprints,
        query_batch=2,
    )
    results, refinements = search_history_vectors(
        history, vectors, query_batch=2, **search_options(native)
    )
    for index, result in enumerate(results[:-1]):
        assert_result(result, native.perception._ranked_result(scores[index], regions[index]))
        assert_result(result, scalar[index])
    assert refinements[:-1] == receipts
    assert refinements[0]["episodes"] > 0 and refinements[0]["chunks"] > 0
    assert_result(results[-1], scalar[-1])
    assert refinements[-1]["episodes"] == refinements[-1]["chunks"] == 0

    # Check that rendering the selected numerical candidate consumes the same
    # raw/placed vectors from both readers, without any original-pixel lookup.
    candidate = actual_scalar[1]["candidate"]
    old_dense = packed.dense_percept_at(candidate)
    new_dense = history.dense_percept_at(candidate)
    old_placed = codec.materialize_dense(old_dense)
    new_placed = codec.materialize_dense(new_dense)
    assert_state(vars(new_placed), vars(old_placed))
    assert byte_equal(codec.model.decode(new_placed), codec.model.decode(old_placed))
    assert content_digest(native.state()) == frozen_source

    # Full record and selected decoded regions are caller-owned.
    detached = history.packed_record_at(0)
    detached["packed"].zero_()
    detached["scales"].zero_()
    detached["dimensions"].zero_()
    detached["overview"].zero_()
    history.decoded_regions_at(0, 0, 2).zero_()
    history.dense_percept_at(0).raw.zero_()
    assert_record(history, packed, 0)

    following = picture(77, 102, seed=133)
    records.extend(packer.pack_record(codec.encode_dense(pixels)) for pixels in (following, second))
    packed = PackedArchive.from_records(packer, records)
    assert content_digest(native.state()) == frozen_source
    native.observe(following, ticks=2, acquire=False)
    native.observe(second, ticks=0, acquire=False)
    current = NativeHistoryRead(common.read_view(), codec)
    assert len(history) == 3 and len(current) == 5
    assert not history.view.is_current(common)
    assert byte_equal(common.times, native.contexts)
    assert byte_equal(common.context.state()["vector"], native.context.state()["vector"])
    for row in (3, 4):
        assert_record(current, packed, row)
        assert byte_equal(current.whole_at(row), common.whole_at(row))
    assert search_history_vectors(history, vectors, query_batch=2, **search_options(native)) == (
        results,
        refinements,
    )
    with pytest.raises(IndexError):
        history.dense_percept_at(3)
    for vector in vectors:
        assert_result(
            search_history_vector(current, vector, **search_options(native)),
            native.perception.search_vector(vector),
        )


def test_native_region_reader_and_search_materialize_only_bounded_subsets(codec2048, monkeypatch):
    codec = codec2048
    native = create_visual_mind(codec, max_patterns=8, score_threshold=0.5, margin_threshold=0.0)
    height, width = 1, 64 + 48 * 257
    count = region_count(height, width)
    assert count == 258
    cue = torch.randn(DIM, dtype=torch.complex64, generator=torch.Generator().manual_seed(183))
    rows = torch.zeros((count, DIM), dtype=torch.complex64)
    rows[255] = cue
    rows[256] = cue
    content = DensePercept(
        dimension_vectors(height, width, DIM),
        torch.ones(DIM, dtype=torch.complex128),
        rows,
        *codec.identity,
    )
    packer = PackedPerceptCodec(codec, 8)
    record = packer.pack_record(content)
    native.perception.history.append_records([record])
    common = native.memory
    whole = common.whole_at(0)
    history = NativeHistoryRead(common.read_view(), codec)
    assert history.region_count_at(0) == count
    assert byte_equal(history.whole_at(0), whole)
    source = packer.dense_percept(record).raw
    calls = []
    view_type = type(history.view)
    members = view_type.members

    def bounded(reader, wanted, *, start=0, stop=None):
        if reader is history.view:
            calls.append((start, stop))
            assert stop is not None and stop - start <= 256
        return members(reader, wanted, start=start, stop=stop)

    monkeypatch.setattr(view_type, "members", bounded)
    assert byte_equal(history.decoded_regions_at(0, 255, 257), source[255:257])
    assert (258, 260) in calls  # Three envelope members precede region ordinal 255.
    calls.clear()
    expected = native.perception.search_vector(cue)
    result = search_history_vector(history, cue, **search_options(native))
    assert_result(result, expected)
    assert result["status"] == "accepted" and result["regions"] == [255]
    assert (3, 259) in calls and (259, 261) in calls
    calls.clear()
    batch, refinement = search_history_vectors(
        history, torch.stack((cue, cue)), **search_options(native)
    )
    assert batch == [result, result]
    assert all(receipt["chunks"] >= 2 for receipt in refinement)
    assert (3, 259) in calls and (259, 261) in calls
    for start, stop in ((-1, 1), (1, 0), (0, count + 1), (True, 2), (0, 1.5)):
        with pytest.raises(ValueError):
            history.decoded_regions_at(0, start, stop)


def test_direct_eight_bit_scan_rejects_other_precision_but_historical_readback_preserves_it(
    codec2048,
):
    codec = codec2048
    packer = PackedPerceptCodec(codec, 4)
    memory = Memory()
    dense = codec.encode_dense(picture(73, 97, seed=139))
    record = packer.pack_record(dense)
    (whole,) = admit_native_encounters(memory, packer, [dense])
    view = NativeHistoryRead(memory.read_view(), codec)
    assert_state(view.envelope_at(0), {key: record[key] for key in ENVELOPE})
    assert_state(
        read_native_encounter(memory, whole).state(),
        packer.dense_percept(record).state(),
    )
    with pytest.raises(ValueError, match="direct eight-bit"):
        view.decoded_regions_at(0, 0, 1)
    with pytest.raises(ValueError, match="direct eight-bit"):
        view.packed_record_at(0)


def test_native_reader_rejects_incompatible_producer_and_non_native_history(codec2048):
    codec = codec2048
    native = create_visual_mind(codec, max_patterns=8)
    native.observe(picture(73, 97, seed=181), acquire=False)
    members = native.memory.members(native.memory.whole_at(0))
    altered = tuple(
        VectorMember(member.value, member.representation, ("a" * 64, "b" * 64))
        for member in members
    )
    memory = Memory()
    memory.observe(altered, projection=altered[2])
    with pytest.raises(ValueError):
        NativeHistoryRead(memory.read_view(), codec).packed_record_at(0)
    non_native = Memory()
    non_native.observe(torch.ones(DIM, dtype=torch.complex64))
    with pytest.raises(ValueError):
        NativeHistoryRead(non_native.read_view(), codec).dense_percept_at(0)


def test_mixed_history_visual_candidates_keep_actual_indices_and_capture(codec2048):
    codec = codec2048
    mind = create_visual_mind(codec, max_patterns=8)
    ordinary = torch.ones(DIM, dtype=torch.complex64)
    first = mind.memory.observe(ordinary)
    assert mind.observe(picture(73, 97, seed=187), acquire=False) == 1
    appearance = mind.memory.whole_at(1)
    # Referencing an appearance is a relationship, never another visual appearance.
    opaque = VectorMember(ordinary * 1j, "test:sensor", ("source",))
    association = mind.memory.observe([appearance, opaque, [ordinary]], projection=appearance)
    assert mind.observe(picture(73, 97, seed=188), acquire=False) == 3
    reader = mind.perception.history.read_view()
    records = mind.perception.history.records_in_view(reader)
    assert len(reader) == 4 and reader.eligible_indices == (1, 3)
    assert tuple(record.index for record in records) == (1, 3)
    assert byte_equal(reader.whole_at(1), appearance)
    assert reader.view.occurrence_index(first) == 0
    assert reader.view.occurrence_index(association) == 2
    structural = reader.view.members(association)[2]
    assert isinstance(structural, torch.Tensor)
    assert reader.view.occurrence_index(structural) is None
    metadata = reader.view.occurrence_member_metadata(2)
    assert metadata[0] is None and metadata[2] is None
    assert metadata[1] is not None and metadata[1].representation == opaque.representation
    assert metadata[1].packed_bits is None and not metadata[1].residual
    captured = MemoryView.capture(mind)
    assert captured.indices == (1, 3) and captured.row_count == 4
    assert captured.record_at(3).index == 3
    with pytest.raises(ValueError, match="does not contain a native visual encounter"):
        captured.record_at(2)
    mind.memory.observe(ordinary, ticks=0)
    assert not captured.current(mind)
    assert captured.indices == (1, 3) and captured.row_count == 4
    newer = MemoryView.capture(mind)
    assert newer.indices == (1, 3) and newer.row_count == 5
    assert captured.record_at(1).cache_key == newer.record_at(1).cache_key


def test_eligibility_refuses_incomplete_claim_instead_of_ignoring_it(codec2048):
    codec = codec2048
    mind = create_visual_mind(codec, max_patterns=8)
    mind.observe(picture(73, 97, seed=190), acquire=False)
    visual = mind.memory.members(mind.memory.whole_at(0))
    # Omit all but one native geometry constituent while supplying a valid
    # common projection. Memory can retain it, the visual profile must refuse it.
    assert isinstance(visual[0], VectorMember)
    generic = torch.ones(DIM, dtype=torch.complex64)
    mind.memory.observe([generic, visual[0]], projection=generic)
    with pytest.raises(ValueError, match="represented native encounter members"):
        mind.perception.history.records_in_view()
    with pytest.raises(ValueError, match="represented native encounter members"):
        mind.state()
    with pytest.raises(ValueError, match="represented native encounter members"):
        create_visual_mind(codec, memory=mind.memory, max_patterns=8)


def test_live_batch_hold_recall_and_snapshot_continuation(codec2048, tmp_path):
    checkpoint = tmp_path / "codec.pt"
    checksum = codec2048.model.save(checkpoint)
    settings = dict(seed=19, max_patterns=8, score_threshold=0.5, margin_threshold=0.0)
    home = tmp_path / "common-life"
    common, _, _ = persistence.birth(home, checkpoint, checksum, **settings)
    sequential = create_visual_mind(common.perception.codec, **settings)
    first = picture(73, 97, seed=201)
    second = picture(81, 113, seed=202)
    third = picture(77, 102, seed=203)
    assert common.observe_batch([first, second], ticks=7) == [0, 1]
    sequential.observe(first, ticks=7)
    sequential.observe(second, ticks=7)
    for life in (common, sequential):
        assert isinstance(life.memory, Memory)
        assert life.perception.history.history is life.memory
        life.recall_episode(0)
        life.hold()
    assert_state(common.state(), sequential.state())
    held = content_digest(common.working.content.state())
    for life in (common, sequential):
        life.advance(13)
    assert common.observe_batch([third, second], ticks=0, acquire=False) == [2, 3]
    sequential.observe(third, ticks=0, acquire=False)
    sequential.observe(second, ticks=0, acquire=False)
    assert_state(common.state(), sequential.state())
    assert content_digest(common.working.content.state()) == held
    for life in (common, sequential):
        life.release()
        life.recall_episode(2)
    assert_state(common.state(), sequential.state())
    assert byte_equal(common.perception.render_working(), sequential.perception.render_working())

    cue = sequential.perception.history.dense_percept_at(2).raw[0]
    assert_result(common.perception.search_vector(cue), sequential.perception.search_vector(cue))
    assert_result(common.perception.recall_vector(cue), sequential.perception.recall_vector(cue))
    assert_state(common.state(), sequential.state())
    state = common.state()
    assert state["memory"]["kind"] == "cliste-native-common-memory"
    assert "contexts" not in state and "current_context" not in state
    retained_wholes = common.memory.wholes
    name = persistence.save(home, common)
    restored, _, selected = persistence.load(home)
    assert selected == name
    assert_state(restored.state(), common.state())
    assert byte_equal(restored.memory.wholes, retained_wholes)
    following = picture(87, 109, seed=204)
    for life in (common, restored):
        assert life.observe_batch([following, first], ticks=5, acquire=False) == [4, 5]
    sequential.observe(following, ticks=5, acquire=False)
    sequential.observe(first, ticks=5, acquire=False)
    assert_state(restored.state(), sequential.state())
    assert_state(common.state(), restored.state())


def test_active_common_cache_reuses_prefix_and_never_exports_whole_history(codec2048, monkeypatch):
    common = create_visual_mind(codec2048, max_patterns=8)
    common.observe_batch([picture(73, 97, seed=101), picture(81, 113, seed=102)], acquire=False)
    retained = common.perception.history.record_at(0)
    digest = content_digest(retained)
    detached = common.perception.history.episodes
    detached[0]["packed"].zero_()
    detached[0]["overview"].zero_()
    detached.pop()
    assert common.size == 2 and content_digest(common.perception.history.record_at(0)) == digest
    cue = common.perception.history.read_view().decoded_regions_at(0, 0, 1)[0]
    common.perception.configure_recall_cache(1 << 20)

    def forbidden(*args, **kwargs):
        raise AssertionError("whole packed export in common regional scan")

    monkeypatch.setattr(NativeHistoryStore, "episodes", property(forbidden))
    monkeypatch.setattr(NativeHistoryRead, "packed_record_at", forbidden)
    first = common.perception.search_vector(cue)
    initial = common.perception.recall_cache_info()
    captured = MemoryView.capture(common)
    key = captured.records[0].cache_key
    old_view = weakref.ref(captured.history.view)
    assert initial["records"] == initial["chunks"] == initial["misses"] == 2
    assert initial["fingerprint_bytes"] == 0
    assert all(entry.owner is None for entry in common.perception._recall_cache._records.values())

    common.observe(picture(70, 106, seed=103), acquire=False)
    assert not captured.current(common)
    assert len(captured.records) == len(captured.history) == 2
    assert byte_equal(captured.records[0].decoded_regions(0, 1)[0], cue)
    after = common.perception.search_vector(cue)
    info = common.perception.recall_cache_info()
    assert info["hits"] == 2 and info["misses"] == 3
    assert info["records"] == info["chunks"] == 3
    assert info["invalidations"] == info["fingerprint_bytes"] == 0
    assert after["scores"][:2] == first["scores"] and len(after["scores"]) == 3
    assert MemoryView.capture(common).records[0].cache_key == key
    del captured
    gc.collect()
    assert old_view() is None
