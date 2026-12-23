"""Exact heterogeneous state storage and full-vector retrieval through one history."""

import json
import math

import pytest
import torch

from cliste.core import Memory
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.packing import dequantize, quantize
from cliste.core.rows import Rows
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import PackedVector, VectorMember
from cliste.core.vsa import bundle

DIM = 64


def basis(index: int, *, width: int = DIM, dtype=torch.complex64) -> torch.Tensor:
    vector = torch.zeros(width, dtype=dtype)
    vector[index] = 1
    return vector


def vector(value, representation="space:one", producer=("producer:one",)):
    return VectorMember(value=value, representation=representation, producer=producer)


def same_member(actual, expected):
    assert isinstance(actual, VectorMember)
    assert actual.representation == expected.representation
    assert actual.producer == expected.producer
    assert byte_equal(actual.decoded(), expected.decoded())
    if isinstance(expected.value, PackedVector):
        assert isinstance(actual.value, PackedVector)
        assert actual.value.bits == expected.value.bits
        assert byte_equal(actual.value.coordinates, expected.value.coordinates)
        assert byte_equal(actual.value.scale.reshape(1), expected.value.scale.reshape(1))
    else:
        assert isinstance(actual.value, torch.Tensor)
        assert byte_equal(actual.value, expected.value)


def typed_slots(memory):
    return [
        (index, item)
        for index, item in enumerate(memory.iter_states())
        if isinstance(item, VectorMember)
    ]


def cosine_oracle(left, right):
    # Scale before taking norms so finite near-limit complex128 inputs remain
    # meaningful. Score every coordinate independently of any retained metadata.
    left = left.to(torch.complex128)
    right = right.to(torch.complex128)
    left_scale = max(left.real.abs().max(), left.imag.abs().max())
    right_scale = max(right.real.abs().max(), right.imag.abs().max())
    left = torch.complex(left.real / left_scale, left.imag / left_scale)
    right = torch.complex(right.real / right_scale, right.imag / right_scale)
    return (torch.sum(left * right.conj()).real / (left.norm() * right.norm())).item()


def test_full_width_scores_and_exact_typed_readback():
    memory = Memory(dim=DIM, seed=131)
    a = torch.zeros(2 * DIM, dtype=torch.complex128)
    a[0], a[DIM] = 1, 8
    b = a.clone()
    b[DIM] = -8
    question = a.clone()
    question[DIM + 1] = 0.25j

    # The first DIM coordinates give exactly the same candidate evidence.
    assert byte_equal(a[:DIM], b[:DIM])
    assert math.isclose(cosine_oracle(question[:DIM], a[:DIM]), 1)
    assert math.isclose(cosine_oracle(question[:DIM], b[:DIM]), 1)
    left = vector(a, producer=("producer:old",))
    right = vector(b, producer=("producer:new",))
    left_root = memory.observe([left, basis(3)], projection=basis(3))
    right_root = memory.observe([right, basis(4)], projection=basis(4))
    cue = vector(question, producer=("producer:query",))

    expected = torch.tensor(
        [[cosine_oracle(question, a), cosine_oracle(question, b)]], dtype=torch.float64
    )
    actual = memory.scores(cue, experiences=True)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    assert byte_equal(memory.recall(cue, experiences=True, minimum=0.9), left_root[None])
    assert byte_equal(memory.lookup([[cue]], minimum=0.9)[0], left_root[None])
    hits = memory.recall_members(cue, minimum=0.9)
    assert len(hits) == 1
    same_member(hits[0], left)
    assert math.isclose(actual[0, 1].item(), cosine_oracle(question, b))
    assert not byte_equal(left_root, right_root)

    first, projection = memory.members(left_root)
    same_member(first, left)
    assert byte_equal(projection, basis(3))
    assert byte_equal(memory.projection(left_root), basis(3))
    with pytest.raises(ValueError):
        memory.parts(left_root)
    with pytest.raises(ValueError):
        _ = memory.states
    stored = list(memory.iter_states())
    raw = memory.scores(cue)
    assert raw.shape == (1, len(stored))
    for i, item in enumerate(stored):
        if isinstance(item, VectorMember):
            expected_score = cosine_oracle(question, item.decoded())
            assert raw[0, i].item() == pytest.approx(expected_score, abs=1e-14)
        else:
            assert torch.isneginf(raw[0, i])
    ordinary = memory.scores(basis(3))
    for index, _ in typed_slots(memory):
        assert torch.isneginf(ordinary[0, index])


def test_representation_width_and_precision_are_explicit_compatibility_constraints():
    memory = Memory(dim=DIM, seed=623)
    a = basis(1, width=2 * DIM, dtype=torch.complex128)
    typed = vector(a)
    root = memory.observe([typed, basis(3)], projection=basis(3))
    for incompatible in (
        vector(a, representation="space:another"),
        vector(a[:DIM]),
        vector(a.to(torch.complex64)),
    ):
        assert torch.isneginf(memory.scores(incompatible)).all()
        assert torch.isneginf(memory.scores(incompatible, experiences=True)).all()
        # Even the lowest valid cosine threshold must abstain when no
        # compatible candidate exists.
        assert not len(memory.lookup([[incompatible]], minimum=-1)[0])
        assert not len(memory.recall(incompatible, experiences=True, minimum=-1))
        assert not len(memory.recall_members(incompatible, minimum=-1))
    equivalent_space = vector(a.clone(), producer=("another producer",))
    assert byte_equal(memory.lookup([[equivalent_space]])[0], root[None])
    assert len(memory.recall_members(equivalent_space)) == 1
    same_member(memory.recall_members(equivalent_space)[0], typed)


@pytest.mark.parametrize(
    "value, representation, producer",
    [
        (torch.ones(3), "space", ()),
        (torch.ones(2, 3, dtype=torch.complex64), "space", ()),
        (torch.ones(0, dtype=torch.complex128), "space", ()),
        (torch.tensor([float("nan")], dtype=torch.complex128), "space", ()),
        (torch.ones(3, dtype=torch.complex64), " ", ()),
        (torch.ones(3, dtype=torch.complex64), "space", ["source"]),
        (torch.ones(3, dtype=torch.complex64), "space", ("",)),
    ],
)
def test_malformed_typed_records_are_rejected(value, representation, producer):
    with pytest.raises(ValueError):
        vector(value, representation, producer)


@pytest.mark.parametrize(
    "coordinates, scale, bits",
    [
        (torch.tensor([-128, 0], dtype=torch.int8), torch.tensor(1.0), 8),
        (torch.tensor([0xF7], dtype=torch.uint8), torch.tensor(1.0), 4),
        (torch.tensor([7], dtype=torch.uint8), torch.tensor(0.0), 4),
        (torch.tensor([0, 0], dtype=torch.int8), torch.ones(1), 8),
        (torch.tensor([0, 0], dtype=torch.int8), torch.tensor(1.0), 3),
    ],
)
def test_malformed_packed_records_are_rejected(coordinates, scale, bits):
    with pytest.raises(ValueError):
        PackedVector(coordinates, scale, bits)


def test_zero_typed_cues_are_rejected_and_zero_states_are_retained():
    memory = Memory(dim=DIM)
    zeros = vector(torch.zeros(128, dtype=torch.complex128))
    projection = basis(3)
    for empty in (True, False):
        if not empty:
            root = memory.observe([zeros, projection], projection=projection)
            same_member(memory.members(root)[0], zeros)
        with pytest.raises(ValueError, match="zero"):
            memory.scores(zeros)
        with pytest.raises(ValueError, match="zero"):
            memory.lookup([[zeros, projection]])


def test_mixed_cues_find_jointly_supported_occurrence():
    memory = Memory(dim=DIM, seed=39)
    first = vector(basis(0, width=128))
    second = vector(basis(1, width=128), representation="other")
    p, q = basis(2), basis(3)
    left = memory.observe([first, p], projection=p)
    middle = memory.observe([first, second, q], projection=q)
    right = memory.observe([second, p], projection=p)
    assert torch.isneginf(memory.scores(first, experiences=True)[0, 2])
    assert torch.isneginf(memory.scores(second, experiences=True)[0, 0])

    questions = [[first, second], [first, p], [second, p], p[None]]
    answers = memory.lookup(questions)
    for actual, expected in zip(answers[:3], (middle, left, right), strict=True):
        assert byte_equal(actual, expected[None])
    assert {content_digest(root) for root in answers[3]} == {
        content_digest(left),
        content_digest(right),
    }
    assert byte_equal(memory.recall([first, second], experiences=True), middle[None])
    # Individually both typed cues support at least one occurrence, but only
    # the middle occurrence supports both. A third incompatible representation
    # gives no joint match at any legal minimum score.
    absent = vector(basis(1, width=128), representation="absent")
    assert not len(memory.lookup([[first, second, absent]], minimum=-1)[0])


@pytest.mark.parametrize("scale", [1e-310, 1e-250, 1e250, 1e307])
def test_extreme_finite_typed_complex128_uses_scaled_full_cosine(scale):
    memory = Memory(dim=DIM, seed=113)
    a = torch.zeros(128, dtype=torch.complex128)
    a[0] = complex(scale, 2 * scale)
    a[100] = complex(3 * scale, -4 * scale)
    b = a.clone()
    b[100] *= -1
    q = a.clone()
    q[110] = complex(0, scale / 10)
    left = memory.observe([vector(a), basis(3)], projection=basis(3))
    memory.observe([vector(b), basis(4)], projection=basis(4))
    inverse = memory.observe([vector(-a), basis(5)], projection=basis(5))
    expected = torch.tensor(
        [[cosine_oracle(q, a), cosine_oracle(q, b), cosine_oracle(q, -a)]], dtype=torch.float64
    )
    scores = memory.scores(vector(q), experiences=True)
    torch.testing.assert_close(scores, expected, atol=1e-14, rtol=1e-14)
    assert byte_equal(memory.recall(vector(q), experiences=True, minimum=0.9), left[None])
    exact = memory.scores(vector(a), experiences=True)
    assert exact[0, 0].item() == pytest.approx(1, abs=1e-14)
    assert exact[0, 2].item() == pytest.approx(-1, abs=1e-14)
    assert byte_equal(memory.lookup([vector(a)])[0], left[None])
    assert byte_equal(memory.lookup([vector(-a)])[0], inverse[None])
    same_member(memory.recall_members(vector(a), minimum=0.99)[0], vector(a))
    same_member(memory.members(left)[0], vector(a))
    same_member(memory.members(inverse)[0], vector(-a))


@pytest.mark.parametrize(
    "failure",
    ["ordinary_zero", "typed_zero", "missing_projection", "invalid_minimum", "invalid_tolerance"],
)
def test_invalid_requests_leave_flat_checkpoint_representation_unchanged(failure):
    givens = Givens(seed=127, dim=DIM, time_dim=DIM, grid=2, patch=2)
    mind = Mind.born(givens)
    mind.perceive_state(basis(1))
    before = mind.episodes.state()
    assert "bank" in before and "associations" not in before
    clock = mind.context.state()["vector"]

    with pytest.raises(ValueError):
        if failure == "ordinary_zero":
            mind.memory.scores(torch.zeros(DIM, dtype=torch.complex64))
        elif failure == "typed_zero":
            mind.memory.lookup([vector(torch.zeros(128, dtype=torch.complex128))])
        elif failure == "invalid_minimum":
            mind.memory.recall(basis(1), minimum=2)
        elif failure == "invalid_tolerance":
            mind.memory.recall_members(basis(1), tolerance=-1)
        else:
            mind.memory.observe([vector(basis(2, width=128)), basis(3)])

    after = mind.episodes.state()
    assert "bank" in after and "associations" not in after
    assert content_digest(after) == content_digest(before)
    assert byte_equal(mind.context.state()["vector"], clock)


@pytest.mark.parametrize("bits", [4, 8])
def test_retained_packed_bits_scales_and_full_vector_scores(bits):
    generator = torch.Generator().manual_seed(762)
    original = torch.randn(1, 128, generator=generator, dtype=torch.complex64) * 0.35
    coordinates, scales = quantize(original, bits)
    packed = PackedVector(coordinates[0].clone(), scales[0].clone(), bits)
    a = vector(packed)
    twice = vector(PackedVector(coordinates[0].clone(), scales[0].clone() * 2, bits))
    decoded = dequantize(coordinates, scales, bits)[0]
    assert not byte_equal(original[0], decoded)
    opposite = vector(-decoded)
    memory = Memory(dim=DIM, seed=981)
    projection = basis(4)
    left = memory.observe([a, projection], projection=projection)
    right = memory.observe([twice, projection], projection=projection)
    repeated = memory.observe([a, projection], projection=projection)
    wrong = memory.observe([opposite, projection], projection=projection)

    expected = torch.tensor([[1.0, 1.0, 1.0, -1.0]], dtype=torch.float64)
    cue = vector(decoded, producer=("decoder compatible producer",))
    torch.testing.assert_close(
        memory.scores(cue, experiences=True), expected, atol=1e-12, rtol=1e-12
    )
    assert {content_digest(root) for root in memory.lookup([[cue]], minimum=0.99)[0]} == {
        content_digest(left),
        content_digest(right),
        content_digest(repeated),
    }
    assert byte_equal(memory.lookup([[vector(-decoded)]], minimum=0.99)[0], wrong[None])
    assert len(typed_slots(memory)) == 3
    same_member(memory.members(left)[0], a)
    same_member(memory.members(right)[0], twice)
    same_member(memory.members(repeated)[0], a)
    assert byte_equal(memory.members(left)[0].decoded(), decoded)
    assert byte_equal(memory.members(right)[0].decoded(), decoded * 2)


def test_equal_values_in_different_producer_or_representation_records_remain_distinct():
    memory = Memory(dim=DIM)
    v = basis(1, width=128)
    p = basis(2)
    original = vector(v, producer=("old",))
    other_producer = vector(v.clone(), producer=("new",))
    other_space = vector(v.clone(), representation="other", producer=("old",))
    roots = [
        memory.observe([item, p], projection=p)
        for item in (original, other_producer, other_space, original)
    ]
    assert len(typed_slots(memory)) == 3
    matches = memory.lookup([[original]])[0]
    assert {content_digest(w) for w in matches} == {content_digest(roots[i]) for i in (0, 1, 3)}
    assert byte_equal(memory.lookup([[other_space]])[0], roots[2][None])
    for index, expected in enumerate((original, other_producer, other_space, original)):
        same_member(memory.members(roots[index])[0], expected)


def test_typed_structural_members_expand_but_timed_references_stay_opaque():
    memory = Memory(dim=DIM, seed=21)
    item = vector(basis(2, width=128))
    p, q, r, s = (basis(i) for i in (3, 4, 5, 6))
    first = memory.observe([[item, p, item], q], projection=p, ticks=4)
    group, ordinary = memory.parts(first)
    assert byte_equal(ordinary, q)
    first_member, actual_projection, repeated = memory.members(group)
    same_member(first_member, item)
    same_member(repeated, item)
    assert byte_equal(actual_projection, p)
    with pytest.raises(ValueError):
        memory.parts(group)

    second = memory.observe([group, r], projection=p, ticks=7)
    third = memory.observe(torch.stack((first, s)), ticks=0)
    assert len(memory) == 3
    assert byte_equal(memory.wholes, torch.stack((first, second, third)))
    assert byte_equal(memory.times[1], memory.times[2])
    assert len(typed_slots(memory)) == 1
    assert byte_equal(memory.projection(first), p)
    assert byte_equal(memory.projection(second), p)
    assert byte_equal(memory.projection(third), bundle(torch.stack((first, s))))
    assert torch.isneginf(memory.scores(item, experiences=True)[0, 2])
    assert {content_digest(w) for w in memory.lookup([[item]])[0]} == {
        content_digest(first),
        content_digest(second),
    }
    assert byte_equal(memory.lookup([[item, r]])[0], second[None])
    assert not len(memory.lookup([[item, s]])[0])


@pytest.mark.parametrize("represented_group_in", ["question", "answer"])
def test_remember_rejects_unprojected_represented_group_before_recording_any_pair(
    represented_group_in,
):
    memory = Memory(dim=DIM)
    item = vector(basis(3, width=128))
    p, q = basis(1), basis(2)
    root = memory.observe([[item, p], q], projection=p)
    group = memory.parts(root)[0]
    questions = [p[None], q[None]]
    answers = [root[None], root[None]]
    if represented_group_in == "question":
        questions[-1] = group[None]
    else:
        answers[-1] = group[None]
    before = content_digest(memory._association_state())
    times = memory.times
    clock = memory.context.state()["vector"]
    with pytest.raises(ValueError, match="projection"):
        memory.remember(questions, answers)
    assert content_digest(memory._association_state()) == before
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.state()["vector"], clock)


def test_clock_uses_exact_complex128_projection_and_replay_explicitly_projects():
    givens = Givens(seed=17, grid=2, patch=2, dim=DIM, time_dim=DIM, blend_scale=1.0)
    mind = Mind.born(givens)
    values = torch.ones(DIM, dtype=torch.complex128)
    values.imag.copy_(1 + torch.linspace(1e-9, 2e-8, DIM, dtype=torch.float64))
    projection = vector(values, representation="projection")
    detail = vector(basis(3, width=128, dtype=torch.complex128))
    actual = values.clone()
    narrowed = values.to(torch.complex64)
    expected = mind.context.fork()
    historical_approximation = mind.context.fork()
    time = expected.encounter(actual, ticks=5)
    historical_approximation.encounter(narrowed, ticks=5)
    assert not byte_equal(expected.state()["vector"], historical_approximation.state()["vector"])
    whole = mind.memory.observe([[detail, projection], basis(7)], projection=projection, ticks=5)
    assert len(mind.memory) == mind.episodes.size == 1
    assert byte_equal(mind.memory.times, time[None])
    assert byte_equal(mind.memory.projection(whole), actual)
    assert byte_equal(mind.context.state()["vector"], expected.state()["vector"])
    assert byte_equal(mind.episodes.bank[0], narrowed)
    assert mind.now_tick() == 5


@pytest.mark.parametrize(
    "damage", ["omitted", "foreign", "wrong_width", "wrong_producer", "earlier_opaque", "overflow"]
)
def test_invalid_projection_is_atomic(damage):
    memory = Memory(dim=DIM, seed=87)
    control = Memory(dim=DIM, seed=87)
    p, q = basis(1), basis(2)
    item = vector(basis(3, width=128))
    for life in (memory, control):
        life.observe([item, p], projection=p)
    first = memory.whole_at(0)
    parts = [item, q]
    projection = q
    if damage == "omitted":
        projection = None
    elif damage == "foreign":
        projection = basis(9)
    elif damage == "wrong_width":
        projection = item
    elif damage == "wrong_producer":
        actual = vector(p.to(torch.complex128), representation="projection")
        parts = [item, actual]
        projection = vector(actual.decoded(), representation="projection", producer=("different",))
    elif damage == "earlier_opaque":
        # The prior occurrence's content is deliberately opaque to this encounter.
        parts = [item, first, q]
        projection = p
    elif damage == "overflow":
        projection = vector(torch.full((DIM,), 1e100, dtype=torch.complex128))
        parts = [item, projection]
    before = content_digest(memory._association_state())
    times = memory.times
    clock = memory.context.state()["vector"]
    with pytest.raises(ValueError):
        memory.observe(parts, projection=projection, ticks=4)
    assert len(memory) == 1
    assert content_digest(memory._association_state()) == before
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.state()["vector"], clock)
    assert byte_equal(
        memory.observe([item, q], projection=q, ticks=4),
        control.observe([item, q], projection=q, ticks=4),
    )
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )


def test_typed_admission_stages_storage_and_time_atomically(monkeypatch):
    memory = Memory(dim=DIM, seed=72)
    control = Memory(dim=DIM, seed=72)
    item = vector(basis(7, width=128))
    projection = basis(1)
    for life in (memory, control):
        life.observe([item, projection], projection=projection, ticks=2)
    before = content_digest(memory._association_state())
    clock = memory.context.state()["vector"]
    times = memory.times
    later = vector(basis(8, width=128), representation="later")
    stage = Rows.stage
    staged = []

    def fail(column, rows, count=None):
        if column is memory._times:
            assert staged
            raise RuntimeError("injected time-stage failure")
        result = stage(column, rows, count)
        staged.append(column)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Rows, "stage", fail)
        with pytest.raises(RuntimeError, match="injected"):
            memory.observe([[later, projection], item], projection=projection, ticks=7)
    assert len(memory) == 1
    assert len(typed_slots(memory)) == 1
    assert content_digest(memory._association_state()) == before
    assert byte_equal(memory.times, times)
    assert byte_equal(memory.context.state()["vector"], clock)
    assert byte_equal(
        memory.observe([[later, projection], item], projection=projection, ticks=7),
        control.observe([[later, projection], item], projection=projection, ticks=7),
    )
    assert content_digest(memory._association_state()) == content_digest(
        control._association_state()
    )


def test_typed_inputs_and_member_readbacks_are_independent_copies():
    memory = Memory(dim=DIM)
    raw = basis(7, width=128, dtype=torch.complex128)
    raw[8] = 1e-20 + 2e-20j
    original = raw.clone()
    coordinates, scales = quantize(basis(3, width=128)[None], 8)
    packed_coords, packed_scale = coordinates[0].clone(), scales[0].clone()
    original_coords, original_scale = packed_coords.clone(), packed_scale.clone()
    dense = vector(raw)
    packed = vector(PackedVector(packed_coords, packed_scale, 8))
    projection = basis(1)
    whole = memory.observe([dense, packed, projection], projection=projection)
    raw.zero_()
    packed_coords.zero_()
    packed_scale.zero_()
    projection.zero_()
    expected_dense = vector(original)
    expected_packed = vector(PackedVector(original_coords, original_scale, 8))

    retained_dense, retained_packed, retained_projection = memory.members(whole)
    same_member(retained_dense, expected_dense)
    same_member(retained_packed, expected_packed)
    assert byte_equal(retained_projection, basis(1))
    retained_dense.value.zero_()
    retained_packed.value.coordinates.zero_()
    retained_packed.value.scale.zero_()
    retained_projection.zero_()
    # Both the exact member reader and raw state retrieval own their output.
    recalled = memory.recall_members(expected_dense, minimum=0.99)[0]
    same_member(recalled, expected_dense)
    recalled.value.zero_()
    returned_dense, returned_packed, returned_projection = memory.members(whole)
    same_member(returned_dense, expected_dense)
    same_member(returned_packed, expected_packed)
    assert byte_equal(returned_projection, basis(1))


def populated():
    memory = Memory(dim=DIM, seed=112)
    typed = vector(basis(3, width=128, dtype=torch.complex128))
    coordinates, scales = quantize(basis(1, width=128)[None], 4)
    packed = vector(PackedVector(coordinates[0], scales[0], 4))
    p, q = basis(5), basis(6)
    previous = memory.observe(q, ticks=2)
    whole = memory.observe([[typed, packed, p], previous], projection=p, ticks=3)
    group = memory.parts(whole)[0]
    memory.observe([group, q], projection=p, ticks=4)
    return memory, typed, packed, p, previous, whole, group


def test_schema4_roundtrip_compact_payload_and_continuation(tmp_path):
    memory, typed, packed, p, earlier, whole, group = populated()
    path = tmp_path / "life"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    state = payload["state"]
    assert payload["schema"] == 4
    assert len(state["typed"]) == 2
    assert len(state["vectors"]) == len(list(memory.iter_states())) - 2
    assert tuple(state["occurrences"]) == tuple(sorted(state["occurrences"]))
    assert len(state["occurrences"]) == len(memory)
    assert len(state["projections"]) == 2
    restored = Memory.load(path)
    assert byte_equal(restored.wholes, memory.wholes)
    assert byte_equal(restored.times, memory.times)
    assert byte_equal(restored.context.state()["vector"], memory.context.state()["vector"])
    assert byte_equal(restored.parts(whole), torch.stack((group, earlier)))
    restored_typed, restored_packed, restored_p = restored.members(group)
    same_member(restored_typed, typed)
    same_member(restored_packed, packed)
    assert byte_equal(restored_p, p)
    assert byte_equal(restored.projection(whole), p)
    assert byte_equal(restored.lookup([[typed, packed]])[0], memory.lookup([[typed, packed]])[0])
    assert byte_equal(
        memory.observe([group, typed, p], projection=p, ticks=0),
        restored.observe([group, typed, p], projection=p, ticks=0),
    )
    assert content_digest(memory._association_state()) == content_digest(
        restored._association_state()
    )
    assert byte_equal(memory.times, restored.times)


def test_cli_recall_and_ask_render_retained_typed_member_and_continue(tmp_path, capsys):
    from cliste import cli
    from cliste.codecs.text import utf8_vectors

    memory = Memory()
    (cue,) = utf8_vectors("bell", dim=memory.dim)
    item = vector(basis(7, width=128, dtype=torch.complex128))
    whole = memory.observe([item, cue], projection=cue)
    original, continued = tmp_path / "original", tmp_path / "continued"
    memory.save(original)
    expected = [
        [
            {
                "digest": content_digest(item.state()),
                "representation": item.representation,
                "producer": list(item.producer),
                "width": item.width,
                "dtype": str(item.dtype),
            },
            "bell",
        ]
    ]

    def run(*args):
        assert cli.main(["memory", *args]) == 0
        return json.loads(capsys.readouterr().out)

    assert run("recall", "--load", str(original), "--text", "bell") == expected
    assert (
        run("ask", "--load", str(original), "--save", str(continued), "--text", "bell") == expected
    )
    assert len(Memory.load(original)) == 1
    asked, found = memory.ask(cue)
    assert byte_equal(found, whole[None])
    restored = Memory.load(continued)
    assert len(restored) == 3
    same_member(restored.members(whole)[0], item)
    assert byte_equal(restored.parts(restored.whole_at(2)), torch.stack((asked, whole)))
    assert content_digest(restored._association_state()) == content_digest(
        memory._association_state()
    )
    assert byte_equal(restored.times, memory.times)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_typed",
        "missing_projections",
        "typed_root",
        "bad_slot",
        "empty_representation",
        "negative_packed_scale",
        "missing_projection",
        "unrelated_projection",
        "wrong_width",
        "downgrade",
    ],
)
def test_corrupt_typed_snapshot_fails_even_with_recalculated_digest(tmp_path, damage):
    memory, *_ = populated()
    original = tmp_path / "original"
    memory.save(original)
    payload = torch.load(original, weights_only=True)
    state = payload["state"]
    roots = state["occurrences"]
    first_typed = next(iter(state["typed"]))
    packed_slot = next(
        slot for slot, entry in state["typed"].items() if isinstance(entry["value"], dict)
    )
    if damage == "missing_typed":
        del state["typed"]
    elif damage == "missing_projections":
        del state["projections"]
    elif damage == "typed_root":
        state["typed"][roots[-1]] = state["typed"].pop(first_typed)
    elif damage == "bad_slot":
        state["typed"][10000] = state["typed"].pop(first_typed)
    elif damage == "empty_representation":
        state["typed"][first_typed]["representation"] = ""
    elif damage == "negative_packed_scale":
        state["typed"][packed_slot]["value"]["scale"].fill_(-1)
    elif damage == "missing_projection":
        del state["projections"][roots[1]]
    elif damage == "unrelated_projection":
        state["projections"][roots[1]] = roots[-1]
    elif damage == "wrong_width":
        state["projections"][roots[1]] = first_typed
    elif damage == "downgrade":
        payload["schema"] = 3
    payload["digest"] = content_digest(state)
    corrupt = tmp_path / "corrupt"
    torch.save(payload, corrupt)
    with pytest.raises((ValueError, RuntimeError)):
        Memory.load(corrupt)
