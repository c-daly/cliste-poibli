"""Import recorded history without reenacting time or replacing retained content."""

import json

import pytest
import torch

from cliste.core import Memory, Mind, snapshot
from cliste.core.context import Context
from cliste.core.givens import Givens
from cliste.core.memory import RecordedEncounter
from cliste.core.packing import dequantize, quantize
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import PackedVector, PredictorBank, ResidualVector, VectorMember


DIM = 64


def settings():
    return Givens(seed=134, dim=DIM, time_dim=32, grid=2, patch=2, blend_scale=1.0)


def basis(index, *, width=DIM, dtype=torch.complex64):
    result = torch.zeros(width, dtype=dtype)
    result[index] = 1
    return result


def assert_history(actual, expected):
    assert content_digest(actual._association_state()) == content_digest(
        expected._association_state()
    )
    assert byte_equal(actual.wholes, expected.wholes)
    assert byte_equal(actual.times, expected.times)
    assert byte_equal(actual.context.state()["vector"], expected.context.state()["vector"])


def assert_typed(actual, expected):
    assert isinstance(actual, VectorMember)
    assert content_digest(actual.state()) == content_digest(expected.state())
    assert byte_equal(actual.decoded(), expected.decoded())


def test_unrepresentable_current_clock_cannot_publish_checkpoint(tmp_path):
    givens = settings()
    memory = Memory.from_history(
        givens,
        torch.ones(givens.time_dim, dtype=torch.complex128),
        [RecordedEncounter([basis(1)], torch.ones(givens.time_dim, dtype=torch.complex64))],
    )
    mind = Mind.from_memory(memory)
    memory.context._v.fill_(1e200)
    path = tmp_path / "memory.pt"
    with pytest.raises(ValueError, match="invalid clock"):
        memory.save(path)
    assert not path.exists()
    home = tmp_path / "mind"
    with pytest.raises(ValueError, match="invalid memory clock"):
        snapshot.save(mind, home)
    assert snapshot.complete_snapshots(home) == []


def test_historical_import_preserves_actual_context_members_and_ordinal_continuation(tmp_path):
    givens = settings()
    source = Memory._with_context(Context(givens))
    first, second, third = basis(1), basis(2), basis(3)
    detail = VectorMember(basis(117, width=128, dtype=torch.complex128), "details", ("source",))
    values = torch.ones(DIM, dtype=torch.complex128)
    values.imag.copy_(torch.linspace(1.0, 1.0 + 5e-8, DIM, dtype=torch.float64))
    projection = VectorMember(values, "projection", ("source",))

    # These are actual admissions and pre-blend context rows of the original life.
    earlier = source.observe(first, ticks=3)
    middle = source.observe([[detail, projection, second], earlier], projection=projection, ticks=8)
    group = source.parts(middle)[0]
    final = source.observe([group, third], projection=projection, ticks=0)
    source.context.tick(41)
    recorded_clock = source.context.state()["vector"]
    assert not byte_equal(recorded_clock.to(torch.complex64), source.times[-1])
    assert not byte_equal(source.times[0], source.times[1])
    assert not byte_equal(source.times[1], source.times[2])
    records = [
        RecordedEncounter([first], source.times[0]),
        RecordedEncounter([[detail, projection, second], earlier], source.times[1], projection),
        RecordedEncounter([group, third], source.times[2], projection),
    ]

    imported = Memory.from_history(givens, recorded_clock, iter(records))
    assert imported.dim == DIM and imported.context.givens == givens
    for name in ("base", "places", "beta", "taus", "clock"):
        assert byte_equal(getattr(imported.context, name), getattr(source.context, name))
    assert_history(imported, source)
    assert byte_equal(imported.wholes, torch.stack((earlier, middle, final)))
    recovered_group, previous = imported.parts(imported.whole_at(1))
    assert byte_equal(recovered_group, group)
    assert byte_equal(previous, earlier)
    recovered_detail, recovered_projection, recovered_second = imported.members(recovered_group)
    assert_typed(recovered_detail, detail)
    assert_typed(recovered_projection, projection)
    assert byte_equal(recovered_second, second)
    assert byte_equal(imported.projection(final), values)
    assert byte_equal(imported.projection(middle), values)
    assert {content_digest(w) for w in imported.lookup([detail])[0]} == {
        content_digest(middle),
        content_digest(final),
    }
    assert torch.isneginf(imported.scores(detail, experiences=True)[0, 0])
    for row in (-1, 3, 1.0, True):
        with pytest.raises(IndexError):
            imported.whole_at(row)
    with pytest.raises(ValueError):
        imported.members(basis(42))

    # Mutating the input after import must leave the retained history intact.
    recorded_clock.zero_()
    first.zero_()
    second.zero_()
    third.zero_()
    detail.value.zero_()
    projection.value.zero_()
    for record in records:
        record.time.zero_()
    assert_history(imported, source)

    path = tmp_path / "memory.pt"
    imported.save(path)
    assert torch.load(path, weights_only=True)["schema"] == 4
    restored = Memory.load(path)
    assert_history(restored, source)
    cue = basis(7)
    expected_id = source.observe(cue, ticks=11)
    for life in (imported, restored):
        assert byte_equal(life.observe(cue, ticks=11), expected_id)
        assert_history(life, source)


@pytest.mark.parametrize(
    "damage",
    [
        "clock_dtype",
        "clock_width",
        "clock_nonfinite",
        "clock_c64_overflow",
        "time_dtype",
        "time_width",
        "time_nonfinite",
        "time_rank",
        "missing_projection",
        "foreign_projection",
        "wrong_width_projection",
        "missing_members",
        "malformed_member",
        "not_record",
    ],
)
def test_invalid_historical_records_are_rejected_without_mutating_source(damage):
    givens = settings()
    context = Context(givens)
    p, q = basis(4), basis(5)
    detail = VectorMember(basis(6, width=128), "space")
    time = context.encounter(p, ticks=3)
    later_time = context.encounter(q, ticks=2)
    context.tick(7)
    clock = context.state()["vector"]
    first = RecordedEncounter([p], time)
    parts, projection = [detail, q], q
    correct_clock = clock.clone()
    if damage == "clock_dtype":
        clock = clock.to(torch.complex64)
    elif damage == "clock_width":
        clock = clock[:-1]
    elif damage == "clock_nonfinite":
        clock = torch.full_like(clock, float("inf"))
    elif damage == "clock_c64_overflow":
        clock = torch.full_like(clock, 1e100)
        assert torch.isfinite(clock).all() and not torch.isfinite(clock.to(torch.complex64)).all()
    elif damage == "time_dtype":
        later_time = later_time.to(torch.complex128)
    elif damage == "time_width":
        later_time = later_time[:-1]
    elif damage == "time_nonfinite":
        later_time = torch.full_like(later_time, float("nan"))
    elif damage == "time_rank":
        later_time = later_time[None]
    elif damage == "missing_projection":
        projection = None
    elif damage == "foreign_projection":
        projection = p
    elif damage == "wrong_width_projection":
        projection = detail
    elif damage == "missing_members":
        parts = []
    elif damage == "malformed_member":
        parts = [None]
    wrong = RecordedEncounter(parts, later_time, projection)
    if damage == "not_record":
        wrong = (parts, later_time)

    before = content_digest((p, q, detail.state(), time, later_time, clock))
    with pytest.raises(ValueError):
        Memory.from_history(givens, clock, (first, wrong))
    assert content_digest((p, q, detail.state(), time, later_time, clock)) == before
    assert byte_equal(context.state()["vector"], correct_clock)
    valid = Memory.from_history(givens, correct_clock, [first])
    assert len(valid) == 1
    assert byte_equal(valid.parts(valid.whole_at(0)), p[None])


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_clock_blend_settings_are_rejected(scale):
    with pytest.raises(ValueError):
        Givens(seed=134, dim=DIM, time_dim=32, grid=2, patch=2, blend_scale=scale)


def test_import_freezes_temporal_settings_from_mutable_bands(tmp_path):
    original = settings()
    mutable = [list(band) for band in original.bands]
    givens = Givens(
        seed=original.seed,
        dim=DIM,
        time_dim=32,
        grid=2,
        patch=2,
        bands=mutable,
        blend_scale=original.blend_scale,
    )
    assert givens.bands == original.bands
    assert isinstance(givens.bands, tuple) and all(isinstance(row, tuple) for row in givens.bands)
    source = Memory._with_context(Context(original))
    first, next_member = basis(2), basis(3)
    source.observe(first, ticks=3)
    source.context.tick(7)
    imported = Memory.from_history(
        givens,
        source.context.state()["vector"],
        [RecordedEncounter([first], source.times[0])],
    )
    mutable[0][0] = 999
    mutable.append([10, 1])
    assert imported.context.givens == original
    assert_history(imported, source)
    path = tmp_path / "immutable-settings.pt"
    imported.save(path)
    restarted = Memory.load(path)
    expected = source.observe(next_member, ticks=5)
    for memory in (imported, restarted):
        assert byte_equal(memory.observe(next_member, ticks=5), expected)
        assert_history(memory, source)


def test_imported_clock_is_detached_from_callers_autograd_graph():
    givens = settings()
    context = Context(givens)
    part, another = basis(5), basis(6)
    time = context.encounter(part, ticks=3)
    context.tick(7)
    clock = context.state()["vector"].requires_grad_()
    actual = clock.detach().clone()
    time.requires_grad_()
    part.requires_grad_()
    memory = Memory.from_history(givens, clock, [RecordedEncounter([part], time)])
    assert not memory.context.vector.requires_grad
    assert memory.context.vector.grad_fn is None
    assert not memory.times.requires_grad
    assert byte_equal(memory.context.state()["vector"], actual)
    with torch.no_grad():
        clock.zero_()
    assert byte_equal(memory.context.state()["vector"], actual)
    expected = context.encounter(another, ticks=8)
    memory.observe(another, ticks=8)
    assert byte_equal(memory.times[-1], expected)
    assert byte_equal(memory.context.state()["vector"], context.state()["vector"])
    assert not memory.context.vector.requires_grad
    assert memory.context.vector.grad_fn is None


def test_failing_history_iterator_can_be_retried_and_ordinary_format_is_unchanged(tmp_path):
    givens = settings()
    context = Context(givens)
    p, q = basis(1), basis(2)
    records = [RecordedEncounter([part], context.encounter(part, ticks=2)) for part in (p, q)]
    context.tick(4)
    clock = context.state()["vector"]

    def failing_source():
        yield records[0]
        raise RuntimeError("interrupted history source")

    original = [content_digest((r.parts, r.time)) for r in records]
    with pytest.raises(RuntimeError, match="interrupted"):
        Memory.from_history(givens, clock, failing_source())
    with pytest.raises(TypeError):
        Memory.from_history(givens, clock, None)
    assert [content_digest((r.parts, r.time)) for r in records] == original

    actual = Memory.from_history(givens, clock, iter(records))
    again = Memory.from_history(givens, clock, iter(records))
    assert_history(actual, again)
    path = tmp_path / "ordinary.pt"
    actual.save(path)
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == 2 and "predictors" not in payload["state"]
    assert_history(Memory.load(path), actual)


def predictive_history():
    givens = settings()
    generator = torch.Generator().manual_seed(45)
    vectors = torch.randn(3, DIM, dtype=torch.complex64, generator=generator)
    roles = torch.polar(torch.ones(3, DIM), torch.rand(3, DIM, generator=generator))
    indices = torch.tensor([7, 4, 7], dtype=torch.int64)
    bank = PredictorBank(vectors, roles, indices)
    residual = torch.randn(1, DIM, dtype=torch.complex64, generator=generator) / 3
    members = []
    for bits, refs in ((4, torch.tensor([2, 2, 0])), (8, torch.full((3,), -1))):
        coordinates, scales = quantize(residual, bits)
        packed = PackedVector(coordinates[0], scales[0], bits)
        item = VectorMember(ResidualVector(packed, bank, refs), "represented", ("codec",))
        raw = dequantize(coordinates, scales, bits)[0]
        base = (vectors[refs] * roles).sum(0) if refs[0] >= 0 else torch.zeros_like(raw)
        assert byte_equal(item.decoded(), raw + base)
        members.append(item)
    first, second = members
    p, q = basis(4), basis(5)
    context = Context(givens)
    records = [
        RecordedEncounter([first, p], context.encounter(p, ticks=3), p),
        RecordedEncounter(
            [[second, q], first], context.encounter(second.decoded(), ticks=5), second
        ),
    ]
    context.tick(2)
    memory = Memory.from_history(givens, context.state()["vector"], records)
    # External operand mutation cannot affect the retained immutable bank.
    original_bank = content_digest(bank.state())
    vectors.zero_()
    roles.zero_()
    indices.zero_()
    assert content_digest(bank.state()) == original_bank
    return memory, bank, first, second, p


def test_predictor_schema5_and_mind_format9_share_bank_and_continue(tmp_path):
    memory, bank, first, second, projection = predictive_history()
    path = tmp_path / "memory.pt"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    state = payload["state"]
    assert payload["schema"] == 5
    assert list(state["predictors"]) == [bank.identity]
    assert content_digest(state["predictors"][bank.identity]) == bank.identity
    records = list(state["typed"].values())
    assert len(records) == 2
    assert all(record["value"]["predictor"] == bank.identity for record in records)
    restored = Memory.load(path)
    assert_history(restored, memory)
    first_root, second_root = restored.wholes
    restored_first, p = restored.members(first_root)
    group, repeated_first = restored.members(second_root)
    restored_second, _ = restored.members(group)
    for actual, expected in (
        (restored_first, first),
        (repeated_first, first),
        (restored_second, second),
    ):
        assert_typed(actual, expected)
        assert actual.value.predictor.identity == bank.identity
    assert restored_first.value.predictor is restored_second.value.predictor
    assert byte_equal(p, projection)
    assert byte_equal(restored.projection(second_root), second.decoded())
    assert byte_equal(restored.lookup([second])[0], second_root[None])
    # A new source with an independently reconstructed identical bank uses the
    # same persisted dependency and exact existing member identities.
    independent = PredictorBank.from_state(bank.state())
    additional = VectorMember(
        ResidualVector(first.value.residual, independent, torch.tensor([0, 1, 2])),
        first.representation,
        first.producer,
    )
    mind = Mind.from_memory(restored)
    assert byte_equal(mind.episodes.bank, torch.stack((projection, second.decoded())))
    home = tmp_path / "mind"
    saved = snapshot.save(mind, home)
    assert json.loads((saved / "manifest.json").read_text())["format"] == 9
    again = snapshot.load(home)
    assert_history(again.memory, memory)
    assert byte_equal(again.episodes.bank, mind.episodes.bank)
    expected = memory.observe([additional, projection], projection=projection, ticks=6)
    for life in (restored, again.memory):
        assert byte_equal(
            life.observe([additional, projection], projection=projection, ticks=6), expected
        )
        assert_history(life, memory)
        assert list(life._association_state()["predictors"]) == [bank.identity]


def test_predictor_loaded_cli_recall_and_ask_use_compact_digest(tmp_path, capsys, monkeypatch):
    from cliste import cli
    from cliste.codecs.text import utf8_vectors

    _, bank, item, *_ = predictive_history()
    memory = Memory()
    (cue,) = utf8_vectors("bell", dim=memory.dim)
    whole = memory.observe([item, cue], projection=cue)
    original, continued = tmp_path / "original.pt", tmp_path / "continued.pt"
    memory.save(original)
    residual = item.value.residual
    compact_digest = content_digest(
        {
            "representation": item.representation,
            "producer": item.producer,
            "value": {
                "residual": {
                    "coordinates": residual.coordinates,
                    "scale": residual.scale,
                    "bits": residual.bits,
                },
                "predictor": bank.identity,
                "references": item.value.references,
            },
        }
    )
    expected = [
        [
            {
                "digest": compact_digest,
                "representation": item.representation,
                "producer": list(item.producer),
                "width": item.width,
                "dtype": str(item.dtype),
            },
            "bell",
        ]
    ]
    exports = []
    export_bank = PredictorBank.state

    def count_bank_export(predictor):
        exports.append(predictor.identity)
        return export_bank(predictor)

    def run(*args):
        assert cli.main(["memory", *args]) == 0
        return json.loads(capsys.readouterr().out)

    with monkeypatch.context() as patch:
        patch.setattr(PredictorBank, "state", count_bank_export)
        assert run("recall", "--load", str(original), "--text", "bell") == expected
        assert exports == []
        assert (
            run("ask", "--load", str(original), "--save", str(continued), "--text", "bell")
            == expected
        )
        assert exports == [bank.identity]  # The checkpoint exports the shared dependency once.

    assert len(Memory.load(original)) == 1
    asked, found = memory.ask(cue)
    assert byte_equal(found, whole[None])
    restored = Memory.load(continued)
    assert len(restored) == 3
    assert_typed(restored.members(whole)[0], item)
    assert byte_equal(restored.parts(restored.whole_at(2)), torch.stack((asked, whole)))
    assert_history(restored, memory)
    followup = utf8_vectors("school", dim=memory.dim)
    assert byte_equal(restored.observe(followup), memory.observe(followup))
    assert_history(restored, memory)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_predictors",
        "empty_predictors",
        "dependency_digest",
        "unreferenced_bank",
        "noncanonical_order",
        "missing_member_dependency",
        "inline_member_dependency",
        "partial_fallback",
        "missing_bank_field",
        "downgrade",
        "clock_c64_overflow",
    ],
)
def test_malformed_schema5_rejected_even_with_recalculated_checkpoint_digest(tmp_path, damage):
    memory, bank, *_ = predictive_history()
    path = tmp_path / "valid.pt"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    state = payload["state"]
    predictors = state["predictors"]
    member = next(iter(state["typed"].values()))["value"]
    if damage == "missing_predictors":
        del state["predictors"]
    elif damage == "empty_predictors":
        state["predictors"] = {}
    elif damage == "dependency_digest":
        predictors[bank.identity]["vectors"][0, 0] += 1
    elif damage in ("unreferenced_bank", "noncanonical_order"):
        extra = PredictorBank(bank.vectors, bank.roles * -1, bank.source_indices)
        predictors[extra.identity] = extra.state()
        state["predictors"] = dict(
            sorted(predictors.items(), reverse=damage == "noncanonical_order")
        )
    elif damage == "missing_member_dependency":
        member["predictor"] = "unused"
    elif damage == "inline_member_dependency":
        member["predictor"] = bank.state()
    elif damage == "partial_fallback":
        member["references"][0] = -1
    elif damage == "missing_bank_field":
        del predictors[bank.identity]["source_indices"]
    elif damage == "downgrade":
        payload["schema"] = 4
        del state["predictors"]
    elif damage == "clock_c64_overflow":
        state["clock"].fill_(1e100)
        assert torch.isfinite(state["clock"]).all()
    payload["digest"] = content_digest(state)
    corrupt = tmp_path / "invalid.pt"
    torch.save(payload, corrupt)
    with pytest.raises(ValueError):
        Memory.load(corrupt)


def test_mind_snapshot_rejects_finite_clock_without_finite_replay_precision(tmp_path):
    memory, *_ = predictive_history()
    saved = snapshot.save(Mind.from_memory(memory), tmp_path)
    assert json.loads((saved / "manifest.json").read_text())["format"] == 9
    path = saved / "context.pt"
    state = torch.load(path, weights_only=True)
    state["vector"].fill_(1e100)
    assert torch.isfinite(state["vector"]).all()
    torch.save(state, path)
    with pytest.raises(ValueError, match="clock"):
        snapshot.load_snapshot(tmp_path, saved.name)
