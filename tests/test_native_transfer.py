"""Cross-scene feature replacement, real persistence and source ownership."""

import json

import pytest
import torch

from cliste.life.visual.cued_edit import propose_cued_edit
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.snapshot import restore as restore_visual_mind
from native_fixtures import replace_visual_record
from cliste.life.visual.transfer import (
    ARMS,
    install_transfer,
    propose_transfer,
    select_transfer_pairs,
    transfer_metadata,
)
from test_native_cued_edit import mocked_recall
from test_native_working_operations import (  # noqa: F401
    codec,
    execution,
    mind,
    picture,
    readout_for,
    rehash_working,
)

# Imported fixtures intentionally appear as arguments.
# ruff: noqa: F811


def operands(monkeypatch, mind, tmp_path, *, source_settings=None, destination_settings=None):
    tool = readout_for(mind, tmp_path)
    result = []
    pixels = picture(34)
    for episode, settings in ((0, source_settings), (1, destination_settings)):
        mocked_recall(monkeypatch, mind, episode=episode, **(settings or {}))
        result.append(
            propose_cued_edit(mind, pixels, torch.ones_like(pixels, dtype=torch.bool), readout=tool)
        )
    return *result, tool


def proposed(monkeypatch, mind, tmp_path, **kwargs):
    source, destination, tool = operands(monkeypatch, mind, tmp_path)
    return (
        propose_transfer(mind, source, destination, readout=tool, **kwargs),
        tool,
    )


def test_pair_fit_matches_direct_unweighted_error_and_stable_ties():
    generator = torch.Generator().manual_seed(28)
    bank = torch.randn(19, 64, dtype=torch.complex64, generator=generator)
    predicted = torch.randn(3, 64, dtype=torch.complex64, generator=generator)
    predicted[0] = 0
    fit = select_transfer_pairs(predicted, bank, block=3)
    precise = bank.to(torch.complex128)
    costs = (
        (predicted.to(torch.complex128)[:, None, None] - (precise[:, None] - precise[None]))
        .abs()
        .square()
        .sum(-1)
    )
    winners = costs.flatten(1).argmin(1)
    assert torch.equal(fit["handles"], torch.stack((winners // len(bank), winners % len(bank)), 1))
    assert fit["handles"][0].tolist() == [0, 0]
    torch.testing.assert_close(
        fit["objective"], costs.flatten(1).min(1).values, rtol=1e-14, atol=1e-14
    )
    assert torch.equal(select_transfer_pairs(predicted, bank, block=19)["handles"], fit["handles"])
    bank[0, 0] = complex(float("nan"), 0)
    with pytest.raises(ValueError, match="finite"):
        select_transfer_pairs(predicted, bank)


def test_two_scene_probes_and_single_binding_match_independent_arithmetic(
    monkeypatch, mind, tmp_path
):
    mind.hold()
    before = content_digest(mind.state())
    value, tool = proposed(monkeypatch, mind, tmp_path, destination_index=0)
    assert value["status"] == "ready" and tuple(value["arms"]) == ARMS
    assert value["source"]["slot"] == value["destination"]["slot"] == 18
    assert content_digest(mind.state()) == before
    codes = mind.perception.codec.model._net.codes().to(torch.complex128)
    mean = tool.correction_mean
    source = (
        mind.perception.history.dense_percept(mind.perception.history.episodes[0])
        .raw[0]
        .to(torch.complex128)
    )
    destination = value["original"].raw[0].to(torch.complex128)
    left = mean + (source - mean * codes.sum(0)) * codes[18].conj()
    right = mean + (destination - mean * codes.sum(0)) * codes[18].conj()
    centered = (left - right).to(torch.complex64)
    assert byte_equal(centered, value["arms"]["centered"]["difference"])
    assert byte_equal(
        tool.model(centered[None])[0], value["arms"]["learned_continuous"]["difference"]
    )
    for arm in value["arms"].values():
        expected = (destination + arm["difference"].to(torch.complex128) * codes[18]).to(
            torch.complex64
        )
        assert byte_equal(arm["content"].raw[0], expected)
        assert byte_equal(arm["content"].raw[1:], value["original"].raw[1:])
        assert byte_equal(arm["content"].overview, value["original"].overview)
    json.dumps(transfer_metadata(value), allow_nan=False)
    value["arms"]["learned_continuous"]["content"].raw.zero_()
    assert content_digest(mind.state()) == before


def test_within_scene_same_role_copy_is_exact_noop(monkeypatch, mind, tmp_path):
    source, _, tool = operands(monkeypatch, mind, tmp_path)
    value = propose_transfer(
        mind, source, source, readout=tool, source_index=0, destination_index=0
    )
    for name in ARMS:
        assert not value["arms"][name]["changed"]
        assert byte_equal(value["arms"][name]["content"].raw, source["original"].raw)
    assert install_transfer(mind, value, "learned_continuous")["installed"]
    assert byte_equal(mind.working.content.raw, source["original"].raw)


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_installs_saves_reloads_and_undoes_real_work(monkeypatch, mind, tmp_path, arm):
    value, _ = proposed(monkeypatch, mind, tmp_path)
    memory = content_digest(mind.perception.history.state())
    receipt = install_transfer(mind, value, arm)
    assert receipt["installed"] and mind.working.episode == 1
    assert content_digest(mind.working.content.state()) == content_digest(
        value["arms"][arm]["content"].state()
    )
    expected_render = mind.perception.render_working()
    saved = tmp_path / "transferred-work.pt"
    torch.save(mind.state(), saved)
    restored = restore_visual_mind(mind.perception.codec, torch.load(saved, weights_only=True))
    assert torch.equal(expected_render, restored.perception.render_working())
    if arm == "unchanged":
        assert restored.working_origin == "recalled" and not restored.working.history
    else:
        assert restored.working_origin == "constructed" and restored.working_held
        assert restored.working.provenance["sources"] == [0, 1]
        restored.perception.undo_working()
        assert content_digest(restored.working.content.state()) == content_digest(
            value["original"].state()
        )
    assert content_digest(restored.perception.history.state()) == memory


@pytest.mark.parametrize(
    "side,settings",
    [
        ("source", {"status": "ambiguous"}),
        ("destination", {"status": "ambiguous"}),
        ("source", {"phase": (0, 3)}),
    ],
)
def test_refusal_and_unsupported_geometry_emit_nothing(monkeypatch, mind, tmp_path, side, settings):
    source, destination, tool = operands(
        monkeypatch, mind, tmp_path, **{side + "_settings": settings}
    )
    before = content_digest(mind.state())
    value = propose_transfer(mind, source, destination, readout=tool)
    assert value["status"] != "ready" and value["arms"] == {}
    assert not install_transfer(mind, value)["installed"]
    assert content_digest(mind.state()) == before


def test_changed_inputs_bank_weights_and_foreign_owner_are_rejected(monkeypatch, mind, tmp_path):
    source, destination, tool = operands(monkeypatch, mind, tmp_path)
    other = restore_visual_mind(mind.perception.codec, mind.state())
    with pytest.raises(ValueError, match="another mind"):
        propose_transfer(other, source, destination, readout=tool)
    source["memory_slots"][0] += 1
    with pytest.raises(ValueError, match="changed after inference"):
        propose_transfer(mind, source, destination, readout=tool)
    value, tool = proposed(monkeypatch, mind, tmp_path)
    with torch.no_grad():
        tool.model.alpha.add_(0.1)
    with pytest.raises(ValueError, match="readout changed"):
        install_transfer(mind, value)
    value, _ = proposed(monkeypatch, mind, tmp_path)
    mind.perception.bank.vectors[0, 0] += 1
    with pytest.raises(ValueError, match="changed"):
        install_transfer(mind, value)


@pytest.mark.parametrize(
    "damage", ["difference", "source", "destination", "handles", "outside", "nonfinite"]
)
def test_saved_corruption_is_rejected_even_with_rehashed_journal(
    monkeypatch, mind, tmp_path, damage
):
    value, _ = proposed(monkeypatch, mind, tmp_path)
    install_transfer(mind, value, "learned_patterns")
    state = mind.state()
    work = state["working"]
    operation = work["provenance"]["operation"]
    if damage == "difference":
        operation["difference"].add_(1)
        operation["difference_sha256"] = content_digest(operation["difference"])
    elif damage in {"source", "destination"}:
        operation[damage]["slot"] += 1
    elif damage == "handles":
        operation["handles"][0] = (operation["handles"][0] + 1) % mind.perception.bank.n
    elif damage == "nonfinite":
        operation["difference"][0] = complex(float("nan"), 0)
        operation["difference_sha256"] = content_digest(operation["difference"])
    else:
        work["content"]["overview"][0] += 1
    rehash_working(work)
    with pytest.raises(ValueError):
        restore_visual_mind(mind.perception.codec, state)


def test_install_history_failure_and_changed_source_leave_work_untouched(
    monkeypatch, mind, tmp_path
):
    value, _ = proposed(monkeypatch, mind, tmp_path)
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="byte cap"):
        install_transfer(mind, value, max_history_bytes=1)
    assert content_digest(mind.state()) == before
    record = mind.perception.history.record_at(0)
    record["scales"].mul_(0.9)
    replace_visual_record(mind, 0, record)
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="retained source changed"):
        install_transfer(mind, value)
    assert content_digest(mind.state()) == before
