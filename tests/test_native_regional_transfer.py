"""Real current-work composition, overlap geometry, persistence and authority."""

from copy import deepcopy
import json

import pytest
import torch

from cliste.life.visual import cli
from cliste.life.visual import persistence
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.snapshot import restore as restore_visual_mind
from native_fixtures import replace_visual_record
from cliste.life.visual.regional_transfer import (
    apply_regional_differences,
    install_regional_transfer,
    propose_regional_transfer,
    region_mapping,
    regional_transfer_metadata,
)
from cliste.core.snapshot_io import digest
from cliste.codecs.representation import region_origins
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


def brute_mapping(source_shape, destination_shape, box, destination):
    """Small independent enumeration: duplicate occurrences must not disappear."""
    source = region_origins(*source_shape).tolist()
    result = []
    y, x, height, width = box
    dy, dx = destination
    for row, (oy, ox) in enumerate(region_origins(*destination_shape).tolist()):
        for slot in range(64):
            gy, gx = oy + (slot // 8) * 8, ox + (slot % 8) * 8
            if not (dy <= gy < dy + height and dx <= gx < dx + width):
                continue
            sy, sx = y + gy - dy, x + gx - dx
            possible = []
            for source_row, (soy, sox) in enumerate(source):
                ly, lx = (sy - soy) // 8, (sx - sox) // 8
                if 0 <= ly < 8 and 0 <= lx < 8:
                    possible.append(
                        ((2 * ly - 7) ** 2 + (2 * lx - 7) ** 2, source_row, ly * 8 + lx)
                    )
            _, source_row, source_slot = min(possible)
            result.append([source_row, source_slot, row, slot])
    return torch.tensor(result)


@pytest.mark.parametrize(
    "shape,box,destination",
    [
        ((80, 80), (8, 8, 16, 16), (40, 40)),
        ((193, 219), (48, 56, 96, 96), (96, 112)),
        ((64, 64), (0, 0, 64, 64), (0, 0)),
    ],
)
def test_mapping_matches_independent_occurrence_enumeration(shape, box, destination):
    actual = region_mapping(shape, shape, box, destination)
    assert torch.equal(actual, brute_mapping(shape, shape, box, destination))
    if shape == (80, 80):
        assert len(actual) == 9  # Four cells, with 1, 2, 2, and 4 occurrences.
        assert actual[:, 2].unique().tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "box,destination",
    [
        ((1, 0, 8, 8), (0, 0)),
        ((0, 0, 0, 8), (0, 0)),
        ((0, 0, 88, 8), (0, 0)),
        ((0, 0, 16, 16), (72, 0)),
        ((0, 0, 16, 16), (0, -8)),
        ((False, 0, 16, 16), (0, 0)),
    ],
)
def test_invalid_geometry_has_no_partial_proposal(mind, tmp_path, box, destination):
    tool = readout_for(mind, tmp_path)
    before = content_digest(mind.state())
    with pytest.raises(ValueError):
        propose_regional_transfer(mind, 1, box, destination, readout=tool)
    assert content_digest(mind.state()) == before


def test_proposal_matches_independent_current_probes_and_bound_sums(mind, tmp_path):
    tool = readout_for(mind, tmp_path)
    mind.perception.blend_working(1, 0.2)
    before = content_digest(mind.state())
    proposal = mind.perception.propose_regional_transfer(1, (8, 8, 16, 16), (40, 40), readout=tool)
    original = proposal["original"]
    source = mind.perception.history.dense_percept(mind.perception.history.episodes[1])
    codes = mind.perception.codec.model._net.codes().to(torch.complex128)
    mean = tool.correction_mean
    expected = []
    for source_row, source_slot, row, slot in proposal["mapping"].tolist():
        left = (
            mean
            + (source.raw[source_row].to(torch.complex128) - mean * codes.sum(0))
            * codes[source_slot].conj()
        )
        right = (
            mean
            + (original.raw[row].to(torch.complex128) - mean * codes.sum(0)) * codes[slot].conj()
        )
        expected.append(tool.model((left - right).to(torch.complex64)[None])[0])
    torch.testing.assert_close(proposal["differences"], torch.stack(expected), rtol=1e-6, atol=1e-6)
    for row in proposal["mapping"][:, 2].unique().tolist():
        terms = torch.zeros((64, mind.perception.codec.dim), dtype=torch.complex128)
        for index, (_, _, target_row, slot) in enumerate(proposal["mapping"].tolist()):
            if row == target_row:
                terms[slot] = proposal["differences"][index].to(torch.complex128) * codes[slot]
        expected_raw = (original.raw[row].to(torch.complex128) + terms.sum(0)).to(torch.complex64)
        assert byte_equal(proposal["content"].raw[row], expected_raw)
    assert byte_equal(proposal["content"].overview, original.overview)
    assert byte_equal(proposal["content"].dimensions, original.dimensions)
    assert content_digest(mind.state()) == before
    json.dumps(regional_transfer_metadata(proposal), allow_nan=False)
    # Batching changes workspace, not numerical accumulation order.
    smaller = apply_regional_differences(
        original,
        proposal["mapping"],
        proposal["differences"],
        codes.to(torch.complex64),
        max_batch=1,
    )
    assert byte_equal(smaller.raw, proposal["content"].raw)


def test_successive_edits_save_reload_undo_and_preserve_prior_sources(mind, tmp_path):
    tool = readout_for(mind, tmp_path)
    retained = content_digest(mind.perception.history.state())
    original = content_digest(mind.working.content.state())
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    original_patterns = deepcopy(mind.working.provenance["patterns"])
    pre_transfer = content_digest(mind.working.content.state())
    first = mind.perception.transfer_region(1, (8, 8, 16, 16), (40, 40), readout=tool)
    first_content = deepcopy(mind.working.content)
    second_proposal = mind.perception.propose_regional_transfer(
        1, (48, 48, 16, 16), (8, 8), readout=tool
    )
    assert content_digest(second_proposal["original"].state()) == content_digest(
        first_content.state()
    )
    second = mind.perception.install_regional_transfer(second_proposal)
    assert first["history_steps"] == 2 and second["history_steps"] == 3
    assert byte_equal(mind.working.content.raw[1:], first_content.raw[1:])
    assert mind.working.provenance["sources"] == [0, 1]
    assert mind.working.provenance["patterns"] == original_patterns
    assert mind.working_origin == "constructed" and mind.working_held
    path = tmp_path / "constructed.pt"
    torch.save(mind.state(), path)
    restored = restore_visual_mind(mind.perception.codec, torch.load(path, weights_only=True))
    assert torch.equal(restored.perception.render_working(), mind.perception.render_working())
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == content_digest(first_content.state())
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == pre_transfer
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == original
    assert content_digest(restored.perception.history.state()) == retained


@pytest.mark.parametrize(
    "mind,damage",
    [
        (False, damage)
        for damage in ("content", "mapping", "differences", "working", "held", "weights", "bank")
    ]
    + [(True, "source")],
    indirect=["mind"],
)
def test_stale_or_tampered_proposals_never_install(mind, tmp_path, damage):
    tool = readout_for(mind, tmp_path)
    proposal = propose_regional_transfer(mind, 1, (8, 8, 16, 16), (40, 40), readout=tool)
    if damage == "content":
        proposal["content"].raw[0, 0] += 1
    elif damage == "mapping":
        proposal["mapping"][0, 0] += 1
    elif damage == "differences":
        proposal["differences"][0, 0] += 1
    elif damage == "working":
        mind.perception.blend_working(1, 0)
    elif damage == "held":
        mind.hold()
    elif damage == "weights":
        with torch.no_grad():
            tool.model.alpha.add_(0.01)
    elif damage == "bank":
        mind.perception.bank.vectors[0, 0] += 1
    else:
        record = mind.perception.history.record_at(1)
        record["scales"].mul_(0.9)
        replace_visual_record(mind, 1, record)
    before = content_digest(mind.state())
    with pytest.raises(ValueError):
        install_regional_transfer(mind, proposal)
    assert content_digest(mind.state()) == before


@pytest.mark.parametrize(
    "damage", ["difference", "mapping", "before", "outside", "sources", "namespace"]
)
def test_saved_corruption_fails_even_with_rehashed_journal(mind, tmp_path, damage):
    tool = readout_for(mind, tmp_path)
    mind.perception.transfer_region(1, (8, 8, 16, 16), (8, 8), readout=tool)
    state = mind.state()
    work = state["working"]
    operation = work["provenance"]["operation"]
    if damage == "difference":
        operation["differences"][0, 0] += 1
        operation["differences_sha256"] = content_digest(operation["differences"])
    elif damage == "mapping":
        operation["mapping"][0, 1] += 1
        operation["mapping_sha256"] = content_digest(operation["mapping"])
    elif damage == "before":
        operation["before_sha256"] = "0" * 64
    elif damage == "outside":
        work["content"]["raw"][1, 0] += 1
    elif damage == "sources":
        work["provenance"]["sources"] = [0]
    else:
        operation["readout_namespace"]["dimension"] += 1
    rehash_working(work)
    with pytest.raises(ValueError):
        restore_visual_mind(mind.perception.codec, state)


def test_resource_and_history_failures_preserve_work(mind, tmp_path):
    tool = readout_for(mind, tmp_path)
    proposal = propose_regional_transfer(mind, 1, (8, 8, 16, 16), (40, 40), readout=tool)
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="byte cap"):
        install_regional_transfer(mind, proposal, max_history_bytes=1)
    assert content_digest(mind.state()) == before
    # Enough to read the scene, insufficient for even one inference batch.
    mind.perception.codec.model.max_vector_bytes = 8_000
    with pytest.raises(ValueError, match="max_vector_bytes"):
        propose_regional_transfer(mind, 1, (8, 8, 16, 16), (40, 40), readout=tool)
    assert content_digest(mind.state()) == before


def test_native_cli_transfers_and_persists_current_work(tmp_path, codec):
    home = tmp_path / "life"
    checkpoint = tmp_path / "codec.pt"
    active, _, _ = persistence.birth(home, checkpoint, digest(checkpoint), max_patterns=8)
    active.observe_batch([picture(1), picture(2)])
    active.recall_episode(0)
    persistence.save(home, active)
    readout = readout_for(active, tmp_path)
    artifact = tmp_path / "readout.pt"
    readout.save(artifact)
    expected = active.perception.transfer_region(1, (8, 8, 16, 16), (40, 40), readout=readout)
    result = cli.main(
        [
            "--home",
            str(home),
            "transfer-region",
            "1",
            "--source-box",
            "8",
            "8",
            "16",
            "16",
            "--destination-origin",
            "40",
            "40",
            "--readout",
            str(artifact),
        ]
    )
    assert result["installed"] and result["snapshot"]
    assert result["history_steps"] == expected["history_steps"]
    restored, _, _ = persistence.load(home)
    assert content_digest(restored.working.content.state()) == content_digest(
        active.working.content.state()
    )
    json.dumps(result, allow_nan=False)
