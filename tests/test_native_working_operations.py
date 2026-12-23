"""Real native work, saved provenance, learned selection and restart behavior."""

from copy import deepcopy

import pytest
import torch

from cliste.codecs.perception import configure_perceptual_execution
from cliste.life.visual import persistence
from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.core.tensors import byte_equal
from cliste.core.tensors import content_digest
from cliste.life.visual.runtime import NativeLife
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.codecs.difference_readout import DifferenceReadout, Readout
from perception_reference import checkpoint_state


@pytest.fixture(autouse=True)
def execution():
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.get_num_threads(),
    )
    try:
        configure_perceptual_execution()
        torch.set_num_threads(2)
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cudnn.allow_tf32 = before[3]
        torch.backends.cudnn.benchmark = before[4]
        torch.set_num_threads(before[5])


@pytest.fixture
def codec(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(64).float()
        net.load_state_dict(checkpoint_state(64), strict=False)
        model = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path / "codec.pt"
    checksum = model.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


def picture(seed, height=80, width=80):
    return torch.randint(
        256, (3, height, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
    )


def acquire_distinct_patterns(mind):
    """Synthetic phasors exercise selection without claiming visual semantics."""
    phases = (
        torch.rand(64, mind.perception.codec.dim, generator=torch.Generator().manual_seed(13))
        * 6.28
    )
    mind.perception.bank.admit_ordered(torch.polar(torch.ones_like(phases), phases), acquire=True)
    assert mind.perception.bank.n == 16


@pytest.fixture
def mind(codec, request):
    value = create_visual_mind(codec, max_patterns=16)
    value.observe_batch([picture(1), picture(2)])
    acquire_distinct_patterns(value)
    value.recall_episode(0)
    return value


def readout_for(mind, tmp_path):
    path = tmp_path / "legacy-readout.pt"
    model = Readout(torch.eye(128, 8))
    with torch.no_grad():
        model.alpha.fill_(0.25)
        model.W.copy_(torch.eye(8) * 0.15)
    torch.save(model.state_dict(), path)
    return DifferenceReadout.from_legacy(
        path, mind.perception.codec, mind.perception.bank.vectors[: mind.perception.bank.n]
    )


def test_constructed_work_survives_intake_restart_and_exact_undo(mind):
    original = content_digest(mind.working.content.state())
    retained = content_digest(mind.perception.history.episodes)
    first = mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    edited = content_digest(mind.working.content.state())
    assert edited != original and first["history_steps"] == 1
    mind.perception.blend_working(1, 0.3)
    blended = content_digest(mind.working.content.state())
    assert mind.working_origin == "constructed"
    assert mind.working.provenance["sources"] == [0, 1]
    assert mind.working.provenance["context_anchor"] == 0
    assert len(mind.working.provenance["patterns"]) == 1
    assert mind.state()["schema"] == 3
    mind.observe(picture(3, 75, 93))
    assert mind.size == 3 and content_digest(mind.perception.history.episodes[:2]) == retained
    assert content_digest(mind.working.content.state()) == blended
    restored = restore_visual_mind(mind.perception.codec, mind.state())
    assert restored.working_origin == "constructed" and restored.working_held
    assert torch.equal(restored.perception.render_working(), mind.perception.render_working())
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == edited
    assert restored.working.provenance["sources"] == [0]
    restored.perception.undo_working()
    assert content_digest(restored.working.content.state()) == original
    assert restored.working_origin == "recalled" and not restored.working.history
    assert restored.state()["schema"] == 2
    restored.release()
    restored.observe(picture(4))
    assert restored.working_origin == "observed" and restored.working.episode == 3


def test_new_operation_uses_current_vectors_and_preserves_both_blend_sources(mind):
    mind.perception.blend_working(1, 0.4)
    before = mind.working.content.raw.clone()
    codes = mind.perception.codec.model._net.codes()
    expected = before[0] + (mind.perception.bank.vectors[0] - mind.perception.bank.vectors[1]) * (
        codes[3] - codes[1]
    )
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    assert byte_equal(mind.working.content.raw[0], expected)
    assert byte_equal(mind.working.content.raw[1:], before[1:])
    assert mind.working.provenance["sources"] == [0, 1]


@pytest.mark.parametrize("damage", ["origin", "sources", "identity", "history", "kind"])
def test_malformed_constructed_state_never_becomes_recalled_content(mind, damage):
    mind.perception.blend_working(1, 0.4)
    state = mind.state()
    working = state["working"]
    if damage == "origin":
        working["origin"] = mind.origin_codes[1].clone()
    elif damage == "sources":
        working["provenance"]["sources"] = [999]
    elif damage == "identity":
        working["content"]["state_sha256"] = "f" * 64
    elif damage == "history":
        working["history"][0]["after_sha256"] = "0" * 64
    else:
        working["provenance"]["kind"] = "observed"
    with pytest.raises(ValueError):
        restore_visual_mind(mind.perception.codec, state)


def test_history_limits_and_geometry_rejection_leave_state_unchanged(mind):
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="byte cap"):
        mind.perception.blend_working(1, 0.5, max_history_bytes=1)
    assert content_digest(mind.state()) == before
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1], history_limit=1)
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="history limit"):
        mind.perception.blend_working(1, 0.5, history_limit=1)
    assert content_digest(mind.state()) == before
    mind.observe(picture(7, 91, 83))
    before = content_digest(mind.state())
    with pytest.raises(ValueError, match="geometry"):
        mind.perception.blend_working(2, 0.5)
    assert content_digest(mind.state()) == before


def rehash_working(working):
    """A checksum alone must not legitimize invented operation provenance."""
    snapshots = [item["before"] for item in working["history"][1:]]
    snapshots.append({k: v for k, v in working.items() if k != "history"})
    for item, after in zip(working["history"], snapshots, strict=True):
        item["after_sha256"] = content_digest(after)


@pytest.mark.parametrize(
    "damage", ["sources", "patterns", "weight", "slots", "handles", "readout", "dimension"]
)
def test_rehashed_invalid_operation_provenance_is_rejected(mind, damage):
    mind.perception.blend_working(1, 0.4)
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    state = mind.state()
    work = state["working"]
    operation = work["provenance"]["operation"]
    if damage == "sources":
        # Omit a contributor from both current and intermediate work, keeping
        # the byte chain internally consistent. The first blend must catch it.
        work["provenance"]["sources"] = [0]
        work["history"][1]["before"]["provenance"]["sources"] = [0]
    elif damage == "patterns":
        work["provenance"]["patterns"] = []
    elif damage == "weight":
        work["history"][1]["before"]["provenance"]["operation"]["weight"] = -1.0
    elif damage == "slots":
        operation["slots"] = [1, 1]
    elif damage == "handles":
        operation["handles"] = [2, 3]
    elif damage == "readout":
        operation["readout"] = {"correction_count": 2}
    else:
        # All tensors agree with one another, but not with this life's codec.
        for key in ("raw", "overview", "dimensions"):
            value = work["content"][key]
            work["content"][key] = torch.cat([value, value], dim=-1)
    rehash_working(work)
    with pytest.raises(ValueError):
        restore_visual_mind(mind.perception.codec, state)


def test_prefix_references_survive_append_but_reject_changed_referenced_content(mind):
    mind.perception.bank.n = 8
    mind.perception.exchange_features(0, [1, 3], handles=[0, 1])
    state = mind.state()
    original_digest = content_digest(state)
    # Independent later patterns do not change the prefix used by this operation.
    mind.perception.bank.n = 12
    expanded = mind.state()
    assert restore_visual_mind(mind.perception.codec, expanded).working_origin == "constructed"
    changed = deepcopy(expanded)
    changed["bank"]["vectors"][0].mul_(-1)
    with pytest.raises(ValueError, match="prefix"):
        restore_visual_mind(mind.perception.codec, changed)
    assert content_digest(state) == original_digest


def test_learned_proposals_preserve_exchange_across_roundtrip(mind, tmp_path):
    tool = readout_for(mind, tmp_path)
    bank = mind.perception.bank.vectors[: mind.perception.bank.n]
    raw = mind.working.content.raw[:2]
    slots = torch.tensor([[1, 3], [2, 5]])
    actual = tool.propose(raw, slots, mind.perception.codec, bank, bank)
    artifact = tmp_path / "compatible.pt"
    tool.save(artifact)
    loaded = DifferenceReadout.load(artifact, mind.perception.codec, bank)
    repeated = loaded.propose(raw, slots, mind.perception.codec, bank, bank)
    assert byte_equal(repeated["exchange"], actual["exchange"])
    result = mind.perception.exchange_features(0, slots[0], readout=loaded)
    assert result["operation"]["readout"] == tool.namespace
    assert byte_equal(mind.working.content.raw[0], actual["exchange"][0])


def test_readout_correction_stays_fixed_when_candidate_bank_grows(mind, tmp_path):
    mind.perception.bank.n = 8
    tool = readout_for(mind, tmp_path)
    original = mind.perception.bank.vectors[:8]
    raw, slots = mind.working.content.raw[:1], torch.tensor([[1, 3]])
    before = tool.predict(raw, slots, mind.perception.codec, original)
    expanded = mind.perception.bank.vectors[:12]
    after = tool.predict(raw, slots, mind.perception.codec, expanded)
    assert byte_equal(before, after)
    independent_candidates = expanded.flip(0).clone()
    assert tool.propose(raw, slots, mind.perception.codec, expanded, independent_candidates)[
        "handles"
    ].shape == (1, 2)
    with torch.no_grad():
        mind.perception.bank.vectors[0].mul_(-1)
    with pytest.raises(ValueError, match="prefix"):
        tool.predict(raw, slots, mind.perception.codec, expanded)


def test_life_saves_constructed_state_and_rolls_back_on_failed_publication(
    codec, tmp_path, monkeypatch
):
    home = tmp_path / "home"
    mind, cursor, _ = persistence.birth(
        home, tmp_path / "codec.pt", codec.identity[1], max_patterns=16
    )
    mind.observe_batch([picture(1), picture(2)])
    acquire_distinct_patterns(mind)
    mind.recall_episode(0)
    life = NativeLife(mind, home, intake=cursor, keep=1)
    life.blend_working(1, 0.4)
    restored, _, _ = persistence.load(home)
    assert content_digest(restored.state()) == content_digest(mind.state())
    before = content_digest(mind.state())

    def fail():
        raise OSError("simulated full disk")

    monkeypatch.setattr(life, "_save", fail)
    with pytest.raises(OSError, match="full disk"):
        life.exchange_features(0, [1, 3], handles=[0, 1])
    assert content_digest(mind.state()) == before
    with pytest.raises(OSError):
        life.undo_working()
    assert content_digest(mind.state()) == before
