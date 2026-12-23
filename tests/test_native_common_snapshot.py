"""Embedded common history, native checkpoint validation and continuation."""

import json

import pytest
import torch

from cliste.core.intake import IntakeCursor
from cliste.core.snapshot_io import digest
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import PackedVector, VectorMember
from cliste.life.visual import persistence
from cliste.life.visual.history import NativeHistoryStore
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.snapshot import COMMON_MEMORY_KIND
from cliste.core.memory import Memory
from cliste.core.mind import Mind
from native_fixtures import assert_state, codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def test_common_checkpoint_preserves_native_history_and_continuation(codec, tmp_path):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    first, second = picture(seed=17), picture(81, 113, seed=18)
    mind.observe_batch([first, second, first], ticks=7, acquire=False)
    mind.recall_episode(0)
    mind.hold()
    mind.advance(13)

    before = mind.state()
    assert before["memory"]["kind"] == COMMON_MEMORY_KIND
    assert before["memory"]["schema"] == 3
    assert "contexts" not in before and "current_context" not in before
    assert "episodes" not in before["memory"]
    assert type(mind) is Mind
    assert isinstance(mind.memory, Memory)
    assert mind.perception.history.history is mind.memory
    assert_state(before["memory"]["history"], mind.memory.state())

    name = persistence.save(home, mind)
    restored, _, restored_name = persistence.load(home)
    assert isinstance(restored.perception.history, NativeHistoryStore)
    assert type(restored) is Mind
    assert isinstance(restored.memory, Memory)
    assert restored.perception.history.history is restored.memory
    assert restored_name == name
    assert_state(restored.state(), before)
    assert_state(restored.contexts, mind.contexts)
    assert_state(restored.context.state(), mind.context.state())
    assert_state(restored.perception.render_working(), mind.perception.render_working())
    for learner in (restored, mind):
        learner.observe(second, ticks=9, acquire=False)
    assert_state(restored.state(), mind.state())
    assert_state(restored.perception.history.episodes, mind.perception.history.episodes)


def test_intake_cursor_is_validated_against_visual_admissions_in_mixed_history(codec, tmp_path):
    home = tmp_path / "life"
    mind, _, birth = persistence.birth(
        home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8
    )
    cursor = IntakeCursor(
        source_kind="image", source_sha256="a" * 64, next_ordinal=1, admitted=1, status="complete"
    )
    mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64), ticks=2)
    with pytest.raises(ValueError, match="intake progress"):
        persistence.save(home, mind, intake=cursor)
    assert (home / "snapshots" / "LATEST").read_text().strip() == birth

    assert mind.observe(picture(seed=5), acquire=False) == 1
    persistence.save(home, mind, intake=cursor)
    mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64) * 1j)
    latest = persistence.save(home, mind, intake=cursor)
    restored, actual, name = persistence.load(home)
    assert name == latest and actual == cursor
    assert restored.size == 3
    assert restored.perception.history.read_view().eligible_indices == (1,)
    assert restored.working.episode == 2


@pytest.mark.parametrize("nested", [False, True])
def test_mixed_common_checkpoint_preserves_visual_and_ordinary_history(codec, tmp_path, nested):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    if nested:
        mind.perception.enable_recurrence()
    vector = torch.ones(codec.dim, dtype=torch.complex64)
    ordinary = mind.memory.observe(vector)
    assert mind.observe(picture(seed=19), acquire=False) == 1
    visual = mind.memory.whole_at(1)
    opaque = VectorMember(vector * 1j, "test:sensor", ("source",))
    sensory = mind.memory.observe([visual, opaque], projection=visual)
    assert mind.size == 3
    assert_state(mind.memory.parts(ordinary), vector[None])
    assert mind.memory.occurrence_index(visual) == 1
    assert mind.memory.occurrence_index(sensory) == 2
    attached = create_visual_mind(codec, max_patterns=8, memory=mind.memory)
    reader = attached.perception.history.read_view()
    assert reader.eligible_indices == (1,)
    assert len(reader) == 3
    assert not reader.is_visual(0) and reader.is_visual(1) and not reader.is_visual(2)
    assert_state(reader.envelope_at(1), mind.perception.history.envelope_at(1))
    mind.recall_episode(2)
    mind.hold()
    expected = content_digest(mind.state())
    name = persistence.save(home, mind, keep=1)
    restored, _, actual = persistence.load(home)
    assert name == actual and content_digest(restored.state()) == expected
    assert restored.size == 3
    assert_state(restored.working.content, visual)
    retained = restored.memory.members(sensory)[1]
    assert isinstance(retained, VectorMember)
    assert_state(retained.decoded(), opaque.decoded())
    assert restored.working.episode == 2 and restored.working_held
    assert restored.perception.history.read_view().eligible_indices == (1,)
    restored.release()
    assert restored.observe(picture(seed=20), acquire=False) == 3
    assert restored.perception.history.read_view().eligible_indices == (1, 3)


def test_ordinary_only_visual_checkpoint_and_selected_core_work(codec, tmp_path):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    vector = torch.ones(codec.dim, dtype=torch.complex64)
    mind.memory.observe(vector)
    mind.recall_episode(0)
    assert mind.perception.history.read_view().eligible_indices == ()
    name = persistence.save(home, mind)
    restored, _, actual = persistence.load(home)
    assert actual == name
    assert_state(restored.state(), mind.state())
    assert_state(restored.working.content, vector)
    assert restored.observe(picture(seed=20), acquire=False) == 1


def test_core_projection_of_encoded_visual_encounter_survives_snapshot(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.perception.history
    record = visual.pack_record(codec.encode_dense(picture(seed=31)))
    encounters, projections = visual.prepare_records([record])
    assert mind.admit_encoded(encounters[0], projection=projections[0]) == 0
    assert_state(mind.working.content, projections[0].decoded().to(torch.complex64))
    restored = restore_visual_mind(codec, mind.state())
    assert_state(restored.state(), mind.state())
    assert restored.perception.history.read_view().eligible_indices == (0,)
    restored.recall_episode(0)
    assert_state(restored.working.content.state(), visual.dense_percept_at(0).state())


def test_codec_trial_checkpoint_preserves_selected_ordinary_work(codec, tmp_path):
    from test_native_codec_versions import enable, saved_variant

    mind = create_visual_mind(codec, max_patterns=8)
    mind.observe(picture(seed=32))
    candidate = saved_variant(codec, tmp_path)
    enable(mind, candidate)
    assert mind.observe(picture(seed=33), acquire=False) == 1
    vector = torch.ones(codec.dim, dtype=torch.complex64)
    assert mind.admit_encoded(vector) == 2
    mind.hold()
    state = mind.state()
    assert state["schema"] == 4
    restored = restore_visual_mind(codec, state, candidate_codec=candidate)
    assert_state(restored.state(), state)
    assert restored.perception.history.read_view().eligible_indices == (0, 1)
    assert restored.working_held and restored.working.episode == 2
    assert_state(restored.working.content, vector)
    state["working"]["state"]["held"] = False
    with pytest.raises(ValueError, match="invalid native core working selection"):
        restore_visual_mind(codec, state, candidate_codec=candidate)


def test_lidar_checkpoint_requires_the_same_captured_common_history(codec):
    from cliste.life.visual.snapshot import export
    from test_native_lidar import scan

    first = create_visual_mind(codec, max_patterns=8)
    second = create_visual_mind(codec, max_patterns=8)
    first.observe(picture(seed=42), acquire=False)
    second.observe(picture(seed=43), acquire=False)
    earlier = first.memory.state()
    first.perception.remember_lidar(scan(), 0)
    with pytest.raises(ValueError, match="no retained scan occurrences"):
        export(first, history=earlier, copy=True)
    second.perception.lidar = first.perception.lidar
    with pytest.raises(ValueError, match="LiDAR view belongs to a different learner history"):
        second.state()
    state = first.state()
    restored = restore_visual_mind(codec, state)
    assert_state(restored.state(), state)


def test_direct_visual_append_keeps_common_checkpoint_readable(codec, tmp_path):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.observe(picture(seed=20), acquire=False)
    visual = mind.perception.history
    record = visual.pack_record(codec.encode_dense(picture(seed=21)))
    encounters, projections = visual.prepare_records([record])
    mind.memory.observe_many(encounters, projections=projections)
    assert mind.size == 2 and mind.working.episode == 0
    attached = create_visual_mind(codec, max_patterns=8, memory=mind.memory)
    assert attached.memory is mind.memory
    assert_state(attached.perception.history.record_at(1), record)
    expected = content_digest(mind.state())
    name = persistence.save(home, mind, keep=1)
    restored, _, actual = persistence.load(home)
    assert actual == name and content_digest(restored.state()) == expected
    assert_state(restored.perception.history.record_at(1), record)


def test_visual_checkpoint_refuses_incompatible_typed_region_admitted_to_common_memory(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.perception.history
    record = visual.pack_record(codec.encode_dense(picture(seed=22)))
    encounters, projections = visual.prepare_records([record])
    members = list(encounters[0])
    packed = members[3]
    members[3] = VectorMember(packed.decoded(), packed.representation, packed.producer)
    mind.memory.observe_many([members], projections=projections)
    assert mind.size == 1
    with pytest.raises(ValueError, match="direct eight-bit"):
        mind.state()
    with pytest.raises(ValueError, match="direct eight-bit"):
        create_visual_mind(codec, max_patterns=8, memory=mind.memory)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("schema", "common memory"),
        ("duplicate_clock", "native life schema"),
        ("registry", "producer registry"),
        ("settings", "temporal settings"),
        ("projection", "projection differs"),
        ("storage", "direct eight-bit"),
    ],
)
def test_common_snapshot_rejects_malformed_payload(codec, damage, message):
    mind = create_visual_mind(codec, max_patterns=8)
    mind.observe(picture(seed=23), acquire=False)
    state = mind.state()
    memory = state["memory"]
    history = memory["history"]
    inner = history["state"]
    root = inner["occurrences"][0]
    if damage == "schema":
        memory["schema"] = 2
    elif damage == "duplicate_clock":
        state["current_context"] = mind.context.state()["vector"]
    elif damage == "registry":
        memory["allowed_identities"] = (("a" * 64, "b" * 64),)
    elif damage == "settings":
        settings = json.loads(inner["givens"])
        settings["tick_ms"] = 20
        inner["givens"] = json.dumps(settings)
    elif damage == "projection":
        inner["projections"][root] = inner["links"][root][0]
    else:
        region = inner["typed"][inner["links"][root][3]]
        region["value"] = PackedVector.from_state(region["value"]).decoded()
    history["digest"] = content_digest(inner)
    with pytest.raises(ValueError, match=message):
        restore_visual_mind(codec, state)


@pytest.mark.parametrize("damage", ["registry", "manifest_count"])
def test_invalid_common_snapshot_falls_back_without_losing_valid_head(codec, tmp_path, damage):
    home = tmp_path / "life"
    mind, _, _ = persistence.birth(home, tmp_path / "codec.pt", codec.identity[1], max_patterns=8)
    mind.observe(picture(seed=9), acquire=False)
    previous = persistence.save(home, mind)
    expected = content_digest(mind.state())
    mind.observe(picture(seed=10), acquire=False)
    newest = persistence.save(home, mind)
    directory = home / "snapshots" / newest
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if damage == "registry":
        state_path = directory / "state.pt"
        state = torch.load(state_path, weights_only=True)
        state["memory"]["allowed_identities"] = (("invalid", "invalid"),)
        torch.save(state, state_path)
        manifest["sha256"]["state.pt"] = digest(state_path)
    else:
        manifest["episodes"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="unreadable"):
        restored, _, name = persistence.load(home)
    assert name == previous
    assert content_digest(restored.state()) == expected
