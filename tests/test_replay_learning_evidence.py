"""Ordinary replay owns learning state while retaining the original encoded evidence."""

import dataclasses
import hashlib
import json
from copy import deepcopy

import pytest
import torch

from cliste.codecs.innate import Innate, InnateNet, file_sha256
from cliste.core import Memory, snapshot
from cliste.core.context import Context
from cliste.core.episodes import Episodes
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.sleep import sleep
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember, state_digest


SCENE = "cliste.replay.scene.v1:"
DESCRIPTION = "cliste.replay.description.v1:"
CAPTIONS = [["catdog", "catdog"], ["bird", "bird"], ["catdog"], ["bird"]]


@pytest.fixture
def configured_life(tmp_path):
    path = tmp_path / "innate-vision.pt"
    # The deterministic untrained model exercises the actual visual interface.
    # The test establishes storage and replay behavior, with no recognition claim.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        torch.save(InnateNet().state_dict(), path)
    g = dataclasses.replace(
        Givens.colour(seed=2), min_pair=2, innate_vision=path.name, innate_sha256=file_sha256(path)
    )
    mind = Mind.born(g, innate=Innate.load(path, g.innate_sha256))
    frames = torch.rand(2, g.sensors, g.features, generator=torch.Generator().manual_seed(3))
    return mind, frames, tmp_path


def typed_values(view, row, prefix):
    return [
        member
        for member in view.members(view.whole_at(row))
        if isinstance(member, VectorMember) and member.representation.startswith(prefix)
    ]


def stored_slots(association_state, row, prefix):
    typed = association_state["typed"]
    return [
        slot
        for slot in association_state["links"][association_state["occurrences"][row]]
        if slot in typed and typed[slot]["representation"].startswith(prefix)
    ]


def original_values(mind, frames):
    scenes, descriptions = [], []
    for i, captions in enumerate(CAPTIONS):
        frame = frames[i % 2]
        scene = mind.meaning_of(frame)
        assert scene is not None and scene.shape == (2048,)
        rows = mind.units.describe_many([mind.units.read_text(text) for text in captions])
        scenes.append(scene)
        descriptions.append(rows)
        mind.tick(2)
        assert mind.perceive_photo(frame, captions).row == i
        if i == 0:
            mind.hold()
    return scenes, descriptions


def spellings(mind, vectors):
    return [mind.units.spellings(seq) for seq in mind.units.read_descriptions(vectors)]


def test_scene_and_description_members_survive_reconsolidation_and_replay(configured_life):
    mind, frames, home = configured_life
    scenes, descriptions = original_values(mind, frames)
    original = torch.cat(descriptions)
    assert mind.working_held and mind.working.episode == 0

    # A reading recorded through the replay writer has an explicit zero scene.
    # An independent ordinary admission has no supplied scene at all.
    mind.tick(2)
    reading = mind.perceive_reading(mind.units.read_text("a")[0])
    external = mind.admit_encoded(torch.ones(2048, dtype=torch.complex64), ticks=2)
    assert (reading, external) == (4, 5)
    assert mind.working_held and mind.working.episode == 0
    zero = torch.zeros_like(scenes[0])

    def check_original(memory):
        view = memory.read_view()
        for row, (scene, rows) in enumerate(zip(scenes, descriptions, strict=True)):
            (retained,) = typed_values(view, row, SCENE)
            assert retained.representation == f"{SCENE}{mind.givens.innate_sha256}"
            assert retained.producer == (mind.givens.innate_sha256,)
            assert isinstance(retained.value, torch.Tensor)
            assert torch.equal(retained.value, scene)
            members = typed_values(view, row, DESCRIPTION)
            assert len(members) == len(rows)
            assert torch.equal(torch.stack([member.decoded() for member in members]), rows)
        (retained_zero,) = typed_values(view, reading, SCENE)
        assert torch.equal(retained_zero.decoded(), zero)
        assert not typed_values(view, external, SCENE)
        assert not typed_values(view, reading, DESCRIPTION)
        assert not typed_values(view, external, DESCRIPTION)
        # Re-encode the supplied early captions independently. The returned
        # occurrence identities, including multiple equally good answers, are
        # found by the shared Memory lookup interface.
        seed = str(mind.givens.seed)
        mode = "words" if mind.givens.word_space else "letters"
        cue_pairs = ((0, [0, 2]), (2, [1, 3]))
        for ordinal, expected_rows in cue_pairs:
            cue = VectorMember(
                original[ordinal],
                f"{DESCRIPTION}{seed}:{mode}",
                ("cliste.core.text.Units:v1", seed, mode),
            )
            (wholes,) = view.lookup([cue])
            assert [view.occurrence_index(whole) for whole in wholes] == expected_rows

    check_original(mind.memory)
    assert torch.equal(mind.episodes.meanings, torch.stack([*scenes, zero, zero]))
    assert torch.equal(mind.episodes.descriptions, original)
    assert mind.episodes.description_count == len(original) == 6
    state = mind.episodes.state()
    assert "descriptions" not in state and "meanings" not in state
    associations = state["associations"]
    assert stored_slots(associations, 0, SCENE) == stored_slots(associations, 2, SCENE)
    assert stored_slots(associations, 1, SCENE) == stored_slots(associations, 3, SCENE)
    assert stored_slots(associations, 0, SCENE) != stored_slots(associations, 1, SCENE)
    first, second, third, fourth = (
        stored_slots(associations, row, DESCRIPTION) for row in range(4)
    )
    assert first == third * 2 and second == fourth * 2 and first != second
    assert state["description_revisions"]["description_count"] == 6
    assert state["description_revisions"]["records"] == []

    before = content_digest(mind.memory.state())
    before_working = content_digest(mind.working_state())
    initial = sleep(mind, mode="none")
    assert initial.joins_added == 7
    assert initial.joins == [
        ("a", "t"),
        ("b", "i"),
        ("c", "at"),
        ("o", "g"),
        ("bi", "r"),
        ("d", "og"),
        ("cat", "dog"),
    ]
    current = mind.episodes.descriptions
    assert spellings(mind, current) == [
        ["catdog"],
        ["catdog"],
        ["bir", "d"],
        ["bir", "d"],
        ["catdog"],
        ["bir", "d"],
    ]
    assert spellings(mind, original) == [list(text) for group in CAPTIONS for text in group]
    assert not torch.equal(original, current)
    assert content_digest(mind.memory.state()) == before
    assert content_digest(mind.working_state()) == before_working
    check_original(mind.memory)
    assert sleep(mind, mode="none").joins_added == 0
    assert torch.equal(mind.episodes.descriptions, current)

    revised = mind.episodes.state()["description_revisions"]
    assert revised["description_count"] == len(revised["records"]) == 6
    view = mind.memory.read_view()
    sources = []
    for i, record in enumerate(revised["records"]):
        whole = view.whole_at(record["row"])
        member = view.members(whole)[record["member"]]
        assert isinstance(member, VectorMember) and member.representation.startswith(DESCRIPTION)
        assert record["whole_digest"] == content_digest(whole)
        assert record["member_digest"] == state_digest(member)
        assert torch.equal(member.decoded(), original[i])
        assert torch.equal(record["vector"], current[i])
        sources.append((record["row"], record["member"]))
    # Shared member slots must preserve distinct occurrence and member receipts.
    assert len(set(sources)) == 6
    assert [row for row, _ in sources] == [0, 0, 1, 1, 2, 3]

    # Memory alone retains the original evidence, independent of learned-state snapshots.
    memory_file = home / "memory.pt"
    mind.memory.save(memory_file)
    independent = Memory.load(memory_file)
    assert content_digest(independent.state()) == before
    check_original(independent)

    snapshot.save(mind, home)
    restored = snapshot.load(home)
    assert restored.innate is not None and restored.working_held
    assert content_digest(restored.working_state()) == before_working
    assert content_digest(restored.memory.state()) == before
    assert torch.equal(restored.episodes.descriptions, current)
    assert content_digest(restored.episodes.state()["description_revisions"]) == content_digest(
        revised
    )

    later = ["catdog", "bird", "catdog"]
    expected_later = mind.units.describe_many([mind.units.read_text(text) for text in later])
    for life in (mind, restored):
        life.release()
        life.tick(2)
        row = life.perceive_photo(frames[0], later).row
        assert row == 6 and life.working.episode == row
        assert torch.equal(life.working.content, life.memory.projection_at(row))
        view = life.memory.read_view()
        assert torch.equal(
            torch.stack([m.decoded() for m in typed_values(view, row, DESCRIPTION)]), expected_later
        )
        assert torch.equal(life.episodes.descriptions, torch.cat((current, expected_later)))
        assert life.episodes.description_count == 9
        later_revisions = life.episodes.state()["description_revisions"]
        assert later_revisions["description_count"] == 9
        assert content_digest(later_revisions["records"]) == content_digest(revised["records"])
        life.recall_episode(row)
        result = life.replay(2, direction=-1, horizon_ticks=20)
        assert result["steps_completed"] == 2 and result["final_episode"] == reading
        assert torch.equal(life.working.content, life.memory.projection_at(reading))
    assert content_digest(mind.episodes.state()) == content_digest(restored.episodes.state())
    reports = []
    for life in (mind, restored):
        evidence = content_digest(life.memory.state())
        report = sleep(life, budget=life.size, now_tick=life.now_tick(), mode="uniform")
        assert report.replay is not None
        assert report.replay.recent == list(range(life.size))
        assert report.gains
        assert float(life.beliefs.second_evidence().sum()) > 0
        assert content_digest(life.memory.state()) == evidence
        assert life.working.episode == reading
        check_original(life.memory)
        reports.append((report.joins, report.gains, report.replay.scenes, report.replay.reading))
    assert content_digest(reports[0]) == content_digest(reports[1])
    assert content_digest(mind.episodes.state()) == content_digest(restored.episodes.state())
    assert content_digest(mind.beliefs.state()) == content_digest(restored.beliefs.state())


def test_description_revision_sources_are_validated_on_snapshot_restore(configured_life):
    mind, frames, home = configured_life
    original_values(mind, frames)
    assert sleep(mind, mode="none").joins_added == 7
    path = snapshot.save(mind, home)
    episodes_path = path / "episodes.pt"
    manifest_path = path / "manifest.json"
    original = torch.load(episodes_path, weights_only=True)
    manifest = json.loads(manifest_path.read_text())

    def reject(change):
        state = deepcopy(original)
        change(state)
        torch.save(state, episodes_path)
        checked = dict(
            manifest, episodes_sha256=hashlib.sha256(episodes_path.read_bytes()).hexdigest()
        )
        manifest_path.write_text(json.dumps(checked))
        # This checksum is valid. The evidence/learning boundary itself must refuse the state.
        with pytest.raises(ValueError, match="description"):
            snapshot.load_snapshot(home, path.name)

    reject(lambda state: state.pop("description_revisions"))
    reject(lambda state: state["description_revisions"].update(description_count=7))
    reject(lambda state: state["description_revisions"]["records"][0].update(whole_digest="0" * 64))
    reject(
        lambda state: state["description_revisions"]["records"][0].update(member_digest="0" * 64)
    )
    reject(
        lambda state: state["description_revisions"]["records"].append(
            state["description_revisions"]["records"][0]
        )
    )

    def remove_original_member(state):
        association = state["associations"]
        source = state["description_revisions"]["records"][0]
        slot = association["occurrences"][source["row"]]
        members = list(association["links"][slot])
        # Remove one duplicated member occurrence while leaving the original vector
        # reachable through the other equal member. Core membership is still valid.
        members.pop(source["member"])
        association["links"][slot] = tuple(members)

    reject(remove_original_member)
    torch.save(original, episodes_path)
    manifest["episodes_sha256"] = hashlib.sha256(episodes_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    restored = snapshot.load_snapshot(home, path.name)
    assert content_digest(restored.episodes.state()) == content_digest(mind.episodes.state())

    # A caller may supply its empty common owner explicitly. Failure must not
    # publish the checkpoint's history, change the clock or consume its RNG.
    memory = Memory._with_context(Context(mind.givens, vector=mind.context.state()["vector"]))
    blank = content_digest(memory.state())
    invalid = deepcopy(original)
    invalid["description_revisions"]["records"][0]["whole_digest"] = "0" * 64
    settings = dict(time_dim=mind.givens.time_dim, meanings=True, memory=memory)
    with pytest.raises(ValueError, match="description"):
        Episodes.from_state(2048, invalid, **settings)
    assert len(memory) == 0 and content_digest(memory.state()) == blank
    attached = Episodes.from_state(2048, original, **settings)
    assert content_digest(attached.state()) == content_digest(mind.episodes.state())
    control = Memory.from_state(mind.memory.state())
    cue = torch.ones(2048, dtype=torch.complex64)
    assert torch.equal(memory.observe(cue, ticks=3), control.observe(cue, ticks=3))
    assert content_digest(memory.state()) == content_digest(control.state())

    before = content_digest(restored.episodes.state())
    with pytest.raises(ValueError, match="description"):
        restored.episodes.replace_descriptions(restored.episodes.descriptions[:-1])
    assert content_digest(restored.episodes.state()) == before


@pytest.mark.parametrize("column", ["descriptions", "meanings"])
def test_legacy_separate_replay_evidence_requires_the_historical_reader(column):
    given = Givens(grid=2, patch=2, dim=64, time_dim=64)
    owner = Memory._with_context(Context(given))
    before = content_digest(owner.state())
    vector = torch.ones((1, 64), dtype=torch.complex64)
    state = {
        "bank": vector,
        "times": vector,
        "descriptions": vector[:0],
        column: vector.clone(),
    }
    with pytest.raises(ValueError, match="separate replay evidence"):
        Episodes.from_state(64, state, time_dim=64, meanings=column == "meanings", memory=owner)
    assert len(owner) == 0 and content_digest(owner.state()) == before
