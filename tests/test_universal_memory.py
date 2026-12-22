"""One input, one timeline and one history for intact recall and the existing replay."""

import json

import pytest
import torch

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core import Memory
from cliste.core.mind import Mind
from cliste.core.replay import replay
from cliste.core.rows import Rows
from cliste.core.sleep import sleep
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vsa import bundle


def vectors():
    gen = torch.Generator().manual_seed(8210)
    return torch.polar(torch.ones(6, 2048), torch.rand(6, 2048, generator=gen) * 6.28)


@pytest.mark.parametrize("reverse", [False, True])
def test_unlabelled_parts_can_stand_alone_and_link_multiple_events(tmp_path, reverse):
    m = Memory(seed=917)
    x, a, b, c, d, missing = vectors()
    alone = m.observe(d, ticks=11)
    data = [torch.stack((a, x, x)), torch.stack((x, b))]
    pair = [m.observe(parts, ticks=4) for parts in (data[::-1] if reverse else data)]
    left, right = pair[::-1] if reverse else pair
    m.observe(torch.stack((c, b)))
    m.save(tmp_path / "life")
    for memory in (m, Memory.load(tmp_path / "life")):
        mind = Mind.from_memory(memory)
        assert mind.memory is memory and mind.context is memory.context
        assert mind.episodes._contexts.data_ptr() == memory._times.rows.data_ptr()
        hits, specific, absent, invalid = memory.lookup(
            [x[None], torch.stack((b, x)), missing[None], torch.stack((x, c))]
        )
        assert sorted(map(content_digest, hits)) == sorted(map(content_digest, pair))
        assert byte_equal(specific, right[None])
        assert not len(absent) and not len(invalid)
        assert byte_equal(memory.parts(left), data[0])
        assert byte_equal(memory.recall(d), d[None])
        assert byte_equal(memory.lookup([d])[0], alone[None])
        new = memory.observe(torch.stack((specific[0], a)), ticks=0)
        assert byte_equal(next(memory.nested(new)), data[1])
        assert mind.episodes.size == len(memory) == 5
        assert mind.now_tick() == 20
        assert byte_equal(mind.episodes.times, memory.times)


def test_content_replay_and_surprise_use_the_recorded_encounters(tmp_path):
    memory = Memory()
    x, a, b, c, d, _ = vectors()
    first = memory.observe(torch.stack((x, a)), ticks=4)
    mind = Mind.from_memory(memory)
    for _ in range(5):
        memory.observe(torch.stack((x, a)), ticks=4)
    other = memory.observe(torch.stack((c, d)), ticks=4)
    repeated = memory.observe(torch.stack((x, a)), ticks=4)
    assert mind.episodes.size == len(memory) == 8
    assert byte_equal(mind.episodes.bank[0], bundle(torch.stack((x, a))))
    assert not byte_equal(first, repeated)
    assert torch.equal(mind.episodes.bank[0], mind.episodes.bank[-1])
    saved_time = memory.context.vector.clone()
    report = replay(mind, 2, mind.now_tick())
    assert report.recent_ticks == [28, 32]
    assert byte_equal(memory.whole_at(report.recent[0]), other)
    assert byte_equal(memory.whole_at(report.recent[1]), repeated)
    assert report.surprise[0] > 0.9 and abs(report.surprise[1]) < 1e-5
    assert byte_equal(memory.context.vector, saved_time)
    assert sleep(mind, budget=2, now_tick=mind.now_tick()).replay.recent == report.recent
    assert mind.episodes.size == len(memory) == 8
    assert mind.now_tick() == 32
    # Snapshot owns the original parts. A projected bundle cannot recover them.
    saved = snapshot.save(mind, tmp_path)
    state = torch.load(saved / "episodes.pt", weights_only=True)
    assert "bank" not in state and "associations" in state
    resumed = snapshot.load(tmp_path)
    assert byte_equal(resumed.memory.wholes, memory.wholes)
    assert byte_equal(resumed.memory.parts(other), torch.stack((c, d)))
    assert byte_equal(resumed.memory.times, memory.times)
    assert byte_equal(resumed.episodes.bank, mind.episodes.bank)
    assert replay(resumed, 2, resumed.now_tick()).surprise == report.surprise
    later = memory.future(7)
    for life in (mind, resumed):
        life.tick(6)
        row = life.perceive_state(b)
        assert row == 8 and life.now_tick() == 39
        assert byte_equal(life.memory.times[-1], later)
        assert byte_equal(life.memory.lookup([b])[0], life.memory.whole_at(row)[None])
    assert byte_equal(resumed.memory.states, memory.states)


def test_legacy_flat_history_reopens_into_same_memory(tmp_path):
    m = Mind.born(Givens(seed=41))
    a, b, c, *_ = vectors()
    for item in (a, b, a):
        m.perceive_state(item)
    path = snapshot.save(m, tmp_path)
    assert json.loads((path / "manifest.json").read_text())["format"] == 3
    assert "bank" in torch.load(path / "episodes.pt", weights_only=True)
    restored = snapshot.load(tmp_path)
    assert byte_equal(restored.memory.states, m.memory.states)
    assert byte_equal(restored.memory.times, m.memory.times)
    assert byte_equal(
        m.memory.observe(torch.stack((b, c))), restored.memory.observe(torch.stack((b, c)))
    )
    assert byte_equal(restored.context.vector, m.context.vector)
    assert byte_equal(restored.episodes.bank, m.episodes.bank)
    assert len(restored.memory.lookup([a])[0]) == 2


def test_failed_time_stage_keeps_one_history_and_the_next_identity(monkeypatch):
    m = Mind.from_memory(Memory(seed=12))
    control = Memory(seed=12)
    a, b, *_ = vectors()
    before = m.context.vector.clone()
    stage = Rows.stage

    def fail(column, data, count=None):
        if column is m.memory._times:
            raise RuntimeError("injected failure")
        return stage(column, data, count)

    with monkeypatch.context() as patch:
        patch.setattr(Rows, "stage", fail)
        with pytest.raises(RuntimeError, match="injected"):
            m.memory.observe(torch.stack((a, b)))
        with pytest.raises(RuntimeError, match="injected"):
            m.perceive_state(a)
    assert m.episodes.size == len(m.memory) == len(m.memory.states) == 0
    assert byte_equal(m.context.vector, before)
    assert byte_equal(m.memory.observe(b), control.observe(b))
    assert byte_equal(m.memory.times, control.times)


@pytest.mark.parametrize("standard", [True, False])
def test_memory_only_restart_after_elapsed_time_or_blend(tmp_path, standard):
    settings = Givens(
        seed=137, time_dim=2048 if standard else 128, blend_scale=0.0 if standard else 1.0
    )
    mind = Mind.born(settings)
    a, b, c, *_ = vectors()
    mind.perceive_state(a)
    if standard:
        mind.tick(9)
    assert not byte_equal(mind.memory.times[-1], mind.context.vector)
    mind.memory.save(tmp_path / "history")
    after = Mind.from_memory(Memory.load(tmp_path / "history"))
    assert after.givens == settings
    assert byte_equal(mind.context.state()["vector"], after.context.state()["vector"])
    assert byte_equal(mind.memory.times, after.memory.times)
    for life in (mind, after):
        life.memory.observe(torch.stack((a, b)), ticks=31)
        life.perceive_state(c)
    assert byte_equal(mind.memory.states, after.memory.states)
    assert byte_equal(mind.memory.times, after.memory.times)
    assert byte_equal(mind.context.state()["vector"], after.context.state()["vector"])


def test_mind_cannot_attach_an_unrelated_clock():
    with pytest.raises(ValueError, match="settings"):
        Mind.born(Givens(seed=2), memory=Memory(seed=7))


def test_goal_and_urgency_are_ordinary_recallable_parts(tmp_path):
    memory = Memory()
    wanted, urgency, interest, *_ = vectors()
    when = memory.future(40)
    simple = memory.goal(wanted, when)
    more = memory.goal(wanted, when, urgency, interest)
    legacy = memory.goal(wanted, when, need=urgency)
    memory.save(tmp_path / "goals")
    restored = Memory.load(tmp_path / "goals")
    assert Mind.from_memory(restored).now_tick() == 0
    assert byte_equal(restored.parts(simple), torch.stack((wanted, when)))
    assert byte_equal(restored.parts(more), torch.stack((wanted, when, urgency, interest)))
    assert byte_equal(restored.parts(legacy), torch.stack((wanted, when, urgency)))
    urgent, specific = restored.lookup([urgency, torch.stack((urgency, interest))])
    assert sorted(map(content_digest, urgent)) == sorted(map(content_digest, [more, legacy]))
    assert byte_equal(specific, more[None])


@pytest.mark.parametrize("blend", [False, True])
def test_replay_keeps_distinct_encounters_at_one_tick_without_advancing_time(tmp_path, blend):
    mind = Mind.born(Givens(blend_scale=float(blend)))
    delay = [1, 1, 0, 0, 0, 2]
    items = [mind.memory.observe(v, ticks=t) for v, t in zip(vectors(), delay, strict=True)]
    snapshot.save(mind, tmp_path)
    for life in (mind, snapshot.load(tmp_path)):
        assert life.now_tick() == 4
        report = replay(life, len(items), 4)
        assert report.recent_ticks == [1, 2, 2, 2, 2, 4]
        assert report.recent == list(range(len(items)))
        assert len(report.surprise) == len(items)
        for row in report.recent:
            assert byte_equal(life.memory.whole_at(row), items[row])
        partial = replay(life, 3, 4)
        assert partial.recent == [3, 4, 5] and partial.recent_ticks == [2, 2, 4]
        assert life.now_tick() == 4
        assert len(life.memory) == len(items)


def test_equal_replay_sums_cannot_merge_or_replace_actual_members(tmp_path):
    mind = Mind.from_memory(Memory())
    a, b, *_ = vectors()
    left = mind.memory.observe(torch.stack((a, -a)))
    right = mind.memory.observe(torch.stack((b, -b)))
    assert byte_equal(mind.episodes.bank[0], mind.episodes.bank[1])
    snapshot.save(mind, tmp_path)
    restored = snapshot.load(tmp_path)
    for memory in (mind.memory, restored.memory):
        assert byte_equal(memory.lookup([a])[0], left[None])
        assert byte_equal(memory.lookup([b])[0], right[None])
        assert not len(memory.lookup([torch.stack((a, b))])[0])
        assert byte_equal(memory.parts(left), torch.stack((a, -a)))
        assert byte_equal(memory.parts(right), torch.stack((b, -b)))


def test_zero_tick_answers_have_separate_replay_rows():
    m = Memory()
    cue, a, b, *_ = vectors()
    m.observe(torch.stack((cue, a)), ticks=2)
    m.observe(torch.stack((cue, b)), ticks=3)
    question, answers = m.ask(cue)
    assert len(answers) == 2
    mind = Mind.from_memory(m)
    report = replay(mind, 3, mind.now_tick())
    assert report.recent == [2, 3, 4]
    assert report.recent_ticks == [6, 6, 6]
    assert byte_equal(m.whole_at(report.recent[0]), question)
    for row, answer in zip(report.recent[1:], answers, strict=True):
        assert byte_equal(m.parts(m.whole_at(row)), torch.stack((question, answer)))
    assert mind.now_tick() == 6


def test_one_part_identities_are_preserved_after_associative_use(tmp_path):
    mind = Mind.born(Givens(seed=83))
    for vector in vectors():
        mind.perceive_state(vector)
    assert mind.memory._flat is mind.episodes._bank
    assert not mind.memory._links
    content = mind.episodes.bank
    whens = mind.episodes.times
    (hit,) = mind.memory.lookup([content[3]])[0]
    assert byte_equal(mind.memory.parts(hit), content[3:4])
    assert mind.memory._flat is None
    path = snapshot.save(mind, tmp_path)
    saved = torch.load(path / "episodes.pt", weights_only=True)
    assert json.loads((path / "manifest.json").read_text())["format"] == 6
    assert "associations" in saved and "bank" not in saved
    restored = snapshot.load(tmp_path)
    assert byte_equal(restored.memory.whole_at(3), hit)
    assert byte_equal(restored.episodes.bank, content)
    assert byte_equal(restored.memory.times, whens)
    assert len(restored.memory) == len(whens)


def test_chunked_scores_keep_all_members_and_tied_experiences(monkeypatch):
    from cliste.core import memory

    m = Memory()
    x, a, b, c, d, _ = vectors()
    m.observe(torch.stack((x, a, a)))
    m.observe(torch.stack((b, c, d)))
    m.observe(torch.stack((b, x)))
    questions = torch.stack((x, b, c))
    full = [m.scores(questions, experiences=all_parts) for all_parts in (False, True)]
    monkeypatch.setattr(memory, "_SCORE_ELEMENTS", 2 * m.dim)
    for experiences, reference in zip((False, True), full, strict=True):
        torch.testing.assert_close(
            m.scores(questions, experiences=experiences), reference, atol=1e-13, rtol=0
        )
    assert len(m.lookup([x])[0]) == 2


def test_replay_steps_between_ticks_without_dropping_peers_in_a_called_stretch():
    memory = Memory()
    a, b, c, d, *_ = vectors()
    for x, delay in zip((a, b, c, d, a), (1, 1, 0, 0, 1), strict=True):
        memory.observe(x, ticks=delay)
    mind = Mind.from_memory(memory)
    report = replay(mind, 1, 3)
    assert report.recent == [4]
    assert [call["row"] for call in report.called] == [0]
    assert report.stretches == [[0, 1, 2, 3, 4]]
    assert mind.now_tick() == 3


@pytest.mark.parametrize("damage", ["format", "checksum", "count", "clock", "payload"])
def test_bad_indexed_snapshot_warns_and_falls_back_to_original_flat_history(tmp_path, damage):
    m = Mind.born(Givens(seed=12))
    a, b, c, *_ = vectors()
    m.perceive_state(a)
    original = m.episodes.bank
    snapshot.save(m, tmp_path)
    m.memory.observe(torch.stack((b, c)))
    path = snapshot.save(m, tmp_path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format"] == 6
    if damage == "format":
        manifest["format"] = 3
    elif damage == "checksum":
        del manifest["episodes_sha256"]
    elif damage == "count":
        manifest["episodes"] += 1
    elif damage == "clock":
        torch.save({"vector": torch.zeros(1)}, path / "context.pt")
    else:
        with (path / "episodes.pt").open("ab") as stream:
            stream.write(b"changed")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="trying an earlier one"):
        life = snapshot.load(tmp_path)
    assert snapshot.home_kind(tmp_path) == "core"
    assert byte_equal(life.episodes.bank, original)
    assert len(life.memory) == 1 and life.now_tick() == 1


def test_a_shared_clock_reference_tracks_both_writers_and_zero_time_goals():
    memory = Memory(seed=51)
    mind = Mind.from_memory(memory)
    clock = mind.context
    a, b, *_ = vectors()
    expected = memory.future(3)
    first = memory.observe(a, ticks=3)
    assert memory.context is mind.context is clock
    assert byte_equal(clock.vector, expected)
    expected = memory.future(1)
    mind.perceive_state(b)
    memory.goal(first, memory.future(4))
    assert memory.context is mind.context is clock
    assert byte_equal(clock.vector, expected)
    assert mind.now_tick() == 4


def test_historical_flat_width_keeps_its_settings_on_memory_only_save(tmp_path):
    g = Givens(dim=128, time_dim=128, blend_scale=0.0)
    mind = Mind.born(g)
    mind.perceive_state(vectors()[0, :128])
    mind.memory.save(tmp_path / "history")
    resumed = Mind.from_memory(Memory.load(tmp_path / "history"))
    assert resumed.givens == g
    assert byte_equal(resumed.memory.times, mind.memory.times)
    assert byte_equal(resumed.memory.states, mind.memory.states)
    assert byte_equal(resumed.memory.future(3), mind.memory.future(3))
    with pytest.raises(ValueError, match="2048"):
        Memory(128)


def test_previous_wholes_are_valid_foreign_parts_even_when_seeds_match(tmp_path):
    left, right = Memory(seed=94), Memory(seed=94)
    a, b, c, *_ = vectors()
    first, second = left.observe(a), left.observe(b)
    expected = left.observe(c)
    # The first two candidate identities are already present in the incoming experience.
    event = torch.stack([first, a, second, first])
    local = right.observe(event, ticks=7)
    assert byte_equal(local, expected)
    assert len(right) == 1
    assert byte_equal(right.parts(local), event)
    assert list(right.nested(local)) == []
    right.save(tmp_path / "foreign")
    reopened = Memory.load(tmp_path / "foreign")
    assert byte_equal(reopened.lookup([second])[0], local[None])
    assert byte_equal(reopened.observe(first), right.observe(first))


def test_a_narrow_clock_can_supply_an_ordinary_goal_cue_after_a_restart(tmp_path):
    mind = Mind.born(Givens(seed=193, time_dim=128, blend_scale=0.0))
    memory = mind.memory
    a, b, *_ = vectors()
    wanted = memory.observe(a, ticks=3)
    at = memory.future(9)
    assert at.shape == wanted.shape
    goal = memory.goal(wanted, at, b)
    assert byte_equal(memory.lookup([at])[0], goal[None])
    assert mind.now_tick() == 3
    snapshot.save(mind, tmp_path)
    for life in mind, snapshot.load(tmp_path):
        assert byte_equal(life.memory.future(9), at)
        assert byte_equal(life.memory.parts(goal), torch.stack([wanted, at, b]))
        life.tick(9)
        assert life.now_tick() == 12
        assert byte_equal(life.context.as_state(), at)
        assert life.episodes.times.shape == (2, 128)


def test_a_time_cue_cannot_drop_coordinates_of_an_incompatible_legacy_clock():
    mind = Mind.born(Givens(seed=4, time_dim=192))
    before = mind.context.vector
    with pytest.raises(ValueError, match="divisible"):
        mind.memory.future(6)
    assert byte_equal(mind.context.vector, before)
    assert len(mind.memory) == 0
    # Raw temporal records still work at their historical width.
    mind.memory.observe(vectors()[0], ticks=8)
    assert mind.memory.times.shape == (1, 192)


def test_reading_an_empty_memory_cannot_disconnect_an_existing_replay_view(tmp_path):
    m = Memory(seed=7)
    a = Mind.from_memory(m)
    assert len(m.wholes) == 0
    m.save(tmp_path / "empty")
    b = Mind.from_memory(m)
    x, y, *_ = vectors()
    b.perceive_state(x)
    assert byte_equal(a.episodes.bank, b.episodes.bank)
    assert byte_equal(a.episodes.times, m.times)
    ident = m.observe(torch.stack([x, y]))
    assert byte_equal(a.episodes.times, b.episodes.times)
    assert byte_equal(a.episodes.bank, b.episodes.bank)
    assert byte_equal(a.memory.whole_at(1), ident)
    assert a.now_tick() == b.now_tick() == 2
