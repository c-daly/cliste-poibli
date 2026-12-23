"""Exercise the installed memory without research fixtures or a grading key in the reader."""

import json

import pytest
import torch

from cliste import cli
from cliste.boundary import offered
from cliste.core import Memory
from cliste.core.tensors import byte_equal, content_digest
from cliste.codecs.text import read_utf8, utf8_vectors


def text(*parts):
    return torch.vstack([utf8_vectors(x) for x in parts])


def identities(rows):
    return sorted(map(content_digest, rows))


def test_public_width_and_checkpoint_contract(tmp_path):
    memory = Memory()
    assert memory.dim == 2048
    path = tmp_path / "empty"
    memory.save(path)
    original = torch.load(path, weights_only=True)
    assert original["schema"] == 1
    assert "givens" not in original["state"]
    for width in (1024, 4096, 16384):
        with pytest.raises(ValueError, match="2048"):
            memory.observe(torch.ones(width, dtype=torch.complex64))
        payload = torch.load(path, weights_only=True)
        payload["state"]["dim"] = width
        payload["digest"] = content_digest(payload["state"])
        damaged = tmp_path / f"wrong-width-{width}"
        torch.save(payload, damaged)
        with pytest.raises(ValueError, match="invalid clock"):
            Memory.load(damaged)
    assert not len(memory)


@pytest.mark.parametrize("dim", [64, 1024, 4096, 16384])
def test_declared_width_preserves_nested_admission_and_continuation(tmp_path, dim):
    memory = Memory(dim, seed=47)
    assert memory.dim == memory.context.givens.time_dim == dim
    a, b, c = torch.randn(
        3, dim, dtype=torch.complex64, generator=torch.Generator().manual_seed(821)
    )
    inner = memory.observe(torch.stack((a, b, a)), ticks=0)
    outer = memory.observe(torch.stack((inner, c)), ticks=7)
    assert byte_equal(memory.parts(inner), torch.stack((a, b, a)))
    assert byte_equal(memory.parts(outer), torch.stack((inner, c)))
    assert byte_equal(memory.recall(torch.stack((a, b)), experiences=True), inner[None])

    path = tmp_path / "declared"
    memory.save(path)
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == 2
    assert payload["state"]["dim"] == dim
    assert "givens" in payload["state"]
    restored = Memory.load(path)
    assert restored.context.givens == memory.context.givens

    # Historical independent-learner width ablations wrote this same complete
    # representation in schema 1, with the standard settings inferred from dim.
    payload["schema"] = 1
    del payload["state"]["givens"]
    payload["digest"] = content_digest(payload["state"])
    legacy = tmp_path / "legacy"
    torch.save(payload, legacy)
    old = Memory.load(legacy)
    subsequent = memory.observe(c, ticks=3)
    for life in (restored, old):
        assert byte_equal(life.parts(inner), torch.stack((a, b, a)))
        assert byte_equal(life.parts(outer), torch.stack((inner, c)))
        assert byte_equal(life.observe(c, ticks=3), subsequent)
        assert byte_equal(life.states, memory.states)
        assert byte_equal(life.wholes, memory.wholes)
        assert byte_equal(life.times, memory.times)
        assert byte_equal(life.context.vector, memory.context.vector)


@pytest.mark.parametrize("dim", [False, 0, 13, 64.0])
def test_invalid_declared_width_is_rejected(dim):
    with pytest.raises(ValueError, match="invalid clock width"):
        Memory(dim)


def test_restart_preserves_each_membership_and_the_next_whole_and_time(tmp_path):
    m = Memory(seed=917)
    song, place, face, need = text("song", "street", "face", "help")
    a = m.observe(torch.stack([place, song, song]), ticks=15)
    b = m.observe(torch.stack([song, face]))
    request, hits = m.ask(song)
    assert identities(hits) == identities([a, b])
    goal = m.goal(request, m.future(21), need)
    assert byte_equal(m.times[-1], m.times[-2])
    assert byte_equal(m.parts(goal)[0], request)
    assert byte_equal(m.parts(request), song[None])
    assert [content_digest(x) for x in m.nested(goal[None])] == [content_digest(song[None])]
    m.save(tmp_path / "checkpoint")
    resumed = Memory.load(tmp_path / "checkpoint")
    for life in (m, resumed):
        assert life.states.shape[1] == life.wholes.shape[1] == life.times.shape[1] == 2048
        assert byte_equal(life.future(21), life.parts(goal)[1])
        life.observe(torch.stack([b, a, goal, face, face]), ticks=21)
        assert byte_equal(life.times[-1], life.parts(goal)[1])
    for field in ("states", "times", "wholes"):
        assert byte_equal(getattr(m, field), getattr(resumed, field))
    for w in m.wholes:
        assert byte_equal(m.parts(w), resumed.parts(w))
    with pytest.raises(ValueError):
        resumed.goal(torch.stack([song, face]), resumed.future(1), need)
    with pytest.raises(ValueError):
        resumed.future(0)
    assert len(resumed) == len(m)


@pytest.mark.parametrize("reverse", [True, False])
def test_question_is_not_evidence_that_an_answer_or_effect_exists(reverse):
    m = Memory()
    cues = text("tulip", "height")
    question, empty = m.ask(cues)
    assert not len(empty)
    assert byte_equal(m.lookup([cues])[0], question[None])
    menu = text("raise", "lower")
    assert not len(offered(m.parts(question), menu))
    need, success, fault = text("need", "level", "tilted")
    goal = m.goal(question, m.future(5), need)
    rows = [text("tulip", "height", "raise"), text("tulip", "depth", "lower")]
    for row in rows[::-1] if reverse else rows:
        m.observe(row.flip(0) if reverse else row)
    wanted = next(m.nested(goal))
    found = m.lookup([wanted, wanted[:1], text("absent")])
    assert [len(x) for x in found] == [2, 3, 0]
    action, ambiguous = [
        offered(torch.cat([m.parts(w) for w in group]), menu.flip(0)) for group in found[:2]
    ]
    assert read_utf8(action) == "raise"
    assert identities(ambiguous) == identities(menu)
    # A measurement is supplied separately. Its time is a cue, never a status bit.
    first = m.future(1)
    m.observe(torch.vstack([goal, action, first, success]))
    later = m.future(1)
    assert not len(m.lookup([torch.stack([goal, later])])[0])
    m.observe(torch.vstack([fault, later, action, goal]))
    evidence = m.lookup([torch.stack([goal, when]) for when in (first, later)])
    values = [offered(m.parts(w), torch.stack([success, fault])) for (w,) in evidence]
    assert [read_utf8(x) for x in values] == ["level", "tilted"]
    assert byte_equal(m.parts(goal)[0], question)


def test_context_followup_and_recording_share_the_previous_read():
    m = Memory()
    a = m.observe(text("elm", "tree"))
    b = m.observe(text("tree", "leaf", "green"))
    c = m.observe(text("elm", "leaf", "brown"))
    queries = [text("tree", "elm"), text("elm", "tree"), text("missing")]
    hits = m.lookup(queries)
    assert identities(hits[0]) == identities(hits[1]) == identities([a])
    answers = m.follow(hits, [text("leaf"), text("brown"), text("leaf")])
    assert identities(answers[0]) == identities([b, c])
    assert identities(answers[1]) == identities([c])
    assert not len(answers[-1])
    with pytest.raises(ValueError, match="complex64"):
        m.follow(hits[:1], [text("leaf").real])
    first, second, last = m.remember(queries, hits)
    for asked in (first, second):
        assert len(m.lookup([torch.stack([asked, a])])[0]) == 1
    assert len(m.lookup([last])[0]) == 1
    before = len(m)
    with pytest.raises(ValueError, match="unknown whole"):
        m.remember(queries, [*hits[:2], text("made up")])
    assert len(m) == before


def test_command_continues_and_reopens_memory_without_overwriting(tmp_path, capsys):
    a, b, c = [str(tmp_path / name) for name in ("first", "second", "third")]
    vectors = tmp_path / "vectors"
    torch.save(text("bell", "school"), vectors)

    def run(*args):
        assert cli.main(["memory", *args]) == 0
        return json.loads(capsys.readouterr().out)

    assert run("observe", "--vectors", str(vectors), "--save", a) == [["bell", "school"]]
    assert run("ask", "--load", a, "--save", b, "--text", "bell") == [["bell", "school"]]
    assert run("recall", "--load", a, "--text", "unknown") == []
    result = run(
        "goal",
        "--load",
        b,
        "--save",
        c,
        "--text",
        "bell",
        "--text",
        "need",
        "--after",
        "2",
    )
    assert result[0][0] == "bell" and result[0][2] == "need" and "digest" in result[0][1]
    assert run("recall", "--load", c, "--text", "need") == result
    assert cli.main(["memory", "observe", "--text", "new", "--save", a]) == 2
    # Two rows of a single long message cannot silently become a desired state and need.
    path = tmp_path / "invalid"
    args = ["memory", "goal", "--after", "1", "--text", "x" * 32, "--save", str(path)]
    assert cli.main(args) == 2
    assert not path.exists()
    assert len(Memory.load(tmp_path / "first")) == 1
    assert len(Memory.load(tmp_path / "third")) == 4


def test_command_text_uses_the_loaded_memory_width(tmp_path, capsys):
    original, continued = (tmp_path / name for name in ("original", "continued"))
    Memory(dim=4096).save(original)
    assert (
        cli.main(
            [
                "memory",
                "observe",
                "--load",
                str(original),
                "--save",
                str(continued),
                "--text",
                "bell",
                "--text",
                "school",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == [["bell", "school"]]
    memory = Memory.load(continued)
    assert memory.dim == 4096
    assert byte_equal(
        memory.parts(memory.whole_at(0)),
        torch.vstack((utf8_vectors("bell", dim=4096), utf8_vectors("school", dim=4096))),
    )
    assert cli.main(["memory", "recall", "--load", str(continued), "--text", "bell"]) == 0
    assert json.loads(capsys.readouterr().out) == [["bell", "school"]]
    assert not len(Memory.load(original))


@pytest.mark.parametrize("context", [[], ["soon"], ["soon", "outside"]])
def test_cli_goal_uses_the_supplied_cues_only(tmp_path, capsys, context):
    path = tmp_path / "life"
    args = ["memory", "goal", "--save", str(path), "--after", "7", "--text", "move"]
    for cue in context:
        args.extend(["--text", cue])
    assert cli.main(args) == 0
    [parts] = json.loads(capsys.readouterr().out)
    assert parts[0] == "move" and "digest" in parts[1] and parts[2:] == context
    memory = Memory.load(path)
    assert byte_equal(memory.parts(memory.whole_at(0))[1], memory.future(7))
