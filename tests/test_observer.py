import json

import pytest
import torch

from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.sleep import sleep
from cliste.observer import history
from cliste.observer.log import ObserverLog


def test_the_log_appends_and_reads_back(tmp_path):
    log = ObserverLog(tmp_path)
    log.append("moment", row=0, source="a.jpg")
    log.append("sleep", age=1)
    log.append("moment", row=1, source="b.jpg")
    log.append("moment", row=1, source="c.jpg")  # after a crash, a row is lived again
    assert [e["kind"] for e in log.events()] == ["moment", "sleep", "moment", "moment"]
    assert len(log.moments()) == 3 and log.sources_by_row()[1]["source"] == "c.jpg"
    assert ObserverLog(tmp_path / "nowhere").events() == []


def test_reference_reading_is_exact_bpe():
    joins = [("t", "h"), ("th", "e"), ("e", "n")]
    assert history.reference_read("thethen", joins) == ["the", "the", "n"]
    assert history.reference_read("", joins) == []


def test_group_events_are_matched_by_membership():
    prev = [["snow", "ski", "hill"], ["sea", "wave"], ["cat", "dog"], ["red", "pink"]]
    cur = [
        ["snow", "ski", "slope"],
        ["sea"],
        ["wave"],
        ["kite", "sky"],
        ["red", "pink", "cat", "dog"],
    ]
    events = history.group_events(prev, cur)
    kinds = {(e["event"], tuple(e.get("members", e.get("was", e.get("into", []))))) for e in events}
    cont = [e for e in events if e["event"] == "continued" and "snow" in e["members"]][0]
    assert cont["joined"] == ["slope"] and cont["left"] == ["hill"]
    assert ("split", ("sea", "wave")) in kinds
    assert ("born", ("kite", "sky")) in kinds
    merged = [e for e in events if e["event"] == "merged"][0]
    assert sorted(map(tuple, merged["from"])) == [("cat", "dog"), ("pink", "red")]
    assert history.group_events([["x", "y"]], []) == [{"event": "dissolved", "was": ["x", "y"]}]


SMALL = Givens(seed=2, grid=4)  # a 4x4 retina keeps decoding cheap on CPU


def photo(value, gen):
    return (value + 0.02 * torch.randn(SMALL.sensors, SMALL.features, generator=gen)).clamp(0, 1)


def lived(n):
    m, gen = Mind.born(SMALL), torch.Generator().manual_seed(0)
    for _ in range(n):
        m.perceive_photo(photo(0.85, gen), ["white snow", "snow on a hill"])
        m.perceive_photo(photo(0.15, gen), ["a dark night", "night"])
        m.perceive_photo(photo(0.5, gen), ["a grey day"])
    return m


def test_fidelity_of_a_clean_life_is_high():
    m = lived(30)
    sleep(m)
    gen = torch.Generator().manual_seed(1)
    patches = photo(0.5, gen)
    sensors = torch.arange(SMALL.sensors)
    f = history.fidelity(m, ["white snow", "a dark night"], patches, sensors)
    assert f["units_read_back"] == 1.0 and f["descriptions_read_back"] >= 0.95
    assert f["reading_disagreement"] == 0.0 and f["decode_mae"] <= 0.08


def _word_space_mind():
    import dataclasses

    from cliste.codecs.innate import Innate, InnateNet

    torch.manual_seed(0)
    g = dataclasses.replace(
        Givens.colour(seed=1), innate_vision="x.pt", innate_sha256="a" * 64, word_space=True
    )
    return Mind.born(g, "cpu", innate=Innate(InnateNet().state_dict(), "cpu"))


def test_the_space_does_not_lower_read_back_fidelity():
    m = _word_space_mind()
    assert m.units.space == 26 and m.units.size == 27  # Cliste's letters and the space
    assert history.fidelity(m, [], None, None)["units_read_back"] == 1.0


def test_a_word_space_mind_is_read_word_by_word(monkeypatch):
    m = _word_space_mind()
    u = m.units
    u.add_join(u.add_join(3, 14), 6)  # d + o, then + g: Cliste's joins are all within words
    read, calls = u.read, []

    def spy(letters):
        calls.append(letters)
        return read(letters)

    monkeypatch.setattr(u, "read", spy)
    f = history.fidelity(m, ["a dog", "Dog, runs!"], None, None)
    assert f["reading_disagreement"] == 0.0 and f["recent_descriptions"] == 2
    assert calls and set(calls) <= {"a", "dog", "runs"}  # word by word, as Cliste reads


def test_a_keyframe_and_a_diff(tmp_path):
    m = lived(30)
    sleep(m)
    live = torch.Generator().manual_seed(7)
    for _ in range(25):  # Cliste continues after sleep: the new units gather evidence
        m.perceive_photo(photo(0.85, live), ["white snow", "snow on a hill"])
        m.perceive_photo(photo(0.15, live), ["a dark night", "night"])
    kf, dirs, renders = history.keyframe(
        m, m.episodes.size, watch=["snow", "zzz"], fidelity={}, new_units=[], top_render=3
    )
    assert kf["totals"]["units_established"] == len(kf["units"]) > 0
    assert history.AVERAGE in renders and len(renders) <= 3 + 2 + 1
    assert all(r[:4] == b"\x89PNG" for r in renders.values())
    assert set(kf["rendered"]) == set(renders)
    assert dirs["directions"].shape == (len(dirs["spellings"]), 256)
    snow = [u for u in kf["units"] if "snow" in u]
    assert snow and max(kf["units"][u]["z"] for u in snow) >= 3
    history.write(tmp_path, kf, dirs, None, renders)
    for _ in range(10):
        m.perceive_photo(photo(0.85, torch.Generator().manual_seed(5)), ["snow"])
    sleep(m)
    kf2, dirs2, renders2 = history.keyframe(
        m, m.episodes.size, watch=[], fidelity={}, new_units=["x"], top_render=2
    )
    prev = history.latest(tmp_path)
    change = history.diff(prev[0], prev[1], kf2, dirs2)
    history.write(tmp_path, kf2, dirs2, change, renders2)
    assert history.ages(tmp_path) == [kf["age"], kf2["age"]]
    assert change["units_born"] == ["x"] and change["since"] == kf["age"]
    assert all(-1.0001 <= c <= 1.0001 for _, c in change["belief_turned_most"])
    assert (tmp_path / "history" / f"diff-{kf2['age']:08d}.json").is_file()


def test_the_watch_list_is_read_without_writing_and_ensured_by_the_observer(tmp_path):
    assert history.read_watch(tmp_path) == []
    assert not (tmp_path / "observer" / "watch.txt").exists()
    assert history.ensure_watch(tmp_path) == []
    (tmp_path / "observer" / "watch.txt").write_text("Snow!\n\nbeach\n")
    assert history.read_watch(tmp_path) == ["snow", "beach"]
    (tmp_path / "observer" / "watch.txt").write_text("snow\nbeach\nSnow\n")
    assert history.read_watch(tmp_path) == ["snow", "beach"]


def _empty_keyframe(m):
    kf, dirs, renders = history.keyframe(m, 0, watch=[], fidelity={}, new_units=[], top_render=2)
    assert kf["units"] == {} and kf["groups"] == [] and history.AVERAGE in renders
    assert dirs["directions"].shape == (0, 256)
    return kf


def test_a_keyframe_of_a_mind_with_nothing_established():
    kf = _empty_keyframe(Mind.born(SMALL))
    assert kf["totals"]["settledness"] is None
    assert kf["totals"]["appearances_per_sensor_median"] is None
    json.dumps(kf, allow_nan=False)


def test_a_keyframe_of_a_mind_that_has_only_seen_frames():
    m, gen = Mind.born(SMALL), torch.Generator().manual_seed(0)
    for _ in range(3):
        m.perceive_frame(photo(0.5, gen))
    _empty_keyframe(m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_keyframe_on_the_gpu_of_a_mind_that_has_only_seen_frames():
    # a video-only life has no established units; the empty means must live on Cliste's device
    m, gen = Mind.born(SMALL, "cuda"), torch.Generator().manual_seed(0)
    for _ in range(3):
        m.perceive_frame(photo(0.5, gen))
    _empty_keyframe(m)


def test_every_grouping_gets_an_event():
    a = [f"a{i}" for i in range(1, 11)]
    prev = [a, ["b1", "b2"]]
    cur = [a[:8] + ["b1", "b2"], ["a9", "a10"]]
    events = history.group_events(prev, cur)

    def told(group, side):
        want = sorted(group)
        for e in events:
            if e["event"] == "continued":
                old = sorted((set(e["members"]) - set(e["joined"])) | set(e["left"]))
                if want == (old if side == "old" else e["members"]):
                    return True
            lists = (
                [e.get("was"), e.get("members")] + list(e.get("from", [])) + list(e.get("into", []))
            )
            if e["event"] == "merged":
                lists.append(e["into"])
            if want in [x for x in lists if isinstance(x, list) and x and isinstance(x[0], str)]:
                return True
        return False

    assert all(told(g, "old") for g in prev) and all(told(g, "new") for g in cur)
    assert any(e["event"] in ("split", "merged", "dissolved") and "b1" in str(e) for e in events)


def test_a_torn_last_line_of_the_log_is_skipped(tmp_path):
    log = ObserverLog(tmp_path)
    log.append("moment", row=0, source="a.jpg")
    with open(log.path, "a", encoding="utf-8") as handle:
        handle.write('{"kind": "mom')
    assert len(log.events()) == 1
    log.append("sleep", age=1)  # appending ends the torn line first, so the new event is whole
    assert [e["kind"] for e in log.events()] == ["moment", "sleep"]
    assert log.events("sleep")[0]["age"] == 1
    log.append("sleep", age=2)
    assert [e.get("age") for e in log.events("sleep")] == [1, 2]  # the torn line stays skipped


def test_a_sleep_records_replay_fidelity_and_concepts(tmp_path):
    from cliste.core import snapshot
    from cliste.life.runner import Life

    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    (home / "observer").mkdir(exist_ok=True)
    (home / "observer" / "watch.txt").write_text("a\n")
    life = Life(snapshot.load(home), home)
    life.read("thedogandthecat" * 6, "book.txt")
    sleeps = ObserverLog(home).events("sleep")
    rep = sleeps[0]["replay"]
    assert 0.0 <= rep["replay_fidelity"] <= 1.0 and rep["replay_steps"] >= 2
    assert rep["replay_fidelity"] >= rep["replay_content_only"]
    assert "called_records" in rep
    kf, _ = history.latest(home)
    assert set(kf["concepts"]) <= set(history.read_watch(home))
    assert "a" in kf["concepts"]
    a = kf["concepts"]["a"]
    assert set(a) == {"evidence", "evidence_first", "evidence_second", "z", "z_first", "gains"}
    some = next(iter(kf["units"].values()), None)
    assert some is None or {"evidence_first", "evidence_second", "z_first"} <= set(some)


def test_a_keyframe_decodes_cliste_looks_once_not_once_per_picture(monkeypatch):
    import cliste.core.associate as associate_module

    m = lived(30)
    sleep(m)
    calls = {"n": 0}
    real = history.decode

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(history, "decode", counted)
    monkeypatch.setattr(associate_module, "decode", counted)
    _, _, renders = history.keyframe(
        m, m.episodes.size, watch=["snow"], fidelity={}, new_units=[], top_render=3
    )
    assert len(renders) >= 3 and calls["n"] == 1
