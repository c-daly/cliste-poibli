import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cliste import cli
from cliste.core import snapshot
from cliste.codecs.innate import InnateNet, file_sha256
from cliste.life.runner import Life
from cliste.observer import history
from cliste.observer.log import ObserverLog

PALETTE = {"bright": (230, 230, 220), "dark": (25, 25, 35)}
WORDS = {"bright": "white snow", "dark": "a dark night"}


def run(home, *args):
    if args and args[0] == "birth":  # a 4x4 retina keeps decoding cheap in CLI tests
        args = (*args, "--grid", "4")
    return cli.main(["--home", str(home), "--device", "cpu", *args])


def folder(path, n=30):
    path.mkdir()
    rng = np.random.default_rng(0)
    for k in range(n):
        kind = "bright" if k % 2 else "dark"
        img = np.clip(np.array(PALETTE[kind]) + rng.normal(0, 4, (40, 48, 3)), 0, 255)
        Image.fromarray(img.astype(np.uint8)).save(path / f"p{k:03d}.png")
        (path / f"p{k:03d}.txt").write_text(f"{WORDS[kind]}\n")
    return path


def test_birth_creates_a_colour_mind_unless_grey_and_refuses_twice(tmp_path, capsys):
    assert run(tmp_path / "c", "birth", "--seed", "3") == 0
    assert snapshot.load(tmp_path / "c").givens.channels == 3
    assert run(tmp_path / "g", "birth", "--grey") == 0
    assert snapshot.load(tmp_path / "g").givens.channels == 1
    assert run(tmp_path / "g", "birth") == 1
    assert "already" in capsys.readouterr().err


def test_home_and_device_work_after_the_subcommand(tmp_path):
    assert (
        cli.main(["birth", "--grey", "--grid", "4", "--home", str(tmp_path), "--device", "cpu"])
        == 0
    )
    assert snapshot.exists(tmp_path)


def test_live_sleeps_records_and_plays(tmp_path, capsys):
    photos = folder(tmp_path / "f")
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    assert run(home, "live", str(photos), "--renders", "0") == 0
    assert snapshot.load(home).episodes.size == 30
    assert history.ages(home) == [25]
    path = home / "snapshots" / snapshot.latest_name(home)
    assert (path / "graph.json").is_file() and (path / "atlas.png").is_file()
    out = tmp_path / "t.png"
    assert run(home, "play", "--text", "snow", "--out", str(out)) == 0
    assert out.read_bytes()[:4] == b"\x89PNG" and "read as" in capsys.readouterr().out
    out2 = tmp_path / "p.png"
    assert run(home, "play", str(photos / "p001.png"), "--out", str(out2)) == 0
    assert out2.read_bytes()[:4] == b"\x89PNG"
    assert run(home, "sleep", "--renders", "0") == 0
    log = ObserverLog(home)
    assert len(log.events("sleep")) == 2
    assert [e["command"] for e in log.events("run")] == ["live", "sleep"]
    ends = log.events("run_end")  # every run closes: outcome, age and the snapshot it left
    assert [e["outcome"] for e in ends] == ["finished", "finished"]
    assert [e["age"] for e in ends] == [30, 30] and ends[-1]["snapshot"] == snapshot.latest_name(
        home
    )
    assert (home / "snapshots" / snapshot.latest_name(home) / "graph.json").is_file()


def files_under(path):
    return {
        str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()
    }


def test_a_second_sleep_at_the_same_age_is_refused_and_changes_nothing(tmp_path, capsys):
    photos = folder(tmp_path / "f", n=12)
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    run(home, "live", str(photos), "--until", "0.5", "--renders", "0")  # six photos: no sleep yet
    assert run(home, "sleep", "--renders", "0") == 0
    history_before = files_under(home / "history")
    snapshot_before = snapshot.latest_name(home)
    sleeps_before = len(ObserverLog(home).events("sleep"))
    assert run(home, "sleep", "--renders", "0") == 2
    assert "cliste: Cliste already slept at age 6; live more first" in capsys.readouterr().err
    assert files_under(home / "history") == history_before
    assert snapshot.latest_name(home) == snapshot_before
    assert len(ObserverLog(home).events("sleep")) == sleeps_before


def test_living_in_halves_gives_the_same_mind(tmp_path):
    photos = folder(tmp_path / "f")
    run(tmp_path / "a", "birth", "--grey")
    run(tmp_path / "a", "live", str(photos), "--shuffle", "1", "--renders", "0")
    run(tmp_path / "b", "birth", "--grey")
    run(tmp_path / "b", "live", str(photos), "--shuffle", "1", "--until", "0.5", "--renders", "0")
    run(tmp_path / "b", "live", str(photos), "--shuffle", "1", "--from", "0.5", "--renders", "0")
    a, b = snapshot.load(tmp_path / "a"), snapshot.load(tmp_path / "b")
    assert torch.equal(torch.view_as_real(a.episodes.bank), torch.view_as_real(b.episodes.bank))
    assert torch.equal(torch.view_as_real(a.units.vectors), torch.view_as_real(b.units.vectors))


def test_a_corrupt_photo_is_skipped_and_counted_and_the_life_goes_on(tmp_path, capsys):
    photos = folder(tmp_path / "f", n=6)
    (photos / "bad.png").write_bytes(b"these bytes are no image")
    (photos / "bad.txt").write_text("a broken file\n")
    Image.new("RGB", (8, 8)).save(photos / "lonely.png")  # no description
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    assert run(home, "live", str(photos), "--renders", "0") == 0
    out = capsys.readouterr().out
    assert "lived 6 photos (1 without descriptions, 1 unreadable skipped)" in out
    assert snapshot.load(home).episodes.size == 6
    log = ObserverLog(home)
    (skipped,) = log.events("skipped")
    assert skipped["source"].endswith("bad.png") and skipped["reason"]
    assert [m["row"] for m in log.moments()] == list(range(6))
    assert log.events("run_end")[-1]["outcome"] == "finished"


def same_mind(a, b):
    assert a.episodes.size == b.episodes.size and a.units.size == b.units.size
    for x, y in (
        (a.episodes.bank, b.episodes.bank),
        (a.episodes.descriptions, b.episodes.descriptions),
        (a.units.vectors, b.units.vectors),
    ):
        assert torch.equal(torch.view_as_real(x), torch.view_as_real(y))


def test_an_interrupted_life_ends_cleanly_and_continues_where_it_stopped(
    tmp_path, capsys, monkeypatch
):
    import signal

    photos = folder(tmp_path / "f", n=12)
    flags = ("--shuffle", "1", "--renders", "0")
    run(tmp_path / "whole", "birth", "--grey")
    assert run(tmp_path / "whole", "live", str(photos), *flags) == 0
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real, calls = Life.photo, []

    def ctrl_c_during_the_sixth(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 6:
            signal.raise_signal(signal.SIGINT)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", ctrl_c_during_the_sixth)
    capsys.readouterr()
    assert run(home, "live", str(photos), *flags) == 130
    assert "interrupted after 6 photos; continue with --start-index 6" in capsys.readouterr().out
    assert snapshot.load(home).episodes.size == 6
    ends = ObserverLog(home).events("run_end")
    assert ends[-1]["outcome"] == "interrupted" and ends[-1]["age"] == 6
    monkeypatch.setattr(Life, "photo", real)
    assert run(home, "live", str(photos), *flags, "--start-index", "6") == 0
    same_mind(snapshot.load(home), snapshot.load(tmp_path / "whole"))


def test_the_first_ctrl_c_finishes_the_moment_then_stops(tmp_path, capsys, monkeypatch):
    import signal

    handler_before = signal.getsignal(signal.SIGINT)
    photos = folder(tmp_path / "f", n=8)
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real, calls = Life.photo, []

    def ctrl_c_during_the_third(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            signal.raise_signal(signal.SIGINT)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", ctrl_c_during_the_third)
    assert run(home, "live", str(photos), "--renders", "0") == 130
    assert "continue with --start-index 3" in capsys.readouterr().out
    assert snapshot.load(home).episodes.size == 3  # the third moment was finished, not cut
    assert signal.getsignal(signal.SIGINT) is handler_before  # Ctrl-C is restored


def test_a_forced_stop_never_saves_and_continues_from_the_newest_snapshot(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=30)
    flags = ("--shuffle", "1", "--renders", "0")
    run(tmp_path / "whole", "birth", "--grey")
    assert run(tmp_path / "whole", "live", str(photos), *flags) == 0
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real, calls = Life.photo, []

    def cut_in_the_middle(self, *args, **kwargs):  # bypasses the guard: no flag, a bare interrupt
        calls.append(1)
        if len(calls) == 28:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", cut_in_the_middle)
    capsys.readouterr()
    assert run(home, "live", str(photos), *flags) == 130
    name = snapshot.latest_name(home)  # the sleep at age 25 wrote it; nothing after
    assert snapshot.load(home).episodes.size == 25
    out = capsys.readouterr().out
    assert (
        f"forced stop: not saved; newest snapshot {name} at age 25; continue with --start-index 25"
        in out
    )
    end = ObserverLog(home).events("run_end")[-1]
    assert end["outcome"] == "forced" and end["age"] == 25 and end["snapshot"] == name
    monkeypatch.setattr(Life, "photo", real)
    assert run(home, "live", str(photos), *flags, "--start-index", "25") == 0
    same_mind(snapshot.load(home), snapshot.load(tmp_path / "whole"))


def test_a_forced_stop_before_any_sleep_continues_from_the_birth_snapshot(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=8)
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    before = snapshot.latest_name(home)
    real, calls = Life.photo, []

    def cut_in_the_middle(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", cut_in_the_middle)
    assert run(home, "live", str(photos), "--renders", "0") == 130
    assert snapshot.latest_name(home) == before and snapshot.load(home).episodes.size == 0
    assert "at age 0; continue with --start-index 0" in capsys.readouterr().out


def test_a_forced_stop_in_watch_does_not_save_either(tmp_path, capsys, bar_video, monkeypatch):
    run(tmp_path, "birth", "--grey")
    before = snapshot.latest_name(tmp_path)
    real, calls = Life.frame, []

    def cut_in_the_middle(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "frame", cut_in_the_middle)
    assert run(tmp_path, "watch", str(bar_video), "--until", "0.25", "--renders", "0") == 130
    assert "forced stop: not saved" in capsys.readouterr().out
    assert snapshot.latest_name(tmp_path) == before
    assert ObserverLog(tmp_path).events("run_end")[-1]["outcome"] == "forced"


def test_a_forced_stop_after_the_photo_returned_snapshot_uses_the_fallback_index(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=30)
    run(tmp_path / "whole", "birth", "--grey")
    assert run(tmp_path / "whole", "live", str(photos), "--renders", "0") == 0
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real, calls = Life.photo, []

    def cut_as_the_photo_returns(self, *args, **kwargs):
        calls.append(1)
        result = real(self, *args, **kwargs)
        if len(calls) == 25:  # Cliste's sleep snapshot at age 25 is written; photo not counted
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Life, "photo", cut_as_the_photo_returns)
    assert run(home, "live", str(photos), "--renders", "0") == 130
    assert "at age 25; continue with --start-index 25" in capsys.readouterr().out
    monkeypatch.setattr(Life, "photo", real)
    assert run(home, "live", str(photos), "--renders", "0", "--start-index", "25") == 0
    same_mind(snapshot.load(home), snapshot.load(tmp_path / "whole"))


def test_a_forced_stop_steps_past_an_unreadable_photo_in_the_resume_map(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=30)
    (photos / "p024x.png").write_bytes(b"no image")  # sorts right after the 25th photo
    (photos / "p024x.txt").write_text("broken\n")
    run(tmp_path / "whole", "birth", "--grey")
    assert run(tmp_path / "whole", "live", str(photos), "--renders", "0") == 0
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real, calls = Life.photo, []

    def cut(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 29:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", cut)
    assert run(home, "live", str(photos), "--renders", "0") == 130
    assert "at age 25; continue with --start-index 26" in capsys.readouterr().out
    monkeypatch.setattr(Life, "photo", real)
    assert run(home, "live", str(photos), "--renders", "0", "--start-index", "26") == 0
    same_mind(snapshot.load(home), snapshot.load(tmp_path / "whole"))


def test_a_forced_stop_during_the_final_save_keeps_the_previous_snapshot(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=30)
    flags = ("--shuffle", "1", "--renders", "0")
    run(tmp_path / "whole", "birth", "--grey")
    assert run(tmp_path / "whole", "live", str(photos), *flags) == 0
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    real = snapshot.save

    def cut_the_end_save(mind, home_, graph_builder=None, keep=snapshot.KEEP):
        if graph_builder is not None:  # only the end of a run builds the graph
            raise KeyboardInterrupt
        return real(mind, home_, graph_builder, keep)

    monkeypatch.setattr(snapshot, "save", cut_the_end_save)
    assert run(home, "live", str(photos), *flags) == 130
    out = capsys.readouterr().out
    name = snapshot.latest_name(home)  # still the sleep at age 25
    assert snapshot.load(home).episodes.size == 25
    assert f"newest snapshot {name} at age 25; continue with --start-index 25" in out
    assert "--shuffle 1 --start-index 25" in out and str(photos) in out  # the whole command
    end = ObserverLog(home).events("run_end")[-1]
    assert end["outcome"] == "forced" and end["snapshot"] == name and end["age"] == 25
    monkeypatch.setattr(snapshot, "save", real)
    assert run(home, "live", str(photos), *flags, "--start-index", "25") == 0
    same_mind(snapshot.load(home), snapshot.load(tmp_path / "whole"))


def test_a_forced_stop_names_the_snapshot_cliste_was_loaded_from_after_a_fallback(
    tmp_path, capsys, monkeypatch
):
    photos = folder(tmp_path / "f", n=12)
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    birth = snapshot.latest_name(home)
    run(home, "live", str(photos), "--until", "0.5", "--renders", "0")
    newest = snapshot.latest_name(home)
    (home / "snapshots" / newest / "episodes.pt").write_bytes(b"unreadable")
    real, calls = Life.photo, []

    def cut(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "photo", cut)
    capsys.readouterr()
    with pytest.warns(UserWarning, match="unreadable"):
        assert run(home, "live", str(photos), "--renders", "0") == 130
    out = capsys.readouterr().out
    assert f"newest snapshot {birth} at age 0; continue with --start-index 0" in out
    assert newest not in out


def test_a_handler_set_from_c_is_replaced_by_the_default_on_exit(monkeypatch):
    import signal

    calls = []
    monkeypatch.setattr(cli.signal, "signal", lambda sig, handler: calls.append(handler))
    with cli._Interrupts():
        pass
    assert calls[-1] is signal.default_int_handler  # signal.signal gave back None


def test_a_repeat_sleep_is_refused_when_any_keyframe_has_cliste_age(tmp_path, capsys):
    import shutil

    photos = folder(tmp_path / "f", n=12)
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    run(home, "live", str(photos), "--until", "0.5", "--renders", "0")
    run(home, "sleep", "--renders", "0")  # a keyframe at age 6
    older = snapshot.latest_name(home)
    run(home, "live", str(photos), "--start-index", "6", "--renders", "0")
    run(home, "sleep", "--renders", "0")  # and one at age 12
    for name in snapshot.complete_snapshots(home):  # fall back to the age-6 state
        if name > older:
            shutil.rmtree(home / "snapshots" / name)
    assert history.ages(home) == [6, 12] and snapshot.load(home).episodes.size == 6
    capsys.readouterr()
    assert run(home, "sleep", "--renders", "0") == 2
    assert "already slept at age 6" in capsys.readouterr().err


def test_an_interrupted_watch_ends_cleanly_and_says_where_it_got_to(
    tmp_path, capsys, bar_video, monkeypatch
):
    import signal

    run(tmp_path, "birth", "--grey")
    real, calls = Life.frame, []

    def ctrl_c_during_the_fourth(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            signal.raise_signal(signal.SIGINT)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Life, "frame", ctrl_c_during_the_fourth)
    assert run(tmp_path, "watch", str(bar_video), "--until", "0.25", "--renders", "0") == 130
    assert "interrupted after 4 of 10 frames" in capsys.readouterr().out
    assert snapshot.load(tmp_path).episodes.size == 4
    assert ObserverLog(tmp_path).events("run_end")[-1]["outcome"] == "interrupted"


def test_live_refuses_a_missing_folder_an_empty_one_and_an_empty_selection(tmp_path, capsys):
    home = tmp_path / "h"
    run(home, "birth", "--grey")
    name, events = snapshot.latest_name(home), len(ObserverLog(home).events())
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("no photos here")
    photos = folder(tmp_path / "f", n=4)
    attempts = [
        ((str(tmp_path / "absent"),), "cliste: no such folder"),
        ((str(empty),), "cliste: no photos with descriptions"),
        ((str(photos), "--from", "0.9", "--until", "0.95"), "selects no photos"),
        ((str(photos), "--start-index", "9"), "--start-index must be between 0 and 4"),
        ((str(photos), "--start-index", "4"), "selects no photos"),
        ((str(photos), "--start-index", "1", "--from", "0.5"), "give only one"),
    ]
    for args, message in attempts:
        assert run(home, "live", *args) == 2
        assert message in capsys.readouterr().err
    assert snapshot.latest_name(home) == name and snapshot.load(home).episodes.size == 0
    assert len(ObserverLog(home).events()) == events  # nothing was logged: no run began


def test_watch_and_play_video(tmp_path, bar_video):
    run(tmp_path, "birth", "--grey")
    assert run(tmp_path, "watch", str(bar_video), "--until", "0.75", "--renders", "0") == 0
    assert snapshot.load(tmp_path).episodes.size == 30
    assert history.ages(tmp_path) == [25]
    out = tmp_path / "round.png"
    assert run(tmp_path, "play", str(bar_video), "--at", "3.0", "--out", str(out)) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_clear_errors(tmp_path, capsys):
    assert run(tmp_path / "none", "play", "--text", "snow") == 2
    assert "cliste birth" in capsys.readouterr().err
    run(tmp_path / "h", "birth", "--grey")
    assert run(tmp_path / "h", "play", "--text", "123") == 2
    assert run(tmp_path / "h", "live", str(tmp_path / "absent")) == 2
    assert (
        run(
            tmp_path / "h",
            "live",
            str(folder(tmp_path / "f", 4)),
            "--from",
            "0.9",
            "--until",
            "0.1",
        )
        == 2
    )
    err = capsys.readouterr().err
    assert err.count("cliste:") >= 3


def test_an_iteration_1_home_is_refused(tmp_path, capsys):
    old = tmp_path / "snapshots" / "20250101T000000000000Z-000001"
    old.mkdir(parents=True)
    for name in ("givens.json", "vocabulary.pt", "traces.pt", "rng.pt", "manifest.json"):
        (old / name).write_text("{}")
    assert run(tmp_path, "sleep") == 2 and "iteration-1" in capsys.readouterr().err
    assert run(tmp_path, "birth") == 1


def test_cuda_requested_but_absent_is_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli.main(["--home", str(tmp_path), "--device", "cuda", "birth"]) == 2
    assert "CUDA" in capsys.readouterr().err


def test_view_reports_a_taken_port(tmp_path, capsys):
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert run(tmp_path, "view", "--port", str(port)) == 2
    assert "cannot serve" in capsys.readouterr().err


@pytest.fixture(scope="module")
def two_snapshots(tmp_path_factory):
    base = tmp_path_factory.mktemp("graph")
    photos, home = folder(base / "f", n=12), base / "h"
    run(home, "birth", "--grey")
    run(home, "live", str(photos), "--until", "0.5", "--renders", "0")
    run(home, "live", str(photos), "--from", "0.5", "--renders", "0")
    return home


def mind_files(home, name):
    return {
        k: v
        for k, v in files_under(home / "snapshots" / name).items()
        if k not in ("graph.json", "atlas.png")
    }


def test_graph_rebuilds_the_newest_graph_and_leaves_cliste_mind_alone(two_snapshots, capsys):
    home = two_snapshots
    name = snapshot.latest_name(home)
    mind, latest = mind_files(home, name), (home / "snapshots" / "LATEST").read_bytes()
    (home / "snapshots" / name / "graph.json").write_text("{}")  # a stale graph
    capsys.readouterr()
    assert run(home, "graph") == 0
    graph = json.loads((home / "snapshots" / name / "graph.json").read_text())
    assert graph["min_support"] == 3 and graph["grid"] == 4
    assert (home / "snapshots" / name / "atlas.png").read_bytes()[:4] == b"\x89PNG"
    assert mind_files(home, name) == mind and (home / "snapshots" / "LATEST").read_bytes() == latest
    assert not list((home / "snapshots" / name).glob(".tmp-*"))
    out = capsys.readouterr().out
    assert out.startswith(f"graph rebuilt for {name}: ") and "(min support 3)" in out
    log = ObserverLog(home)
    assert log.events("run")[-1]["command"] == "graph"
    assert log.events("run_end")[-1]["snapshot"] == name


def test_graph_snapshot_picks_an_older_one_and_refuses_an_unknown_name(two_snapshots, capsys):
    home = two_snapshots
    names = snapshot.complete_snapshots(home)
    assert len(names) >= 2
    older, newest = names[0], names[-1]
    newest_graph = (home / "snapshots" / newest / "graph.json").read_bytes()
    (home / "snapshots" / older / "graph.json").write_text("{}")
    assert run(home, "graph", "--snapshot", older) == 0
    assert "min_support" in (home / "snapshots" / older / "graph.json").read_text()
    assert (home / "snapshots" / newest / "graph.json").read_bytes() == newest_graph
    capsys.readouterr()
    assert run(home, "graph", "--snapshot", "nope") == 2
    assert "cliste: no complete snapshot named nope" in capsys.readouterr().err


def test_the_viewer_serves_the_rebuilt_graph(two_snapshots):
    from fastapi.testclient import TestClient

    from cliste.viewer.server import create_app

    home = two_snapshots
    name = snapshot.latest_name(home)
    (home / "snapshots" / name / "graph.json").write_text('{"nodes": []}')
    assert run(home, "graph") == 0
    served = TestClient(create_app(home)).get("/api/graph").json()
    assert served["min_support"] == 3 and served["format"] == 2


def test_a_failed_graph_build_closes_the_run_as_failed(two_snapshots, monkeypatch):
    def boom(mind):
        raise RuntimeError("no graph today")

    monkeypatch.setattr(cli, "build", boom)
    with pytest.raises(RuntimeError):
        run(two_snapshots, "graph")
    ends = ObserverLog(two_snapshots).events("run_end")
    assert ends[-1]["outcome"] == "failed"


def test_a_snapshot_pruned_mid_write_is_a_clear_error(two_snapshots, monkeypatch, capsys):
    def gone(*args):
        raise FileNotFoundError("snapshot directory is gone")

    monkeypatch.setattr(snapshot, "write_graph", gone)
    assert run(two_snapshots, "graph") == 2
    assert "cliste: snapshot" in capsys.readouterr().err
    assert ObserverLog(two_snapshots).events("run_end")[-1]["outcome"] == "failed"


def test_cli_read_reads_a_text_file(tmp_path):
    home = tmp_path / "home"
    assert cli.main(["--home", str(home), "--device", "cpu", "birth", "--seed", "2"]) == 0
    book = tmp_path / "book.txt"
    book.write_text("The dog and the cat. " * 10)
    assert cli.main(["--home", str(home), "--device", "cpu", "read", str(book)]) == 0
    events = ObserverLog(home).moments()
    assert "".join(e["unit"] for e in events) == ("thedogandthecat" * 10)
    other = tmp_path / "home2"
    assert cli.main(["--home", str(other), "--device", "cpu", "birth", "--seed", "2"]) == 0
    argv = ["--home", str(other), "--device", "cpu", "read", str(book)]
    assert cli.main(argv + ["--no-replay"]) == 0
    sleeps = ObserverLog(other).events("sleep")
    assert sleeps and all(e["replay"]["mode"] == "none" for e in sleeps)


def test_birth_with_innate_copies_and_guards_it(tmp_path):
    src = tmp_path / "vision.pt"
    torch.save(InnateNet().state_dict(), src)
    home = tmp_path / "home"
    argv = ["--home", str(home), "--device", "cpu", "birth", "--innate", str(src), "--word-space"]
    assert cli.main(argv) == 0
    assert file_sha256(home / "innate-vision.pt") == file_sha256(src)
    mind = snapshot.load(home)
    assert mind.givens.innate_vision == "innate-vision.pt" and mind.givens.word_space
    assert mind.innate is not None


def test_plain_birth_is_iteration_3(tmp_path):
    assert cli.main(["--home", str(tmp_path), "--device", "cpu", "birth"]) == 0
    mind = snapshot.load(tmp_path)
    assert mind.givens.innate_vision is None and not mind.givens.word_space


def test_innate_with_grey_eyes_is_refused(tmp_path, capsys):
    src = tmp_path / "vision.pt"
    torch.save(InnateNet().state_dict(), src)
    home = tmp_path / "home"
    assert (
        cli.main(["--home", str(home), "--device", "cpu", "birth", "--grey", "--innate", str(src)])
        == 2
    )
    assert "colour" in capsys.readouterr().err
    assert not snapshot.exists(home)


def test_birth_refuses_an_innate_file_that_is_not_cliste_vision(tmp_path, capsys):
    not_net = tmp_path / "not-net.pt"
    torch.save({"x": torch.zeros(1)}, not_net)  # a state dict, but not InnateNet's
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a torch file at all")
    for k, src in enumerate([not_net, junk]):
        home = tmp_path / f"home{k}"
        argv = ["--home", str(home), "--device", "cpu", "birth", "--innate", str(src)]
        assert cli.main(argv) == 2
        assert capsys.readouterr().err.startswith("cliste: ")
        assert not (home / "innate-vision.pt").exists() and not home.exists()


def test_birth_with_a_missing_innate_file_is_refused(tmp_path, capsys):
    home = tmp_path / "home"
    argv = ["--home", str(home), "--device", "cpu", "birth", "--innate", str(tmp_path / "no.pt")]
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.startswith("cliste: ")
    assert not home.exists()


def test_birth_refuses_a_copy_that_differs_from_its_source(tmp_path, capsys, monkeypatch):
    src = tmp_path / "vision.pt"
    torch.save(InnateNet().state_dict(), src)
    home = tmp_path / "home"
    monkeypatch.setattr(cli.shutil, "copyfile", lambda a, b: Path(b).write_bytes(b"changed"))
    assert cli.main(["--home", str(home), "--device", "cpu", "birth", "--innate", str(src)]) == 2
    assert "cliste: " in capsys.readouterr().err
    assert not (home / "innate-vision.pt").exists() and not snapshot.exists(home)


def test_read_counts_letters_not_the_spaces_between_words(tmp_path, capsys):
    home = tmp_path / "home"
    assert cli.main(["--home", str(home), "--device", "cpu", "birth", "--word-space"]) == 0
    book = tmp_path / "book.txt"
    book.write_text("The dog, the cat.", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["--home", str(home), "--device", "cpu", "read", str(book)]) == 0
    run = [e for e in ObserverLog(home).events("run") if e.get("command") == "read"][-1]
    assert run["letters"] == len("thedogthecat")
    assert "read 15 units (12 letters)" in capsys.readouterr().out  # 12 letters, 3 spaces


def word_home(tmp_path):
    src = tmp_path / "vision.pt"
    torch.manual_seed(0)
    torch.save(InnateNet().state_dict(), src)
    home = tmp_path / "home"
    argv = ["--home", str(home), "--device", "cpu"]
    assert cli.main(argv + ["birth", "--innate", str(src), "--word-space"]) == 0
    mind = snapshot.load(home)
    u, g = mind.units, mind.givens
    u.add_join(u.add_join(3, 14), 6)  # d + o, then + g: a whole word
    mind.beliefs.grow_to(u.size)
    mind.perceive_photo(torch.rand(g.sensors, g.features), ["a dog"])
    snapshot.save(mind, home)
    return home, argv


def test_paint_learned_units(tmp_path):
    _, argv = word_home(tmp_path)
    png = tmp_path / "words.png"
    assert cli.main(argv + ["paint-words", "--out", str(png), "--n", "4"]) == 0
    assert Image.open(png).format == "PNG"


def test_birth_sets_the_dials(tmp_path):
    home = tmp_path / "h"
    assert run(home, "birth", "--seed", "1", "--grey", "--belief-baseline", "word_occasions",
               "--distinctiveness-by", "size", "--replay-score", "information_gain") == 0  # fmt: skip
    g = json.loads(next(home.glob("snapshots/*/givens.json")).read_text())
    assert (g["belief_baseline"], g["distinctiveness_by"], g["replay_score"]) == (
        "word_occasions",
        "size",
        "information_gain",
    )


def test_birth_sets_the_second_hand_fade(tmp_path):
    home = tmp_path / "h"
    assert run(home, "birth", "--grey", "--second-fade", "1.0") == 0
    g = json.loads(next(home.glob("snapshots/*/givens.json")).read_text())
    assert g["second_fade"] == 1.0


def test_birth_refuses_an_unknown_dial_and_leaves_no_home(tmp_path):
    home = tmp_path / "h"
    with pytest.raises(SystemExit) as e:  # argparse refuses a value outside choices=
        run(home, "birth", "--replay-score", "nonsense")
    assert e.value.code == 2 and not home.exists()


def test_birth_sets_the_brought_base(tmp_path):
    home = tmp_path / "h"
    assert run(home, "birth", "--grey", "--brought-base", "scaled") == 0
    g = json.loads(next(home.glob("snapshots/*/givens.json")).read_text())
    assert g["brought_base"] == "scaled"
