import dataclasses
import json
import time

import pytest
import torch

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.codecs.innate import Innate, InnateNet, file_sha256
from cliste.core.mind import Mind


def lived(frames, upto, mind=None):
    mind = mind or Mind.born(Givens(seed=2))
    gen = torch.Generator().manual_seed(0)
    for i in range(upto):
        if i % 2:
            mind.perceive_frame(frames[i])
        else:
            mind.perceive_photo(frames[i], [f"a dog {i}", "snow"])
    del gen
    return mind


def assert_same_mind(a, b):
    for name in ("appearances", "units", "episodes", "beliefs"):
        sa, sb = getattr(a, name).state(), getattr(b, name).state()
        assert sa.keys() == sb.keys()
        for key in sa:
            x, y = sa[key], sb[key]
            if x.is_complex():
                x, y = torch.view_as_real(x), torch.view_as_real(y)
            assert torch.equal(x, y), f"{name}.{key}"
    assert a.givens == b.givens and torch.equal(a.rng.get_state(), b.rng.get_state())


def test_round_trip_gives_an_identical_mind(tmp_path, planted):
    mind = lived(planted[0], 20)
    snapshot.save(mind, tmp_path)
    assert_same_mind(mind, snapshot.load(tmp_path))


def test_snapshot_numbers_come_from_names_and_only_the_newest_are_kept(tmp_path, planted):
    mind = lived(planted[0], 4)
    names = [snapshot.save(mind, tmp_path, keep=2).name for _ in range(4)]
    assert [n.rsplit("-", 1)[1] for n in names] == ["000001", "000002", "000003", "000004"]
    assert snapshot.complete_snapshots(tmp_path) == names[-2:]
    with pytest.raises(ValueError, match="keep"):
        snapshot.save(mind, tmp_path, keep=0)


def test_graph_builder_output_is_written_and_its_failure_only_warns(tmp_path, planted):
    mind = lived(planted[0], 4)
    path = snapshot.save(mind, tmp_path, graph_builder=lambda m: ({"nodes": []}, b"\x89PNG"))
    assert json.loads((path / "graph.json").read_text()) == {"nodes": []}
    assert (path / "atlas.png").read_bytes() == b"\x89PNG"

    def broken(m):
        raise RuntimeError("no graph today")

    with pytest.warns(UserWarning, match="graph not built"):
        path = snapshot.save(mind, tmp_path, graph_builder=broken)
    assert not (path / "graph.json").exists()
    assert_same_mind(mind, snapshot.load(tmp_path))


def test_a_failed_save_leaves_no_debris(tmp_path, planted, monkeypatch):
    mind = lived(planted[0], 4)
    snapshot.save(mind, tmp_path)
    before = snapshot.complete_snapshots(tmp_path)

    def failing(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(snapshot, "_fsync_file", failing)
    with pytest.raises(OSError):
        snapshot.save(mind, tmp_path)
    assert snapshot.complete_snapshots(tmp_path) == before
    assert not list((tmp_path / "snapshots").glob(".tmp-*"))


def test_partial_snapshots_are_ignored_and_a_broken_pointer_falls_back(tmp_path, planted):
    mind = lived(planted[0], 6)
    snapshot.save(mind, tmp_path)
    (tmp_path / "snapshots" / ".tmp-20990101T000000000000Z-999999").mkdir()
    (tmp_path / "snapshots" / "LATEST").write_text("nope")
    assert_same_mind(mind, snapshot.load(tmp_path))


def test_a_corrupt_newest_snapshot_falls_back_to_the_previous(tmp_path, planted):
    first = lived(planted[0], 4)
    snapshot.save(first, tmp_path)
    time.sleep(0.01)
    newest = snapshot.save(lived(planted[0], 6), tmp_path)
    (newest / "units.pt").write_bytes(b"garbage")
    with pytest.warns(UserWarning, match="unreadable"):
        assert_same_mind(first, snapshot.load(tmp_path))


def test_all_snapshots_unreadable_says_so(tmp_path, planted):
    path = snapshot.save(lived(planted[0], 4), tmp_path)
    (path / "episodes.pt").write_bytes(b"garbage")
    with pytest.warns(UserWarning):
        with pytest.raises(snapshot.NoMind, match="none could be read"):
            snapshot.load(tmp_path)


def test_no_mind_is_a_clear_error(tmp_path):
    with pytest.raises(snapshot.NoMind, match="cliste birth"):
        snapshot.load(tmp_path)


def test_an_iteration_1_home_is_refused(tmp_path):
    old = tmp_path / "snapshots" / "20250101T000000000000Z-000001"
    old.mkdir(parents=True)
    for name in ("givens.json", "vocabulary.pt", "traces.pt", "rng.pt"):
        (old / name).write_bytes(b"x")
    (old / "manifest.json").write_text(json.dumps({"format": 1}))
    assert snapshot.exists(tmp_path)
    with pytest.raises(snapshot.OldMind, match="iteration-1"):
        snapshot.load(tmp_path)


def test_format_3_keeps_cliste_context_and_second_hand_beliefs(tmp_path, planted):
    m = Mind.born(Givens(seed=4))
    m.tick(123)
    m.perceive_frame(planted[0][0])
    m.beliefs.grow_to(2)
    m.beliefs.add_seconds(
        m.beliefs.average[None], torch.tensor([0]), torch.tensor([1]), torch.tensor([1.0])
    )
    snapshot.save(m, tmp_path)
    again = snapshot.load(tmp_path)
    assert torch.allclose(again.context.vector, m.context.vector)
    assert torch.allclose(again.episodes.times, m.episodes.times)
    assert torch.allclose(again.beliefs.second_sums, m.beliefs.second_sums)
    manifest = json.loads(
        (tmp_path / "snapshots" / snapshot.latest_name(tmp_path) / "manifest.json").read_text()
    )
    assert manifest["format"] == 3


def test_a_format_2_home_is_refused_with_a_reason(tmp_path):
    m = Mind.born(Givens(seed=4))
    path = snapshot.save(m, tmp_path)
    (path / "context.pt").unlink()  # what an iteration-2 snapshot looks like
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["format"] = 2
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(snapshot.OldMind, match="format 2"):
        snapshot.load(tmp_path)
    assert snapshot.exists(tmp_path)  # birth still refuses to overwrite it


def test_a_home_from_before_time_had_its_own_dimensions_is_refused_with_a_reason(tmp_path):
    m = Mind.born(Givens(seed=4))
    m.perceive_frame(torch.rand(m.givens.sensors, m.givens.features))
    path = snapshot.save(m, tmp_path)
    # what a snapshot from before 164fbeb looks like: no context block per moment, and the old
    # time_weight given
    episodes = torch.load(path / "episodes.pt", weights_only=True)
    del episodes["times"]
    torch.save(episodes, path / "episodes.pt")
    givens = json.loads((path / "givens.json").read_text())
    givens["time_weight"] = 1.0
    (path / "givens.json").write_text(json.dumps(givens))
    with pytest.raises(snapshot.OldMind, match="own dimensions"):
        snapshot.load(tmp_path)


def _born_with_innate(home):
    torch.manual_seed(0)
    home.mkdir(parents=True, exist_ok=True)
    path = home / "innate-vision.pt"
    torch.save(InnateNet().state_dict(), path)
    g = dataclasses.replace(
        Givens.colour(seed=1),
        innate_vision=path.name,
        innate_sha256=file_sha256(path),
        word_space=True,
    )
    m = Mind.born(g, "cpu", innate=Innate.load(path, g.innate_sha256, "cpu"))
    m.perceive_photo(torch.rand(g.sensors, g.features), ["a dog"])
    return m


def test_meanings_and_innate_survive_save_and_load(tmp_path):
    m = _born_with_innate(tmp_path / "home")
    snapshot.save(m, tmp_path / "home")
    back = snapshot.load(tmp_path / "home")
    assert back.innate is not None
    assert torch.equal(back.episodes.meanings, m.episodes.meanings.cpu())
    p = torch.rand(m.givens.sensors, m.givens.features)
    assert torch.allclose(back.meaning_of(p), m.meaning_of(p))


def test_load_refuses_a_changed_innate_file(tmp_path):
    m = _born_with_innate(tmp_path / "home")
    snapshot.save(m, tmp_path / "home")
    snapshot.save(m, tmp_path / "home")
    assert len(snapshot.complete_snapshots(tmp_path / "home")) == 2  # no fallback either way
    torch.save(InnateNet().state_dict(), tmp_path / "home" / "innate-vision.pt")  # another vision
    with pytest.raises(snapshot.InnateChanged, match="checksum"):
        snapshot.load(tmp_path / "home")


def test_load_refuses_a_missing_innate_file_by_name(tmp_path):
    home = tmp_path / "home"
    m = _born_with_innate(home)
    for _ in range(3):
        snapshot.save(m, home)
    assert len(snapshot.complete_snapshots(home)) == 3
    (home / "innate-vision.pt").unlink()
    with pytest.raises(snapshot.InnateChanged, match="missing or unreadable"):
        snapshot.load(home)


def test_a_mind_born_with_the_dials_keeps_them_in_its_snapshot(tmp_path, planted):
    g = Givens(seed=2, belief_baseline="word_occasions", distinctiveness_by="size")
    mind = lived(planted[0], 20, Mind.born(g))
    snapshot.save(mind, tmp_path)
    again = snapshot.load(tmp_path)
    assert (again.beliefs.baseline, again.beliefs.distinctiveness_by) == ("word_occasions", "size")
    assert again.givens == g


@pytest.mark.parametrize("marker", ["perceptual.json", "perception.pt", "manifest"])
def test_core_entrypoints_refuse_perceptual_homes_even_if_incomplete(tmp_path, marker):
    if marker == "manifest":
        directory = tmp_path / "snapshots" / "20261007T000000000000Z-000001"
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text('{"format": 4, "kind": "perceptual"}')
    else:
        (tmp_path / marker).write_bytes(b"incomplete")
    assert snapshot.home_kind(tmp_path) == "perceptual"
    assert snapshot.exists(tmp_path)  # core birth must not overwrite an incomplete new home
    mind = Mind.born(Givens(grid=4))
    for operation in (
        lambda: snapshot.load(tmp_path),
        lambda: snapshot.load_named(tmp_path),
        lambda: snapshot.load_snapshot(tmp_path, "anything"),
        lambda: snapshot.write_graph(tmp_path, "anything", {}, b""),
        lambda: snapshot.save(mind, tmp_path),
    ):
        with pytest.raises(ValueError, match="perceptual mind.*core mind"):
            operation()


@pytest.mark.parametrize("marker", ["home", "manifest"])
def test_core_cannot_replace_a_packed_visual_checkpoint(tmp_path, marker, capsys):
    from cliste.cli import main

    path = tmp_path / "snapshots" / "original"
    path.mkdir(parents=True)
    pointer = path.parent / "LATEST"
    pointer.write_text("original")
    if marker == "home":
        (tmp_path / "native-life.json").write_text('{"kind":"cliste-native-life-home"}')
    else:
        (path / "manifest.json").write_text('{"kind":"cliste-native-life-snapshot","schema":3}')

    assert snapshot.home_kind(tmp_path) == "visual"
    assert snapshot.exists(tmp_path)
    assert main(["--home", str(tmp_path), "birth", "--grid", "4"]) == 2
    assert "cliste native" in capsys.readouterr().err
    with pytest.raises(ValueError, match="packed visual"):
        snapshot.save(Mind.born(Givens(grid=4)), tmp_path)
    assert pointer.read_text() == "original"
    assert set(path.parent.iterdir()) == {pointer, path}


def test_dangling_perceptual_model_is_still_an_existing_home(tmp_path):
    (tmp_path / "perception.pt").symlink_to(tmp_path / "missing-model")
    assert snapshot.exists(tmp_path)
    with pytest.raises(ValueError, match="perceptual mind"):
        snapshot.load(tmp_path)


def test_mixed_home_is_refused_before_core_save_or_load(tmp_path):
    mind = Mind.born(Givens(grid=4))
    snapshot.save(mind, tmp_path)
    (tmp_path / "perceptual.json").write_text("{}")
    assert snapshot.home_kind(tmp_path) == "mixed"
    for operation in (lambda: snapshot.load(tmp_path), lambda: snapshot.save(mind, tmp_path)):
        with pytest.raises(ValueError, match="mixes incompatible checkpoint types"):
            operation()


def test_shared_publication_pointer_failure_preserves_core_snapshot(tmp_path, monkeypatch):
    mind = Mind.born(Givens(grid=4))
    first = snapshot.save(mind, tmp_path)
    write = snapshot._fsync_file

    def fail_pointer(path, data):
        if path.name == "LATEST.tmp":
            path.write_bytes(b"unfinished")
            raise OSError("pointer full")
        write(path, data)

    monkeypatch.setattr(snapshot, "_fsync_file", fail_pointer)
    with pytest.raises(OSError, match="pointer full"):
        snapshot.save(mind, tmp_path, keep=1)
    assert snapshot.load_named(tmp_path)[1] == first.name
    assert len(snapshot.complete_snapshots(tmp_path)) == 2  # no premature pruning
    assert not (tmp_path / "snapshots" / "LATEST.tmp").exists()
    assert not list((tmp_path / "snapshots").glob(".tmp-*"))


@pytest.mark.parametrize("stage", ["before-rename", "after-rename", "after-pointer"])
def test_shared_publication_fsync_failures_preserve_recoverable_core_state(
    tmp_path, monkeypatch, stage
):
    mind = Mind.born(Givens(grid=4))
    first = snapshot.save(mind, tmp_path)
    sync = snapshot._fsync_dir
    calls = 0
    target_call = {"before-rename": 1, "after-rename": 2, "after-pointer": 3}[stage]

    def fail_at_stage(path):
        nonlocal calls
        calls += 1
        if calls == target_call:
            raise OSError("injected fsync failure")
        sync(path)

    monkeypatch.setattr(snapshot, "_fsync_dir", fail_at_stage)
    message = "published.*fsync failed" if stage == "after-pointer" else "injected fsync"
    with pytest.raises(OSError, match=message):
        snapshot.save(mind, tmp_path, keep=1)
    restored, name = snapshot.load_named(tmp_path)
    assert_same_mind(mind, restored)
    assert (name != first.name) == (stage == "after-pointer")
    assert len(snapshot.complete_snapshots(tmp_path)) == (1 if stage == "before-rename" else 2)
    assert not list((tmp_path / "snapshots").glob(".tmp-*"))
    assert not (tmp_path / "snapshots" / "LATEST.tmp").exists()
