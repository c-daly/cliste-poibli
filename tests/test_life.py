import dataclasses
import json

import numpy as np
import pytest
import torch
from PIL import Image

from cliste.core import snapshot
from cliste.core.givens import Givens
from cliste.core.mind import Mind
from cliste.core.replay import reading_units
from cliste.cli import _arrange as arrange, _portion as portion
from cliste.life.media import (
    MediaError as PhotoError,
    read_annotations as descriptions,
    annotated_images as list_photos,
    load_image_frame as load_photo,
    image_patches as photo_patches,
)
from cliste.life.runner import Life, next_sleep_after
from cliste.observer import history
from cliste.observer.log import ObserverLog

PALETTE = {"bright": (230, 230, 220), "dark": (25, 25, 35), "green": (40, 160, 50)}
WORDS = {"bright": "white snow", "dark": "a dark night", "green": "green grass"}


def make_folder(path, n=30, seed=0):
    path.mkdir()
    rng = np.random.default_rng(seed)
    kinds = list(PALETTE)
    for k in range(n):
        kind = kinds[k % 3]
        img = np.clip(np.array(PALETTE[kind]) + rng.normal(0, 4, (40, 48, 3)), 0, 255)
        Image.fromarray(img.astype(np.uint8)).save(path / f"p{k:03d}.png")
        (path / f"p{k:03d}.txt").write_text(f"{WORDS[kind]}\n\n{WORDS[kind]} here\n")
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(path / "lonely.jpg")  # no .txt
    (path / "notes.md").write_text("not a photo")
    return path


def test_the_sleep_schedule():
    ages, age = [], 0
    for _ in range(9):
        age = next_sleep_after(age, 25, 1000)
        ages.append(age)
    assert ages == [25, 50, 100, 200, 400, 800, 1600, 2600, 3600]


def test_photo_folders(tmp_path):
    folder = make_folder(tmp_path / "f")
    photos, skipped = list_photos(folder)
    assert len(photos) == 30 and skipped == 1
    assert descriptions(photos[0]) == ["white snow", "white snow here"]
    assert arrange(photos, None) == photos
    shuffled = arrange(photos, 3)
    assert (
        shuffled == arrange(photos, 3) and shuffled != photos and sorted(shuffled) == sorted(photos)
    )
    assert portion(photos, 0.0, 0.5) == photos[:15] and portion(photos, 0.5, 1.0) == photos[15:]
    with pytest.raises(ValueError):
        portion(photos, 0.6, 0.5)
    with pytest.raises(PhotoError):
        list_photos(tmp_path / "absent")


def test_photo_sources_are_absolute_whatever_folder_was_given(tmp_path, monkeypatch):
    make_folder(tmp_path / "f")
    monkeypatch.chdir(tmp_path)
    photos, _ = list_photos("f")
    assert photos and all(p.image.is_absolute() and p.text.is_absolute() for p in photos)


def test_running_out_of_memory_is_not_a_bad_photo(tmp_path, monkeypatch):
    def no_room(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(Image, "open", no_room)
    with pytest.raises(MemoryError):
        load_photo(tmp_path / "any.png", 16, 3)


def test_images_of_any_mode_load(tmp_path):
    for mode in ("L", "RGBA", "P", "CMYK"):
        path = tmp_path / f"m-{mode}.png" if mode != "CMYK" else tmp_path / "m.jpg"
        Image.new(mode, (30, 20)).save(path)
        assert load_photo(path, 16, 3).shape == (16, 16, 3)
        assert load_photo(path, 16, 1).shape == (16, 16)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    with pytest.raises(PhotoError):
        load_photo(bad, 16, 3)
    assert photo_patches(tmp_path / "m-L.png", Givens()).shape == (256, 16)


def small_givens():
    return Givens(seed=2, sleep_first=10, sleep_gap_max=20, grid=4)  # 4x4 retina: cheap renders


def live(home, photos, mind=None):
    mind = mind or Mind.born(small_givens())
    life = Life(mind, home, renders=2)
    for p in photos:
        life.photo(p.image, descriptions(p))
    life.end()
    return mind


def test_a_life_sleeps_on_schedule_and_keeps_its_record(tmp_path):
    photos, _ = list_photos(make_folder(tmp_path / "f"))
    home = tmp_path / "home"
    mind = live(home, photos)
    assert mind.episodes.size == 30
    log = ObserverLog(home)
    assert len(log.moments()) == 30 and [e["age"] for e in log.events("sleep")] == [10, 20]
    assert history.ages(home) == [10, 20]
    for sleep_event in log.events("sleep"):  # the joins themselves, as pairs of spellings
        assert len(sleep_event["joins"]) == sleep_event["joins_added"]
        assert all(
            len(pair) == 2 and all(isinstance(s, str) for s in pair)
            for pair in sleep_event["joins"]
        )
    assert (home / "history" / "diff-00000020.json").is_file()
    assert snapshot.load(home).episodes.size == 30


def test_living_in_parts_gives_the_same_mind(tmp_path):
    photos, _ = list_photos(make_folder(tmp_path / "f"))
    whole = live(tmp_path / "a", photos)
    live(tmp_path / "b", photos[:15])
    parts = live(tmp_path / "b", photos[15:], mind=snapshot.load(tmp_path / "b"))
    for name in ("appearances", "units", "episodes", "beliefs"):
        a, b = getattr(whole, name).state(), getattr(parts, name).state()
        for key in a:
            x, y = a[key], b[key]
            if x.is_complex():
                x, y = torch.view_as_real(x), torch.view_as_real(y)
            assert torch.equal(x, y), f"{name}.{key}"
    assert history.ages(tmp_path / "b") == history.ages(tmp_path / "a")


def test_a_sleep_diffs_against_the_keyframe_below_its_age_never_one_above(tmp_path):
    photos, _ = list_photos(make_folder(tmp_path / "f"))
    home = tmp_path / "h"
    live(home, photos)  # keyframes at 10 and 20
    life = Life(Mind.born(small_givens()), home, renders=2)
    for p in photos[:15]:  # a younger mind in the same home, as after a fall back to older state
        life.photo(p.image, descriptions(p))
    life.sleep(scheduled=False)  # age 15, with keyframes at 10 and 20 already there
    change = json.loads((home / "history" / "diff-00000015.json").read_text())
    assert change["age"] == 15 and change["since"] == 10
    life.sleep(scheduled=False)  # the same age again overwrites its keyframe, still against 10
    assert history.ages(home) == [10, 15, 20]
    again = json.loads((home / "history" / "diff-00000015.json").read_text())
    assert again["since"] == 10


def lines_beside(image):
    return [x for x in image.with_suffix(".txt").read_text().splitlines() if x.strip()]


def test_photos_are_glances_200_ticks_apart(tmp_path):
    folder = make_folder(tmp_path / "photos", n=4)
    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    life = Life(snapshot.load(home), home)
    for p in sorted(folder.glob("p*.png")):
        life.photo(p, lines_beside(p))
    ticks = [e["tick"] for e in ObserverLog(home).moments()]
    assert ticks == [200, 400, 600, 800]


def test_reading_across_sleeps_reads_every_letter_once(tmp_path):
    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    life = Life(snapshot.load(home), home)
    letters = "thedogandthecat" * 20
    done = life.read(letters, "book.txt")
    events = ObserverLog(home).moments()
    assert "".join(e["unit"] for e in events) == letters
    assert done == len(events) and life.sleeps >= 2
    offsets = [sum(len(x["unit"]) for x in events[:i]) for i in range(len(events))]
    assert [e["offset"] for e in events] == offsets
    later = [e["unit"] for e in events[-20:]]
    assert any(len(u) > 1 for u in later)  # Cliste reads with units learned in sleep
    assert events[-1]["tick"] == 5 * len(letters)


def test_ticks_and_budget_continue_across_runs(tmp_path):
    home = tmp_path / "home"
    snapshot.save(Mind.born(Givens(seed=2)), home)
    first = Life(snapshot.load(home), home)
    first.read("abcdefghij" * 2, "a.txt")
    first.end()
    second = Life(snapshot.load(home), home)
    assert second.ticks == 5 * 20
    second.read("klmnopqrst" * 2, "b.txt")
    sleeps = ObserverLog(home).events("sleep")
    budgets = [e["replay"]["budget"] for e in sleeps]
    ages = [e["age"] for e in sleeps]
    assert budgets == [a - b for a, b in zip(ages, [0] + ages[:-1])]


def test_a_space_is_a_moment_with_its_own_pause(tmp_path):
    m = Mind.born(dataclasses.replace(Givens(), word_space=True, space_ticks=10), "cpu")
    life = Life(m, tmp_path)
    life.read("ab cd", "t")
    assert m.episodes.size == 5  # a b space c d (no joins yet)
    assert life.ticks == 4 * m.givens.letter_ticks + 10


def test_a_sleep_inside_a_word_reads_the_rest_of_it_again(tmp_path):
    from cliste.core.text import text_of

    m = Mind.born(dataclasses.replace(Givens(seed=2), word_space=True, sleep_first=3), "cpu")
    th = m.units.add_join(19, 7)  # "t" + "h"
    m.units.add_join(th, 4)  # "th" + "e"
    assert m.units.spellings(m.units.read("theatre")) == ["the", "a", "t", "r", "e"]
    text = "Theatre, then the other thing."
    life = Life(m, tmp_path)
    done = life.read(text, "t")
    sleeps = ObserverLog(tmp_path).events("sleep")
    assert sleeps and sleeps[0]["age"] == 3  # after "the", "a", "t": inside "theatre"
    unit, read = reading_units(m)
    units = unit[read].tolist()
    spelled = m.units.spellings(units)
    assert "".join(s if s else " " for s in spelled) == text_of(text)
    moments = [e for e in ObserverLog(tmp_path).moments() if e.get("source") == "t"]
    assert done == len(moments) == len(units) == m.episodes.size


def test_read_stops_on_the_unit_stop_asks_on(tmp_path):
    for n in (2, 4):  # inside a word ("a", "b"), and right after a space
        m = Mind.born(dataclasses.replace(Givens(), word_space=True), "cpu")
        life = Life(m, tmp_path / str(n))
        calls: list[int] = []
        done = life.read("abc de", "t", stop=lambda: calls.append(1) or len(calls) >= n)
        assert done == n == len(calls) == m.episodes.size


def test_read_never_splits_a_word_at_the_window(tmp_path, monkeypatch):
    import cliste.life.runner as runner

    monkeypatch.setattr(runner, "READ_WINDOW", 4)
    m = Mind.born(dataclasses.replace(Givens(), word_space=True), "cpu")
    life = Life(m, tmp_path)
    life.read("abc defg hi", "t")
    unit, read = reading_units(m)
    spelled = m.units.spellings(unit[read].tolist())
    assert "".join(s if s else " " for s in spelled) == "abc defg hi"
