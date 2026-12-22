"""The batched sleep code gives what the one-moment-at-a-time code gave: the loop versions are
kept here as the reference."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from cliste.core import replay as rp
from cliste.core.givens import Givens, project_out
from cliste.core.mind import Mind
from cliste.core.sleep import enrich
from cliste.life.media import read_annotations as descriptions, annotated_images as list_photos
from cliste.life.runner import Life


def moments_loop(mind, rows, ticks, recent):
    """Settle each moment by content; what the signals and enrichment need."""
    bank, g, b = mind.episodes.bank, mind.givens, mind.beliefs
    ev, z = b.evidence(), b.distinctiveness()
    n_beliefs = min(len(ev), len(z))
    out: dict[str, list] = {
        k: [] for k in ("old_best", "old_row", "unc", "scene", "unit", "read", "units", "weights")
    }
    one = torch.ones(1, device=mind.device)
    for s in range(0, len(rows), rp._BATCH):
        r = torch.tensor(rows[s : s + rp._BATCH], device=mind.device)
        cont = bank[r]
        blend, first, _ = rp._settle_content(mind, cont, r)
        old = first.masked_fill(recent[None], -float("inf"))
        best, arg = old.max(1)
        unit, reading = rp.reading_units(mind, cont)
        bi, bw = rp._brought(mind, blend)
        (seen,) = rp._visions(mind, [cont])
        for i in range(len(r)):
            read = bool(reading[i])
            units = torch.cat([bi[i], unit[i : i + 1]]) if read else bi[i]
            weights = torch.cat([bw[i], one]) if read else bw[i]
            keep = weights > 0
            units, weights = units[keep], weights[keep]
            inside = units[units < n_beliefs]
            if len(inside):
                unc = float((1.0 / (1.0 + ev[inside].clamp_min(0)) / (1.0 + z[inside])).mean())
            else:
                unc = 0.0
            if not read:
                scene = seen[i] / seen[i].norm().clamp_min(1e-9) * math.sqrt(g.dim)
            else:
                value, index = first[i].topk(min(rp._RELATED, len(bank) - 1))
                w = torch.softmax(g.time_sharpness * value, 0)
                _, is_read = rp.reading_units(mind, bank[index])
                w = torch.where(is_read, torch.zeros_like(w), w)
                if float(w.sum()) < 1e-3:
                    scene = None
                else:
                    drawn = (w / w.sum()).to(torch.complex64) @ bank[index]
                    (v,) = rp._visions(mind, [drawn[None]])
                    scene = v[0] / v[0].norm().clamp_min(1e-9) * math.sqrt(g.dim)
            out["old_best"].append(float(best[i]))
            out["old_row"].append(int(arg[i]) if math.isfinite(float(best[i])) else -1)
            out["unc"].append(unc)
            out["scene"].append(scene)
            out["unit"].append(int(unit[i]))
            out["read"].append(read)
            out["units"].append(units)
            out["weights"].append(weights)
    return out


def enrich_loop(mind, report):
    """Independently accumulate each contribution, including repeated unit indices."""
    gains = {}
    expected = mind.beliefs.second_sums.clone()
    presence = mind.beliefs.presence
    for scene, units, weights, kind in report.scenes:
        if scene is None:
            continue
        item = project_out(scene, presence) + presence
        for unit, weight in zip(units.tolist(), weights.float().tolist(), strict=True):
            if unit == mind.units.space:
                continue
            expected[unit] += weight * item
            entry = gains.setdefault(unit, {"seen": 0.0, "read": 0.0})
            entry[kind] += weight
    return gains, expected


@pytest.fixture
def lived(tmp_path):
    """Captioned photos (many units per moment), then a little reading."""
    photos = tmp_path / "f"
    photos.mkdir()
    rng = np.random.default_rng(0)
    words = [
        "a dog runs in the white snow",
        "a black cat sits on a red mat",
        "two men walk at night",
    ]
    for k in range(30):
        value = (220, 30, 120)[k % 3]
        img = np.clip(value + rng.normal(0, 20, (40, 48, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(photos / f"p{k:03d}.png")
        (photos / f"p{k:03d}.txt").write_text("\n".join([words[k % 3]] * 3) + "\n")
    life = Life(
        Mind.born(Givens(seed=2, sleep_first=8, sleep_gap_max=8, grid=4)),
        tmp_path / "home",
        renders=0,
        replay_mode="none",
    )
    found, _ = list_photos(photos)
    for p in found:
        life.photo(p.image, descriptions(p))
    for c in "thedogrunsinthesnowandthecatsits":
        life.mind.tick(5)
        life.mind.perceive_reading(ord(c) - 97)
    return life.mind


WORDS = [
    w
    for base in [
        "the",
        "they",
        "there",
        "then",
        "these",
        "dog",
        "dogs",
        "doing",
        "do",
        "done",
        "snow",
        "snowy",
        "now",
        "know",
        "known",
        "white",
        "while",
        "whit",
        "black",
        "blank",
        "back",
        "cat",
        "cats",
        "catch",
        "sit",
        "sits",
        "sitting",
        "red",
        "read",
        "ready",
        "mat",
        "mate",
        "matter",
        "men",
        "mean",
        "meant",
        "walk",
        "walks",
        "talk",
        "night",
        "nights",
        "right",
        "light",
        "runs",
        "run",
        "running",
    ]
    for w in (base, base + "s", "a" + base, base + "ing", "the" + base, base + "and")
]


@pytest.fixture
def lived_photos(tmp_path):
    photos = tmp_path / "f"
    photos.mkdir()
    rng = np.random.default_rng(0)
    words = [
        "a dog runs in the white snow",
        "a black cat sits on a red mat",
        "two men walk at night",
    ]
    for k in range(30):
        img = np.clip(rng.uniform(0, 255, (40, 48, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(photos / f"p{k:03d}.png")
        (photos / f"p{k:03d}.txt").write_text("\n".join([words[k % 3]] * 3) + "\n")
    life = Life(
        Mind.born(Givens(seed=2, sleep_first=8, sleep_gap_max=8, grid=4)),
        tmp_path / "home",
        renders=0,
        replay_mode="none",
    )
    found, _ = list_photos(photos)
    for p in found:
        life.photo(p.image, descriptions(p))
    return life.mind, [p.image for p in found]


def _true_vision(mind, photos):
    from cliste.life.media import image_patches as photo_patches

    sensors = torch.arange(mind.givens.sensors)
    return torch.stack(
        [mind.encoder.encode(photo_patches(p, mind.givens), sensors).sum(0) for p in photos]
    )


def _cos(a, b):
    return ((a.conj() * b).sum(1).real / (a.norm(dim=1) * b.norm(dim=1))).tolist()


def test_replay_leaves_the_scene_and_takes_out_only_the_words(lived_photos):
    mind, photos = lived_photos
    traces = mind.episodes.bank[: len(photos)]
    truth = _true_vision(mind, photos)
    (got,) = rp._visions(mind, [traces])
    # what is left is the scene: closer to it than the trace was, and close
    assert min(_cos(got, truth)) > 0.95
    assert min(_cos(got, truth)) > max(_cos(traces, truth))
    read = mind.reading_content(mind.units.read("dog")[0])[None]
    (residual,) = rp._visions(mind, [read])
    assert float(residual.norm()) < 0.2 * float(read.norm())


def test_each_caption_keeps_a_bounded_unit_count_as_vocabulary_grows(lived_photos):
    mind, photos = lived_photos
    u = mind.units
    for word in WORDS:
        ids = [ord(c) - 97 for c in word]
        cur = ids[0]
        for nxt in ids[1:]:
            cur = u.add_join(cur, nxt)
    assert u.size > 300
    [(chosen, _)] = rp._choose_many(mind, [mind.episodes.bank[: len(photos)]])
    counts = (chosen >= 0).sum(dim=1)
    assert ((counts > 0) & (counts <= 40)).all()


def test_moments_batched_gives_the_same_signals_and_scenes(lived, monkeypatch):
    rows = list(range(lived.episodes.size))
    recent = torch.zeros(len(rows), dtype=torch.bool)
    recent[-10:] = True
    new = rp._moments(lived, rows, [0] * len(rows), recent)
    ref = moments_loop(lived, rows, [0] * len(rows), recent)
    for key in ("old_best", "old_row", "unit", "read"):
        assert new[key] == ref[key], key
    assert np.allclose(new["unc"], ref["unc"], atol=1e-5)
    for a, b in zip(new["units"], ref["units"]):
        assert a.tolist() == b.tolist()
    for a, b in zip(new["weights"], ref["weights"]):
        assert torch.allclose(a.cpu(), b.cpu(), atol=1e-5)
    for a, b in zip(new["scene"], ref["scene"]):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.allclose(a.to(b.device), b, atol=1e-3)


def test_the_gain_batched_is_the_gain_of_each_moment_alone(lived):
    lived.set_dials(replay_score="information_gain")
    rows = list(range(lived.episodes.size))
    recent = torch.zeros(len(rows), dtype=torch.bool)
    together = rp._moments(lived, rows, [0] * len(rows), recent)["gain"]
    alone = [rp._moments(lived, [r], [0], recent)["gain"][0] for r in rows[:12]]
    assert np.allclose(together[:12], alone, rtol=1e-3, atol=1e-3)


def test_enrich_batched_is_the_loop(lived):
    report = rp.replay(lived, 20, 1000, "uniform")
    assert report.scenes
    gains_loop, expected = enrich_loop(lived, report)
    gains = enrich(lived, report)
    assert torch.allclose(lived.beliefs.second_sums, expected, atol=1e-3)
    assert gains.keys() == gains_loop.keys()
    for u in gains:
        for k in ("seen", "read"):
            assert gains[u][k] == pytest.approx(gains_loop[u][k], abs=1e-5)


def test_sleep_fits_moments_together_and_applies_one_batch_of_gains(lived):
    bank = lived.episodes.bank
    with patch.object(torch.linalg, "solve_ex", wraps=torch.linalg.solve_ex) as solve:
        rp._visions(lived, [bank])
    assert 0 < solve.call_count <= rp._MOST_HELD
    assert solve.call_count < len(bank)
    assert all(call.args[0].shape[0] == len(bank) for call in solve.call_args_list)

    report = rp.replay(lived, 20, 1000, "uniform")
    with patch.object(lived.beliefs, "add_seconds", wraps=lived.beliefs.add_seconds) as add:
        gains = enrich(lived, report)
    assert gains
    add.assert_called_once()
