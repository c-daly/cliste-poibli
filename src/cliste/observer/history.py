"""Cliste's structure over time, recorded by the observer after each sleep: keyframes and diffs.

The observer reads Cliste's vectors and records what they show. Spellings are read back from
unit vectors; pictures are decoded from appearances; exact reference readings exist only
here, for measuring Cliste. Nothing here is part of Cliste's mind.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from PIL import Image

from cliste.core.associate import decoded_vocabulary
from cliste.codecs.decode import decode
from cliste.codecs.frames import picture
from cliste.core.mind import Mind
from cliste.core.text import letters_of, spell, text_of

ESTABLISHED = 20
GROUP_Z = 1.5
KNN = 5
TOP_RENDER = 48
SPLIT_SHARE = 0.3
PROJECTION = 256
AVERAGE = "_average"
_DESCRIPTION_SAMPLE = 500


def _dir(home: Path | str) -> Path:
    return Path(home) / "history"


def _watch_path(home: Path | str) -> Path:
    return Path(home) / "observer" / "watch.txt"


def read_watch(home: Path | str) -> list[str]:
    path = _watch_path(home)
    if not path.is_file():
        return []
    words = [letters_of(line) for line in path.read_text().splitlines()]
    return list(dict.fromkeys(w for w in words if w))


def ensure_watch(home: Path | str) -> list[str]:
    path = _watch_path(home)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return read_watch(home)


def reference_read(letters: str, joins: list[tuple[str, str]]) -> list[str]:
    """Exact byte-pair application by rank, on strings (the observer's reference)."""
    rank: dict[tuple[str, str], int] = {}
    for j, pair in enumerate(joins):
        rank.setdefault(pair, j)
    seq = list(letters)
    while len(seq) > 1:
        best = min((rank[p] for p in zip(seq, seq[1:]) if p in rank), default=None)
        if best is None:
            break
        a, b = joins[best]
        out, i = [], 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        seq = out
    return seq


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    image = image.resize((image.width * 2, image.height * 2), Image.NEAREST)  # type: ignore[attr-defined]
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render(
    mind: Mind, vector: torch.Tensor, against: torch.Tensor, table: torch.Tensor | None = None
) -> np.ndarray:
    """For each sensor, the appearance the vector brings to mind more than `against` does,
    decoded (or looked up in `table`, Cliste's looks decoded once by decoded_vocabulary); as an
    image (side, side) or (side, side, 3), uint8."""
    g = mind.givens
    sensors = torch.arange(g.sensors, device=mind.device)
    if mind.appearances.size == 0:
        pixels = torch.full((g.sensors, g.features), 0.5)
    else:
        slots, chosen = mind.appearances.recall(vector, sensors, against)
        if table is None:
            pixels = decode(mind.encoder, chosen, sensors).cpu()
        else:
            pixels = table[sensors, slots.clamp_min(0)].cpu()
        pixels[slots.cpu() < 0] = 0.5
    image = picture(pixels, g.grid, g.patch, g.channels)
    return (image.clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def _projection(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + 99)
    return torch.randn(2 * dim, PROJECTION, generator=gen) / math.sqrt(PROJECTION)


def fidelity(
    mind: Mind,
    recent: list[str],
    patches: torch.Tensor | None,
    sensors: torch.Tensor | None,
) -> dict:
    """How faithfully Cliste's vectors hold what they should, measured from outside."""
    u = mind.units
    read_back = u.read_back(u.vectors)
    clean = 0
    for k, spelled in enumerate(read_back):
        if k == u.space:  # the space is spelled by no letters: not a unit to read back
            continue
        if spelled:
            again = u.compose(spelled)
            cos = (again * u.vectors[k].conj()).real.sum() / (again.norm() * u.vectors[k].norm())
            clean += int(float(cos) >= mind.givens.identity)
    spelled_units = u.size - (1 if u.space is not None else 0)
    out: dict = {"units_read_back": round(clean / max(spelled_units, 1), 4)}
    count = mind.episodes.description_count
    if count:
        pick = torch.linspace(0, count - 1, min(count, _DESCRIPTION_SAMPLE)).long()
        sample = mind.episodes.descriptions_at(pick.to(mind.device))
        good = 0
        for seq, original in zip(u.read_descriptions(sample), sample):
            again = u.describe(seq) if seq else torch.zeros_like(original)
            cos = (again * original.conj()).real.sum() / (
                again.norm().clamp_min(1e-9) * original.norm().clamp_min(1e-9)
            )
            good += int(float(cos) >= mind.givens.identity)
        out["descriptions_read_back"] = round(good / len(sample), 4)
    else:
        out["descriptions_read_back"] = None
    joins = (
        [(spell(a), spell(b)) for a, b in zip(u.read_back(u.left), u.read_back(u.right))]
        if u.joins
        else []
    )
    if u.space is None:
        texts = [letters_of(t) for t in recent]
        texts = [t for t in texts if t]
        disagree = sum(u.spellings(u.read(t)) != reference_read(t, joins) for t in texts)
    else:  # word by word, as Cliste reads: no join crosses a word, and the space is left out
        texts = [text_of(t) for t in recent]
        texts = [t for t in texts if t]
        disagree = sum(
            any(u.spellings(u.read(w)) != reference_read(w, joins) for w in t.split())
            for t in texts
        )
    if texts:
        out["reading_disagreement"] = round(disagree / len(texts), 4)
    else:
        out["reading_disagreement"] = None
    if patches is not None and sensors is not None and len(patches):
        codes = mind.encoder.encode(patches, sensors)
        back = decode(mind.encoder, codes, sensors).cpu()
        out["decode_mae"] = round(float((back - patches.cpu()).abs().mean()), 4)
    else:
        out["decode_mae"] = None
    out["recent_descriptions"] = len(texts)
    return out


def replay_fidelity(mind: Mind, report: object | None) -> dict:
    """How faithfully reverse replay brought back what Cliste experienced (rows in time order), beside
    content-only replay (each step taking the recent moment most like the last) and chance."""
    from cliste.core.similarity import cos

    rows: list[int] = list(getattr(report, "recent", []) or [])
    out: dict = {"replay_steps": len(rows)}
    if report is None or len(rows) < 2:
        out.update(replay_fidelity=None, replay_content_only=None, replay_chance=None)
        return out
    steps = len(rows) - 1
    out["replay_fidelity"] = round(sum(b == a + 1 for a, b in zip(rows, rows[1:])) / steps, 4)
    cont = mind.episodes.content_at(torch.tensor(rows, device=mind.device))
    sims = cos(cont, cont)
    sims.fill_diagonal_(-float("inf"))
    hits = sum(int(rows[int(sims[i].argmax())] == rows[i] - 1) for i in range(1, len(rows)))
    out["replay_content_only"] = round(hits / steps, 4)
    out["replay_chance"] = round(1 / steps, 4)
    return out


def _finite(value: float, size: int, digits: int = 4) -> float | None:
    """None (JSON null) rather than NaN when there are no appearances."""
    if size == 0 or math.isnan(value):
        return None
    return round(value, digits)


def keyframe(
    mind: Mind,
    age: int,
    *,
    watch: list[str],
    fidelity: dict,
    new_units: list[str],
    top_render: int = TOP_RENDER,
    gains: dict[int, dict[str, float]] | None = None,
) -> tuple[dict, dict, dict[str, bytes]]:
    b, u, app = mind.beliefs, mind.units, mind.appearances
    n = min(b.size, u.size)
    evidence = b.evidence()[:n] if n else torch.zeros(0)
    z = b.distinctiveness()[:n] if n else torch.zeros(0)
    ev1 = b.first_evidence()[:n] if n else torch.zeros(0)
    ev2 = b.second_evidence()[:n] if n else torch.zeros(0)
    z1 = b.distinctiveness(first_only=True)[:n] if n else torch.zeros(0)
    established = torch.nonzero(evidence >= ESTABLISHED).flatten().tolist()
    spellings = u.spellings(established)
    g = b.average_scene()
    means = b.mean_scenes()[established] if established else g.new_zeros((0, mind.givens.dim))
    dirs = means - g[None]
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-9)
    units: dict[str, dict] = {}
    index_of: dict[str, int] = {}
    raw_z: dict[str, float] = {}
    for k, (s, unit) in enumerate(zip(spellings, established)):
        if s not in units:
            raw_z[s] = float(z[unit])
            units[s] = {
                "evidence": round(float(evidence[unit]), 1),
                "z": round(raw_z[s], 2),
                "evidence_first": round(float(ev1[unit]), 1),
                "evidence_second": round(float(ev2[unit]), 2),
                "z_first": round(float(z1[unit]), 2),
            }
            index_of[s] = k
    concepts: dict[str, dict] = {}
    for word in watch:
        letters = letters_of(word)
        ids = u.read(letters) if letters else []
        if len(ids) != 1 or ids[0] >= n:
            continue
        i = ids[0]
        concepts[word] = {
            "evidence": round(float(evidence[i]), 2),
            "evidence_first": round(float(ev1[i]), 2),
            "evidence_second": round(float(ev2[i]), 2),
            "z": round(float(z[i]), 2),
            "z_first": round(float(z1[i]), 2),
            "gains": (gains or {}).get(i, {"seen": 0.0, "read": 0.0}),
        }
    duplicates = len(spellings) - len(units)
    names = list(units)
    sel = [index_of[s] for s in names if raw_z[s] >= GROUP_Z]
    groups: list[list[str]] = []
    edges: list[list] = []
    if len(sel) > KNN + 1:
        d = dirs[sel]
        cos = (d @ d.conj().T).real
        cos.fill_diagonal_(-2.0)
        top = cos.topk(KNN, 1).indices.cpu().numpy()
        cos_np = cos.cpu().numpy()
        tops = [set(int(x) for x in row) for row in top]
        graph = nx.Graph()
        graph.add_nodes_from(range(len(sel)))
        for i in range(len(sel)):
            for j in tops[i]:
                # only positive similarities are links (Louvain needs positive weights)
                if i < j and i in tops[j] and cos_np[i, j] > 0:
                    graph.add_edge(i, j, weight=float(cos_np[i, j]))
                    edges.append(
                        [spellings[sel[i]], spellings[sel[j]], round(float(cos_np[i, j]), 3)]
                    )
        for community in nx.community.louvain_communities(
            graph, weight="weight", seed=mind.givens.seed
        ):
            if len(community) >= 2:
                groups.append(sorted(spellings[sel[i]] for i in community))
    ranked = sorted(names, key=lambda s: -units[s]["z"])
    to_render = ranked[:top_render] + [
        w for w in watch if w in units and w not in ranked[:top_render]
    ]
    # Cliste's looks decoded once for every picture of this keyframe (after the sleep's merges)
    table = decoded_vocabulary(mind) if app.size else None
    renders: dict[str, bytes] = {AVERAGE: _png(render(mind, g, torch.zeros_like(g), table))}
    for s in to_render:
        renders[s] = _png(render(mind, means[index_of[s]], g, table))
    totals = {
        "appearances": app.size,
        "appearances_per_sensor_median": _finite(float(app.n.float().median()), app.size),
        "settledness": _finite(app.settledness(), app.size, 4),
        "units_known": u.size,
        "units_established": len(units),
        "groupings": len(groups),
        "duplicate_spellings": duplicates,
    }
    kf = {
        "age": age,
        "totals": totals,
        "fidelity": fidelity,
        "new_units": new_units,
        "units": units,
        "groups": groups,
        "edges": edges,
        "rendered": list(renders),
        "concepts": concepts,
    }
    projected = torch.view_as_real(dirs).reshape(
        len(dirs), 2 * mind.givens.dim
    ).cpu() @ _projection(mind.givens.dim, mind.givens.seed)
    projected = projected / projected.norm(dim=1, keepdim=True).clamp_min(1e-9)
    keep = [index_of[s] for s in names]
    directions = {"spellings": names, "directions": projected[keep].numpy().astype(np.float16)}
    return kf, directions, renders


def group_events(prev_groups: list[list[str]], cur_groups: list[list[str]]) -> list[dict]:
    """Match groupings by membership. Every old and every new grouping is in some event.
    A grouping can both continue and send members elsewhere (continued plus split)."""
    p = [set(x) for x in prev_groups]
    c = [set(x) for x in cur_groups]
    overlap = [[len(a & b) for b in c] for a in p]
    best_new = {
        i: max(range(len(c)), key=lambda j: overlap[i][j])
        for i in range(len(p))
        if c and max(overlap[i]) > 0
    }
    best_old = {
        j: max(range(len(p)), key=lambda i: overlap[i][j])
        for j in range(len(c))
        if p and max(overlap[i][j] for i in range(len(p))) > 0
    }
    events: list[dict] = []
    continued_old, continued_new = set(), set()
    for i, j in best_new.items():
        if best_old.get(j) == i:
            continued_old.add(i)
            continued_new.add(j)
            events.append(
                {
                    "event": "continued",
                    "members": sorted(c[j]),
                    "joined": sorted(c[j] - p[i]),
                    "left": sorted(p[i] - c[j]),
                }
            )
    split_old: set[int] = set()
    split_into: set[int] = set()
    merge_from: set[int] = set()
    merged_new: set[int] = set()
    for i, a in enumerate(p):
        takers = [j for j in range(len(c)) if overlap[i][j] >= SPLIT_SHARE * len(a)]
        if len(takers) >= 2:
            split_old.add(i)
            split_into.update(takers)
            events.append(
                {"event": "split", "was": sorted(a), "into": [sorted(c[j]) for j in takers]}
            )
    for j, b in enumerate(c):
        givers = [i for i in range(len(p)) if overlap[i][j] >= SPLIT_SHARE * len(b)]
        if len(givers) >= 2:
            merged_new.add(j)
            merge_from.update(givers)
            events.append(
                {"event": "merged", "from": [sorted(p[i]) for i in givers], "into": sorted(b)}
            )
    for i, a in enumerate(p):
        if i not in continued_old and i not in split_old and i not in merge_from:
            events.append({"event": "dissolved", "was": sorted(a)})
    for j, b in enumerate(c):
        if j not in continued_new and j not in merged_new and j not in split_into:
            events.append({"event": "born", "members": sorted(b)})
    return events


def diff(prev: dict, prev_dirs: dict, cur: dict, cur_dirs: dict) -> dict:
    """What changed between two keyframes. Belief directions are combined beliefs (first-hand
    and second-hand), so a belief that turned because of second-hand evidence shows here; read
    it beside the unit's evidence_second in the keyframe."""
    pu, cu = prev["units"], cur["units"]
    shared = sorted(set(pu) & set(cu))
    pmap = {s: k for k, s in enumerate(prev_dirs["spellings"])}
    cmap = {s: k for k, s in enumerate(cur_dirs["spellings"])}
    pd = np.asarray(prev_dirs["directions"], dtype=np.float32)
    cd = np.asarray(cur_dirs["directions"], dtype=np.float32)
    turned = [(s, round(float(pd[pmap[s]] @ cd[cmap[s]]), 3)) for s in shared]
    turned.sort(key=lambda t: t[1])
    sharpened = sorted(shared, key=lambda s: -(cu[s]["z"] - pu[s]["z"]))[:12]
    pe = {(a, b) for a, b, _ in prev["edges"]}
    ce = {(a, b) for a, b, _ in cur["edges"]}
    return {
        "age": cur["age"],
        "since": prev["age"],
        "units_born": cur["new_units"],
        "units_newly_established": sorted(set(cu) - set(pu), key=lambda s: -cu[s]["z"]),
        "belief_turned_most": [list(t) for t in turned[:12]],
        "belief_turned_median_cos": (
            round(float(np.median([t[1] for t in turned])), 3) if turned else None
        ),
        "sharpened_most": [[s, pu[s]["z"], cu[s]["z"]] for s in sharpened],
        "links_gained": len(ce - pe),
        "links_lost": len(pe - ce),
        "group_events": group_events(prev["groups"], cur["groups"]),
    }


def write(
    home: Path | str, kf: dict, dirs: dict, change: dict | None, renders: dict[str, bytes]
) -> None:
    root = _dir(home)
    tag = f"{kf['age']:08d}"
    folder = root / "renders" / tag
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in renders.items():
        (folder / f"{name}.png").write_bytes(data)
    np.savez(
        root / f"keyframe-{tag}.npz",
        spellings=np.array(dirs["spellings"]),
        directions=dirs["directions"],
    )
    if change is not None:
        (root / f"diff-{tag}.json").write_text(json.dumps(change, indent=1))
    else:  # a keyframe lived again after a crash must not keep the diff of its first life
        (root / f"diff-{tag}.json").unlink(missing_ok=True)
    (root / f"keyframe-{tag}.json").write_text(json.dumps(kf, indent=1))


def ages(home: Path | str) -> list[int]:
    return sorted(int(p.stem.split("-")[1]) for p in _dir(home).glob("keyframe-*.json"))


def latest(home: Path | str, below: int | None = None) -> tuple[dict, dict] | None:
    """The newest keyframe, or with `below` the newest at an age strictly under it."""
    found = [a for a in ages(home) if below is None or a < below]
    if not found:
        return None
    tag = f"{found[-1]:08d}"
    kf = json.loads((_dir(home) / f"keyframe-{tag}.json").read_text())
    with np.load(_dir(home) / f"keyframe-{tag}.npz") as data:
        dirs = {"spellings": [str(s) for s in data["spellings"]], "directions": data["directions"]}
    return kf, dirs
