"""The graph the viewer draws: a view derived from Cliste's traces, not structure Cliste holds.

Nodes are Cliste's appearances with the most evidence (at most max_nodes). For a sample of traces,
each sensor's present appearance is recovered by cleanup against that sensor's bank.
Appearances from different sensors that turn up together clearly more than chance (z > z_keep
against independence) and in at least `min_support` sampled moments are linked, keeping each
appearance's `cap` strongest links by lift. The support floor matters: a one-off between two
rare appearances has an enormous lift but is not evidence of a link. The graph records the
`min_support` and the sensor `grid` it was built with. The atlas tiles are decoded from Cliste's vectors.
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
from PIL import Image

from cliste.codecs.decode import decode
from cliste.core.givens import Givens
from cliste.core.mind import Mind

TILE = 16
_CHUNK = 64
BLOCK = 1024  # rows of the co-occurrence matrix handled at once
MAX_NODES = 5000
NOTE = "Links and groups are the viewer's analysis of Cliste's memory, not structure Cliste holds."


def _atlas_png(tiles: torch.Tensor, columns: int, givens: Givens) -> bytes:
    p, c = givens.patch, givens.channels
    n = len(tiles)
    rows = max(1, math.ceil(n / columns))
    padded = torch.ones(rows * columns, p * p * c)
    padded[:n] = tiles.detach().cpu().float().clamp(0, 1)
    image = padded.reshape(rows, columns, p, p, c).permute(0, 2, 1, 3, 4)
    image = image.reshape(rows * p, columns * p, c)
    array = (image.numpy() * 255).round().astype(np.uint8)
    picture = Image.fromarray(array[..., 0] if c == 1 else array)
    scale = TILE // p
    picture = picture.resize(
        (columns * p * scale, rows * p * scale), Image.NEAREST  # type: ignore[attr-defined]
    )
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def _links(
    presence: torch.Tensor,
    sensor: torch.Tensor,
    *,
    cap: int,
    z_keep: float,
    min_support: int,
    block: int,
) -> list[list[float]]:
    """Links [a, b, lift, co] from a (moments x nodes) 0/1 presence matrix.

    A link needs different sensors, co > 0, z > z_keep and co >= min_support shared moments;
    each node keeps its `cap` highest-lift allowed links.
    """
    device = presence.device
    n, moments = presence.shape[1], presence.shape[0]
    freq = presence.sum(0)
    k = min(cap, n)
    keys, lifts, cos = [], [], []
    for start in range(0, n, block):  # row blocks keep memory at O(block*n + sample*n)
        stop = min(start + block, n)
        co = presence[:, start:stop].T @ presence
        expected = freq[start:stop, None] * freq[None] / moments
        z = (co - expected) / expected.clamp_min(1e-9).sqrt()
        allowed = (sensor[start:stop, None] != sensor[None]) & (co > 0) & (z > z_keep)
        allowed &= co >= min_support
        lift = torch.where(
            allowed, co / expected.clamp_min(1e-9), torch.full_like(co, -float("inf"))
        )
        top_value, top_index = lift.topk(k, dim=1)
        rows = torch.arange(start, stop, device=device)[:, None].expand(-1, k)
        keep = torch.isfinite(top_value)
        lo = torch.minimum(rows[keep], top_index[keep])
        hi = torch.maximum(rows[keep], top_index[keep])
        keys.append(lo * n + hi)
        lifts.append(top_value[keep])
        cos.append(co.gather(1, top_index)[keep])
    unique, inverse = torch.unique(torch.cat(keys), return_inverse=True)
    edge_lift = torch.zeros(len(unique), device=device)
    edge_co = torch.zeros(len(unique), device=device)
    edge_lift[inverse] = torch.cat(lifts)  # both ends of a link hold the same value
    edge_co[inverse] = torch.cat(cos)
    a, b = unique // n, unique % n
    return [
        [int(x), int(y), float(u), float(c)]
        for x, y, u, c in zip(a.tolist(), b.tolist(), edge_lift.tolist(), edge_co.tolist())
    ]


def build(
    mind: Mind,
    *,
    sample: int = 5000,
    cap: int = 10,
    z_keep: float = 3.0,
    min_support: int = 3,
    seed: int = 0,
    block: int = BLOCK,
    max_nodes: int = MAX_NODES,
) -> tuple[dict, bytes]:
    g, app, device = mind.givens, mind.appearances, mind.device
    evidence = app.evidence()
    flat = torch.nonzero(app.valid())
    order = torch.argsort(evidence[flat[:, 0], flat[:, 1]], descending=True)[:max_nodes]
    nodes = flat[order]
    n, t = len(nodes), mind.episodes.size
    columns = max(1, math.ceil(math.sqrt(max(n, 1))))
    graph: dict = {
        "format": 2,
        "appearances": app.size,
        "traces": t,
        "sampled_traces": 0,
        "sample": sample,
        "cap": cap,
        "z_keep": z_keep,
        "min_support": min_support,
        "grid": g.grid,
        "max_nodes": max_nodes,
        "tile": TILE,
        "columns": columns,
        "note": NOTE,
        "nodes": [],
        "edges": [],
    }
    if n == 0 or t == 0:
        return graph, _atlas_png(torch.zeros(0, g.features), columns, g)
    node_of = torch.full((g.sensors, app.cap), -1, dtype=torch.long, device=device)
    node_of[nodes[:, 0], nodes[:, 1]] = torch.arange(n, device=device)
    pick = torch.randperm(t, generator=torch.Generator().manual_seed(seed))[:sample].to(device)
    presence = torch.zeros(len(pick), n, device=device)
    everyone = torch.arange(g.sensors, device=device)
    for start in range(0, len(pick), _CHUNK):
        slots = app.cleanup(mind.episodes.content_at(pick[start : start + _CHUNK]))
        member = node_of[everyone[None], slots.clamp_min(0)]
        member = torch.where(slots >= 0, member, torch.full_like(member, -1))
        r, c = torch.nonzero(member >= 0, as_tuple=True)
        presence[start + r, member[r, c]] = 1.0
    sensor = nodes[:, 0]
    graph["sampled_traces"] = int(len(pick))
    graph["edges"] = _links(
        presence, sensor, cap=cap, z_keep=z_keep, min_support=min_support, block=block
    )
    node_evidence = evidence[nodes[:, 0], nodes[:, 1]].tolist()
    graph["nodes"] = [
        {
            "i": i,
            "sensor": s,
            "row": s // g.grid,
            "col": s % g.grid,
            "evidence": round(node_evidence[i], 1),
        }
        for i, s in enumerate(sensor.tolist())
    ]
    tiles = decode(mind.encoder, app.prototypes_of(nodes), nodes[:, 0])
    return graph, _atlas_png(tiles, columns, g)
