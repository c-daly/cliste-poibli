import io

import torch
from PIL import Image

from cliste.viewer.derived_graph import _links, build
from cliste.core.givens import Givens
from cliste.core.mind import Mind


def test_the_planted_pairs_are_linked_and_the_atlas_is_a_png(planted):
    m = Mind.born(Givens(seed=2))
    for f in planted[0]:
        m.perceive_frame(f)
    graph, atlas = build(m, sample=160)
    assert graph["format"] == 2 and atlas[:4] == b"\x89PNG"
    sensor = {n["i"]: n["sensor"] for n in graph["nodes"]}
    links = {}
    for a, b, lift, co in graph["edges"]:
        if {sensor[a], sensor[b]} == {0, 1}:
            s0, s1 = (a, b) if sensor[a] == 0 else (b, a)
            links.setdefault(s0, set()).add(s1)
    assert len(links) == 2 and all(len(v) == 1 for v in links.values())  # A-B and C-D only


def test_nodes_are_capped_strongest_first(planted):
    m = Mind.born(Givens(seed=2))
    for f in planted[0][:40]:
        m.perceive_frame(f)
    graph, _ = build(m, sample=40, max_nodes=10)
    ev = [n["evidence"] for n in graph["nodes"]]
    assert len(ev) == 10 and ev == sorted(ev, reverse=True)
    assert graph["appearances"] == m.appearances.size


def test_a_colour_atlas_is_rgb_and_an_empty_mind_has_an_empty_graph():
    m = Mind.born(Givens.colour(seed=2))
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        m.perceive_photo(torch.rand(256, 48, generator=gen), ["red"])
    _, atlas = build(m, sample=3, max_nodes=50)
    assert Image.open(io.BytesIO(atlas)).mode == "RGB"
    graph, atlas = build(Mind.born(Givens(seed=2)))
    assert graph["nodes"] == [] and atlas[:4] == b"\x89PNG"


def _presence():
    """100 moments, 4 nodes on 4 sensors: 0-1 together twice (huge lift), 2-3 together 5 times."""
    p = torch.zeros(100, 4)
    p[:2, 0] = p[:2, 1] = 1
    p[10:15, 2] = p[10:15, 3] = 1
    p[20:25, 2] = p[30:35, 3] = 1  # each seen 5 more times apart
    return p, torch.arange(4)


def _pairs(edges):
    return {(a, b) for a, b, _, _ in edges}


def test_a_pair_seen_together_in_too_few_moments_is_not_linked():
    p, sensor = _presence()
    old = _links(p, sensor, cap=10, z_keep=3.0, min_support=1, block=1024)
    assert _pairs(old) == {(0, 1), (2, 3)}
    lift = {(a, b): u for a, b, u, _ in old}
    assert lift[(0, 1)] > lift[(2, 3)]  # the one-off beats the kept link on lift
    new = _links(p, sensor, cap=10, z_keep=3.0, min_support=3, block=1024)
    assert _pairs(new) == {(2, 3)} and new[0][3] == 5


def test_a_pair_seen_together_in_three_moments_is_linked():
    p, sensor = _presence()
    p[:3, 0] = p[:3, 1] = 1  # now 3 shared moments
    assert _pairs(_links(p, sensor, cap=10, z_keep=3.0, min_support=3, block=1024)) == {
        (0, 1),
        (2, 3),
    }
    assert _pairs(_links(p, sensor, cap=10, z_keep=3.0, min_support=4, block=1024)) == {(2, 3)}


def test_the_graph_records_min_support_and_grid(planted):
    m = Mind.born(Givens(seed=2))
    for f in planted[0][:40]:
        m.perceive_frame(f)
    graph, _ = build(m, sample=40, min_support=5)
    assert graph["min_support"] == 5 and graph["grid"] == m.givens.grid
    assert all(e[3] >= 5 for e in graph["edges"])
    assert build(m, sample=40)[0]["min_support"] == 3


def test_the_support_floor_applies_before_the_cap():
    """With cap=1, a node whose best link is a one-off keeps its best supported link instead."""
    p = torch.zeros(100, 4)  # nodes A, B, C, D on sensors 0..3
    p[:2, 0] = p[:2, 1] = 1  # A-B together twice: lift 14
    p[10:15, 0] = p[10:15, 2] = 1  # A-C together 5 times: lift 7
    p[20:25, 2] = p[20:25, 3] = 1  # C-D together 5 times: lift 10, so C keeps D, not A
    sensor = torch.arange(4)
    floor = _links(p, sensor, cap=1, z_keep=3.0, min_support=3, block=1024)
    assert _pairs(floor) == {(0, 2), (2, 3)}  # A kept its 5-moment link
    old = _links(p, sensor, cap=1, z_keep=3.0, min_support=1, block=1024)
    assert _pairs(old) == {(0, 1), (2, 3)}  # the one-off won A slot
