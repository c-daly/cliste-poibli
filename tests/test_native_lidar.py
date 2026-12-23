from copy import deepcopy
import json

import pytest
import torch

from cliste.codecs.lidar import decode_scan, encode_scan
from cliste.core.tensors import byte_equal, content_digest
from cliste.core.vector_storage import VectorMember
from cliste.life.visual.perception import create_visual_mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from native_fixtures import codec, execution, picture  # noqa: F401
from test_native_history_read import codec2048  # noqa: F401

# ruff: noqa: F811


def scan(**changes):
    return dict(
        dict(
            frame_id="lidar_link",
            angle_min=-1.0,
            angle_increment=0.2,
            range_min=0.15,
            range_max=12.0,
            ranges=[0.15, 1.23, 12.0, "no_return", "too_close", None, 13.0, 0.1],
        ),
        **changes,
    )


def test_scan_fidelity_geometry_and_missing_returns():
    geom, v, hits = encode_scan(scan(), 2048)
    assert hits == 3
    decoded = decode_scan(geom, v)["ranges"]
    assert decoded[:3] == pytest.approx([0.15, 1.23, 12.0], abs=1e-5)
    assert decoded[3:] == ["no_return", "too_close", None, None, None]
    assert v.is_complex() and len(v) == 2048
    for bad in (
        scan(angle_increment=0),
        scan(angle_min=float("nan")),
        scan(frame_id=""),
        scan(ranges=[None, True]),
        scan(ranges=[float("nan"), 1]),
        scan(range_max=0.1),
    ):
        with pytest.raises(ValueError):
            encode_scan(bad, 2048)


def test_pair_and_reload_without_source_scans(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    a, b = picture(31), picture(32)
    first = mind.observe(a)
    second = mind.observe(b)
    assert mind.state()["schema"] == 2
    one = scan()
    two = scan(ranges=one["ranges"][::-1])
    mind.perception.remember_lidar(one, first)
    assert mind.size == 3 and mind.working.episode == second
    pair = mind.memory.whole_at(2)
    member, target = mind.memory.members(pair)
    assert isinstance(member, VectorMember)
    assert byte_equal(member.decoded(), encode_scan(one, 2048)[1])
    assert byte_equal(target, mind.memory.whole_at(first))
    assert mind.memory.occurrence_index(target) == first
    assert mind.perception.remember_lidar(one, first)["records"] == 1
    assert mind.size == 3
    assert mind.perception.lidar_from_image(b)["status"] == "unpaired"
    with pytest.raises(ValueError):
        mind.perception.remember_lidar(two, first)
    mind.perception.remember_lidar(two, second)
    receipt = mind.state()
    assert set(receipt["lidar"]) == {"schema", "geometry"}
    assert receipt["lidar"]["schema"] == 2
    checkpoint = deepcopy(receipt)
    saved = restore_visual_mind(codec, checkpoint)
    # The learner must own both sides of the pairing after restore.
    checkpoint["lidar"]["geometry"]["frame_id"] = "changed"
    for member_state in checkpoint["base"]["memory"]["history"]["state"]["typed"].values():
        if member_state["representation"].startswith("cliste.lidar.scan.v1:"):
            member_state["value"].zero_()
    assert saved.perception.query_lidar(two)["episode"] == second
    assert saved.perception.query_lidar(one)["episode"] == first
    assert saved.perception.lidar_from_image(a)["scan"]["ranges"][1] == pytest.approx(
        1.23, abs=1e-5
    )
    with pytest.raises(ValueError):
        saved.perception.query_lidar(scan(frame_id="other_laser"))
    assert saved.perception.query_lidar(scan(ranges=[None] * 8))["status"] == "insufficient_returns"
    third = saved.observe(picture(33))
    saved.perception.remember_lidar(one, third)
    assert saved.perception.query_lidar(one)["status"] == "ambiguous"
    assert saved.perception.query_lidar(one, include_images=True)["image_groups"] == [
        [first],
        [third],
    ]
    fourth = saved.observe(a)
    saved.perception.remember_lidar(one, fourth)
    assert saved.perception.query_lidar(one, include_images=True)["image_groups"] == [
        [first, fourth],
        [third],
    ]
    fifth = saved.observe(b)
    saved.perception.remember_lidar(two, fifth)
    assert saved.perception.query_lidar(two, include_images=True) == dict(
        status="ambiguous", episode=None, image_groups=[[second, fifth]]
    )
    corrupt = deepcopy(receipt)
    corrupt["lidar"]["geometry"]["frame_id"] = "wrong geometry"
    with pytest.raises(ValueError, match="no retained scan occurrences"):
        restore_visual_mind(codec, corrupt)


def test_same_clock_visual_occurrences_pair_by_actual_whole(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    mind.admit_encoded(ordinary, ticks=0)
    a, b = picture(seed=31), picture(seed=32)
    first = mind.observe(a, ticks=0, acquire=False)
    second = mind.observe(b, ticks=0, acquire=False)
    assert (first, second) == (1, 2)
    assert byte_equal(mind.time_at(first), mind.time_at(second))
    assert not byte_equal(mind.memory.whole_at(first), mind.memory.whole_at(second))
    one = scan()
    two = scan(ranges=one["ranges"][::-1])
    for episode, value in ((second, two), (first, one)):
        mind.perception.remember_lidar(value, episode)
    assert mind.size == 5
    assert [record.target for record in mind.perception.lidar.records()] == [second, first]
    restored = restore_visual_mind(codec, mind.state())
    assert restored.perception.history.read_view().eligible_indices == (first, second)
    assert restored.perception.query_lidar(one)["episode"] == first
    assert restored.perception.query_lidar(two)["episode"] == second
    assert restored.perception.lidar_from_image(a)["episode"] == first
    assert restored.perception.lidar_from_image(b)["episode"] == second
    before = content_digest(restored.state())
    with pytest.raises(ValueError, match="already has a different scan"):
        restored.perception.remember_lidar(two, first)
    with pytest.raises(ValueError, match="retained visual encounter"):
        restored.perception.remember_lidar(two, 0)
    assert content_digest(restored.state()) == before


def test_independent_scans_and_linked_pairs_share_life_width_history(codec2048):
    mind = create_visual_mind(codec2048, max_patterns=8)
    value = scan()
    first = mind.perception.observe_scan(value, ticks=13)["episode"]
    assert first == 0 and mind.working.episode == first
    assert byte_equal(mind.working.content, encode_scan(value, 2048)[1])
    assert mind.now_tick() == 13
    assert mind.perception.query_lidar(value, include_images=True) == dict(
        status="accepted", episode=first, image_groups=[]
    )
    image = picture(seed=7)
    visual = mind.observe(image, ticks=4, acquire=False)
    other = scan(ranges=value["ranges"][::-1])
    mind.perception.remember_lidar(other, visual)
    held = mind.working
    mind.hold()
    second = mind.perception.observe_scan(value, ticks=0)["episode"]
    assert (first, visual, second) == (0, 1, 3)
    assert mind.working is held and mind.now_tick() == 17
    assert not byte_equal(mind.memory.whole_at(first), mind.memory.whole_at(second))
    restored = restore_visual_mind(codec2048, mind.state())
    assert restored.perception.history.read_view().eligible_indices == (visual,)
    assert restored.perception.query_lidar(value)["status"] == "ambiguous"
    assert restored.perception.query_lidar(other, include_images=True) == dict(
        status="accepted", episode=visual, image_groups=[[visual]]
    )
    assert restored.perception.lidar.from_episode(first)["scan"]["ranges"][1] == pytest.approx(
        1.23, abs=1e-5
    )
    restored.release()
    restored.recall_episode(second)
    assert byte_equal(restored.working.content, encode_scan(value, 2048)[1])
    restored = restore_visual_mind(codec2048, restored.state())
    assert restored.working.episode == second


def test_generic_mixed_scan_and_ordinary_vector_stays_retained_without_fabricated_link(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.observe(picture(), acquire=False)
    mind.perception.remember_lidar(scan(), visual)
    member, _ = mind.memory.members(mind.memory.whole_at(1))
    unlinked = torch.ones(codec.dim, dtype=torch.complex64)
    mixed = mind.memory.observe([member, unlinked], projection=unlinked)
    restored = restore_visual_mind(codec, mind.state())
    scan_member, plain = restored.memory.members(mixed)
    assert byte_equal(scan_member.decoded(), member.decoded())
    assert byte_equal(plain, unlinked)
    assert restored.memory.occurrence_index(mixed) == 2
    assert len(restored.perception.lidar) == 1
    assert restored.perception.lidar.from_episode(2)["status"] == "unpaired"
    found = restored.memory.recall(member, experiences=True, minimum=1 - 1e-6)
    assert any(byte_equal(value, mixed) for value in found)


def test_malformed_encoded_scan_refuses_checkpoint(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.observe(picture(), acquire=False)
    mind.perception.remember_lidar(scan(), visual)
    member, _ = mind.memory.members(mind.memory.whole_at(1))
    malformed = VectorMember(
        torch.zeros_like(member.decoded()), member.representation, member.producer
    )
    target = mind.memory.whole_at(visual)
    mind.memory.observe([malformed, target], projection=target)
    with pytest.raises(ValueError, match="invalid retained LiDAR scan encoding"):
        mind.state()


def test_scan_links_to_ordinary_occurrences_and_preserves_repeat_evidence(codec):
    mind = create_visual_mind(codec, max_patterns=8)
    visual = mind.observe(picture(), acquire=False)
    mind.perception.remember_lidar(scan(), visual)
    (member, _) = mind.memory.members(mind.memory.whole_at(1))
    row = mind.admit_encoded(torch.ones(codec.dim, dtype=torch.complex64))
    target = mind.memory.whole_at(row)
    for _ in range(2):
        mind.admit_encoded([member, target], ticks=0, projection=target, select_working=False)
    restored = restore_visual_mind(codec, mind.state())
    assert restored.perception.lidar.from_episode(row)["status"] == "ambiguous"
    assert restored.perception.query_lidar(scan(), include_images=True) == dict(
        status="ambiguous", episode=None, image_groups=[[visual]]
    )
    assert len(restored.perception.lidar) == 3


def test_standalone_lidar_home_cli_mixed_roundtrip(codec2048, tmp_path):
    from cliste.life.visual import cli
    from cliste.life.visual import persistence

    checkpoint = tmp_path / "codec.pt"
    identity = codec2048.model.save(checkpoint)
    home = tmp_path / "life"
    persistence.birth(home, checkpoint, identity, max_patterns=8)
    value = scan()
    path = tmp_path / "scan.json"
    path.write_text(json.dumps(value))
    invoke = ["--home", str(home)]
    observed = cli.main([*invoke, "observe-lidar", str(path), "--ticks", "13"])
    assert observed["episode"] == 0 and observed["records"] == 1
    status = cli.main([*invoke, "status"])
    assert status["episodes"] == 1 and status["lidar"]["records"] == 1
    assert cli.main([*invoke, "query-lidar", str(path)])["episode"] == 0
    from_episode = cli.main([*invoke, "lidar-from-episode", "0"])
    assert from_episode["scan"]["ranges"][1] == pytest.approx(1.23, abs=1e-5)
    mind, _, _ = persistence.load(home)
    before = mind.memory.whole_at(0)
    assert mind.now_tick() == 13
    visual = mind.observe(picture(seed=7), ticks=1, acquire=False)
    persistence.save(home, mind)
    other = scan(ranges=value["ranges"][::-1])
    path.write_text(json.dumps(other))
    paired = cli.main([*invoke, "remember-lidar", str(path), str(visual)])
    assert paired["episode"] == visual and paired["records"] == 2
    assert cli.main([*invoke, "query-lidar", str(path)])["episode"] == visual
    status = cli.main([*invoke, "status"])
    assert status["episodes"] == 3 and status["lidar"]["records"] == 2
    reopened, _, _ = persistence.load(home)
    assert byte_equal(reopened.memory.whole_at(0), before)
    assert byte_equal(reopened.memory.members(before)[0].decoded(), encode_scan(value, 2048)[1])
