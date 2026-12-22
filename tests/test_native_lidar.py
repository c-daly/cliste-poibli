from copy import deepcopy

import pytest
import torch

from cliste.codecs.lidar import decode_scan, encode_scan
from cliste.native.mind import NativeMind
from native_fixtures import codec, execution, picture  # noqa: F401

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
    mind = NativeMind(codec, max_patterns=8)
    a, b = picture(31), picture(32)
    first = mind.observe(a)
    second = mind.observe(b)
    assert mind.state()["schema"] == 2
    one = scan()
    two = scan(ranges=one["ranges"][::-1])
    mind.remember_lidar(one, first)
    assert mind.remember_lidar(one, first)["records"] == 1
    assert mind.lidar_from_image(b)["status"] == "unpaired"
    with pytest.raises(ValueError):
        mind.remember_lidar(two, first)
    mind.remember_lidar(two, second)
    receipt = mind.state()
    checkpoint = deepcopy(receipt)
    saved = NativeMind.from_state(codec, checkpoint)
    # The learner must own both sides of the pairing after restore.
    checkpoint["lidar"]["contexts"].zero_()
    checkpoint["lidar"]["bound"].zero_()
    assert saved.query_lidar(two)["episode"] == second
    assert saved.query_lidar(one)["episode"] == first
    assert saved.lidar_from_image(a)["scan"]["ranges"][1] == pytest.approx(1.23, abs=1e-5)
    with pytest.raises(ValueError):
        saved.query_lidar(scan(frame_id="other_laser"))
    assert saved.query_lidar(scan(ranges=[None] * 8))["status"] == "insufficient_returns"
    third = saved.observe(picture(33))
    saved.remember_lidar(one, third)
    assert saved.query_lidar(one)["status"] == "ambiguous"
    assert saved.query_lidar(one, include_images=True)["image_groups"] == [[first], [third]]
    fourth = saved.observe(a)
    saved.remember_lidar(one, fourth)
    assert saved.query_lidar(one, include_images=True)["image_groups"] == [[first, fourth], [third]]
    fifth = saved.observe(b)
    saved.remember_lidar(two, fifth)
    assert saved.query_lidar(two, include_images=True) == dict(
        status="ambiguous", episode=None, image_groups=[[second, fifth]]
    )
    corrupt = deepcopy(receipt)
    corrupt["lidar"]["contexts"][0] = torch.zeros_like(corrupt["lidar"]["contexts"][0])
    with pytest.raises(ValueError):
        NativeMind.from_state(codec, corrupt)
