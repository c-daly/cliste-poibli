"""Encode and reconstruct a planar scan without a visual encounter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class ScanGeometry:
    frame_id: str
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    beams: int

    def __post_init__(self):
        if not isinstance(self.frame_id, str) or not self.frame_id or len(self.frame_id) > 256:
            raise ValueError("expected a sensor frame ID")
        for value in (self.angle_min, self.angle_increment, self.range_min, self.range_max):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("expected finite scan geometry")
        if (
            type(self.beams) is not int
            or not 2 <= self.beams <= 8192
            or self.angle_increment == 0
            or abs(self.angle_increment) * (self.beams - 1) > 2 * math.pi + 1e-4
            or not 0 <= self.range_min < self.range_max <= 10000
        ):
            raise ValueError("invalid beam count, angular sweep or metric range")


def encode_scan(scan, dim):
    """Place beams by bearing index in one Fourier vector. Phase tags preserve return status."""
    if (
        not isinstance(scan, dict)
        or set(scan)
        != {"frame_id", "angle_min", "angle_increment", "range_min", "range_max", "ranges"}
        or not isinstance(scan["ranges"], (list, tuple))
    ):
        raise ValueError("expected planar scan geometry and ranges")
    ranges = scan["ranges"]
    geometry = ScanGeometry(**{k: v for k, v in scan.items() if k != "ranges"}, beams=len(ranges))
    if geometry.beams > dim:
        raise ValueError("scan exceeds native temporal vector width")
    values = []
    for r in ranges:
        if r is None:
            value = math.nan
        elif r == "no_return":
            value = math.inf
        elif r == "too_close":
            value = -math.inf
        elif type(r) in (float, int) and math.isfinite(r):
            value = float(r)
        else:
            raise ValueError("use metres, no_return, too_close or null for each beam")
        values.append(value)
    v = torch.tensor(values, dtype=torch.float64)
    hits = (v >= geometry.range_min) & (v <= geometry.range_max)
    real = torch.where(
        hits, 1 + (v - geometry.range_min) / (geometry.range_max - geometry.range_min), 0
    )
    tag = torch.where(torch.isposinf(v), 1, torch.where(torch.isneginf(v), -1, 2))
    tag = torch.where(hits, 0, tag)
    signal = torch.complex(real.float(), tag.float())
    return geometry, torch.fft.fft(signal, n=dim, norm="ortho"), int(hits.sum())


def decode_scan(geometry, vector):
    beam = torch.fft.ifft(vector, norm="ortho")[: geometry.beams]
    tags = beam.imag.round().int().tolist()
    metric = (
        ((beam.real.double() - 1) * (geometry.range_max - geometry.range_min) + geometry.range_min)
        .clamp(geometry.range_min, geometry.range_max)
        .tolist()
    )
    labels = {1: "no_return", -1: "too_close", 2: None}
    ranges = [labels[tag] if tag else value for value, tag in zip(metric, tags, strict=True)]
    fields = asdict(geometry)
    del fields["beams"]
    return dict(**fields, ranges=ranges)
