"""Measured spatial transformations associated with actuator selections."""

import math

import torch

from cliste.core.vsa import bundle, cleanup, coordinate_key, unbind
from cliste.codecs.tracks import spatial_frequencies


def body_coordinates(pose, heading):
    x, y, yaw = pose
    return [
        x * math.cos(heading) + y * math.sin(heading),
        y * math.cos(heading) - x * math.sin(heading),
        math.remainder(yaw - heading, 2 * math.pi),
    ]


class ActionEffects:
    """Infer an average spatial transformation per actuator choice from its occurrences."""

    def __init__(self, channels, seed=61210):
        self.channels = tuple(channels)
        self.frequencies = spatial_frequencies(seed)
        self.records = []

    def learn(self, episode, channel, before, after):
        if channel not in self.channels:
            raise ValueError("unknown intervention")
        coordinates = torch.tensor(
            [body_coordinates(p, before[2]) for p in (before, after)], dtype=torch.float64
        )
        keys = coordinate_key(coordinates, self.frequencies)
        self.records.append(
            dict(
                episode=episode,
                channel=channel,
                transform=unbind(keys[1], keys[0]),
                body=(coordinates[1] - coordinates[0]).tolist(),
            )
        )

    def predict(self, channel):
        rows = [r for r in self.records if r["channel"] == channel]
        if not rows:
            return None
        return dict(
            body=torch.tensor([r["body"] for r in rows]).mean(0).tolist(),
            support=[r["episode"] for r in rows],
        )

    def recall(self, desired):
        channels, bank = [], []
        for channel in self.channels:
            values = [r["transform"] for r in self.records if r["channel"] == channel]
            if values:
                channels.append(channel)
                bank.append(bundle(torch.stack(values)))
        if not bank:
            return None
        query = coordinate_key(torch.tensor(desired, dtype=torch.float64), self.frequencies)
        match = cleanup(query, torch.stack(bank), threshold=0.70, margin=0.04)
        return channels[int(match.indices)] if bool(match.accepted) else None
