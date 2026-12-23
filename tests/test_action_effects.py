"""Observed action-effect averaging and cleanup without an independent history."""

import math

import pytest
import torch

from cliste.codecs.tracks import body_coordinates, measured_body_effect, spatial_frequencies
from cliste.core.action_effects import EffectObservation, predict_effect, recall_action
from cliste.core.vsa import coordinate_key


def observation(occurrence, action, before, after, frequencies):
    transform, measured = measured_body_effect(before, after, frequencies)
    return EffectObservation(occurrence, action, transform, measured)


def test_body_frame_includes_measured_yaw_and_relative_translation():
    frequencies = spatial_frequencies()
    before = [1.0, 2.0, math.pi / 2]
    after = [1.0, 3.0, math.pi / 2 + 0.3]
    transform, measured = measured_body_effect(before, after, frequencies)
    assert measured == pytest.approx([1, 0, 0.3])
    assert body_coordinates(before, before[2]) == pytest.approx([2, -1, 0])
    query = coordinate_key(torch.tensor(measured, dtype=torch.float64), frequencies)
    torch.testing.assert_close(transform, query, atol=2e-6, rtol=2e-6)


def test_forecast_and_cleanup_keep_actual_support_and_reject_ties():
    frequencies = spatial_frequencies()
    before = [0, 0, 0]
    first = observation(4, "arc", before, [0.10, 0.02, 0.4], frequencies)
    later = observation(13, "arc", before, [0.12, 0.02, 0.6], frequencies)
    reverse = observation(8, "turn", before, [-0.1, 0, -0.5], frequencies)
    recorded = [first, reverse, later]

    earlier = predict_effect(recorded[:2], "arc")
    updated = predict_effect(recorded, "arc")
    assert earlier is not None and earlier.support == (4,)
    assert updated is not None and updated.support == (4, 13)
    assert updated.mean == pytest.approx([0.11, 0.02, 0.5])
    assert predict_effect(recorded, "unseen") is None

    desired = coordinate_key(torch.tensor(updated.mean, dtype=torch.float64), frequencies)
    matched = recall_action(recorded, ["turn", "unseen", "arc"], desired)
    assert matched is not None and matched.action == "arc" and matched.support == (4, 13)
    assert recall_action([], ["arc"], desired) is None
    assert recall_action(recorded, ["unseen"], desired) is None
    assert recall_action(recorded, ["turn"], desired) is None

    tied = [first, EffectObservation(20, "other", first.transformation, first.measured)]
    for offered in (["arc", "other"], ["other", "arc"]):
        assert recall_action(tied, offered, first.transformation) is None
