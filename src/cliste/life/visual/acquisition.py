"""Validate observed images and acquire their regional features in causal order."""

import torch

from cliste.core.host import to_host
from cliste.codecs.features import DensePercept


def validate_inputs(sequence, acquire, source_ids):
    if not isinstance(sequence, (list, tuple)):
        raise ValueError("observation batch must be a sequence of native images")
    if type(acquire) is not bool:
        raise ValueError("acquire must be boolean")
    if source_ids is None:
        source_ids = [None] * len(sequence)
    if (
        not isinstance(source_ids, (list, tuple))
        or len(source_ids) != len(sequence)
        or any(
            source is not None and (not isinstance(source, str) or len(source) > 1024)
            for source in source_ids
        )
    ):
        raise ValueError("source_ids must match the images and contain bounded observer text")
    for pixels in sequence:
        if (
            not isinstance(pixels, torch.Tensor)
            or pixels.device.type != "cpu"
            or pixels.dtype != torch.uint8
            or pixels.ndim != 3
            or pixels.shape[0] != 3
            or min(pixels.shape[1:]) < 1
        ):
            raise ValueError("observation requires nonempty CPU uint8 CHW RGB")
    return source_ids


def acquire_frame(codec, pixels, bank, recurrence, *, episode, acquire, learn_patterns, source_id):
    """Update only the staged vocabulary and recurrence data for this frame."""
    envelope = codec.envelope(pixels)
    raw = []
    report = dict(features_seen=0, new_patterns=0, reused_features=0, unmatched_features=0)
    collector = None if recurrence is None else recurrence.collector(pixels)
    for where, features, values in codec.regions(pixels):
        raw.append(to_host(values))
        region_handles = []
        for local in features:  # Admission affects the next local feature decisions.
            handles, before = bank.admit_ordered(local, acquire=learn_patterns)
            region_handles.append(handles)
            new = bank.n - before
            matched = int((handles >= 0).sum())
            report["features_seen"] += 64
            report["new_patterns"] += new
            report["reused_features"] += matched - new
            report["unmatched_features"] += 64 - matched
        if collector is not None:
            collector.add(where, features, torch.stack(region_handles))
    if recurrence is not None:
        report["recurrence"] = recurrence.admit(
            collector, episode, acquire=acquire, source_id=source_id
        )
    dense = DensePercept(raw=torch.cat(raw), **envelope)
    report.update(patterns=bank.n, capacity_saturated=bank.n == bank.config.max_entries)
    return dense, report
