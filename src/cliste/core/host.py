"""Moving a tensor to host memory for saving, and host integers to the device."""

from __future__ import annotations

import torch


def to_host(tensor: torch.Tensor) -> torch.Tensor:
    """A CPU tensor holding only the elements of this one, sharing no storage with it.

    From an accelerator, `.cpu()` already makes a fresh copy of just these elements, so it is
    not copied again. On the CPU `.cpu()` returns the same tensor, which may be a view into a
    larger spare-capacity buffer (torch.save would write the whole buffer) and would alias live
    memory, so that case is cloned.
    """
    host = tensor.detach().cpu()
    return host.clone() if tensor.device.type == "cpu" else host


def copy_state(value, *, reuse_tuples=True):
    """Own tensor slices and mutable containers while preserving checkpoint tuple policy."""
    if isinstance(value, torch.Tensor):
        return to_host(value)
    if isinstance(value, dict):
        return {key: copy_state(item, reuse_tuples=reuse_tuples) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_state(item, reuse_tuples=reuse_tuples) for item in value]
    if isinstance(value, tuple):
        items = type(value)(copy_state(item, reuse_tuples=reuse_tuples) for item in value)
        # Repeated immutable layouts can keep one pickle reference. Nested lists
        # and tensors still force a fresh tuple at every enclosing level.
        if reuse_tuples and all(a is b for a, b in zip(value, items, strict=True)):
            return value
        return items
    return value


def to_device(values: list[int], device: torch.device) -> torch.Tensor:
    """Host integers as a long tensor on the device. The copy is from ordinary (pageable) memory:
    a pinned-memory copy crashed a long life under WSL ("CUDA driver error: device not ready",
    2026-10-04), most likely the pinned allocator's event polling. The values are the same
    either way."""
    host = torch.tensor(values, dtype=torch.long)
    if device.type != "cuda":
        return host.to(device)
    return host.to(device, non_blocking=True)
