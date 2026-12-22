"""Opt-in isolated PatchSum encoder or decoder refinement (R2/R3/R7/R12).

This owns a model copy, never changes a running life's perception, and exports a candidate
checkpoint rather than installing it. Each forward admits one bounded microbatch; callers
own the optimizer, loss, accumulation weighting and training procedure.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn

from cliste.codecs.perception import PatchSumVision


class _PerceptualRefinement:
    """Shared model isolation, fixed-state auditing and production-compatible export."""

    def __init__(
        self, vision: PatchSumVision, *, trainable_names: tuple[str, ...], component: str
    ) -> None:
        self._net = copy.deepcopy(vision._net).eval().requires_grad_(False)
        self._component = component
        self.dim = vision.dim
        self.device = vision.device
        self.max_batch = vision.effective_batch_size
        self.source_sha256 = vision.checkpoint_sha256
        self._initial = {
            name: value.detach().cpu().clone() for name, value in self._net.state_dict().items()
        }
        parameter_names = dict(self._net.named_parameters()).keys()
        if set(trainable_names) - parameter_names:
            raise ValueError("refinement allowlist contains unknown parameters")
        self.trainable_names = tuple(name for name in parameter_names if name in trainable_names)
        for name, parameter in self._net.named_parameters():
            parameter.requires_grad_(name in self.trainable_names)
        self.fixed_names = tuple(name for name in self._initial if name not in self.trainable_names)

    def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        """Expose the component allowlist only, irrespective of later gradient-flag changes."""
        for name, parameter in self._net.named_parameters():
            if name in self.trainable_names:
                yield name, parameter

    def parameters(self) -> Iterator[nn.Parameter]:
        for _, parameter in self.named_parameters():
            yield parameter

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Independent copies in the exact production checkpoint schema."""
        return {name: value.detach().clone() for name, value in self._net.state_dict().items()}

    def integrity(self) -> dict[str, object]:
        """Inspect every parameter and buffer against the original, without resetting damage."""
        current = self._net.state_dict()
        changed = []
        finite = True
        for name, value in current.items():
            now = value.detach().cpu().contiguous()
            finite = finite and bool(torch.isfinite(now).all())
            original = self._initial.get(name)
            if (
                original is None
                or now.shape != original.shape
                or now.dtype != original.dtype
                or not torch.equal(
                    now.reshape(-1).view(torch.uint8), original.reshape(-1).view(torch.uint8)
                )
            ):
                changed.append(name)
        changed_fixed = sorted(name for name in changed if name not in self.trainable_names)
        changed_trainable = sorted(name for name in changed if name in self.trainable_names)
        missing = sorted(self._initial.keys() - current.keys())
        unexpected = sorted(current.keys() - self._initial.keys())
        training_modules = [name for name, module in self._net.named_modules() if module.training]
        gradient_contract_valid = all(
            parameter.requires_grad == (name in self.trainable_names)
            for name, parameter in self._net.named_parameters()
        )
        valid = (
            finite
            and not changed_fixed
            and not missing
            and not unexpected
            and not training_modules
            and gradient_contract_valid
        )
        return {
            "source_sha256": self.source_sha256,
            "state_count": len(current),
            "trainable_count": len(self.trainable_names),
            "fixed_count": len(self.fixed_names),
            "trainable_names": list(self.trainable_names),
            "fixed_names": list(self.fixed_names),
            "changed_trainable": changed_trainable,
            "changed_fixed": changed_fixed,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "finite": finite,
            "training_modules": training_modules,
            "gradient_contract_valid": gradient_contract_valid,
            "valid": valid,
        }

    def save(self, path: Path | str) -> str:
        """Atomically export a valid candidate and return its checksum; never install it."""
        if not self.integrity()["valid"]:
            raise RuntimeError(
                f"refusing to export a candidate that violates {self._component}-only refinement"
            )
        path = Path(path)
        state = {name: value.cpu() for name, value in self.state_dict().items()}
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
        temporary_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            with temporary_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            os.replace(temporary_path, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary_path.unlink(missing_ok=True)
        return digest


class EncoderRefinement(_PerceptualRefinement):
    """Differentiate through the fixed painter while updating only trunk/local parameters."""

    def __init__(self, vision: PatchSumVision) -> None:
        names = tuple(
            name
            for name, _ in vision._net.named_parameters()
            if name.startswith(("trunk.", "local."))
        )
        super().__init__(vision, trainable_names=names, component="encoder")

    @classmethod
    def from_vision(cls, vision: PatchSumVision) -> EncoderRefinement:
        return cls(vision)

    def reconstruct(self, images: torch.Tensor) -> torch.Tensor:
        """Production immediate encode/decode with autograd and fixed BatchNorm statistics.

        Unlike the inference wrapper, this does not discard the gradient graph. The batch
        ceiling bounds each graph; callers must backward each microbatch before advancing.
        """
        PatchSumVision._check_shape(images, (3, 64, 64), torch.float32)
        if not 1 <= len(images) <= self.max_batch:
            raise ValueError(f"training microbatch must contain 1 to {self.max_batch} images")
        if any(module.training for module in self._net.modules()):
            raise RuntimeError("encoder refinement requires evaluation mode for every module")
        with torch.autocast(device_type=self.device.type, enabled=False):
            images = images.to(self.device)
            PatchSumVision._check_finite(images)
            if ((images < 0) | (images > 1)).any():
                raise ValueError("perceptual pixels must lie in [0, 1]")
            raw = self._net.encode_raw(images)
            PatchSumVision._check_finite(raw)
            result = self._net.paint(PatchSumVision._readout(raw))
            PatchSumVision._check_finite(result)
        return result


_DECODER_PARAMETERS = (
    "lift.weight",
    "lift.bias",
    "ups.0.0.weight",
    "ups.0.0.bias",
    "ups.0.1.weight",
    "ups.0.1.bias",
    "ups.1.0.weight",
    "ups.1.0.bias",
    "ups.1.1.weight",
    "ups.1.1.bias",
    "ups.2.weight",
    "ups.2.bias",
)


class DecoderRefinement(_PerceptualRefinement):
    """Learn the painter from fixed raw VSA bundles, with encoder and place codes unchanged."""

    def __init__(self, vision: PatchSumVision) -> None:
        super().__init__(vision, trainable_names=_DECODER_PARAMETERS, component="decoder")

    @classmethod
    def from_vision(cls, vision: PatchSumVision) -> DecoderRefinement:
        return cls(vision)

    def reconstruct(self, raw: torch.Tensor) -> torch.Tensor:
        """Production raw-vector readout with decoder autograd and fixed normalization state.

        Inputs are detached to enforce the fixed-representation boundary even if a caller
        accidentally supplies a vector attached to an encoder's gradient graph. Backward
        each bounded microbatch before advancing rather than retaining every decoder graph.
        """
        PatchSumVision._check_shape(raw, (self.dim,), torch.complex128)
        if not 1 <= len(raw) <= self.max_batch:
            raise ValueError(f"training microbatch must contain 1 to {self.max_batch} vectors")
        if any(module.training for module in self._net.modules()):
            raise RuntimeError("decoder refinement requires evaluation mode for every module")
        with torch.autocast(device_type=self.device.type, enabled=False):
            raw = raw.detach().to(self.device)
            PatchSumVision._check_finite(raw)
            result = self._net.paint(PatchSumVision._readout(raw))
            PatchSumVision._check_finite(result)
        return result
