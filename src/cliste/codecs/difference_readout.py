"""Compatible learned difference readout with an explicit correction namespace."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cliste.codecs.vision import place_codes
from cliste.core.tensors import content_digest
from cliste.codecs.visual_operations import exchange, select_pairs, validate_selection
from cliste.core.snapshot_io import atomic_save, digest
from cliste.codecs.representation import valid_digest


_DIGESTS = ("place_codes_sha256", "correction_prefix_sha256", "source_weights_sha256")
_FIELDS = {"codec", "dimension", "correction_count", *_DIGESTS}


def _compatible(meta, codec, limit):
    return (
        isinstance(meta, dict)
        and meta.keys() == _FIELDS
        and meta["codec"] == list(codec.identity)
        and type(meta["dimension"]) is int
        and meta["dimension"] == codec.dim
        and type(meta["correction_count"]) is int
        and 0 < meta["correction_count"] <= limit
        and all(valid_digest(meta[key]) for key in _DIGESTS)
    )


def _matches(meta, codec, bank):
    prefix = bank[: meta["correction_count"]]
    return meta["place_codes_sha256"] == content_digest(place_codes(codec.model)) and meta[
        "correction_prefix_sha256"
    ] == content_digest(prefix)


def compatible_readout(meta, codec, bank):
    """Verify a recorded readout against its permitted prefix of acquired vectors."""
    return _compatible(meta, codec, len(bank)) and _matches(meta, codec, bank)


class Readout(nn.Module):
    """The demonstrated scalar attenuation plus shared low-rank correction."""

    B: torch.Tensor

    def __init__(self, basis: torch.Tensor):
        super().__init__()
        if (
            not isinstance(basis, torch.Tensor)
            or basis.dtype != torch.float32
            or basis.ndim != 2
            or basis.shape[0] < 2
            or basis.shape[0] % 2
            or not 1 <= basis.shape[1] <= basis.shape[0]
            or not torch.isfinite(basis).all()
        ):
            raise ValueError("finite float32 [2D,rank] basis required")
        if not torch.allclose(
            basis.T @ basis,
            torch.eye(basis.shape[1], dtype=basis.dtype, device=basis.device),
            rtol=2e-5,
            atol=2e-5,
        ):
            raise ValueError("readout basis must be orthonormal")
        self.register_buffer("B", basis.detach().clone().contiguous())
        self.alpha = nn.Parameter(torch.ones((), device=basis.device, dtype=torch.float32))
        self.W = nn.Parameter(
            torch.zeros((basis.shape[1], basis.shape[1]), device=basis.device, dtype=torch.float32)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if (
            value.dtype != torch.complex64
            or value.ndim != 2
            or value.shape[1] * 2 != self.B.shape[0]
            or value.device != self.B.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("readout input differs from its vector namespace")
        flat = torch.view_as_real(value).flatten(1)
        with torch.autocast(device_type=value.device.type, enabled=False):
            result = self.alpha * flat + ((flat @ self.B) @ self.W) @ self.B.T
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite learned readout")
        return torch.view_as_complex(result.reshape(*value.shape, 2).contiguous())


def _model(state: dict, device: Any) -> Readout:
    if not isinstance(state, dict) or set(state) != {"B", "alpha", "W"}:
        raise ValueError("readout state must contain B, alpha and W")
    if any(
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float32
        or not torch.isfinite(value).all()
        for value in state.values()
    ):
        raise ValueError("readout weights must be finite float32 tensors")
    model = Readout(state["B"])
    if state["alpha"].shape != () or state["W"].shape != model.W.shape:
        raise ValueError("invalid readout weight shapes")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


class DifferenceReadout:
    """A saved tool; candidate patterns do not redefine its correction mean.

    Metadata pins the original prefix, not every later bank entry. Legacy weight
    import is explicit: callers must supply the codec and acquired bank used by
    the recorded fit. No weights are trained or upgraded here.
    """

    def __init__(self, model: Readout, namespace: dict, mean: torch.Tensor):
        if not isinstance(mean, torch.Tensor) or not torch.isfinite(mean).all():
            raise ValueError("readout correction mean must be a finite tensor")
        self.model = model
        self.namespace = deepcopy(namespace)
        self.correction_mean = mean.detach().cpu().clone()
        self._verified: tuple | None = None

    @classmethod
    def from_legacy(cls, path: str | Path, codec: Any, bank: torch.Tensor) -> DifferenceReadout:
        codec.ready()
        codes = place_codes(codec.model)
        if bank.ndim != 2 or not len(bank) or bank.shape[1] != codec.dim:
            raise ValueError("the original correction bank is required")
        validate_selection(
            bank[:1].to(codec.device),
            torch.tensor([[0, 1]], dtype=torch.int64),
            codes,
            bank.to(codec.device),
        )
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = _model(state, codec.device)
        namespace = dict(
            codec=list(codec.identity),
            dimension=codec.dim,
            place_codes_sha256=content_digest(codes),
            correction_count=len(bank),
            correction_prefix_sha256=content_digest(bank),
            source_weights_sha256=digest(path),
        )
        result = cls(model, namespace, bank.to(torch.complex128).mean(0))
        result.validate(codec, bank)
        return result

    @classmethod
    def load(cls, path: str | Path, codec: Any, bank: torch.Tensor) -> DifferenceReadout:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "kind", "namespace", "correction_mean", "weights"}
            or state["schema"] != 1
            or state["kind"] != "cliste-native-difference-readout"
        ):
            raise ValueError(
                "compatible native readout artifact required; legacy import is explicit"
            )
        result = cls(
            _model(state["weights"], codec.device), state["namespace"], state["correction_mean"]
        )
        result.validate(codec, bank)
        return result

    def save(self, path: str | Path) -> str:
        return atomic_save(
            path,
            dict(
                schema=1,
                kind="cliste-native-difference-readout",
                namespace=deepcopy(self.namespace),
                correction_mean=self.correction_mean.clone(),
                weights={
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                },
            ),
        )

    def validate(self, codec: Any, bank: torch.Tensor) -> None:
        codec.ready()
        meta = self.namespace
        if (
            bank.ndim != 2
            or not _compatible(meta, codec, len(bank))
            or self.model.B.shape[0] != 2 * codec.dim
            or self.model.B.device != codec.device
            or bank.shape[1] != codec.dim
            or bank.dtype != torch.complex64
            or self.correction_mean.shape != (codec.dim,)
            or self.correction_mean.dtype != torch.complex128
        ):
            raise ValueError("readout codec or original correction bank is incompatible")
        signature = (
            id(codec),
            tuple(codec.identity),
            bank.data_ptr(),
            bank._version,
            tuple(bank.shape),
            content_digest(meta),
            self.correction_mean._version,
        )
        if signature == self._verified:
            return
        prefix = bank[: meta["correction_count"]]
        if (
            not _matches(meta, codec, bank)
            # Preserve the stored mean for prediction; allow reduction rounding
            # when an artifact moves between CPU and CUDA.
            or not torch.allclose(
                prefix.to(torch.complex128).mean(0).cpu(),
                self.correction_mean,
                rtol=1e-12,
                atol=1e-13,
            )
        ):
            raise ValueError("readout place codes or original correction prefix changed")
        self._verified = signature

    @torch.no_grad()
    def predict(self, raw, slots, codec, correction_bank) -> torch.Tensor:
        self.validate(codec, correction_bank)
        codes = place_codes(codec.model)
        validate_selection(raw, slots, codes, correction_bank.to(raw.device))
        precise_codes = codes.to(torch.complex128)
        mean = self.correction_mean.to(raw.device)
        residual = raw.to(torch.complex128) - mean * precise_codes.sum(0)
        probes = residual[:, None] * precise_codes[slots.to(raw.device)].conj() + mean
        return self.model((probes[:, 0] - probes[:, 1]).to(torch.complex64))

    @torch.no_grad()
    def propose(self, raw, slots, codec, correction_bank, candidate_bank) -> dict:
        predicted = self.predict(raw, slots, codec, correction_bank)
        codes = place_codes(codec.model)
        selected = select_pairs(predicted, slots, codes, candidate_bank)
        selected["predicted_difference"] = predicted
        selected["exchange"] = exchange(
            raw, candidate_bank[selected["handles"]], codes[slots.to(raw.device)]
        )
        return selected
