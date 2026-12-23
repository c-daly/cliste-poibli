"""Experimental shared language signals and native visual semantic attachments.

Text processing learns from a supplied byte alphabet and word/punctuation
boundaries. The common language center consumes ordered vectors, not spelling
or modality IDs. Future audio adapters would have to learn this interface; no
audio equivalence is implied. Semantic outputs are not native decoder inputs.
Original text bytes and original visual percepts remain separate, intact forms.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cliste.core.givens import Givens
from cliste.core.snapshot_io import atomic_save
from cliste.codecs.representation import valid_digest


FORMAT = "cliste-shared-language-v1"
ARCHITECTURE = "byte-cnn64-unit-phase-ordered-bundle256-spatial32x256-v1"
TOKENIZATION = "unicode-word-or-punctuation-utf8-bytes-v1"
POSITION_SEED = 19018


def _dimension(dim: int) -> int:
    if type(dim) is not int or dim < 64:
        raise ValueError("language dimension must be an integer at least 64")
    return dim


def _identity(value: Any) -> tuple[str, str]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(valid_digest(part) for part in value)
    ):
        raise ValueError("language requires two codec identity hashes")
    return value[0], value[1]


def _phase(angles: torch.Tensor) -> torch.Tensor:
    return torch.polar(torch.ones_like(angles), angles)


def _phase_head(inputs: int, dim: int) -> nn.Linear:
    layer = nn.Linear(inputs, dim)
    # Layer-normalized hidden values yield angle SD about two radians rather
    # than initializing every pointer close to the all-ones vector.
    nn.init.normal_(layer.weight, std=2.0 / math.sqrt(inputs))
    nn.init.zeros_(layer.bias)
    return layer


@dataclass
class TextBatch:
    """Supplied unit boundaries plus exact original UTF-8, including whitespace."""

    tokens: torch.Tensor
    byte_lengths: torch.Tensor
    mask: torch.Tensor
    forms: tuple[bytes, ...]

    def to(self, device: torch.device | str) -> TextBatch:
        return TextBatch(
            self.tokens.to(device), self.byte_lengths.to(device), self.mask.to(device), self.forms
        )

    def state(self) -> dict[str, Any]:
        return dict(
            tokens=self.tokens.detach().cpu().clone(),
            byte_lengths=self.byte_lengths.detach().cpu().clone(),
            mask=self.mask.detach().cpu().clone(),
            forms=list(self.forms),
            tokenization=TOKENIZATION,
        )


def tokenize_texts(
    texts: list[str] | tuple[str, ...], *, max_units: int = 128, max_unit_bytes: int = 128
) -> TextBatch:
    """Do not silently truncate, lowercase, strip punctuation, or replace Unicode.

    Whitespace separates supplied units but is preserved in the exact form.
    IDs 1..256 represent bytes 0..255; zero is exclusively padding. Regex unit
    segmentation is scaffolding, not acquired segmentation or a semantic lexicon.
    """
    if (
        not isinstance(texts, (list, tuple))
        or not texts
        or not all(isinstance(x, str) for x in texts)
    ):
        raise ValueError("text batch must be a nonempty list or tuple of strings")
    if (
        type(max_units) is not int
        or type(max_unit_bytes) is not int
        or min(max_units, max_unit_bytes) < 1
    ):
        raise ValueError("text resource limits must be positive integers")
    units = [[part.encode("utf-8") for part in re.findall(r"\w+|[^\w\s]", text)] for text in texts]
    if any(len(row) > max_units for row in units):
        raise ValueError("text exceeds max_units; no truncation was performed")
    if any(len(unit) > max_unit_bytes for row in units for unit in row):
        raise ValueError("text unit exceeds max_unit_bytes; no truncation was performed")
    length = max(1, max(map(len, units)))
    width = max(1, max((len(unit) for row in units for unit in row), default=0))
    tokens = torch.zeros((len(texts), length, width), dtype=torch.int64)
    byte_lengths = torch.zeros((len(texts), length), dtype=torch.int64)
    # Parsing and packing variable-length UTF-8 are input preparation. All
    # learned numerical processing below batches units rather than characters.
    for batch, row in enumerate(units):
        for position, unit in enumerate(row):
            tokens[batch, position, : len(unit)] = torch.tensor(list(unit), dtype=torch.int64) + 1
            byte_lengths[batch, position] = len(unit)
    return TextBatch(
        tokens, byte_lengths, byte_lengths > 0, tuple(x.encode("utf-8") for x in texts)
    )


@dataclass
class CommonLanguageInput:
    """Ordered learned linguistic signals, independent of the producing sense."""

    units: torch.Tensor
    mask: torch.Tensor


class TextProcessor(nn.Module):
    def __init__(self, dim: int = Givens.dim):
        super().__init__()
        self.dim = _dimension(dim)
        self.embedding = nn.Embedding(257, 32, padding_idx=0)
        self.first = nn.Conv1d(32, 64, 3, padding=1)
        self.second = nn.Conv1d(64, 64, 3, padding=1)
        self.hidden = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.LayerNorm(64))
        self.angles = _phase_head(64, self.dim)
        self.activation = nn.GELU()

    def forward(self, tokens, byte_lengths, mask) -> CommonLanguageInput:
        if (
            not isinstance(tokens, torch.Tensor)
            or tokens.dtype != torch.int64
            or tokens.ndim != 3
            or min(tokens.shape) < 1
            or (tokens < 0).any()
            or (tokens > 256).any()
            or not isinstance(byte_lengths, torch.Tensor)
            or byte_lengths.dtype != torch.int64
            or byte_lengths.shape != tokens.shape[:2]
            or byte_lengths.device != tokens.device
            or (byte_lengths < 0).any()
            or (byte_lengths > tokens.shape[-1]).any()
            or not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.shape != tokens.shape[:2]
            or mask.device != tokens.device
            or not torch.equal(mask, byte_lengths > 0)
        ):
            raise ValueError(
                "text processing requires valid padded byte IDs, lengths and a unit mask"
            )
        byte_mask = (
            torch.arange(tokens.shape[-1], device=tokens.device)[None, None]
            < byte_lengths[..., None]
        )
        if (tokens[~byte_mask] != 0).any() or (tokens[byte_mask] == 0).any():
            raise ValueError("byte padding must agree with the supplied lengths")
        batch, count, width = tokens.shape
        flat = tokens.reshape(-1, width)
        active = byte_mask.reshape(-1, width)[:, None]
        value = self.embedding(flat).transpose(1, 2)
        value = self.activation(self.first(value)) * active
        value = self.activation(self.second(value)) * active
        mean = value.sum(-1) / byte_lengths.reshape(-1, 1).clamp_min(1)
        maximum = value.masked_fill(~active, -torch.inf).amax(-1)
        maximum = torch.where(mask.reshape(-1, 1), maximum, torch.zeros_like(maximum))
        angles = self.angles(self.hidden(torch.cat((mean, maximum), dim=-1)))
        units = _phase(angles).reshape(batch, count, self.dim)
        return CommonLanguageInput(units * mask[..., None], mask)


class LanguageCenter(nn.Module):
    position_angles: torch.Tensor

    def __init__(self, dim: int = Givens.dim, *, order_aware: bool = True):
        super().__init__()
        self.dim = _dimension(dim)
        if type(order_aware) is not bool:
            raise ValueError("order_aware must be boolean")
        self.order_aware = order_aware
        generator = torch.Generator().manual_seed(POSITION_SEED)
        self.register_buffer(
            "position_angles", torch.rand(self.dim, generator=generator) * (2 * math.pi) - math.pi
        )
        self.hidden = nn.Sequential(nn.Linear(2 * self.dim, 256), nn.GELU(), nn.LayerNorm(256))
        self.angles = _phase_head(256, self.dim)

    def forward(self, signals: CommonLanguageInput) -> torch.Tensor:
        if not isinstance(signals, CommonLanguageInput):
            raise ValueError("language center consumes CommonLanguageInput vectors")
        units, mask = signals.units, signals.mask
        if (
            not isinstance(units, torch.Tensor)
            or units.dtype != torch.complex64
            or units.ndim != 3
            or min(units.shape[:2]) < 1
            or units.shape[-1] != self.dim
            or not torch.isfinite(units).all()
            or not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.shape != units.shape[:2]
            or mask.device != units.device
        ):
            raise ValueError(
                "language center requires finite complex64[B,L,D] signals and boolean mask"
            )
        content = units * mask[..., None]
        bundle = content.sum(1)
        if self.order_aware:
            # Compact positions ignore padding holes, so adding padding does not
            # move linguistic content to a different role.
            positions = (mask.cumsum(1) - 1).clamp_min(0)
            roles = _phase(positions[..., None] * self.position_angles)
            bundle = bundle + 0.5 * (content * roles).sum(1)
        bundle = bundle / mask.sum(1, keepdim=True).clamp_min(1).sqrt()
        values = torch.cat((bundle.real, bundle.imag), dim=-1)
        semantic = _phase(self.angles(self.hidden(values)))
        return semantic * mask.any(1)[:, None]


class VisualSemanticHead(nn.Module):
    """Spatial native readouts -> semantic attachment, not a sensory replacement.

    The 32 cells are the caller's fixed global 4x4 and overview 4x4 grids.
    Their order is significant and must be fixed by the registered extractor.
    """

    def __init__(self, dim: int = Givens.dim):
        super().__init__()
        self.dim = _dimension(dim)
        self.hidden = nn.Sequential(nn.Linear(32 * 256, 256), nn.GELU(), nn.LayerNorm(256))
        self.angles = _phase_head(256, self.dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(features, torch.Tensor)
            or features.dtype != torch.float32
            or features.ndim != 3
            or features.shape[1:] != (32, 256)
            or not len(features)
            or not torch.isfinite(features).all()
        ):
            raise ValueError(
                "visual semantic head requires finite float32[B,32,256] spatial readouts"
            )
        return _phase(self.angles(self.hidden(features.flatten(1))))


class SharedLanguageModel(nn.Module):
    def __init__(self, dim: int = Givens.dim, *, order_aware: bool = True, codec_identity=None):
        super().__init__()
        self.dim = _dimension(dim)
        self.order_aware = order_aware
        self.codec_identity = None if codec_identity is None else _identity(codec_identity)
        self.text_processor = TextProcessor(dim)
        self.language_center = LanguageCenter(dim, order_aware=order_aware)
        self.visual_head = VisualSemanticHead(dim)
        self.metadata: dict[str, Any] = {}
        self.checkpoint_sha256: str | None = None

    def encode_text(self, tokens, byte_lengths=None, mask=None) -> torch.Tensor:
        if isinstance(tokens, TextBatch):
            if byte_lengths is not None or mask is not None:
                raise ValueError("pass a TextBatch or separate byte tensors, not both")
            tokens, byte_lengths, mask = tokens.tokens, tokens.byte_lengths, tokens.mask
        return self.language_center(self.text_processor(tokens, byte_lengths, mask))

    def encode_image(self, features: torch.Tensor) -> torch.Tensor:
        return self.visual_head(features)

    def save(self, path, *, codec_identity=None, metadata=None) -> str:
        identity = _identity(self.codec_identity if codec_identity is None else codec_identity)
        if self.codec_identity is not None and identity != self.codec_identity:
            raise ValueError("language save codec identity mismatch")
        details = json.loads(
            json.dumps(self.metadata if metadata is None else metadata, allow_nan=False)
        )
        if not isinstance(details, dict):
            raise ValueError("language metadata must be a JSON object")
        state = {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("cannot save nonfinite language weights")
        checksum = atomic_save(
            path,
            dict(
                format=FORMAT,
                architecture=ARCHITECTURE,
                tokenization=TOKENIZATION,
                dim=self.dim,
                order_aware=self.order_aware,
                codec_identity=list(identity),
                position_seed=POSITION_SEED,
                metadata=details,
                state=state,
            ),
        )
        self.codec_identity, self.metadata, self.checkpoint_sha256 = identity, details, checksum
        return checksum

    @classmethod
    def load(
        cls, path, *, codec_identity, expected_sha256=None, device="cpu"
    ) -> SharedLanguageModel:
        identity = _identity(codec_identity)
        with Path(path).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256:
                raise ValueError("language checkpoint checksum mismatch")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        required = {
            "format",
            "architecture",
            "tokenization",
            "dim",
            "order_aware",
            "codec_identity",
            "position_seed",
            "metadata",
            "state",
        }
        if (
            not isinstance(saved, dict)
            or saved.keys() != required
            or saved["format"] != FORMAT
            or saved["architecture"] != ARCHITECTURE
            or saved["tokenization"] != TOKENIZATION
            or saved["position_seed"] != POSITION_SEED
            or _identity(saved["codec_identity"]) != identity
        ):
            raise ValueError("unsupported language checkpoint or codec identity")
        metadata = json.loads(json.dumps(saved["metadata"], allow_nan=False))
        if not isinstance(metadata, dict):
            raise ValueError("language metadata must be a JSON object")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = cls(saved["dim"], order_aware=saved["order_aware"], codec_identity=identity)
        expected, state = model.state_dict(), saved["state"]
        if (
            not isinstance(state, dict)
            or state.keys() != expected.keys()
            or any(
                not isinstance(value, torch.Tensor)
                or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype
                or not torch.isfinite(value).all()
                for name, value in state.items()
            )
        ):
            raise ValueError("invalid language checkpoint weights")
        if not torch.equal(
            state["language_center.position_angles"], expected["language_center.position_angles"]
        ):
            raise ValueError("language position roles differ from their declared fixed codebook")
        model.load_state_dict(state, strict=True)
        model.metadata, model.checkpoint_sha256 = metadata, checksum
        return model.to(device).eval()
