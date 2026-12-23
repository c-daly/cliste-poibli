"""Experimental single-line reading from the retained general visual VSA.

The specialist never accepts pixels, labels, character boxes or target lengths.
Character supervision and the printable alphabet are supplied scaffolding; this
module does not infer linguistic meaning. The original percept retains appearance.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from cliste.codecs.features import DensePercept, FeatureCodec
from cliste.core.givens import Givens
from cliste.codecs.visual_operations import validate_percept
from cliste.core.snapshot_io import atomic_save
from cliste.codecs.representation import region_origins, valid_digest

from cliste.codecs.text import (
    ALPHABET as ALPHABET,
    CODEBOOK_SEED as CODEBOOK_SEED,
    MAX_CHARACTERS as MAX_CHARACTERS,
    _alphabet as _alphabet,
    SequenceCodebook as SequenceCodebook,
)

FORMAT = "cliste-visual-line-reader-v1"
ARCHITECTURE = "cell-layernorm-conv64-collapse128-bidirectional128-two-steps-v1"
SCOPE = "Single horizontal line, 64 pixels high and 64–1024 pixels wide; printable ASCII."


def _identity(value: Any) -> tuple[str, str]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(map(valid_digest, value)):
        raise ValueError("reader requires two valid codec identity hashes")
    return value[0], value[1]


@torch.no_grad()
def read_features(codec: FeatureCodec, percept: DensePercept) -> torch.Tensor:
    """Read saved regional sums and average their overlapping eight-pixel grids.

    Returns float32[256,8,ceil(width/8)] on the codec device. Only retained vectors
    enter the fixed decoder lift; pre-bundle encoder constituents are unavailable.
    """
    codec.ready()
    height, width = validate_percept(percept)
    if (percept.state_sha256, percept.checkpoint_sha256) != codec.identity:
        raise ValueError("reader percept codec identity mismatch")
    if percept.raw.shape[1] != codec.dim:
        raise ValueError("reader percept dimension mismatch")
    if height != 64 or not 64 <= width <= 1024:
        raise ValueError("experimental reader requires height 64 and width 64–1024 pixels")
    columns = (width + 7) // 8
    origins = region_origins(height, width)
    result = torch.zeros((256, 8, columns), device=codec.device, dtype=torch.float32)
    counts = torch.zeros(columns, device=codec.device, dtype=torch.float32)
    offsets = torch.arange(8, device=codec.device)
    # The immutable codec explicitly bounds its neural microbatch to at most four.
    for start in range(0, len(origins), codec.model.max_batch):
        raw = percept.raw[start : start + codec.model.max_batch].to(codec.device)
        with torch.autocast(device_type=codec.device.type, enabled=False):
            hidden = codec.model._net.hidden(raw, codec.model.scale)
        indices = origins[start : start + len(raw), 1].to(codec.device)[:, None] // 8 + offsets
        indices = indices.flatten()
        valid = indices < columns
        values = hidden.permute(1, 2, 0, 3).reshape(256, 8, -1)
        result.index_add_(2, indices[valid], values[:, :, valid])
        counts.index_add_(0, indices[valid], torch.ones_like(indices[valid], dtype=torch.float32))
    return result / counts[None, None]


class LineReader(nn.Module):
    """A CTC specialist over fixed VSA readouts; output blank has index zero."""

    def __init__(self, alphabet: str = ALPHABET, *, codec_identity=None, dim: int = Givens.dim):
        super().__init__()
        self.alphabet = _alphabet(alphabet)
        if type(dim) is not int or dim < 64:
            raise ValueError("reader dimension must be an integer at least 64")
        self.dim = dim
        self.codec_identity = None if codec_identity is None else _identity(codec_identity)
        self.metadata: dict[str, Any] = {}
        self.checkpoint_sha256: str | None = None
        self.normalization = nn.LayerNorm(256)
        self.spatial = nn.Conv2d(256, 64, 3, padding=1)
        self.collapse = nn.Conv2d(64, 128, (8, 1))
        self.temporal = nn.Conv1d(128, 128, 3, padding=1)
        self.sequence = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.output = nn.Linear(256, 2 * (len(alphabet) + 1))
        self.activation = nn.GELU()
        self._codebook: SequenceCodebook | None = None

    @staticmethod
    def _widths(widths, batch: int, maximum: int, device: torch.device) -> torch.Tensor:
        if widths is None:
            return torch.full((batch,), maximum, device=device, dtype=torch.int64)
        if not isinstance(widths, torch.Tensor):
            widths = torch.as_tensor(widths)
        if (
            widths.dtype != torch.int64
            or widths.shape != (batch,)
            or (widths < 1).any()
            or (widths > maximum).any()
        ):
            raise ValueError("widths must be integer feature-column counts within the padded input")
        return widths.to(device)

    def forward(self, features: torch.Tensor, widths=None) -> torch.Tensor:
        if (
            features.dtype != torch.float32
            or features.ndim != 4
            or features.shape[1:3] != (256, 8)
            or min(features.shape[0], features.shape[3]) < 1
        ):
            raise ValueError("reader requires float32[B,256,8,W] features")
        lengths = self._widths(widths, len(features), features.shape[-1], features.device)
        mask = torch.arange(features.shape[-1], device=features.device)[None] < lengths[:, None]
        value = self.normalization(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        value = value * mask[:, None, None]
        value = self.activation(self.spatial(value)) * mask[:, None, None]
        value = self.activation(self.collapse(value)).squeeze(2) * mask[:, None]
        value = self.activation(self.temporal(value)) * mask[:, None]
        value = value.transpose(1, 2)
        if widths is None:
            value, _ = self.sequence(value)
        else:
            packed = pack_padded_sequence(
                value, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed, _ = self.sequence(packed)
            value, _ = pad_packed_sequence(
                packed, batch_first=True, total_length=features.shape[-1]
            )
        return self.output(value).reshape(
            len(features), 2 * features.shape[-1], len(self.alphabet) + 1
        )

    @torch.no_grad()
    def greedy(self, logits: torch.Tensor, widths=None) -> list[str]:
        if (
            logits.ndim != 3
            or logits.shape[-1] != len(self.alphabet) + 1
            or logits.shape[1] % 2
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("reader logits require finite [B,2W,alphabet+blank] scores")
        lengths = 2 * self._widths(widths, len(logits), logits.shape[1] // 2, logits.device)
        frames = logits.argmax(-1).cpu().tolist()
        result = []
        for row, length in zip(frames, lengths.tolist()):
            previous, characters = 0, []
            for identifier in row[:length]:
                if identifier and identifier != previous:
                    characters.append(self.alphabet[identifier - 1])
                previous = identifier
            result.append("".join(characters))
        return result

    @property
    def codebook(self) -> SequenceCodebook:
        if self._codebook is None:
            self._codebook = SequenceCodebook(self.alphabet, self.dim)
        return self._codebook.to(next(self.parameters()).device)

    def save(self, path, *, codec_identity=None, metadata=None) -> str:
        identity = _identity(self.codec_identity if codec_identity is None else codec_identity)
        if self.codec_identity is not None and self.codec_identity != identity:
            raise ValueError("reader codec identity differs from requested save identity")
        details = json.loads(
            json.dumps(self.metadata if metadata is None else metadata, allow_nan=False)
        )
        if not isinstance(details, dict):
            raise ValueError("reader metadata must be a JSON object")
        state = {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("cannot save nonfinite reader weights")
        checksum = atomic_save(
            path,
            dict(
                format=FORMAT,
                architecture=ARCHITECTURE,
                alphabet=self.alphabet,
                dim=self.dim,
                codec_identity=list(identity),
                codebook_seed=CODEBOOK_SEED,
                metadata=details,
                state=state,
            ),
        )
        self.codec_identity, self.metadata, self.checkpoint_sha256 = identity, details, checksum
        return checksum

    @classmethod
    def load(cls, path, *, codec_identity, expected_sha256=None, device="cpu") -> LineReader:
        identity = _identity(codec_identity)
        with Path(path).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256:
                raise ValueError("reader checkpoint checksum mismatch")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        required = {
            "format",
            "architecture",
            "alphabet",
            "dim",
            "codec_identity",
            "codebook_seed",
            "metadata",
            "state",
        }
        if (
            not isinstance(saved, dict)
            or saved.keys() != required
            or saved.get("format") != FORMAT
            or saved.get("architecture") != ARCHITECTURE
            or saved.get("codebook_seed") != CODEBOOK_SEED
        ):
            raise ValueError("unsupported reader checkpoint format or architecture")
        if _identity(saved["codec_identity"]) != identity:
            raise ValueError("reader checkpoint codec identity mismatch")
        metadata = json.loads(json.dumps(saved["metadata"], allow_nan=False))
        if not isinstance(metadata, dict):
            raise ValueError("reader metadata must be a JSON object")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            reader = cls(saved["alphabet"], codec_identity=identity, dim=saved["dim"])
        state = saved["state"]
        expected = reader.state_dict()
        if (
            not isinstance(state, dict)
            or state.keys() != expected.keys()
            or any(
                not isinstance(value, torch.Tensor)
                or value.shape != expected[name].shape
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
                for name, value in state.items()
            )
        ):
            raise ValueError("invalid reader checkpoint weights")
        reader.load_state_dict(state, strict=True)
        reader.metadata, reader.checkpoint_sha256 = metadata, checksum
        return reader.to(device).eval()


@dataclass
class ReadingResult:
    """Usable sequence VSA, original visual appearance and observer diagnostics.

    The source reference is borrowed and unchanged; the sequence tensor is owned
    by this result. Reading does not admit either representation into memory.
    """

    sequence: torch.Tensor
    source: DensePercept
    diagnostics: dict[str, Any]


@torch.no_grad()
def read_vector(codec: FeatureCodec, percept: DensePercept, reader: LineReader) -> ReadingResult:
    if reader.codec_identity != codec.identity or reader.dim != codec.dim:
        raise ValueError("reader and visual codec identity or dimension differ")
    features = read_features(codec, percept)
    reader_device = next(reader.parameters()).device
    logits = reader(features[None].to(reader_device))
    predicted = reader.greedy(logits)[0]
    bundle = reader.codebook.encode(predicted)
    recovered = reader.codebook.decode(bundle)
    diagnostics = dict(
        text=recovered["text"],
        classifier_text=predicted,
        sequence_matches=recovered["terminated"] and recovered["text"] == predicted,
        ended=recovered["terminated"],
        confidence=logits.softmax(-1).amax(-1).mean().item(),
        confidence_note="Mean frame confidence, including CTC blanks; not calibrated character confidence.",
        character_count=len(recovered["text"]),
        sequence_bytes=bundle.numel() * bundle.element_size(),
        reader_sha256=reader.checkpoint_sha256,
        scope=SCOPE,
        qualified=bool(reader.metadata.get("qualified", False)),
    )
    return ReadingResult(sequence=bundle, source=percept, diagnostics=diagnostics)


def read_percept(codec: FeatureCodec, percept: DensePercept, reader: LineReader) -> dict[str, Any]:
    """Observer JSON for the same primitive; downstream consumers use read_vector."""
    return read_vector(codec, percept, reader).diagnostics
