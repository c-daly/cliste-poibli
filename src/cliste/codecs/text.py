"""Ordered digital text and its supplied positional codebook."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import torch

from cliste.core.givens import Givens, turn
from cliste.core.similarity import cosine

ALPHABET = "".join(chr(value) for value in range(32, 127))
CODEBOOK_SEED = 17017
MAX_CHARACTERS = 255


def _alphabet(value: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 255 or len(set(value)) != len(value):
        raise ValueError("alphabet must contain 1–255 distinct characters")
    return value


class SequenceCodebook:
    """Supplied character pointers and composable position roles, including EOS.

    CTC blank is not a character. Every string, including empty, carries an end
    pointer. Cleanup discovers that end without receiving an answer length.
    """

    def __init__(self, alphabet: str = ALPHABET, dim: int = Givens.dim, seed: int = CODEBOOK_SEED):
        self.alphabet = _alphabet(alphabet)
        if type(dim) is not int or dim < 64 or type(seed) is not int:
            raise ValueError("codebook requires dimension at least 64 and an integer seed")
        self.dim, self.seed = dim, seed
        generator = torch.Generator().manual_seed(seed)
        angles = (
            torch.rand((len(alphabet) + 1, dim), generator=generator, dtype=torch.float32)
            * (2 * math.pi)
            - math.pi
        )
        self.prototypes = torch.polar(torch.ones_like(angles), angles)
        self.position_angles = (
            torch.rand(dim, generator=generator, dtype=torch.float32) * (2 * math.pi) - math.pi
        )
        self.end_id = len(alphabet)
        self._indices = {character: index for index, character in enumerate(alphabet)}

    def to(self, device: torch.device | str) -> SequenceCodebook:
        self.prototypes = self.prototypes.to(device)
        self.position_angles = self.position_angles.to(device)
        return self

    def positions(self, indices: torch.Tensor) -> torch.Tensor:
        return turn(self.position_angles, indices)

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        if not isinstance(text, str) or len(text) > MAX_CHARACTERS:
            raise ValueError(f"sequence must contain at most {MAX_CHARACTERS} characters")
        if any(character not in self._indices for character in text):
            raise ValueError("sequence contains a character outside the supplied alphabet")
        ids = torch.tensor(
            [self._indices[character] for character in text] + [self.end_id],
            device=self.prototypes.device,
            dtype=torch.int64,
        )
        return (self.prototypes[ids] * self.positions(torch.arange(len(ids)))).sum(0)

    @torch.no_grad()
    def decode(self, bundle: torch.Tensor) -> dict[str, Any]:
        if (
            not isinstance(bundle, torch.Tensor)
            or bundle.shape != (self.dim,)
            or bundle.dtype != torch.complex64
            or not torch.isfinite(bundle).all()
        ):
            raise ValueError(
                "sequence bundle must be a finite complex64 vector of its declared dimension"
            )
        bundle = bundle.to(self.prototypes.device)
        characters: list[str] = []
        confidence: list[float] = []
        # Sequential stopping is necessary because the recovered EOS sets length.
        # Each bounded block evaluates all character alternatives in one matrix multiply.
        for start in range(0, MAX_CHARACTERS + 1, 16):
            indices = torch.arange(start, min(start + 16, MAX_CHARACTERS + 1))
            probes = bundle[None] * self.positions(indices).conj()
            scores = (probes @ self.prototypes.conj().T).real / self.dim
            values, ids = scores.max(dim=1)
            for identifier, score in zip(ids.tolist(), values.tolist()):
                if identifier == self.end_id:
                    return dict(
                        text="".join(characters),
                        terminated=True,
                        scores=confidence,
                        end_score=score,
                    )
                if len(characters) == MAX_CHARACTERS:
                    break
                characters.append(self.alphabet[identifier])
                confidence.append(score)
        return dict(text="".join(characters), terminated=False, scores=confidence, end_score=None)


@lru_cache(maxsize=2)
def _digital_alphabet(dim: int) -> SequenceCodebook:
    # A Latin-1 character indexes just one octet. UTF-8 never emits C0, C1 or F5..FF.
    alphabet = "".join(chr(i) for i in range(245) if i not in (192, 193))
    return SequenceCodebook(alphabet, dim=dim, seed=19018)


def utf8_vectors(text: str | bytes, *, dim: int = Givens.dim) -> torch.Tensor:
    """Encode ordered characters, including every space and mark, without word boundaries.

    Each row uses the existing positional VSA and its end pointer. Split at a
    complete Unicode scalar when a row fills. No separate lengths or text are retained.
    """
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="strict")
    if not isinstance(text, str):
        raise ValueError("expected Unicode or UTF-8")
    codec = _digital_alphabet(dim)
    # Keep the same density as 255 octets and EOS at the native width.
    # Four octets fit a single Unicode scalar at a chunk boundary.
    limit = min(MAX_CHARACTERS, max(4, dim // 64 - 1))
    rows = []
    chunk = bytearray()
    for character in text:
        encoded = character.encode("utf-8", errors="strict")
        if len(chunk) + len(encoded) > limit:
            rows.append(codec.encode(chunk.decode("latin1")))
            chunk.clear()
        chunk.extend(encoded)
    rows.append(codec.encode(chunk.decode("latin1")))
    return torch.stack(rows)


def read_utf8(vectors: torch.Tensor) -> str:
    """Decode the vectors alone. Reject incomplete, ambiguous or malformed readings."""
    if not isinstance(vectors, torch.Tensor) or vectors.ndim != 2 or not len(vectors):
        raise ValueError("expected ordered character bundles")
    codec = _digital_alphabet(vectors.shape[1])
    chunks = []
    for row in vectors:
        result = codec.decode(row)
        if not result["terminated"]:
            raise ValueError("missing end of digital text")
        word = result["text"]
        decoded = word.encode("latin1").decode("utf-8", errors="strict")
        # The best symbol at every position is only a guess on a blend.
        restored = codec.encode(word)
        if float(cosine(row.cpu()[None], restored[None])[0, 0]) < 0.99999:
            raise ValueError("uncertain digital text")
        chunks.append(decoded)
    return "".join(chunks)
