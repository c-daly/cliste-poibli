"""Cliste's text sense and units, in vectors only.

Cliste perceives letters a-z; everything else in a description is dropped before encoding.
A unit is its composite vector: the unnormalised sum of its letters' atoms, letter k bound to
the position base turned k times. There is no stored spelling: it is read back by unbinding
each position and cleaning up to the nearest letter, stopping at the first position whose best
letter similarity is below letter_floor. Identity is similarity: a vector is a known unit when
its cosine with that unit is at least `identity`.

Cliste's units start as the 26 letters; each join's result is the unit whose vector it composes (a
join that composes an existing unit's vector adds no new unit); join results are resolved by
cleanup at load. Joins are recorded as their (left, right) component vectors. At load each
join's components are resolved to units by cleanup, giving its rank by resolved identity; read-back lengths and
these ranks are derived from the vectors and never stored. Reading applies joins by rank, the
way byte-pair encoding is applied.

A stored description is one vector: unit k (at norm sqrt(D)) bound to the place base turned k
times, summed. It is read back by unbinding each place and cleaning up to the nearest unit,
stopping when the best similarity falls below half the first place's.
"""

from __future__ import annotations

import math

import torch

from cliste.core.givens import Atoms, Givens, turn
from cliste.core.host import to_host
from cliste.core.rows import Rows

MAX_LEN = 64
MAX_PLACES = 256
_CHUNK = 64
_PLACES = 16  # places of many descriptions read back at once
_PROBES = 2048  # probes compared with every unit in one product
_ELEMENTS = 2**23  # complex elements gathered at once when describing


def letters_of(text: str) -> str:
    return "".join(ch for ch in text.lower() if "a" <= ch <= "z")


def text_of(text: str) -> str:
    """Text as Cliste reads it when a space ends a unit: lowercase a-z words, single spaces."""
    words = "".join(ch if "a" <= ch <= "z" else " " for ch in text.lower()).split()
    return " ".join(words)


def spell(ids: list[int]) -> str:
    return "".join(chr(97 + i) for i in ids)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


class Units:
    def __init__(self, givens: Givens, atoms: Atoms, device: torch.device | str = "cpu") -> None:
        self.givens = givens
        self.atoms = atoms
        self.device = torch.device(device)
        d = givens.dim
        start = (
            atoms.letters
            if not givens.word_space
            else torch.cat([atoms.letters, atoms.space[None]])
        )
        self._vectors = Rows(d, self.device, start)
        self._left = Rows(d, self.device)
        self._right = Rows(d, self.device)
        self._derive()

    # ---- views
    @property
    def space(self) -> int | None:
        """The space's unit (iteration 4): a perceived mark that ends a unit, never joined."""
        return 26 if self.givens.word_space else None

    @property
    def size(self) -> int:
        return len(self._vectors)

    @property
    def joins(self) -> int:
        return len(self._left)

    @property
    def vectors(self) -> torch.Tensor:
        return self._vectors.rows

    @property
    def left(self) -> torch.Tensor:
        return self._left.rows

    @property
    def right(self) -> torch.Tensor:
        return self._right.rows

    @property
    def normed(self) -> torch.Tensor:
        return self._normed.rows

    # ---- spelling, in vectors
    def compose(self, ids: list[int]) -> torch.Tensor:
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)
        places = turn(self.atoms.position, torch.arange(len(ids)))
        return (self.atoms.letters[idx] * places).sum(0)

    def shift(self, u: torch.Tensor, k: int) -> torch.Tensor:
        return u * turn(self.atoms.position, k)

    def _read_back(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read-back on the device: each vector letters (n, MAX_LEN) and its length (n,)."""
        d = self.givens.dim
        unturn = turn(self.atoms.position, -torch.arange(MAX_LEN, device=self.device))
        whiches, lengths = [], []
        for s in range(0, len(vectors), _CHUNK):
            probes = vectors[s : s + _CHUNK, None, :] * unturn[None]
            sims = (probes @ self.atoms.letters.conj().T).real / d  # (c, MAX_LEN, 26)
            best, which = sims.max(2)
            ok = best >= self.givens.letter_floor
            length = torch.where(
                ok.all(1),
                torch.full((len(ok),), MAX_LEN, dtype=torch.long, device=self.device),
                (~ok).to(torch.int8).argmax(1),
            )
            whiches.append(which)
            lengths.append(length)
        if not whiches:
            empty = torch.zeros(0, dtype=torch.long, device=self.device)
            return empty.reshape(0, MAX_LEN), empty
        return torch.cat(whiches), torch.cat(lengths)

    def read_back(self, vectors: torch.Tensor) -> list[list[int]]:
        if min(len(vectors), _CHUNK) * MAX_LEN * self.givens.dim > 2**26:
            return self._wide_spellings(vectors)
        which, length = self._read_back(vectors)
        return [row[:n] for row, n in zip(which.tolist(), length.tolist())]

    def _wide_spellings(self, vectors: torch.Tensor) -> list[list[int]]:
        """Read only live positions when a rectangular probe would exceed 512 MiB.

        Full native percepts can be hundreds of thousands of coordinates wide.
        At birth the first miss usually occurs at the second position.
        """
        rows: list[list[int]] = [[] for _ in range(len(vectors))]
        batch = max(1, _ELEMENTS // self.givens.dim)
        active = torch.arange(len(vectors), device=self.device)
        for k in range(MAX_LEN):
            if not len(active):
                break
            unturn = turn(self.atoms.position, -k)
            choices = []
            for indices in active.split(batch):
                probes = vectors.index_select(0, indices) * unturn
                sims = (probes @ self.atoms.letters.conj().T).real / self.givens.dim
                best, which = sims.max(1)
                choices.append(which.masked_fill(best < self.givens.letter_floor, -1))
            accepted = torch.cat(choices)
            for index, letter in zip(active.tolist(), accepted.tolist(), strict=True):
                if letter >= 0:
                    rows[index].append(letter)
            active = active[accepted >= 0]
        return rows

    def spellings(self, indices: list[int]) -> list[str]:
        if not indices:
            return []
        idx = torch.tensor(indices, dtype=torch.long, device=self.device)
        return [spell(r) for r in self.read_back(self.vectors[idx])]

    # ---- identity
    def resolve(self, vectors: torch.Tensor) -> torch.Tensor:
        """Each vector's unit by cleanup (nearest by cosine), or -1 below `identity`."""
        out = []
        for s in range(0, len(vectors), _CHUNK):
            cos = (_unit(vectors[s : s + _CHUNK]) @ self.normed.conj().T).real
            best, which = cos.max(1)
            out.append(torch.where(best >= self.givens.identity, which, torch.full_like(which, -1)))
        if not out:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        return torch.cat(out)

    # ---- derived from the vectors, never stored
    def _derive(self) -> None:
        self.lengths = [len(r) for r in self.read_back(self.vectors)]
        self._normed = Rows(self.givens.dim, self.device, _unit(self.vectors))
        self.left_id = self.resolve(self.left).tolist() if self.joins else []
        self.right_id = self.resolve(self.right).tolist() if self.joins else []
        self.rank: dict[tuple[int, int], int] = {}
        for j, pair in enumerate(zip(self.left_id, self.right_id)):
            if pair[0] >= 0 and pair[1] >= 0:
                self.rank.setdefault(pair, j)
        self.result_id: list[int] = []
        if self.joins:
            left_len = torch.tensor(
                [len(r) for r in self.read_back(self.left)], dtype=torch.long, device=self.device
            )
            composed = self.left + self.right * turn(self.atoms.position, left_len)
            self.result_id = self.resolve(composed).tolist()

    def add_join(self, a: int, b: int) -> int:
        """Join units a and b: the result composes a + shift(b, len(a)). Returns its unit.

        The join is always recorded. If the composed vector is an existing unit, that unit is
        returned and no unit is added; otherwise a new unit is.
        """
        left, right = self.vectors[a].clone(), self.vectors[b].clone()
        v = left + self.shift(right, self.lengths[a])
        # its identity and its read-back length, handed to the host together
        existing, length = torch.cat([self.resolve(v[None]), self._read_back(v[None])[1]]).tolist()
        self._left.extend(left[None])
        self._right.extend(right[None])
        self.left_id.append(a)
        self.right_id.append(b)
        self.rank.setdefault((a, b), self.joins - 1)
        if existing >= 0:
            self.result_id.append(existing)
            return existing
        self._vectors.extend(v[None])
        self._normed.extend(_unit(v)[None])
        self.lengths.append(length)
        self.result_id.append(self.size - 1)
        return self.size - 1

    # ---- reading
    def read(self, letters: str) -> list[int]:
        """Letters into Cliste's units: apply joins by rank, the way byte-pair encoding is applied."""
        if any(not "a" <= c <= "z" for c in letters):
            raise ValueError("read takes letters a-z only; pass text through letters_of first")
        seq = [ord(c) - 97 for c in letters]
        while len(seq) > 1:
            best = min((self.rank[p] for p in zip(seq, seq[1:]) if p in self.rank), default=None)
            if best is None:
                break
            a, b, new = self.left_id[best], self.right_id[best], self.result_id[best]
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return seq

    # ---- text parts and stored descriptions
    def read_text(self, text: str) -> list[int]:
        """Text into Cliste's units: word by word with the space unit between words when a space
        ends a unit; otherwise its letters alone, as before."""
        if self.space is None:
            return self.read(letters_of(text)) if letters_of(text) else []
        out: list[int] = []
        for k, word in enumerate(text_of(text).split()):
            if k:
                out.append(self.space)
            out.extend(self.read(word))
        return out

    def bound(self) -> torch.Tensor:
        """Every unit as it appears in a text part: norm sqrt(D), bound to the text atom."""
        return self.normed * math.sqrt(self.givens.dim) * self.atoms.text[None]

    def bundle(self, ids: list[int]) -> torch.Tensor:
        """The text part of a moment: the units read, summed and bound to the text atom."""
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self.normed[idx].sum(0) * math.sqrt(self.givens.dim) * self.atoms.text

    def describe(self, ids: list[int]) -> torch.Tensor:
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)
        places = turn(self.atoms.place, torch.arange(len(ids)))
        return (self.normed[idx] * places).sum(0) * math.sqrt(self.givens.dim)

    def describe_many(self, seqs: list[list[int]]) -> torch.Tensor:
        """describe() for many sequences at once, (len(seqs), D): one padded index matrix,
        gathered, bound to the places and summed. An empty sequence is the zero vector."""
        d = self.givens.dim
        out = torch.zeros(len(seqs), d, dtype=torch.complex64, device=self.device)
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        if not seqs or int(lengths.max()) == 0:
            return out
        longest = int(lengths.max())
        # padding points at a zero row, so a padded place adds exactly nothing
        idx = torch.full((len(seqs), longest), self.size, dtype=torch.long)
        idx[torch.arange(longest)[None] < lengths[:, None]] = torch.tensor(
            [u for s in seqs for u in s], dtype=torch.long
        )
        order = torch.argsort(lengths, descending=True)
        idx, lengths = idx[order].to(self.device), lengths[order]
        order = order.to(self.device)
        table = torch.cat(
            [self.normed, torch.zeros(1, d, dtype=self.normed.dtype, device=self.device)]
        )
        places = turn(self.atoms.place, torch.arange(longest, device=self.device))
        s = 0
        while s < len(seqs):
            width = max(int(lengths[s]), 1)
            rows = max(1, _ELEMENTS // (width * d))
            chunk = idx[s : s + rows, :width]
            out[order[s : s + rows]] = (table[chunk] * places[:width]).sum(1) * math.sqrt(d)
            s += rows
        return out

    def read_descriptions(self, descriptions: torch.Tensor) -> list[list[int]]:
        """Each description read back into units: every place is unbound and cleaned up to its
        nearest unit, and a description stops at its first place whose best similarity is below
        half its first place (that place not kept). Many descriptions and a run of places at
        once; one hand-over to the host per run of places."""
        n, d = len(descriptions), self.givens.dim
        if n == 0:
            return []
        units_t = self.normed.conj().T
        which_all = torch.zeros(n, MAX_PLACES, dtype=torch.long, device=self.device)
        stop = torch.full((n,), MAX_PLACES, dtype=torch.long, device=self.device)
        first = torch.zeros(n, device=self.device)
        alive = torch.arange(n, device=self.device)
        for k0 in range(0, MAX_PLACES, _PLACES):
            if len(alive) == 0:
                break
            ks = torch.arange(k0, min(k0 + _PLACES, MAX_PLACES), device=self.device)
            unturn = turn(self.atoms.place, -ks)  # (p, D)
            p = len(ks)
            best = torch.empty(len(alive), p, device=self.device)
            which = torch.empty(len(alive), p, dtype=torch.long, device=self.device)
            step = max(1, _PROBES // p)
            for s in range(0, len(alive), step):
                probe = _unit(descriptions[alive[s : s + step]][:, None, :] * unturn[None])
                b, w = (probe.reshape(-1, d) @ units_t).real.max(1)
                best[s : s + step], which[s : s + step] = b.view(-1, p), w.view(-1, p)
            if k0 == 0:
                first[alive] = best[:, 0]
            fail = best < 0.5 * first[alive][:, None]
            which_all[alive[:, None], ks[None]] = which
            ends = fail.any(1)
            stop[alive] = torch.where(ends, k0 + fail.to(torch.int8).argmax(1), stop[alive])
            alive = alive[~ends]  # the one hand-over of this run of places
        lengths = stop.tolist()
        rows = which_all[:, : max(lengths)].tolist()
        return [row[:m] for row, m in zip(rows, lengths)]

    # ---- persistence: the vectors only
    def state(self) -> dict[str, torch.Tensor]:
        return {
            "vectors": to_host(self.vectors),
            "left": to_host(self.left),
            "right": to_host(self.right),
        }

    @classmethod
    def from_state(
        cls,
        givens: Givens,
        atoms: Atoms,
        state: dict[str, torch.Tensor],
        device: torch.device | str = "cpu",
    ) -> Units:
        units = cls.__new__(cls)
        units.givens, units.atoms, units.device = givens, atoms, torch.device(device)
        units._vectors = Rows(givens.dim, units.device, state["vectors"])
        units._left = Rows(givens.dim, units.device, state["left"])
        units._right = Rows(givens.dim, units.device, state["right"])
        units._derive()
        return units
