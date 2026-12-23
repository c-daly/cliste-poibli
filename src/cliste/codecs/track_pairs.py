"""State and action composition for two independently commanded tracks."""

import math

import torch

from cliste.core.vsa import bind, bundle, cleanup, coordinate_key, qualify, unbind, unqualify
from cliste.core.similarity import unit

STATE_FLOOR = 0.80
ACTION_FLOOR = 0.98
EFFECT_FLOOR = 0.97
_SCORE_ELEMENTS = 2**20


class TrackPairs:
    """A common numerical basis must be shared by writer and reader."""

    def __init__(self, spatial_frequencies, *, seed=61271):
        if spatial_frequencies.ndim != 2 or spatial_frequencies.shape[0] < 2:
            raise ValueError("expected at least two spatial coordinate axes")
        self.spatial = spatial_frequencies[:2]
        dim = self.spatial.shape[1]
        device = self.spatial.device
        generator = torch.Generator().manual_seed(seed)
        phases = torch.rand(5, dim, generator=generator) * math.tau
        self.roles = torch.polar(torch.ones_like(phases), phases).to(device)
        self.permutation = torch.randperm(dim, generator=generator).to(device)
        self.slots = torch.arange(dim, device=device) % 3
        self.speed_basis = (torch.randn(1, dim, generator=generator) * 18).to(device)
        self.motion_basis = torch.randn(2, dim, generator=generator).to(device)
        self.motion_basis *= self.motion_basis.new_tensor([[18], [4]])

    def state(self, motion):
        """Initial signed body speed (m/s) and rotation rate (rad/s)."""
        return coordinate_key(motion, self.motion_basis)

    def action(self, tracks):
        if tracks.ndim < 1 or tracks.shape[-1] != 2:
            raise ValueError("one signed speed for each track is required")
        speed_keys = coordinate_key(tracks.unsqueeze(-1), self.speed_basis)
        return bundle(bind(speed_keys, self.roles[3:]))

    def command(self, tracks: torch.Tensor) -> torch.Tensor:
        """Encode one or more track pairs as unit states for observation and output menus."""
        return unit(self.action(tracks), eps=1e-12)

    def translation(self, xy):
        return coordinate_key(xy, self.spatial)

    def _term(self, slot, vector):
        return qualify(self.roles[slot], vector, self.permutation) * (self.slots == slot)

    def pair(self, state, action):
        """Accept an already composed state and action in this complex VSA space."""
        return bundle(torch.stack((self._term(0, state), self._term(1, action)), dim=-2))

    def with_effect(self, pair, effect):
        return bundle(torch.stack((pair * (self.slots != 2), self._term(2, effect)), dim=-2))

    def transition(self, state, tracks, before, after):
        """Encode measured XY endpoints expressed in the same starting body axes."""
        effect = unbind(self.translation(after), self.translation(before))
        return self.with_effect(self.pair(state, self.action(tracks)), effect), effect

    def _slot_scores(self, records, slot, cues):
        """Use one precise per-pair reduction, independent of matrix chunk dimensions."""
        active = self.slots == slot
        queries = unit(self._term(slot, cues)[:, active].to(torch.complex128), eps=1e-12)
        bank = unit(records[:, active].to(torch.complex128), eps=1e-12)
        scores = torch.empty((len(queries), len(bank)), dtype=torch.float64, device=bank.device)
        pair_limit = max(1, _SCORE_ELEMENTS // max(1, bank.shape[-1]))
        bank_chunk = min(256, pair_limit)
        for start in range(0, len(bank), bank_chunk):
            candidates = bank[start : start + bank_chunk]
            query_chunk = max(1, pair_limit // len(candidates))
            for offset in range(0, len(queries), query_chunk):
                query = queries[offset : offset + query_chunk]
                products = (query[:, None] * candidates[None].conj()).real
                scores[offset : offset + len(query), start : start + len(candidates)] = (
                    products.sum(-1).clamp(-1, 1)
                )
        return scores

    def _slot_matches(self, records, slot, cues, floor):
        return self._slot_scores(records, slot, cues) >= floor

    def matches(
        self,
        records,
        *,
        state=None,
        action=None,
        effect=None,
        state_floor=STATE_FLOOR,
        effect_floor=EFFECT_FLOOR,
    ):
        """Return all qualifying occurrence indices, retaining multiple compatible actions."""
        if state is None and effect is None and action is None:
            raise ValueError("at least one cue is required")
        accepted = torch.ones(len(records), dtype=torch.bool, device=records.device)
        for slot, cue, floor in (
            (0, state, state_floor),
            (1, action, ACTION_FLOOR),
            (2, effect, effect_floor),
        ):
            if cue is not None:
                if cue.ndim != 1:
                    raise ValueError("expected one cue vector")
                if not math.isfinite(floor) or not 0 < floor <= 1:
                    raise ValueError("similarity floor must be positive and at most one")
                accepted &= self._slot_matches(records, slot, cue[None, :], floor)[0]
        return accepted.nonzero().flatten()

    def evidence(self, records, *, state, action, effect):
        """Reassess a candidate against all relevant attempts with an observed outcome.

        Use one vector per occurrence. Adding an occurrence can strengthen or
        weaken the same association. An unobserved consequence supplies no vote.
        """
        attempts = self.matches(records, state=state, action=action)
        observed = records[attempts]
        attempts = attempts[observed[:, self.slots == 2].abs().any(dim=-1)]
        successes = attempts[self.matches(records[attempts], effect=effect)]
        return attempts, successes

    def evidence_masks(self, records, *, states, actions, effects):
        """Occurrence membership for a bounded batch of aligned revision questions."""
        if states.ndim != 2 or actions.shape != states.shape or effects.shape != states.shape:
            raise ValueError("expected one state, action and effect vector per question")
        attempts = self._slot_matches(records, 0, states, STATE_FLOOR)
        attempts &= self._slot_matches(records, 1, actions, ACTION_FLOOR)
        attempts &= records[:, self.slots == 2].abs().any(dim=-1)
        return attempts, attempts & self._slot_matches(records, 2, effects, EFFECT_FLOOR)

    def read_tracks(self, records, levels):
        """Read each channel from the action constituent against offered setpoints."""
        content = unqualify(records * (self.slots == 1), self.roles[1], self.permutation)
        # Unqualification moves the active coordinates back to their original positions.
        used = (self.slots == 1)[self.permutation.argsort()]
        probes = unbind(content.unsqueeze(-2), self.roles[3:])
        bank = coordinate_key(levels[:, None], self.speed_basis) * used
        return cleanup(probes, bank, threshold=0.45, margin=0.08)

    def recall_tracks(self, records, *, state, effect, levels):
        """Decode an offered track pair from an occurrence matching sensed motion and goal."""
        indices = self.matches(records, state=state, effect=effect)
        if not len(indices):
            return None
        candidates = records[indices]
        read = self.read_tracks(candidates, levels)
        valid = read.accepted.all(-1)
        if not valid.any():
            return None
        scores = self._slot_scores(candidates, 2, effect[None])[0]
        best = int(scores.masked_fill(~valid, -math.inf).argmax())
        return dict(
            occurrence=int(indices[best]),
            matches=int(valid.sum()),
            tracks=levels[read.indices[best]].tolist(),
            effect_similarity=float(scores[best]),
        )
