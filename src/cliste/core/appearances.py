"""Cliste's appearances: one bank per sensor (anatomy, not a label).

A patch's code is compared only with its own sensor's appearances. It joins the most similar
when the similarity is at least join_threshold; otherwise it becomes a new appearance. An
appearance is the bundle of the codes it absorbed plus one presence atom per absorption, so
its evidence is read from the vector itself; the presence component is projected out before
any comparison. In sleep, appearances of one sensor that have drifted together (similarity at
least join_threshold) are merged by adding their bundles.
Each item's own presence component is removed before the presence atom is added, so the
evidence readout counts items exactly.
"""

from __future__ import annotations

import math

import torch

from cliste.core.givens import Atoms, Givens, amount_of, project_out
from cliste.core.host import to_host

_CHUNK = 32  # sensors handled at once


class Appearances:
    def __init__(self, givens: Givens, atoms: Atoms, device: torch.device | str = "cpu") -> None:
        self.givens = givens
        self.device = torch.device(device)
        self.presence = atoms.presence.to(self.device)
        self.cap = 16
        self.sums = torch.zeros(
            givens.sensors, self.cap, givens.dim, dtype=torch.complex64, device=self.device
        )
        self.n = torch.zeros(givens.sensors, dtype=torch.long, device=self.device)
        # every appearance's prototype, kept between observations: an observation changes one
        # appearance per sensor, so only those are recomputed (None: recompute all when next needed)
        self._kept: torch.Tensor | None = None

    @property
    def size(self) -> int:
        return int(self.n.sum())

    def valid(self) -> torch.Tensor:
        return torch.arange(self.cap, device=self.device)[None] < self.n[:, None]

    def _protos(self, sums: torch.Tensor) -> torch.Tensor:
        x = project_out(sums, self.presence)
        return x / x.abs().clamp_min(1e-6)

    def _grow(self) -> None:
        """Room for more appearances: a quarter more (at least 16), allocated once and copied into,
        so a long life's banks never need a doubled copy beside them."""
        cap = self.cap + max(16, self.cap // 4)

        def wider(old: torch.Tensor) -> torch.Tensor:
            new = torch.zeros(old.shape[0], cap, old.shape[2], dtype=old.dtype, device=old.device)
            new[:, : self.cap] = old
            return new

        self.sums = wider(self.sums)
        if self._kept is not None:  # an empty bundle's prototype is zero
            self._kept = wider(self._kept)
        self.cap = cap

    def _kept_protos(self) -> torch.Tensor:
        if self._kept is None:
            self._kept = torch.cat(
                [
                    self._protos(self.sums[s : s + _CHUNK])
                    for s in range(0, self.givens.sensors, _CHUNK)
                ]
            )
        return self._kept

    def observe(self, codes: torch.Tensor) -> torch.Tensor:
        """codes: (sensors, D), one per sensor in sensor order. Returns each sensor's slot."""
        if int(self.n.max()) >= self.cap:
            self._grow()
        d, s_all = self.givens.dim, self.givens.sensors
        codes = codes.to(self.device)
        kept = self._kept_protos()
        sims = torch.empty(s_all, self.cap, device=self.device)
        for s in range(0, s_all, _CHUNK):
            protos = kept[s : s + _CHUNK]
            sims[s : s + _CHUNK] = (
                torch.einsum("sd,scd->sc", codes[s : s + _CHUNK], protos.conj()).real / d
            )
        sims = sims.masked_fill(~self.valid(), -float("inf"))
        best, slot = sims.max(1)
        new = best < self.givens.join_threshold
        slot = torch.where(new, self.n, slot)
        self.n = self.n + new.long()
        rows = torch.arange(s_all, device=self.device)
        self.sums[rows, slot] += project_out(codes, self.presence) + self.presence
        kept[rows, slot] = self._protos(self.sums[rows, slot])
        return slot

    def evidence(self) -> torch.Tensor:
        """(sensors, cap): about how many patches each appearance absorbed; 0 where none."""
        return amount_of(self.sums, self.presence).masked_fill(~self.valid(), 0.0)

    def settledness(self) -> float:
        """Mean |bundle without presence| / (evidence * sqrt(D)) over appearances with evidence of
        at least 5: 1 means every absorbed patch was identical."""
        values = []
        evidence = self.evidence()
        for s in range(0, self.givens.sensors, _CHUNK):
            ev = evidence[s : s + _CHUNK]
            keep = ev >= 5
            if bool(keep.any()):
                strength = project_out(self.sums[s : s + _CHUNK], self.presence).norm(dim=2)
                values.append(strength[keep] / (ev[keep] * math.sqrt(self.givens.dim)))
        if not values:
            return float("nan")
        return float(torch.cat(values).mean())

    def recall(
        self, vector: torch.Tensor, sensors: torch.Tensor, against: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """For each sensor, the appearance this vector brings to mind most (beyond `against`, if
        given): its slot (-1 if the sensor has none) and its prototype."""
        v = vector if against is None else vector - against
        sensors = sensors.to(self.device)
        return self.recall_each(v.to(self.device).expand(len(sensors), -1), sensors)

    def recall_each(
        self, vectors: torch.Tensor, sensors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """For each sensor, the appearance its own vector brings to mind most: vectors (n, D),
        sensors (n,). Returns slots (-1 where the sensor has none) and prototypes."""
        sensors = sensors.to(self.device)
        vectors = vectors.to(self.device)
        if len(sensors) == 0:
            empty = torch.zeros(0, self.givens.dim, dtype=self.sums.dtype, device=self.device)
            return torch.zeros(0, dtype=torch.long, device=self.device), empty
        valid_all = self.valid()
        slots, chosen = [], []
        for s in range(0, len(sensors), _CHUNK):
            sen = sensors[s : s + _CHUNK]
            protos = self._protos(self.sums[sen])
            score = torch.einsum("scd,sd->sc", protos.conj(), vectors[s : s + _CHUNK]).real
            valid = valid_all[sen]
            pick = score.masked_fill(~valid, -float("inf")).argmax(1)
            slots.append(torch.where(valid.any(1), pick, torch.full_like(pick, -1)))
            chosen.append(protos[torch.arange(len(sen), device=self.device), pick])
        return torch.cat(slots), torch.cat(chosen)

    def cleanup(self, traces: torch.Tensor) -> torch.Tensor:
        """(t, D) -> (t, sensors): each sensor's most present appearance (-1 if it has none)."""
        traces = traces.to(self.device)
        out = torch.full(
            (len(traces), self.givens.sensors), -1, dtype=torch.long, device=self.device
        )
        valid_all = self.valid()
        for s in range(0, self.givens.sensors, _CHUNK):
            protos = self._protos(self.sums[s : s + _CHUNK])
            score = torch.einsum("td,scd->tsc", traces, protos.conj()).real
            valid = valid_all[s : s + _CHUNK]
            pick = score.masked_fill(~valid[None], -float("inf")).argmax(2)
            out[:, s : s + _CHUNK] = torch.where(
                valid.any(1)[None], pick, torch.full_like(pick, -1)
            )
        return out

    def prototypes_of(self, sensor_slots: torch.Tensor) -> torch.Tensor:
        """(m, 2) rows of [sensor, slot] -> (m, D) prototypes."""
        sensor_slots = sensor_slots.to(self.device)
        return self._protos(self.sums[sensor_slots[:, 0], sensor_slots[:, 1]])

    def all_prototypes(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._protos(self.sums), self.valid()

    def merge(self) -> int:
        """Merge, per sensor, mutually most-similar pairs at or above join_threshold, round after
        round until none qualify. Returns how many merges were made."""
        d, threshold = self.givens.dim, self.givens.join_threshold
        self._kept = None  # merging changes bundles wholesale: recompute when next needed
        idx = torch.arange(self.cap, device=self.device)
        total = 0
        while True:
            valid = self.valid()
            removed = torch.zeros_like(valid)
            idx = torch.arange(self.cap, device=self.device)
            not_self = ~torch.eye(self.cap, dtype=torch.bool, device=self.device)
            count = torch.zeros((), dtype=torch.long, device=self.device)
            for s in range(0, self.givens.sensors, _CHUNK):
                protos = self._protos(self.sums[s : s + _CHUNK])
                sim = torch.einsum("scd,sed->sce", protos, protos.conj()).real / d
                v = valid[s : s + _CHUNK]
                ok = v[:, :, None] & v[:, None, :] & not_self[None]
                best, partner = sim.masked_fill(~ok, -float("inf")).max(2)
                mutual = (partner.gather(1, partner) == idx[None]) & (best >= threshold)
                mutual &= idx[None] < partner
                # each appearance of a mutual pair takes in its partner (the pairs are disjoint),
                # every sensor of the chunk at once, with no hand-over to the host
                chunk = self.sums[s : s + _CHUNK]
                given = chunk.gather(1, partner[..., None].expand(-1, -1, chunk.shape[2]))
                chunk += torch.where(mutual[..., None], given, torch.zeros_like(given))
                gone = torch.zeros_like(partner).scatter_add_(1, partner, mutual.long())
                removed[s : s + _CHUNK] |= gone > 0
                count += mutual.sum()
            merged = int(count)  # the one hand-over of the round
            if merged == 0:
                return total
            total += merged
            self._compact(valid & ~removed)

    def _compact(self, keep: torch.Tensor) -> None:
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
        rows = torch.arange(self.givens.sensors, device=self.device)[:, None]
        self.sums = self.sums[rows, order]
        self.n = keep.sum(1)
        self.sums[~self.valid()] = 0

    def state(self) -> dict[str, torch.Tensor]:
        width = max(int(self.n.max()), 1)
        return {"sums": to_host(self.sums[:, :width]), "n": to_host(self.n)}

    @classmethod
    def from_state(
        cls,
        givens: Givens,
        atoms: Atoms,
        state: dict[str, torch.Tensor],
        device: torch.device | str = "cpu",
    ) -> Appearances:
        app = cls(givens, atoms, device)
        width = int(state["sums"].shape[1])
        app.cap = max(16, width)
        app.sums = torch.zeros(
            givens.sensors, app.cap, givens.dim, dtype=torch.complex64, device=app.device
        )
        app.sums[:, :width] = state["sums"].to(app.device)
        app.n = state["n"].to(app.device).clone()
        return app
