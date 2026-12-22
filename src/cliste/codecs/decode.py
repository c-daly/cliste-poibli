"""Pictures from vectors: perception run backwards.

For each vector and its sensor, find the patch (features numbers in [0, 1]) whose encoding
best matches it: maximise Re(conj(v) . code(x)) from many random candidate patches, scored once,
refining the best few by gradient ascent; keeping the best. Nothing is stored; the picture comes
from the vector alone. A bundle's longer arrows (where its members agree) weigh more.
Candidates are scored in slices of 64, so scoring holds about 64 x chunk x D numbers per
intermediate (the phase, and its cosine and sine), however many candidates there are.
"""

from __future__ import annotations

import torch

from cliste.codecs.patches import Encoder


_SLICE = 64


def _score(encoder: Encoder, u: torch.Tensor, v: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    g = encoder.givens
    z = (torch.sigmoid(u) - g.mu) / g.scale
    phase = z @ encoder.weights + atoms  # (starts, m, D)
    return (v.real * torch.cos(phase) + v.imag * torch.sin(phase)).sum(-1)


def decode(
    encoder: Encoder,
    vectors: torch.Tensor,
    sensors: torch.Tensor,
    *,
    steps: int = 300,
    starts: int = 4,
    candidates: int = 512,
    lr: float = 0.08,
    chunk: int = 1024,
    seed: int = 0,
) -> torch.Tensor:
    if min(starts, candidates) > _SLICE:  # each slice must offer at least starts rows to topk
        raise ValueError(f"starts must be at most {_SLICE} (the slice size), got {starts}")
    g = encoder.givens
    device = encoder.device
    vectors = vectors.to(device)
    sensors = sensors.to(device)
    out = torch.empty(len(vectors), g.features, device=device)
    if len(vectors) == 0:
        return out
    gen = torch.Generator().manual_seed(seed)
    for s in range(0, len(vectors), chunk):
        v = vectors[s : s + chunk]
        v = v / v.abs().mean(1, keepdim=True).clamp_min(1e-9)
        atoms = encoder.atoms[sensors[s : s + chunk]]
        m = len(v)
        pool = torch.rand(candidates, m, g.features, generator=gen).clamp(0.05, 0.95).to(device)
        k = min(starts, candidates)
        with torch.no_grad():
            best_score = torch.full((0, m), 0.0, device=device)
            best_index = torch.zeros((0, m), dtype=torch.long, device=device)
            for a in range(0, candidates, _SLICE):
                part = _score(encoder, torch.logit(pool[a : a + _SLICE]), v, atoms)
                index = torch.arange(a, a + len(part), device=device)[:, None].expand(-1, m)
                best_score, at = torch.cat([best_score, part]).topk(k, dim=0)
                best_index = torch.cat([best_index, index]).gather(0, at)
            pick = best_index  # (starts, m)
            init = pool.gather(0, pick[..., None].expand(-1, -1, g.features))
        u = torch.logit(init).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                (-_score(encoder, u, v, atoms).sum()).backward()
                opt.step()
        with torch.no_grad():
            best = _score(encoder, u, v, atoms).argmax(0)
            out[s : s + chunk] = torch.sigmoid(u)[best, torch.arange(m, device=device)]
    return out
