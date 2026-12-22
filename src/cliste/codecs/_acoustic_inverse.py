"""Reconstruct spectral frames and render estimated PCM from acoustic event vectors.

Taken from the archived 2026-12-15 audio inversion run, with the dimension check used by
the width comparison. These calculations never read a recording or a lesson.
"""

import math
import torch
from torch.nn import functional as F
from cliste.codecs.audio import mel_bank

FLOOR = math.log(1e-6)
CEILING = math.log(60000.0)


class Inverse:
    def __init__(self, ear, centers):
        self.ear = ear
        self.lo = (FLOOR - ear.mean.to(ear.device)) / ear.std.to(ear.device)
        self.hi = (CEILING - ear.mean.to(ear.device)) / ear.std.to(ear.device)
        self.mean = ear.mean.to(ear.device)
        self.std = ear.std.to(ear.device)
        self.c = centers.to(ear.device)
        t = self.c @ ear.projection
        a = torch.polar(torch.ones_like(t), t)
        self.spectra = torch.view_as_real(a).flatten(1).half().T.contiguous()
        self.norm = a.shape[-1]
        self.keys = ear.positions
        gram = (self.keys @ self.keys.conj().T).real / self.norm
        self.unmix = torch.linalg.inv(gram + 0.35 * torch.eye(48, device=ear.device))
        self.P = ear.projection
        self.quiet = ear.encode(torch.zeros(8000)).to(ear.device)
        self.step = ear.length2 / self.norm

    def parts(self, x):
        angle = x @ self.P
        return torch.polar(torch.ones_like(angle), angle) * self.keys

    def forward(self, x):
        b = self.parts(x).sum(1)
        return b / b.abs().square().mean(-1, keepdim=True).sqrt()

    def starts(self, v):
        unbound = v[:, None, :] * self.keys.conj()
        features = torch.view_as_real(unbound).flatten(2).half()
        score = (features @ self.spectra).float() / self.norm
        weights = torch.softmax(55 * score, dim=-1)
        sharp = torch.softmax(280 * (self.unmix @ score), dim=-1)
        return weights @ self.c, sharp @ self.c

    def value(self, x, v):
        # Minimize squared residual orthogonal to the target, eliminating its
        # unknown pre-normalization amplitude. Analytic gradient for the phases.
        terms = self.parts(x)
        b = terms.sum(1)
        a = (v.conj() * b).real.mean(-1, keepdim=True).clamp_min(0)
        r = b - v * a
        value = 0.5 * r.abs().square().sum(-1) * self.step
        grad = (terms.conj() * r[:, None, :]).imag.contiguous() @ self.P.T * self.step
        return value, grad

    @staticmethod
    def dot(x, y):
        return (x * y).sum((1, 2), keepdim=True)

    def refine(self, v, x, steps=96, trace=None):
        # Independent L-BFGS histories. A failed proposal for one sound never
        # changes another sound's updates.
        memory = []
        best = x
        lo, g = self.value(x, v)
        lowest = lo.clone()
        for i in range(steps):
            d = g
            alpha = []
            for s, y, rho in reversed(memory):
                a = rho * self.dot(s, d)
                alpha.append(a)
                d = d - y * a
            d = d * 0.48
            for (s, y, rho), a in zip(memory, reversed(alpha)):
                d = d + s * (a - rho * self.dot(y, d))
            change = d / (d.square().sum(-1).amax(-1).sqrt().view(-1, 1, 1) / 1.6).clamp_min(1)
            new = torch.maximum(self.lo, torch.minimum(self.hi, x - change))
            loss, ng = self.value(new, v)
            take = loss < lowest
            best = torch.where(take[:, None, None], new, best)
            lowest = torch.minimum(lowest, loss)
            s = new - x
            y = ng - g
            c = self.dot(s, y)
            memory.append((s, y, torch.where(c > 1.0e-10, c.reciprocal(), 0.0)))
            if len(memory) > 7:
                memory.pop(0)
            x = new
            g = ng
            if trace is not None and (i + 1) % 24 == 0:
                trace.append((i + 1, best.clone(), lowest.clone()))
        return best

    def recover(self, v, steps=120, trace=None):
        assert v.dtype == torch.complex64 and v.shape[1:] == (self.ear.spec.dim,)
        x, alt = self.starts(v)
        silent = (v - self.quiet).abs().amax(-1) < 1e-5
        x = torch.where(silent[:, None, None], self.lo, x)
        best = self.refine(v, x, steps, trace)
        difficult = (~silent) & ((self.forward(best) - v).abs().square().mean(-1) > 2e-6)
        if difficult.any():
            extra = self.refine(v[difficult], alt[difficult], steps)
            a = (self.forward(best[difficult]) - v[difficult]).abs().square().mean(-1)
            b = (self.forward(extra) - v[difficult]).abs().square().mean(-1)
            best[difficult] = torch.where((a > b)[:, None, None], extra, best[difficult])
        best = torch.where(silent[:, None, None], self.lo, best)
        return x * self.std + self.mean, best * self.std + self.mean


class Renderer:
    """Estimate missing magnitudes and phase from estimated log-band energies."""

    def __init__(self, ear):
        self.bank = mel_bank(ear.spec).to(ear.device)
        self.w = torch.hann_window(400, device=ear.device)
        self.denom = self.add(self.w.square().expand(1, 48, -1)).clamp_min(0.04)
        self.scale = self.bank.sum(0).clamp_min(1e-9)
        self.count = self.bank.sum(-1).clamp_min(1e-9)
        g = torch.Generator().manual_seed(8059)
        self.noise = torch.randn((1, 7920), generator=g).to(ear.device)

    @staticmethod
    def add(frames):
        return F.fold(frames.transpose(-2, -1), (1, 7920), (1, 400), stride=(1, 160))[:, 0, 0]

    def fft(self, y):
        return torch.fft.rfft(y.unfold(-1, 400, 160) * self.w)

    def adjust(self, p, e):
        ratio = e / (p @ self.bank.T).clamp_min(1e-12)
        return p * ((ratio @ self.bank) / self.scale)

    def pcm(self, features, steps=72):
        energy = (features.clamp(FLOOR, CEILING).exp() - 1.0e-6).clamp_min(0)
        energy = torch.where(features <= FLOOR + 0.00001, 0.0, energy)
        power = ((energy / self.count) @ self.bank) / self.scale
        for _ in range(8):
            power = self.adjust(power, energy)
        y = self.noise
        z = self.fft(y)
        old = None
        for i in range(steps + 1):
            if i:
                now = self.fft(y)
                z = now if old is None else now + 0.93 * (now - old)
                old = now
                power = self.adjust(z.abs().square() + 1e-7 * power, energy)
            stft = z / z.abs().clamp_min(1e-12) * power.sqrt()
            y = self.add(torch.fft.irfft(stft, n=400) * self.w) / self.denom
        y = F.pad(y, (0, 80))
        return self.emit(y)

    def emit(self, y):
        peak = y.abs().amax(-1)
        return (y * 32768).round().clamp(-32768, 32767).to(torch.int16), peak


def broaden(c):
    # Generic frequency dilation and tilt. The only data are spectral
    # centroids fitted on the first 80 recordings.
    x = torch.arange(40, device=c.device)
    ramp = torch.linspace(-1, 1, 40, device=c.device)
    groups = []
    for dilation, tilt, offset in (
        (1.0, 0.0, 0.0),
        (1.14, 0.0, 0.0),
        (1.0, 3.0, 1.0),
        (0.9, 1.5, -1.0),
        (1.18, 2.0, 1.0),
        (1.0, -1.5, -2.0),
    ):
        at = (x / dilation).clamp(0, 39)
        v = torch.lerp(c[:, at.long()], c[:, at.ceil().long()], at - at.floor())
        groups.append((v + tilt * ramp + offset).clamp(FLOOR, 6.6))
    # Also cover smooth unvoiced sounds, e.g. high-frequency frication.
    groups.append(
        torch.stack(
            [
                (a + b * ramp - 4 * (ramp - pos).square()).clamp(FLOOR, 5.5)
                for pos in (-0.9, -0.4, 0.2, 0.65, 0.9)
                for a in (-10.0, -7.0, -4.0, -2.0, 0.0, 2.0, 4.0)
                for b in (-4.0, -1.0, 2.0, 5.0, 8.0)
            ]
        )
    )
    return torch.cat(groups)


class StableInverse(Inverse):
    def __init__(self, ear, centers):
        super().__init__(ear, centers)
        self.limit = (6.75 - self.mean) / self.std
        raw = self.c * self.std + self.mean
        self.ext = (broaden(raw) - self.mean) / self.std
        terms = []
        for part in self.ext.split(256):
            t = part @ self.P
            terms.append(
                torch.view_as_real(torch.polar(torch.ones_like(t), t))
                .flatten(1)
                .half()
                .T.contiguous()
            )
        self.extra = torch.cat(terms, 1)

    def improve(self, v, estimated):
        x = self.ear.standardize(estimated).minimum(self.limit).maximum(self.lo)

        def distance(u):
            return (self.forward(u) - v).abs().square().mean(-1)

        err = distance(x)
        hard = err > 0.0002
        if not hard.any():
            return estimated
        active = v[hard]
        basis = torch.view_as_real(active[:, None, :] * self.keys.conj()).flatten(2).half()
        s = (basis @ self.extra).float() / self.norm
        # Sharper assignment when the spectra correlate poorly with the
        # available prototypes. No inversion of the unregularized Gram matrix.
        p = (s * 155).softmax(-1) @ self.ext
        q = ((self.unmix @ s) * 450).softmax(-1) @ self.ext
        best = x[hard]
        prior = self.hi
        self.hi = self.limit

        def fit(u):
            return (self.forward(u) - active).abs().square().mean(-1)

        try:
            for start in (p, q, best):
                new = self.refine(active, start, 120)
                best = torch.where((fit(new) < fit(best))[:, None, None], new, best)
        finally:
            self.hi = prior
        x[hard] = best
        return torch.where(hard[:, None, None], x * self.std + self.mean, estimated)


class StableRenderer(Renderer):
    # Apply a single output-level bound only when necessary. No reference amplitude.
    def emit(self, y):
        peak = y.abs().amax(-1)
        y = y / (peak[:, None] / 0.96).clamp_min(1.0)
        return super().emit(y)[0], peak
