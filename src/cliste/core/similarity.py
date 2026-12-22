"""Complex cosine for episodic and regional recall."""

import torch


def unit(x: torch.Tensor, *, eps: float = 1e-9) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def cos(a: torch.Tensor, bank: torch.Tensor, dims: torch.Tensor | None = None) -> torch.Tensor:
    """(B, N) cosine similarity (real part), optionally over some dimensions only."""
    if dims is not None:
        a, bank = a[:, dims], bank[:, dims]
    return cosine(a, bank, eps=1e-9)


def cosine(left: torch.Tensor, right: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Real cosine matrix. The normalization floor is part of each encoder's contract."""
    return (unit(left, eps=eps) @ unit(right, eps=eps).conj().T).real
