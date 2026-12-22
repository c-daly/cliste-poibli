"""Translate intact recalled states to the options offered by an output device."""

import torch

from cliste.core.similarity import cosine, unit


def offered(members: torch.Tensor, menu: torch.Tensor) -> torch.Tensor:
    """Return every supported menu row once, in menu order, without choosing among ties.

    Supply one row per option. Multiple occurrences and raw or unit encodings can
    support the same option. The original states remain available in the learner.
    """
    if (
        members.ndim != 2
        or menu.ndim != 2
        or members.shape[1] != menu.shape[1]
        or not menu.shape[1]
        or members.dtype != torch.complex64
        or menu.dtype != torch.complex64
        or not members.isfinite().all()
        or not menu.isfinite().all()
    ):
        raise ValueError("expected two finite complex64 matrices of equal width")
    members = members.to(menu.device)
    scores = cosine(members.to(torch.complex128), menu.to(torch.complex128))
    # Nearby settings can have indistinguishable cosines. Verify the actual
    # encoding in either direction, restricting pairwise work to candidates.
    matches = scores >= 1 - 1e-6
    i, j = matches.nonzero(as_tuple=True)
    a, b = members[i], menu[j]
    matches[i, j] = (
        (a == b).all(dim=1)
        | (unit(a, eps=1e-12) == b).all(dim=1)
        | (a == unit(b, eps=1e-12)).all(dim=1)
    )
    return menu[matches.any(dim=0)]
