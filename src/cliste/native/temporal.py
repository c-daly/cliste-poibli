"""Bounded temporal selection from retained unitary clock contexts.

Rows are opaque handles. Only the anchor-relative clock vectors determine temporal
distance; this module has no media, observer timestamps or chronological index.
"""

from __future__ import annotations

from typing import Any

import torch

from cliste.core.context import Context
from cliste.core.vsa import fit_axis_coordinates, unbind

FINE_RADIUS = 32
CONFIRMATION = 0.999


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def selection_result(status: str, search: dict[str, Any] | None = None) -> dict[str, Any]:
    return dict(
        status=status,
        candidate=None,
        episode=None,
        delta_ticks=None,
        confirmation=None,
        ambiguous_candidates=[],
        candidates=[],
        search={} if search is None else search,
    )


@torch.no_grad()
def select_temporal(
    contexts: torch.Tensor,
    anchor: torch.Tensor,
    context: Context,
    *,
    direction: int,
    exclude: int | None = None,
    include_zero: bool = False,
    horizon_ticks: int = 20_000,
    max_comparisons: int = 4_000_000,
    candidate_chunk: int = 32,
    probe_chunk: int = 1024,
) -> dict[str, Any]:
    """Select the nearest confirmed encounter in a supplied direction.

    All candidate clocks are searched over the signed horizon. Coarse bands locate
    a displacement, then all pure-clock bands confirm it in a bounded local search.
    The comparison budget covers both stages before any search grid is allocated.
    A failed confirmation is not evidence that nothing exists outside the horizon.
    """
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if type(include_zero) is not bool:
        raise ValueError("include_zero must be boolean")
    for value, name, minimum in (
        (horizon_ticks, "horizon_ticks", 0),
        (max_comparisons, "max_comparisons", 0),
        (candidate_chunk, "candidate_chunk", 1),
        (probe_chunk, "probe_chunk", 1),
    ):
        _integer(value, name, minimum)
    if (
        not isinstance(contexts, torch.Tensor)
        or contexts.dtype != torch.complex64
        or contexts.ndim != 2
        or contexts.shape[1] != context.givens.time_dim
        or not isinstance(anchor, torch.Tensor)
        or anchor.dtype != torch.complex64
        or anchor.shape != (context.givens.time_dim,)
    ):
        raise ValueError("temporal search requires complex64 contexts and anchor")
    n = len(contexts)
    if exclude is not None:
        _integer(exclude, "excluded handle")
        if exclude >= n:
            raise ValueError("excluded handle outside retained contexts")
    clock = context.clock
    coarse = clock & (context.taus > 1)
    if not bool(coarse.any()):
        coarse = clock
    nc, nf = int(coarse.sum()), int(clock.sum())
    if nc == 0 or nf == 0:
        raise ValueError("temporal context has no pure-clock dimensions")
    count = 2 * horizon_ticks + 1
    width = 2 * FINE_RADIUS + 1
    required = n * (count + width)
    b, p = min(n, candidate_chunk), min(count, probe_chunk)
    # Conservative bound on temporary tensor payload, excluding caller-owned input.
    # Coarse/fine grids include float64 phases, complex keys and score intermediates.
    temporary = (
        n * (context.givens.time_dim * 32 + nf * 32 + 64)
        + p * nc * 32
        + b * p * 16
        + b * width * nf * 64
        + b * width * 64
    )
    search: dict[str, Any] = dict(
        horizon_ticks=horizon_ticks,
        max_comparisons=max_comparisons,
        required_comparisons=required,
        comparisons_executed=0,
        candidate_chunk=candidate_chunk,
        probe_chunk=probe_chunk,
        coarse_dimensions=nc,
        clock_dimensions=nf,
        fine_radius=FINE_RADIUS,
        confirmation_threshold=CONFIRMATION,
        temporary_bytes_bound=temporary,
        reference="anchor_relative_clock",
        budget_scope="one temporal selection, counting candidate-probe scores",
    )
    if required > max_comparisons:
        return selection_result("budget_exhausted", search)
    if not n:
        return selection_result("empty", search)
    if not torch.isfinite(contexts).all() or not torch.isfinite(anchor).all():
        raise ValueError("temporal contexts must be finite")
    device = context.device
    # Transfer only the clock block; blended content dimensions do not enter search.
    clock_bank = contexts[:, clock.to(contexts.device)].to(device)
    clock_anchor = anchor.to(device)[clock]
    if not torch.allclose(clock_bank.abs(), torch.ones_like(clock_bank.real), atol=1e-5, rtol=0):
        raise ValueError("retained clocks must be unitary")
    relative = unbind(clock_bank, clock_anchor)
    del clock_bank
    coarse_in_clock = coarse[clock]
    fit = fit_axis_coordinates(
        relative[None, :, coarse_in_clock],
        relative[None],
        context.base[coarse][None],
        context.base[clock][None],
        [(-horizon_ticks, horizon_ticks)],
        radius=FINE_RADIUS,
        probe_chunk=probe_chunk,
        candidate_chunk=candidate_chunk,
        max_grid_elements=None,
        coarse_divisor=nc,
        normalize_fine=True,
        ambiguity_threshold=CONFIRMATION,
    )
    search["comparisons_executed"] = required
    host = (
        torch.stack(
            (
                fit.coordinates.double(),
                fit.coarse_scores.double(),
                fit.scores,
                fit.ambiguous.double(),
            ),
            dim=-1,
        )[0]
        .cpu()
        .tolist()
    )
    candidates: list[dict[str, Any]] = [
        dict(
            episode=index,
            delta_ticks=int(lag),
            coarse_score=coarse_score,
            confirmation=confirmation,
            confirmed=confirmation >= CONFIRMATION and not ambiguous,
            lag_ambiguous=bool(ambiguous),
            excluded=index == exclude,
        )
        for index, (lag, coarse_score, confirmation, ambiguous) in enumerate(host)
    ]
    result = selection_result("no_match_within_horizon", search)
    result["candidates"] = candidates
    uncertain = [
        row["episode"] for row in candidates if row["lag_ambiguous"] and not row["excluded"]
    ]
    if uncertain:
        # Do not discard an unresolved candidate and then confidently select a
        # farther one. Its true side/distance is not established by this search.
        result.update(status="ambiguous", ambiguous_candidates=uncertain)
        return result
    eligible = [
        row
        for row in candidates
        if row["confirmed"]
        and not row["excluded"]
        and (direction * row["delta_ticks"] > 0 or (include_zero and row["delta_ticks"] == 0))
    ]
    if not eligible:
        return result
    distance = min(abs(row["delta_ticks"]) for row in eligible)
    nearest = [row for row in eligible if abs(row["delta_ticks"]) == distance]
    result.update(
        delta_ticks=nearest[0]["delta_ticks"],
        confirmation=min(row["confirmation"] for row in nearest),
    )
    if len(nearest) != 1:
        result.update(status="ambiguous", ambiguous_candidates=[row["episode"] for row in nearest])
    else:
        selected = nearest[0]["episode"]
        result.update(status="accepted", candidate=selected, episode=selected)
    return result
