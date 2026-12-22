"""Shared complex VSA operations; coordinates and roles are explicit numerical inputs.

Bundles preserve amplitude. Unbinding a bundle returns a noisy candidate, not an
isolated constituent. Qualification adds an explicit permutation so ordered nesting
does not collapse through commutative elementwise multiplication. This module does
not discover roles, coordinates, objects or cleanup prototypes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch

ACCEPTED = 0
BELOW_THRESHOLD = 1
AMBIGUOUS = 2
INVALID = 3
EMPTY = 4
NUMERICAL_MARGIN_ULPS = 64
_COMPLEX = (torch.complex64, torch.complex128)


def _complex(value: torch.Tensor, label: str, *, finite: bool = True) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype not in _COMPLEX:
        raise ValueError(f"{label} must be complex64 or complex128")
    if value.ndim < 1 or value.shape[-1] < 1:
        raise ValueError(f"{label} needs a nonempty vector dimension")
    if finite and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} must be finite")


def _compatible(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.dtype != right.dtype or left.device != right.device:
        raise ValueError("vector dtype and device must match explicitly")
    if left.shape[-1] != right.shape[-1]:
        raise ValueError("vector dimensions must match")
    try:
        torch.broadcast_shapes(left.shape, right.shape)
    except RuntimeError as error:
        raise ValueError("vector batch shapes cannot broadcast") from error


def _unitary(key: torch.Tensor) -> None:
    tolerance = 32 * torch.finfo(key.real.dtype).eps
    if not bool((key.abs() - 1).abs().le(tolerance).all()):
        raise ValueError("conjugate unbinding requires a unitary key")


def coordinate_key(
    values: torch.Tensor,
    frequencies: torch.Tensor,
    *,
    dtype: torch.dtype = torch.complex64,
    phase_wrap: bool = True,
) -> torch.Tensor:
    """Role-free keys for ``[..., axes] @ [axes, D]``, frequencies in radians/unit.

    Phase arithmetic is float64, then cast to the requested component precision.
    Wrapping before that cast preserves the existing temporal convention. Explicit
    ``phase_wrap=False, dtype=complex128`` preserves native spatial-key arithmetic;
    callers retain its separate spatial role and coordinate-unit conversions.
    Finite-precision phase arithmetic cannot resolve arbitrary enormous coordinates.
    """
    if dtype not in _COMPLEX or type(phase_wrap) is not bool:
        raise ValueError("invalid coordinate output dtype or phase-wrap setting")
    if (
        not isinstance(values, torch.Tensor)
        or not isinstance(frequencies, torch.Tensor)
        or values.ndim < 1
        or frequencies.ndim != 2
        or frequencies.shape[0] < 1
        or frequencies.shape[1] < 1
        or values.shape[-1] != frequencies.shape[0]
        or values.is_complex()
        or frequencies.is_complex()
        or values.dtype == torch.bool
        or frequencies.dtype == torch.bool
        or not frequencies.is_floating_point()
        or values.device != frequencies.device
    ):
        raise ValueError("coordinates and real frequency matrix must match axes and device")
    if not bool(torch.isfinite(values).all() and torch.isfinite(frequencies).all()):
        raise ValueError("coordinates and frequencies must be finite")
    values = values.to(torch.float64)
    frequencies = frequencies.to(torch.float64)
    # A one-axis turn is the same linear map without a matrix multiply.
    phase = values * frequencies[0] if frequencies.shape[0] == 1 else values @ frequencies
    if not bool(torch.isfinite(phase).all()):
        raise ValueError("coordinate phase overflow")
    if phase_wrap:
        phase = torch.remainder(phase, 2 * math.pi)
    phase = phase.to(torch.float32 if dtype == torch.complex64 else torch.float64)
    if not bool(torch.isfinite(phase).all()):
        raise ValueError("coordinate phase exceeds output precision")
    return torch.polar(torch.ones_like(phase), phase)


@dataclass(frozen=True)
class CoordinateFit:
    """Best integer coordinates and fit scores for each target."""

    coordinates: torch.Tensor
    coarse_scores: torch.Tensor
    scores: torch.Tensor
    ambiguous: torch.Tensor


def fit_axis_coordinates(
    coarse_targets: torch.Tensor,
    fine_targets: torch.Tensor,
    coarse_frequencies: torch.Tensor,
    fine_frequencies: torch.Tensor,
    spans: Sequence[tuple[int, int]],
    *,
    radius: int = 32,
    probe_chunk: int | None = None,
    candidate_chunk: int | None = None,
    max_grid_elements: int | None = 2**23,
    coarse_divisor: float = 1.0,
    normalize_fine: bool = False,
    ambiguity_threshold: float | None = None,
) -> CoordinateFit:
    """Fit a bounded integer coordinate using coarse then fine frequency bands.

    Targets have shape [groups, candidates, D] in their respective bands.
    Each group supplies one inclusive coordinate range. Search ascending
    coordinates on the coarse bands, then refine locally on the fine bands.
    Callers supply normalized or raw coarse targets and the required score
    convention; optional fine cosine confirmation uses complex128 arithmetic.
    No row ordering, domain units or anchor semantics enter the fit.
    """
    if (
        coarse_targets.ndim != 3
        or fine_targets.ndim != 3
        or coarse_targets.shape[:2] != fine_targets.shape[:2]
        or coarse_frequencies.shape != (1, coarse_targets.shape[-1])
        or fine_frequencies.shape != (1, fine_targets.shape[-1])
        or len(spans) != len(coarse_targets)
        or any(lo > hi for lo, hi in spans)
        or radius < 0
        or any(
            value is not None and value < 1
            for value in (probe_chunk, candidate_chunk, max_grid_elements)
        )
        or not math.isfinite(coarse_divisor)
        or coarse_divisor <= 0
    ):
        raise ValueError("invalid bounded coordinate fit")
    groups, candidates = coarse_targets.shape[:2]
    device = coarse_targets.device
    coarse_width, fine_width = coarse_targets.shape[-1], fine_targets.shape[-1]
    lower = torch.tensor([lo for lo, _ in spans], dtype=torch.long, device=device)
    upper = torch.tensor([hi for _, hi in spans], dtype=torch.long, device=device)
    coarse_scores = coarse_targets.real.new_full((groups, candidates), -float("inf"))
    nearest = lower[:, None].expand(groups, candidates).clone()
    scores = fine_targets.real.new_empty(
        (groups, candidates), dtype=torch.float64 if normalize_fine else fine_targets.real.dtype
    )
    ambiguous = torch.zeros((groups, candidates), dtype=torch.bool, device=device)
    if not groups or not candidates:
        return CoordinateFit(nearest, coarse_scores, scores, ambiguous)
    if normalize_fine and (
        not torch.isfinite(coarse_targets).all()
        or not torch.isfinite(fine_targets).all()
        or (fine_targets.abs().amax(-1) == 0).any()
    ):
        raise ValueError("normalized coordinate fitting requires finite nonzero fine targets")

    # Group similar-length ranges so their coordinate probes share a batch.
    lengths = [hi - lo + 1 for lo, hi in spans]
    order = sorted(range(groups), key=lengths.__getitem__)
    start = 0
    width = candidate_chunk or candidates
    while start < groups:
        end = start + 1
        while end < groups and (
            max_grid_elements is None
            or (end - start + 1) * lengths[order[end]] * coarse_width <= max_grid_elements
        ):
            end += 1
        batch = torch.tensor(order[start:end], dtype=torch.long, device=device)
        longest = lengths[order[end - 1]]
        piece = probe_chunk or longest
        if max_grid_elements is not None:
            piece = min(piece, max(1, max_grid_elements // ((end - start) * coarse_width)))
        for first in range(0, longest, piece):
            offsets = torch.arange(first, min(first + piece, longest), device=device)
            ticks = lower[batch, None] + offsets[None]
            probes = coordinate_key(
                ticks[..., None], coarse_frequencies, dtype=coarse_targets.dtype
            )
            valid = ticks <= upper[batch, None]
            for row in range(0, candidates, width):
                rows = slice(row, row + width)
                dots = (coarse_targets[batch, rows] @ probes.conj().transpose(-1, -2)).real
                matches = dots / coarse_divisor if coarse_divisor != 1 else dots
                matches.masked_fill_(~valid[:, None], -float("inf"))
                best, index = matches.max(-1)
                better = best > coarse_scores[batch, rows]
                coarse_scores[batch, rows] = torch.where(better, best, coarse_scores[batch, rows])
                nearest[batch, rows] = torch.where(
                    better, ticks.gather(1, index), nearest[batch, rows]
                )
        start = end

    offsets = torch.arange(-radius, radius + 1, device=device)
    fine_rows = candidate_chunk or groups * candidates
    if max_grid_elements is not None:
        fine_rows = min(fine_rows, max(1, max_grid_elements // (len(offsets) * fine_width)))
    flat = nearest.reshape(-1)
    target = fine_targets.reshape(-1, fine_width)
    lo = lower[:, None].expand(groups, candidates).reshape(-1)
    hi = upper[:, None].expand(groups, candidates).reshape(-1)
    for first in range(0, len(flat), fine_rows):
        rows = slice(first, first + fine_rows)
        ticks = flat[rows, None] + offsets[None]
        valid = (ticks >= lo[rows, None]) & (ticks <= hi[rows, None])
        probes = coordinate_key(ticks[..., None], fine_frequencies, dtype=fine_targets.dtype)
        query = target[rows]
        if normalize_fine:
            probes, query = probes.to(torch.complex128), query.to(torch.complex128)
        matches = (probes.conj() * query[:, None]).real.sum(-1)
        if normalize_fine:
            matches /= query.norm(dim=1)[:, None] * probes.norm(dim=2)
            matches.clamp_(-1, 1)
        matches.masked_fill_(~valid, -float("inf"))
        best, index = matches.max(1)
        flat[rows] = ticks.gather(1, index[:, None])[:, 0]
        scores.view(-1)[rows] = best
        if ambiguity_threshold is not None:
            ambiguous.view(-1)[rows] = (matches >= ambiguity_threshold).sum(1) > 1
    return CoordinateFit(nearest, coarse_scores, scores, ambiguous)


def bind(content: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Broadcast elementwise complex multiplication; no normalization or mutation."""
    _complex(content, "content")
    _complex(key, "key")
    _compatible(content, key)
    return content * key


def unbind(bound: torch.Tensor, unit_key: torch.Tensor) -> torch.Tensor:
    """Conjugate a unitary key, preserving arbitrary filler magnitudes."""
    _complex(bound, "bound content")
    _complex(unit_key, "key")
    _compatible(bound, unit_key)
    _unitary(unit_key)
    return bound * unit_key.conj()


def bundle(terms: torch.Tensor, *, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Raw sum over the penultimate axis, optionally weighted by ``[..., N]``.

    Weights use the terms' real component dtype/device. Empty bundles produce zero.
    """
    _complex(terms, "terms")
    if terms.ndim < 2:
        raise ValueError("bundle needs a constituent axis")
    if weights is not None:
        if (
            not isinstance(weights, torch.Tensor)
            or weights.dtype != terms.real.dtype
            or weights.device != terms.device
            or weights.ndim < 1
            or weights.shape[-1] != terms.shape[-2]
            or not bool(torch.isfinite(weights).all())
        ):
            raise ValueError("weights must match constituent count, real dtype and device")
        try:
            result_shape = torch.broadcast_shapes(terms.shape[:-1], weights.shape)
        except RuntimeError as error:
            raise ValueError("weight batch shapes cannot broadcast") from error
        if result_shape != terms.shape[:-1]:
            raise ValueError("weights cannot add batch dimensions")
        terms = terms * weights[..., None]
    return terms.sum(dim=-2)


def _inverse_permutation(permutation: torch.Tensor, exemplar: torch.Tensor) -> torch.Tensor:
    dim = exemplar.shape[-1]
    if (
        not isinstance(permutation, torch.Tensor)
        or permutation.dtype != torch.int64
        or permutation.device != exemplar.device
        or permutation.shape != (dim,)
        or bool(((permutation < 0) | (permutation >= dim)).any())
        or not bool(torch.bincount(permutation, minlength=dim).eq(1).all())
    ):
        raise ValueError("permutation must contain each vector index once on the same device")
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(dim, device=permutation.device)
    return inverse


def qualify(role: torch.Tensor, filler: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """A unitary role bound to a permuted filler; nesting retains role order."""
    _complex(role, "role")
    _complex(filler, "filler")
    _compatible(role, filler)
    _unitary(role)
    _inverse_permutation(permutation, filler)
    return role * filler[..., permutation]


def unqualify(
    qualified: torch.Tensor, role: torch.Tensor, permutation: torch.Tensor
) -> torch.Tensor:
    """Undo one supplied qualification; a bundled input retains interference."""
    _complex(qualified, "qualified content")
    _complex(role, "role")
    _compatible(qualified, role)
    _unitary(role)
    inverse = _inverse_permutation(permutation, qualified)
    return (qualified * role.conj())[..., inverse]


def _path(roles: torch.Tensor, filler: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    _complex(filler, "filler")
    _complex(roles, "roles")
    if roles.ndim != 2:
        raise ValueError("path roles must have shape [depth, D], outermost first")
    _compatible(filler, roles[0] if len(roles) else roles.new_ones(roles.shape[-1]))
    _unitary(roles)
    return _inverse_permutation(permutation, filler)


def bind_path(filler: torch.Tensor, roles: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Nested qualification with outermost role first; empty path is an owned copy."""
    _path(roles, filler, permutation)
    result = filler.clone()
    # Depth is a genuine recursive dependency; vector coordinates remain batched.
    for role in roles.flip(0).unbind(0):
        result = role * result[..., permutation]
    return result


def unbind_path(
    bound: torch.Tensor, roles: torch.Tensor, permutation: torch.Tensor
) -> torch.Tensor:
    """Undo a supplied ordered path, without pretending to clean up crosstalk."""
    inverse = _path(roles, bound, permutation)
    result = bound.clone()
    for role in roles.unbind(0):
        result = (result * role.conj())[..., inverse]
    return result


@dataclass(frozen=True)
class CleanupResult:
    """Batched decisions; rejected vectors preserve the original probes.

    Scores end in two values. Missing runners are -inf; singleton margins are +inf.
    Invalid/empty probes have candidate and accepted index -1 and margin zero.
    Status uses this module's ACCEPTED/BELOW_THRESHOLD/AMBIGUOUS/INVALID/EMPTY codes.
    """

    vectors: torch.Tensor
    indices: torch.Tensor
    candidates: torch.Tensor
    scores: torch.Tensor
    margins: torch.Tensor
    accepted: torch.Tensor
    status: torch.Tensor
    numerical_margin: float


def _normalized(vectors: torch.Tensor) -> torch.Tensor:
    # Scaling before squaring protects both dtypes from overflow and underflow.
    values = vectors.to(torch.complex128)
    scale = torch.view_as_real(values).abs().amax(dim=(-2, -1), keepdim=False)[:, None]
    values = values / torch.where(scale > 0, scale, 1)
    norms = values.norm(dim=-1, keepdim=True)
    return (values / torch.where(norms > 0, norms, 1)).to(vectors.dtype)


def merge_top_two(
    scores: torch.Tensor,
    indices: torch.Tensor,
    block: torch.Tensor,
    start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the two best ranked candidates after appending a contiguous bank block.

    Earlier handles retain precedence on exact ties. Callers initialize missing
    scores/handles to negative infinity and -1, and scan blocks in handle order.
    Scoring precision, eligibility and acceptance are independent of this merge.
    """
    values = torch.cat((scores, block), dim=-1)
    handles = torch.arange(start, start + block.shape[-1], device=indices.device)
    handles = torch.cat((indices, handles[None].expand(len(block), -1)), dim=-1)
    order = values.argsort(dim=-1, descending=True, stable=True)[:, :2]
    return values.gather(1, order), handles.gather(1, order)


def cleanup(
    probes: torch.Tensor,
    bank: torch.Tensor,
    *,
    threshold: float,
    margin: float,
    query_chunk: int = 64,
    bank_chunk: int = 512,
) -> CleanupResult:
    """Bounded real complex-cosine cleanup with explicit rejection and no learning.

    Gaps at or below 64 component-dtype epsilons reject even when margin=0. This
    explicit numerical ambiguity floor protects near ties across matrix chunks;
    it is a conservative guard, not a universal floating-point error theorem.
    Nonfinite/zero probes reject unchanged;
    nonfinite/zero bank entries raise rather than silently conceal damaged candidates.
    Only an accepted match substitutes the exact bank vector, retaining its amplitude.
    """
    _complex(probes, "probes", finite=False)
    _complex(bank, "bank")
    if bank.ndim != 2:
        raise ValueError("cleanup bank must have shape [candidates, D]")
    if (
        probes.dtype != bank.dtype
        or probes.device != bank.device
        or probes.shape[-1] != bank.shape[-1]
    ):
        raise ValueError("cleanup vector dtype, device and dimensions must match")
    for name, value, low, high in (("threshold", threshold, -1, 1), ("margin", margin, 0, 2)):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"invalid cleanup {name}")
    if any(type(n) is not int or n < 1 for n in (query_chunk, bank_chunk)):
        raise ValueError("cleanup chunks must be positive integers")
    if bool(bank.eq(0).all(dim=-1).any()):
        raise ValueError("cleanup bank cannot contain zero candidates")
    shape, dim = probes.shape[:-1], probes.shape[-1]
    flat = probes.reshape(-1, dim)
    valid = torch.isfinite(flat).all(dim=-1) & ~flat.eq(0).all(dim=-1)
    scores = torch.full((len(flat), 2), -torch.inf, device=probes.device, dtype=probes.real.dtype)
    ids = torch.full((len(flat), 2), -1, device=probes.device, dtype=torch.int64)
    for qstart in range(0, len(flat), query_chunk):
        qstop = min(qstart + query_chunk, len(flat))
        query = torch.where(valid[qstart:qstop, None], flat[qstart:qstop], 0)
        query = _normalized(query)
        best, selected = scores[qstart:qstop], ids[qstart:qstop]
        for start in range(0, len(bank), bank_chunk):
            candidates = _normalized(bank[start : start + bank_chunk])
            similarity = (query @ candidates.conj().T).real.clamp(-1, 1)
            best, selected = merge_top_two(best, selected, similarity, start)
        scores[qstart:qstop], ids[qstart:qstop] = best, selected
        if len(bank):
            # Different GEMM widths can numerically untie identical candidates.
            # Rescore the finalists together with the same float64 reduction;
            # the numerical floor below also protects near-tied third candidates
            # that could have displaced a duplicate during the chunked ranking.
            finalists = bank[selected.clamp_min(0)].to(torch.complex128)
            finalists = _normalized(finalists.reshape(-1, dim)).reshape(len(query), 2, dim)
            precise_query = _normalized(query.to(torch.complex128))
            refined = (precise_query[:, None] * finalists.conj()).real.sum(-1).clamp(-1, 1)
            refined.masked_fill_(selected < 0, -torch.inf)
            # Stable handle order remains the deterministic presentation order at ties.
            handles_order = selected.argsort(dim=1, stable=True)
            refined = refined.gather(1, handles_order)
            selected = selected.gather(1, handles_order)
            ranking = refined.argsort(dim=1, descending=True, stable=True)
            scores[qstart:qstop] = refined.gather(1, ranking).to(scores.dtype)
            ids[qstart:qstop] = selected.gather(1, ranking)
    present = valid & (ids[:, 0] >= 0)
    scores = torch.where(present[:, None], scores, -torch.inf)
    ids = torch.where(present[:, None], ids, -1)
    margins = torch.where(present, scores[:, 0] - scores[:, 1], 0)
    sufficient = scores[:, 0] >= threshold
    numerical_margin = NUMERICAL_MARGIN_ULPS * torch.finfo(probes.real.dtype).eps
    distinct = (margins > numerical_margin) & (margins >= margin)
    accepted = present & sufficient & distinct
    status = torch.full((len(flat),), EMPTY, dtype=torch.int8, device=probes.device)
    status[present] = BELOW_THRESHOLD
    status[present & sufficient] = AMBIGUOUS
    status[accepted] = ACCEPTED
    status[~valid] = INVALID
    result = flat.clone()
    result[accepted] = bank[ids[accepted, 0]]
    return CleanupResult(
        vectors=result.reshape(probes.shape),
        indices=torch.where(accepted, ids[:, 0], -1).reshape(shape),
        candidates=ids[:, 0].reshape(shape),
        scores=scores.reshape(*shape, 2),
        margins=margins.reshape(shape),
        accepted=accepted.reshape(shape),
        status=status.reshape(shape),
        numerical_margin=numerical_margin,
    )
