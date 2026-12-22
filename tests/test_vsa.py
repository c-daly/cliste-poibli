import math

import pytest
import torch

from cliste.core.context import Context
from cliste.core.givens import Givens, turn
from cliste.core.vsa import (
    ACCEPTED,
    AMBIGUOUS,
    BELOW_THRESHOLD,
    EMPTY,
    INVALID,
    bind,
    bind_path,
    bundle,
    cleanup,
    coordinate_key,
    fit_axis_coordinates,
    qualify,
    unbind,
    unbind_path,
    unqualify,
)
from cliste.codecs.representation import _geometry_basis, spatial_keys
from cliste.codecs.text import SequenceCodebook


def phasors(shape, *, dtype=torch.complex128, seed=731):
    generator = torch.Generator().manual_seed(seed)
    phase = torch.rand(shape, generator=generator, dtype=torch.float64) * (2 * math.pi)
    return torch.polar(torch.ones_like(phase), phase).to(dtype)


def permutation(dim):
    return torch.randperm(dim, generator=torch.Generator().manual_seed(79))


@pytest.mark.parametrize("dtype,tolerance", [(torch.complex64, 2e-6), (torch.complex128, 2e-12)])
def test_continuous_joint_shift_inverse_fractional_and_signed_coordinates(dtype, tolerance):
    bases = torch.randn((3, 4096), generator=torch.Generator().manual_seed(14), dtype=torch.float64)
    # Units are seconds, vertical units, rightward units, explicitly supplied.
    positions = torch.tensor([[1.25, -3.75, 8.5], [-7.5, 0.25, -2.0]], dtype=torch.float64)
    delta = torch.tensor([2.0, 0.0, 2.0], dtype=torch.float64)
    before = coordinate_key(positions, bases, dtype=dtype)
    shift = coordinate_key(delta, bases, dtype=dtype)
    after = coordinate_key(positions + delta, bases, dtype=dtype)
    sequential = bind(
        bind(before, coordinate_key(torch.tensor([2.0, 0, 0]), bases, dtype=dtype)),
        coordinate_key(torch.tensor([0.0, 0, 2]), bases, dtype=dtype),
    )
    torch.testing.assert_close(bind(before, shift), after, rtol=0, atol=tolerance)
    torch.testing.assert_close(sequential, after, rtol=0, atol=tolerance)
    torch.testing.assert_close(unbind(after, shift), before, rtol=0, atol=tolerance)
    torch.testing.assert_close(
        bind(shift, coordinate_key(-delta, bases, dtype=dtype)),
        torch.ones_like(shift),
        rtol=0,
        atol=tolerance,
    )


def test_large_coordinates_keep_double_phase_before_single_precision_cast():
    bases = torch.randn((2, 1024), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    position = torch.tensor([1_000_000.25, -3_000_000.125], dtype=torch.float64)
    delta = torch.tensor([0.5, -0.125], dtype=torch.float64)
    left = bind(coordinate_key(position, bases), coordinate_key(delta, bases))
    right = coordinate_key(position + delta, bases)
    torch.testing.assert_close(left, right, rtol=0, atol=2e-6)
    # Turning off wrapping is explicit and does not silently match that precision.
    unwrapped = coordinate_key(position, bases, phase_wrap=False)
    assert (unwrapped - coordinate_key(position, bases)).abs().max() > 0.01


def test_actual_context_and_native_spatial_adapters_keep_existing_conventions():
    context = Context(Givens(seed=3))
    ticks = torch.tensor([-1_200_000, -17, 0, 200, 1_200_000])
    shared = coordinate_key(ticks[:, None], context.base[None])
    assert torch.equal(shared, context.ahead(ticks))
    # Compare to the original numerical encoding independently of the shared implementation.
    old_phase = torch.remainder(ticks.double()[:, None] * context.base[None], 2 * math.pi).float()
    assert torch.equal(context.ahead(ticks), torch.polar(torch.ones_like(old_phase), old_phase))
    origins = torch.tensor([[0, 0], [48, 96], [-3, 7], [12_345_678, -987_654]])
    _, roles, bases = _geometry_basis(256)
    for scale in (0.5, 1.0, 2.75):
        values = torch.cat(
            (
                origins.double() / 64,
                torch.full((len(origins), 1), math.log2(scale), dtype=torch.float64),
            ),
            dim=1,
        )
        shared = coordinate_key(values, bases, dtype=torch.complex128, phase_wrap=False)
        assert torch.equal(bind(shared, roles[3]), spatial_keys(origins, 256, scale=scale))
        old_angles = values @ bases
        old_keys = torch.polar(torch.ones_like(old_angles), old_angles) * roles[3]
        assert torch.equal(spatial_keys(origins, 256, scale=scale), old_keys)
    assert not torch.allclose(
        spatial_keys(origins[:1], 256) * spatial_keys(origins[1:2], 256),
        spatial_keys(origins[:1] + origins[1:2], 256),
    )  # A displacement must not accidentally include the spatial role twice.


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_positional_turn_keeps_original_unwrapped_precision(dtype):
    base = torch.randn(128, generator=torch.Generator().manual_seed(79), dtype=dtype)
    ticks = torch.tensor([-1_200_001, -17, 0, 9, 1_200_001])
    old_phase = ticks.to(dtype)[:, None] * base[None]
    expected = torch.polar(torch.ones_like(old_phase), old_phase)
    assert torch.equal(turn(base, ticks), expected)
    assert torch.equal(torch.stack([turn(base, int(t)) for t in ticks]), expected)
    codec = SequenceCodebook(dim=128)
    old_phase = ticks.float()[:, None] * codec.position_angles[None]
    expected = torch.polar(torch.ones_like(old_phase), old_phase)
    assert torch.equal(codec.positions(ticks), expected)


def test_bounded_coordinate_fit_preserves_signed_ranges_and_ties_across_chunks():
    generator = torch.Generator().manual_seed(419)
    basis = torch.randn(1, 128, dtype=torch.float64, generator=generator)
    ticks = torch.tensor([[-5, 7], [0, 18]])
    targets = coordinate_key(ticks[..., None], basis)
    spans = [(-7, 9), (0, 18)]
    fit = fit_axis_coordinates(
        targets[..., :64],
        targets,
        basis[:, :64],
        basis,
        spans,
        normalize_fine=True,
        ambiguity_threshold=0.999,
    )
    chunked = fit_axis_coordinates(
        targets[..., :64],
        targets,
        basis[:, :64],
        basis,
        spans,
        normalize_fine=True,
        ambiguity_threshold=0.999,
        candidate_chunk=1,
        probe_chunk=3,
        max_grid_elements=1024,
    )
    assert torch.equal(fit.coordinates, ticks)
    assert torch.equal(chunked.coordinates, ticks)
    torch.testing.assert_close(fit.scores, torch.ones_like(fit.scores))
    assert not fit.ambiguous.any() and not chunked.ambiguous.any()
    # Deliberately erase the coordinate basis: distinct positions now alias.
    basis.zero_()
    alias = fit_axis_coordinates(
        targets[..., :64].new_ones(targets[..., :64].shape),
        torch.ones_like(targets),
        basis[:, :64],
        basis,
        spans,
        normalize_fine=True,
        ambiguity_threshold=0.999,
    )
    assert alias.coordinates.tolist() == [[-7, -7], [0, 0]]
    assert alias.ambiguous.all()


def test_bounded_fit_preserves_two_stage_scores_on_corrupted_and_missing_coordinates():
    rng = torch.Generator().manual_seed(907)
    basis = torch.randn(1, 128, dtype=torch.float64, generator=rng)
    spans = [(-52, 39), (3, 93)]
    ticks = torch.tensor([[-51, 12, 79], [9, 93, -2]])
    angles = torch.remainder(ticks.double()[..., None] * basis[0], 2 * math.pi).float()
    targets = torch.polar(torch.ones_like(angles), angles)
    targets[0, 1] *= phasors((128,), dtype=torch.complex64, seed=21)
    coarse = targets[..., :48]
    radius = 4
    fit = fit_axis_coordinates(
        coarse,
        targets,
        basis[:, :48],
        basis,
        spans,
        radius=radius,
        probe_chunk=7,
        candidate_chunk=2,
        coarse_divisor=48,
        normalize_fine=True,
        ambiguity_threshold=0.999,
    )
    for group, (lo, hi) in enumerate(spans):
        coordinates = torch.arange(lo, hi + 1)
        phase = torch.remainder(coordinates.double()[:, None] * basis[0], 2 * math.pi).float()
        bank = torch.polar(torch.ones_like(phase), phase)
        # Direct, unchunked reference: coarse match followed by the historical
        # pure-band local cosine confirmation, without the common fit function.
        coarse_values = (coarse[group] @ bank[:, :48].conj().T).real / 48
        best, where = coarse_values.max(1)
        for row, center in enumerate(coordinates[where]):
            valid = (coordinates - center).abs() <= radius
            nearby = bank[valid].to(torch.complex128)
            target = targets[group, row].to(torch.complex128)
            similarities = (nearby.conj() * target).real.sum(-1)
            similarities /= nearby.norm(dim=-1) * target.norm()
            similarities.clamp_(-1, 1)
            score, index = similarities.max(0)
            assert fit.coordinates[group, row] == coordinates[valid][index]
            torch.testing.assert_close(fit.scores[group, row], score, atol=1e-12, rtol=0)
            assert bool(fit.ambiguous[group, row]) == bool((similarities >= 0.999).sum() > 1)
        torch.testing.assert_close(fit.coarse_scores[group], best, atol=1e-6, rtol=0)


@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_normalized_coordinate_fit_requires_a_finite_direction(value):
    target = torch.full((1, 1, 3), value, dtype=torch.complex64)
    basis = torch.zeros((1, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="finite nonzero fine targets"):
        fit_axis_coordinates(
            torch.ones_like(target), target, basis, basis, [(0, 5)], normalize_fine=True
        )


def test_bind_preserves_amplitude_and_rejects_nonunitary_inverse():
    content = phasors((3, 128)) * torch.arange(1, 129)
    key = phasors((128,), seed=44)
    torch.testing.assert_close(unbind(bind(content, key), key), content, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="unitary"):
        unbind(content, key * 2)
    assert torch.equal(content, phasors((3, 128)) * torch.arange(1, 129))


def test_bundle_is_a_raw_weighted_sum_and_empty_is_zero():
    terms = phasors((2, 4, 128))
    weights = torch.tensor([2.0, -1.0, 0.5, 3.0], dtype=torch.float64)
    assert torch.equal(bundle(terms, weights=weights), (terms * weights[None, :, None]).sum(1))
    assert torch.equal(bundle(terms), terms.sum(1))
    assert not torch.allclose(bundle(terms).abs(), torch.ones((2, 128), dtype=torch.float64))
    assert torch.equal(bundle(terms[:, :0]), torch.zeros_like(terms[:, 0]))


@pytest.mark.parametrize("depth", [0, 1, 2, 8, 32])
def test_ordered_paths_roundtrip_at_depth_and_preserve_repeated_roles(depth):
    dim = 2048
    roles = phasors((depth, dim))
    if depth > 1:
        roles[1] = roles[0]
    fillers = phasors((3, dim), seed=13) * 3
    perm = permutation(dim)
    before = fillers.clone()
    encoded = bind_path(fillers, roles, perm)
    recovered = unbind_path(encoded, roles, perm)
    torch.testing.assert_close(recovered, fillers, rtol=0, atol=2e-13)
    assert torch.equal(fillers, before)
    assert encoded.data_ptr() != fillers.data_ptr()
    if depth:
        assert not torch.allclose(encoded, bind_path(fillers, roles[:-1], perm))


def test_nested_roles_do_not_flatten_or_commute_and_whole_structure_can_be_filler():
    a, b, c, x, y = phasors((5, 4096))
    perm = permutation(len(x))
    nested = qualify(a, qualify(b, x, perm), perm)
    assert torch.equal(nested, bind_path(x, torch.stack([a, b]), perm))
    recovered = unqualify(unqualify(nested, a, perm), b, perm)
    torch.testing.assert_close(recovered, x, rtol=0, atol=1e-14)
    swapped = bind_path(x, torch.stack([b, a]), perm)
    assert not torch.allclose(nested, swapped)
    assert abs(float((nested * swapped.conj()).real.mean())) < 0.1
    assert not torch.allclose(nested, bind(bind(a, b), x))
    structure = bundle(torch.stack([qualify(a, x, perm), qualify(b, y, perm)]))
    torch.testing.assert_close(unqualify(qualify(c, structure, perm), c, perm), structure)


def test_joint_qualified_request_keeps_subject_reference_and_elapsed_fields_on_spatial_edit():
    dim = 4096
    subject_role, reference_role, elapsed_role, displacement_role, frame_role = phasors((5, dim))
    subject, reference = phasors((2, dim), seed=99)
    frequencies = torch.randn(
        (3, dim), generator=torch.Generator().manual_seed(42), dtype=torch.float64
    )
    perm = permutation(dim)
    elapsed = coordinate_key(torch.tensor([2.0, 0, 0]), frequencies, dtype=torch.complex128)
    right2 = coordinate_key(torch.tensor([0.0, 0, 2]), frequencies, dtype=torch.complex128)
    right3 = coordinate_key(torch.tensor([0.0, 0, 3]), frequencies, dtype=torch.complex128)
    terms = torch.stack(
        [
            qualify(subject_role, subject, perm),
            qualify(reference_role, reference, perm),
            qualify(elapsed_role, elapsed, perm),
            qualify(displacement_role, right2, perm),
        ]
    )
    request = qualify(frame_role, bundle(terms), perm)
    changed = request - qualify(frame_role, terms[3], perm)
    changed = changed + qualify(frame_role, qualify(displacement_role, right3, perm), perm)
    expected = terms.clone()
    expected[3] = qualify(displacement_role, right3, perm)
    torch.testing.assert_close(
        changed, qualify(frame_role, bundle(expected), perm), atol=2e-14, rtol=0
    )
    # Probe recovery still has sibling crosstalk. Explicit cleanup must demonstrate use.
    fields = unqualify(changed, frame_role, perm)
    bank = torch.stack([subject, reference, elapsed, right2, right3])
    probes = torch.stack(
        [
            unqualify(fields, role, perm)
            for role in (subject_role, reference_role, elapsed_role, displacement_role)
        ]
    )
    result = cleanup(probes, bank, threshold=0.4, margin=0.1)
    assert result.indices.tolist() == [0, 1, 2, 4]
    assert torch.equal(result.vectors, bank[[0, 1, 2, 4]])
    assert not torch.allclose(probes, result.vectors)


def test_repeated_filler_attachments_and_noisy_cleanup_do_not_claim_exact_extraction():
    dim = 4096
    roles = phasors((4, dim))
    bank = phasors((8, dim), seed=36)
    perm = permutation(dim)
    fillers = bank[[0, 0, 1, 2]]
    scene = bundle(torch.stack([qualify(r, x, perm) for r, x in zip(roles, fillers)]))
    probes = torch.stack([unqualify(scene, r, perm) for r in roles])
    assert not torch.allclose(probes, fillers)
    answer = cleanup(probes, bank, threshold=0.4, margin=0.2, query_chunk=2, bank_chunk=3)
    assert answer.indices.tolist() == [0, 0, 1, 2]
    assert torch.equal(answer.vectors, fillers)
    strict = cleanup(probes, bank, threshold=0.9, margin=0.2)
    assert not strict.accepted.any()
    assert torch.equal(strict.vectors, probes)


def test_cleanup_noise_and_unknown_boundaries_and_exact_duplicate_tie():
    bank = torch.tensor([[1 + 0j, 0j, 0j], [0j, 1 + 0j, 0j]], dtype=torch.complex128)
    probes = torch.tensor([[1, 0.1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=torch.complex128)
    result = cleanup(probes, bank, threshold=0.6, margin=0.1, query_chunk=1, bank_chunk=1)
    assert result.status.tolist() == [ACCEPTED, AMBIGUOUS, BELOW_THRESHOLD, INVALID]
    assert result.indices.tolist() == [0, -1, -1, -1]
    assert torch.equal(result.vectors[1:], probes[1:])
    duplicate = cleanup(probes[:1], bank[[0, 0]], threshold=0.6, margin=0)
    assert duplicate.status.item() == AMBIGUOUS
    assert duplicate.margins.item() == 0
    invalid = probes.clone()
    invalid[0, 0] = complex(float("nan"), 0)
    invalid[1, 0] = complex(float("inf"), 0)
    result = cleanup(invalid, bank, threshold=0.6, margin=0.1)
    assert result.status.tolist() == [INVALID, INVALID, BELOW_THRESHOLD, INVALID]
    torch.testing.assert_close(result.vectors, invalid, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cleanup_declares_precision_floor_in_addition_to_requested_margin(dtype):
    bank = torch.tensor([[1, 0], [1, 0.00001]], dtype=dtype)
    result = cleanup(bank[0], bank, threshold=0.4, margin=0)
    assert result.numerical_margin == 64 * torch.finfo(bank.real.dtype).eps
    if dtype == torch.complex64:
        assert result.status.item() == AMBIGUOUS
    else:
        assert result.status.item() == ACCEPTED


def test_cleanup_batch_chunks_amplitude_and_empty_singleton_banks():
    bank = phasors((7, 128), seed=46)
    probes = bank[[4, 1, 3, 0]].reshape(2, 2, 128)
    small = cleanup(probes, bank, threshold=0.9, margin=0.1, query_chunk=1, bank_chunk=1)
    large = cleanup(probes, bank, threshold=0.9, margin=0.1, query_chunk=64, bank_chunk=512)
    assert torch.equal(small.indices, torch.tensor([[4, 1], [3, 0]]))
    assert torch.equal(small.indices, large.indices)
    torch.testing.assert_close(small.scores, large.scores, atol=1e-14, rtol=0)
    assert torch.equal(small.vectors, probes)
    singleton = cleanup(probes[0, 0], bank[4:5] * 1e200, threshold=0.9, margin=2)
    assert singleton.accepted.item() and singleton.indices.item() == 0
    assert singleton.margins.item() == torch.inf
    assert torch.equal(singleton.vectors, bank[4] * 1e200)
    tiny = cleanup(probes[0, 0] * 1e-200, bank[4:5], threshold=0.9, margin=0.1)
    assert tiny.accepted.item()
    empty = cleanup(probes, bank[:0], threshold=0.9, margin=0.1)
    assert empty.status.eq(EMPTY).all()
    assert torch.equal(empty.vectors, probes)
    zero_queries = cleanup(probes[:0], bank, threshold=0.9, margin=0.1)
    assert zero_queries.vectors.shape == (0, 2, 128)
    assert zero_queries.scores.shape == (0, 2, 2)


@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([0, 0, 2, 3]),
        torch.tensor([0, 1, 2, 4]),
        torch.tensor([0, 1, 2]),
        torch.arange(4).float(),
    ],
)
def test_invalid_permutations_fail(bad):
    role, filler = phasors((2, 4))
    with pytest.raises(ValueError, match="permutation"):
        qualify(role, filler, bad)


def test_invalid_dtype_dimensions_units_and_cleanup_policy_fail_closed():
    vector = phasors((8,))
    with pytest.raises(ValueError, match="dtype"):
        bind(vector, vector.to(torch.complex64))
    with pytest.raises(ValueError, match="dimensions"):
        unbind(vector, vector[:4])
    with pytest.raises(ValueError, match="unitary"):
        qualify(vector * 2, vector, permutation(8))
    with pytest.raises(ValueError, match="finite"):
        coordinate_key(torch.tensor([float("nan")]), torch.ones((1, 8)))
    with pytest.raises(ValueError, match="axes"):
        coordinate_key(torch.ones(2), torch.ones((1, 8)))
    with pytest.raises(ValueError, match="dtype"):
        coordinate_key(torch.ones(1), torch.ones((1, 8)), dtype=torch.float32)
    with pytest.raises(ValueError, match="weights"):
        bundle(vector[None], weights=torch.ones(1, dtype=torch.float32))
    for policy in (
        dict(threshold=float("nan"), margin=0),
        dict(threshold=0.4, margin=-1),
        dict(threshold=0.4, margin=0, bank_chunk=0),
    ):
        with pytest.raises(ValueError, match="cleanup"):
            cleanup(vector, vector[None], **policy)
    with pytest.raises(ValueError, match="zero"):
        cleanup(vector, torch.zeros_like(vector)[None], threshold=0.4, margin=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA requires host execution binding")
def test_cuda_coordinate_nested_and_cleanup_parity():
    bases = torch.randn((3, 1024), generator=torch.Generator().manual_seed(33), dtype=torch.float64)
    coordinates = torch.tensor([[2.125, -3, 2], [123_456, -0.25, 7.5]], dtype=torch.float64)
    cpu_key = coordinate_key(coordinates, bases)
    gpu_key = coordinate_key(coordinates.cuda(), bases.cuda())
    torch.testing.assert_close(gpu_key.cpu(), cpu_key, rtol=0, atol=1e-6)
    roles = phasors((3, 1024), dtype=torch.complex64)
    bank = phasors((4, 1024), seed=50, dtype=torch.complex64)
    perm = permutation(1024)
    recovered = unbind_path(
        bind_path(bank.cuda(), roles.cuda(), perm.cuda()), roles.cuda(), perm.cuda()
    )
    torch.testing.assert_close(recovered.cpu(), bank, rtol=0, atol=1e-6)
    cpu = cleanup(bank, bank, threshold=0.9, margin=0.1, bank_chunk=2)
    gpu = cleanup(bank.cuda(), bank.cuda(), threshold=0.9, margin=0.1, bank_chunk=2)
    assert torch.equal(cpu.indices, gpu.indices.cpu())
    assert torch.equal(cpu.vectors, gpu.vectors.cpu())
    torch.testing.assert_close(cpu.scores, gpu.scores.cpu(), rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA requires host execution binding")
@pytest.mark.parametrize("near_third", [False, True])
def test_cuda_unequal_chunks_cannot_admit_duplicate_or_near_tied_candidates(near_third):
    phases = torch.rand((2, 16384), generator=torch.Generator().manual_seed(913)) * 6.283185307
    x = torch.polar(torch.ones_like(phases), phases).cuda()
    bank = (-x[0]).repeat(17, 1)
    bank[0] = bank[16] = x[0]
    if near_third:
        # An additional candidate can hide a duplicate from the initial top two.
        bank[1] = x[0] + 1e-7 * x[1]
    query = 0.7 * x[0] + 0.3 * x[1]
    for chunk in (1, 16, 17):
        result = cleanup(query, bank, threshold=0.4, margin=0, query_chunk=1, bank_chunk=chunk)
        assert result.status.item() == AMBIGUOUS
        assert result.indices.item() == -1
        assert torch.equal(result.vectors, query)
        assert result.margins.item() <= result.numerical_margin
