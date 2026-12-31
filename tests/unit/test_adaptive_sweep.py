"""The adaptive frequency sweep on a small dense affine system.

A(ω) = K - ω² M + iω C with real symmetric K, M, C (so A is complex
symmetric, like the driven operator), two right-hand sides i ω b_p and two
outputs l_p · x. K has four eigenvalues whose resonances fall in the band
and the rest far above it, so the response is a rational function with a
handful of poles in band plus a smooth background: the greedy needs a few
samples, never the whole grid.
"""

import dataclasses
import math
import re

import adaptive_toy
import numpy as np
import pytest
import scipy.linalg
from adaptive_reference import per_column_extend, reference_next_sample

import gfem
from gfem._sweep import adaptive
from gfem._sweep.adaptive import (
    AffineSystem,
    AffineTerm,
    ReducedModel,
    _agreement,
    _grid_change,
    _next_sample,
    _widest_gap,
    adaptive_sweep,
)

N = 60
GRID = np.linspace(1.0, 3.0, 201)


def _system(seed=0, damping=0.02, correction=False):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    eigenvalues = np.concatenate([[1.4, 2.9, 4.8, 7.3], rng.uniform(40, 90, N - 4)])
    k = q @ np.diag(eigenvalues) @ q.T
    m = np.eye(N)
    c = damping * np.diag(rng.uniform(0.5, 1.5, N))
    b = rng.standard_normal((N, 2))
    pieces = (k, m, c)
    thetas = (lambda _: 1.0, lambda w: -(w**2), lambda w: 1j * w)

    # a low-rank term U C(ω) Uᵀ with a tabulated-looking coefficient, like a
    # wave port's modal correction (rank two, complex symmetric)
    u = rng.standard_normal((N, 3))
    p_vec = rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))

    def coefficient(w):
        d = np.diag([1.0 / (1 + 1j * w), -0.5j * w])
        return p_vec @ d @ p_vec.T

    corrections = (AffineTerm(u, coefficient),) if correction else ()

    def matrix(w):
        a = sum(t(w) * p for t, p in zip(thetas, pieces, strict=True))
        for term in corrections:
            a = a + term.vectors @ term.coefficients(w) @ term.vectors.T
        return a

    calls = []

    def solve(w, rhs, x0):
        calls.append((w, x0))
        return np.linalg.solve(matrix(w), rhs)

    system = AffineSystem(
        thetas=thetas,
        apply=lambda k_, x: pieces[k_] @ x,
        excitation=(AffineTerm(b, lambda w: 1j * w * np.eye(2)),),
        outputs=(AffineTerm(b, lambda _: np.eye(2)),),
        solve=solve,
        corrections=corrections,
    )

    def exact(w):
        x = np.linalg.solve(matrix(w), 1j * w * b)
        return x, b.T @ x

    return system, exact, calls


def _sweep(system, **kwargs):
    kwargs.setdefault("tolerance", 1e-8)
    kwargs.setdefault("max_samples", 40)
    kwargs.setdefault("memory", 2)
    return adaptive_sweep(system, GRID, **kwargs)


def test_greedy_samples_grid_points_from_the_endpoints_until_converged():
    system, _, _ = _system()
    sweep = _sweep(system)
    assert sweep.converged
    assert sweep.samples[:2] == (0, len(GRID) - 1)
    assert len(set(sweep.samples)) == len(sweep.samples)
    # a rational response with four poles in band: a handful of samples
    assert 4 <= len(sweep.samples) <= 16
    assert math.isinf(sweep.errors[0])
    assert math.isinf(sweep.errors[1])
    # memory: the last two samples confirm convergence
    assert all(e < 1e-8 for e in sweep.errors[-2:])
    assert sweep.errors[-3] >= 1e-8
    # two excitations, Re and Im: up to four basis columns per sample
    assert sweep.basis.shape == (N, sweep.model.size)
    assert sweep.model.size <= 4 * len(sweep.samples)
    np.testing.assert_allclose(
        sweep.basis.T @ sweep.basis, np.eye(sweep.model.size), atol=1e-12
    )


def test_reduced_outputs_match_full_solves_over_the_grid():
    system, exact, _ = _system()
    sweep = _sweep(system)
    worst = max(
        np.abs(sweep.outputs[i] - exact(w)[1]).max() / np.abs(exact(w)[1]).max()
        for i, w in enumerate(GRID)
    )
    assert worst < 1e-8
    # at a sample the reduced field is the full solution
    for i in sweep.samples:
        x, _ = exact(GRID[i])
        field = sweep.basis @ sweep.coordinates[i]
        np.testing.assert_allclose(field, x, atol=1e-11 * np.abs(x).max())


def test_a_low_rank_operator_term_is_projected_with_its_coefficient():
    system, exact, _ = _system(correction=True)
    sweep = _sweep(system)
    assert sweep.converged
    worst = max(
        np.abs(sweep.outputs[i] - exact(w)[1]).max() / np.abs(exact(w)[1]).max()
        for i, w in enumerate(GRID)
    )
    assert worst < 1e-8
    for i in sweep.samples:
        x, _ = exact(GRID[i])
        field = sweep.basis @ sweep.coordinates[i]
        np.testing.assert_allclose(field, x, atol=1e-11 * np.abs(x).max())
    # the reduced model's operator is V^T (A + U C U^T) V
    w = GRID[17]
    v = sweep.basis
    full = v.T @ (
        sum(t(w) * system.apply(k, v) for k, t in enumerate(system.thetas))
        + system.corrections[0].vectors
        @ system.corrections[0].coefficients(w)
        @ (system.corrections[0].vectors.T @ v)
    )
    np.testing.assert_allclose(
        sweep.model.matrix(w), full, atol=1e-12 * np.abs(full).max()
    )


def test_a_conjugated_output_term_projects_like_an_explicit_conjugate():
    system, *_ = _system()
    rng = np.random.default_rng(3)
    v = rng.standard_normal((N, 3)) + 1j * rng.standard_normal((N, 3))
    rows = rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3))
    flagged = AffineTerm(v, lambda _: rows, conjugate=True)
    explicit = AffineTerm(np.conj(v), lambda _: rows)
    models = [
        ReducedModel(dataclasses.replace(system, outputs=(t,)))
        for t in (flagged, explicit)
    ]
    snapshots = rng.standard_normal((N, 2)) + 1j * rng.standard_normal((N, 2))
    for model in models:
        model.extend(snapshots[:, :1])
        model.extend(snapshots[:, 1:])
    np.testing.assert_allclose(
        models[0].outputs[0], models[1].outputs[0], rtol=1e-14, atol=0
    )
    x = rng.standard_normal((N, 2)) + 1j * rng.standard_normal((N, 2))
    np.testing.assert_allclose(
        flagged.project(x), np.conj(v).T @ x, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        flagged.combine(rows.T), np.conj(v) @ rows.T, rtol=1e-14, atol=1e-14
    )


def test_adjoint_loads_join_the_basis_at_every_sample():
    # An output functional g not parallel to the excitation: at a sample the
    # basis holds the solution, but the Galerkin adjoint of g is exact only
    # once A^-1 g is in the basis too.
    system, exact, calls = _system()
    rng = np.random.default_rng(7)
    g = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    picks = (0, 200, 80)
    plain = _sweep(system, samples=picks)
    calls.clear()
    enriched = _sweep(
        dataclasses.replace(system, adjoint_loads=lambda _: g[:, None]),
        samples=picks,
    )
    assert enriched.model.size == plain.model.size + 2 * len(picks)
    # one full solve per sample, the loads as extra right-hand-side columns
    assert len(calls) == len(picks)
    for i in picks:
        w = GRID[i]
        adjoint = np.linalg.solve(system_matrix(system, w).T, g)
        v = enriched.basis
        reduced = v @ np.linalg.solve(enriched.model.matrix(w).T, v.T @ g)
        np.testing.assert_allclose(reduced, adjoint, atol=1e-10 * abs(adjoint).max())
        x, _ = exact(w)
        np.testing.assert_allclose(
            enriched.basis @ enriched.coordinates[i], x, atol=1e-11 * abs(x).max()
        )
    # without the loads the reduced adjoint misses
    v = plain.basis
    w = GRID[80]
    adjoint = np.linalg.solve(system_matrix(system, w).T, g)
    reduced = v @ np.linalg.solve(plain.model.matrix(w).T, v.T @ g)
    assert np.linalg.norm(reduced - adjoint) > 1e-3 * np.linalg.norm(adjoint)


def system_matrix(system, w):
    eye = np.eye(N)
    return sum(t(w) * system.apply(k, eye) for k, t in enumerate(system.thetas))


def test_each_new_sample_starts_from_the_reduced_prediction():
    system, exact, calls = _system()
    sweep = _sweep(system)
    assert [w for w, _ in calls] == [GRID[i] for i in sweep.samples]
    assert calls[0][1] is None
    x0 = calls[-1][1]
    x, _ = exact(calls[-1][0])
    # the last sample confirmed convergence: its guess is already accurate
    assert np.linalg.norm(x0 - x) <= 1e-8 * np.linalg.norm(x)


def test_seeds_are_solved_right_after_the_endpoints_then_the_greedy_resumes():
    system, exact, calls = _system()
    sweep = _sweep(system, seeds=(120, 121, 0))
    # an endpoint among the seeds is not solved twice
    assert sweep.samples[:4] == (0, len(GRID) - 1, 120, 121)
    assert [w for w, _ in calls[:4]] == [GRID[i] for i in sweep.samples[:4]]
    assert len(set(sweep.samples)) == len(sweep.samples)
    # the seeds are measured like any greedy sample
    assert all(np.isfinite(sweep.errors[2:]))
    assert sweep.converged
    np.testing.assert_allclose(sweep.outputs[60], exact(GRID[60])[1], atol=1e-6, rtol=0)


def test_frozen_samples_ignore_the_seeds():
    system, _, _ = _system()
    picks = (100, 0, 200)
    assert _sweep(system, samples=picks, seeds=(120, 121)).samples == picks


def test_frozen_samples_are_solved_as_given_without_greedy():
    system, exact, calls = _system()
    picks = (100, 0, 200, 37)
    sweep = _sweep(system, samples=picks)
    assert sweep.samples == picks
    assert [w for w, _ in calls] == [GRID[i] for i in picks]
    assert math.isinf(sweep.errors[0])
    assert all(np.isfinite(sweep.errors[1:]))
    for i in picks:
        np.testing.assert_allclose(
            sweep.outputs[i], exact(GRID[i])[1], atol=1e-10, rtol=0
        )


def test_the_sample_cap_stops_the_greedy_with_a_warning():
    system, _, _ = _system()
    with pytest.warns(gfem.SweepNotConvergedWarning, match="adaptive_max_samples"):
        sweep = _sweep(system, max_samples=3)
    assert not sweep.converged
    assert len(sweep.samples) == 3


def test_an_exhausted_grid_is_exact_and_converged():
    system, exact, _ = _system()
    grid = GRID[::50]  # five frequencies
    sweep = adaptive_sweep(system, grid, tolerance=1e-12, max_samples=20, memory=5)
    assert sweep.converged
    assert sorted(sweep.samples) == list(range(5))
    for i, w in enumerate(grid):
        np.testing.assert_allclose(sweep.outputs[i], exact(w)[1], rtol=1e-10)


def test_one_frequency_is_one_sample():
    system, exact, _ = _system()
    sweep = adaptive_sweep(system, GRID[:1], tolerance=1e-6, max_samples=20, memory=2)
    assert sweep.samples == (0,)
    assert sweep.converged
    np.testing.assert_allclose(sweep.outputs[0], exact(GRID[0])[1], rtol=1e-10)


def test_a_rank_deficient_interpolation_warns_with_its_own_class():
    # three samples of one unknown span two columns: the interpolation has lost rank
    column = np.ones((1, 1), complex)
    with pytest.warns(gfem.SweepRankDeficientWarning, match="rank-deficient"):
        chosen = _next_sample(1j * GRID[:5], [0, 2, 4], [column] * 3, 1)
    assert chosen in (1, 3)
    assert issubclass(gfem.SweepRankDeficientWarning, UserWarning)
    assert not issubclass(gfem.SweepRankDeficientWarning, gfem.SweepNotConvergedWarning)
    assert issubclass(gfem.UnsampledPixelsWarning, UserWarning)


@pytest.mark.parametrize(
    ("rows", "chosen"),
    [(40, [0, 50, 100, 150, 200]), (2, [0, 40, 80, 120, 160, 200])],
    ids=["wide", "narrow"],
)
def test_the_next_sample_is_the_full_svd_s_choice(rows, chosen):
    # wide: rows 2np far above the samples; narrow: fewer rows than samples, so
    # the thin V^H has fewer rows and the padded sigma path runs
    import warnings

    rng = np.random.default_rng(3)
    z = 1j * GRID
    snapshots = [
        rng.standard_normal((rows, 2)) + 1j * rng.standard_normal((rows, 2))
        for _ in chosen
    ]
    expected, deficient = reference_next_sample(z, chosen, snapshots, rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _next_sample(z, chosen, snapshots, rows)
    warned = any(issubclass(w.category, gfem.SweepRankDeficientWarning) for w in caught)
    assert got == expected
    assert warned == deficient


def test_a_block_extend_builds_the_per_column_basis():
    system, _, _ = _system(correction=True)
    rng = np.random.default_rng(5)
    first = rng.standard_normal((N, 2)) + 1j * rng.standard_normal((N, 2))
    # an exact duplicate column, a column inside DROP of the span, a zero
    # column and independent columns
    second = np.zeros((N, 5), complex)
    second[:, 0] = first[:, 0]
    second[:, 1] = first[:, 1] + 1e-13 * rng.standard_normal(N)
    second[:, 3] = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    second[:, 4] = rng.standard_normal(N)
    new, ref = ReducedModel(system), ReducedModel(system)
    for snapshot in (first, second):
        assert new.extend(snapshot) == per_column_extend(ref, snapshot)
    assert new.size == ref.size
    scale = lambda a: np.abs(a).max()  # noqa: E731
    pairs = [(new.basis, ref.basis)]
    for name in ("operators", "excitation", "outputs", "corrections"):
        pairs += list(zip(getattr(new, name), getattr(ref, name), strict=True))
    for a, b in pairs:
        assert a.shape == b.shape
        assert scale(a - b) <= 1e-13 * scale(b)


# --- the stop rule: the last two models agree over the whole grid --------------
#
# A matched line (its first sixty cosine modes) with five weakly coupled, sharp
# resonators along it. The resonators fall between samples, and far from one the
# model's field changes by less than any tolerance: a run of samples under the
# tolerance does not mean the model has found them.

#: Relative size of the toy solve's error: an iterative solve's leftover, seeded.
SOLVE_ERROR = 1e-6


def _toy(length, *, adjoint_only=False, seed=0, n_line=60, error=SOLVE_ERROR):
    """The matched line and its resonators as an `AffineSystem`.

    A(ω) = K - ω² I + iω C; the excitation and the output couple to both ends
    of the line (the output is the scattering matrix, 2 x 2). Each solve
    carries a seeded relative error of `SOLVE_ERROR` in a random direction.
    With ``adjoint_only`` there is no excitation: the output's adjoint loads
    are the only columns.

    Returns:
        ``(system, matrix, response)``: the full operator and the exact output
        at ω.
    """
    stiffness, identity, damping, ends = adaptive_toy.operators(length, n_line)
    n = len(ends)
    pieces = (stiffness, identity, damping)
    thetas = (lambda _: 1.0, lambda w: -(w**2), lambda w: 1j * w)
    generator = np.random.default_rng(seed)

    def matrix(w):
        return sum(t(w) * p for t, p in zip(thetas, pieces, strict=True))

    def solve(w, rhs, x0):  # noqa: ARG001 - the dense solve needs no guess
        x = np.linalg.solve(matrix(w), rhs)
        e = generator.normal(size=x.shape)
        return x + error * np.linalg.norm(x, axis=0) * e / np.linalg.norm(e, axis=0)

    scale = 2 / np.pi
    out = AffineTerm(ends, lambda _: scale * np.eye(2))
    system = AffineSystem(
        thetas=thetas,
        apply=lambda k_, x: pieces[k_] @ x,
        excitation=()
        if adjoint_only
        else (AffineTerm(ends, lambda w: 1j * w * np.eye(2)),),
        outputs=(out,),
        solve=solve,
        adjoint_loads=(lambda _: scale * ends) if adjoint_only else None,
        measure_loads=adjoint_only,
        size=n,
    )

    def response(w):
        return scale * ends.T @ np.linalg.solve(matrix(w), 1j * w * ends)

    return system, matrix, response


def _poles(model):
    """The complex ω at which the reduced operator ``K - ω² M + iω C`` is singular."""
    k, m, c = (np.asarray(a) for a in model.operators)
    n = k.shape[0]
    zero, eye = np.zeros((n, n)), np.eye(n)
    return scipy.linalg.eigvals(
        np.block([[zero, eye], [k, 1j * c]]), np.block([[eye, zero], [zero, m]])
    )


class _FullModel:
    """The full operators as a model's ``operators`` (for `_poles`)."""

    def __init__(self, system):
        eye = np.eye(system.size)
        self.operators = [system.apply(k, eye) for k in range(3)]


def _streak_reached(errors, tolerance, memory):
    """The sample count at which the old rule (``memory`` errors in a row) stopped."""
    streak = 0
    for k, e in enumerate(errors):
        streak = streak + 1 if e < tolerance else 0
        if streak >= memory:
            return k + 1
    return len(errors)


TOY_CASES = [
    # tolerance, band, line length. Measured with the rule that stops at the
    # streak alone: S off by 0.72 (first), 1.9e-2 (second, tolerance 1e-3).
    pytest.param(0.02, (0.7, 1.3), 2.0, id="loose-wide"),
    pytest.param(1e-3, (0.9, 1.3), 3.3, id="tight-narrow"),
]


def _toy_sweep(length, band, **kwargs):
    grid = np.linspace(*band, 401)
    system, matrix, response = _toy(length)
    kwargs.setdefault("max_samples", 60)
    kwargs.setdefault("memory", 2)
    return grid, matrix, response, adaptive_sweep(system, grid, **kwargs)


@pytest.mark.parametrize(("tolerance", "band", "length"), TOY_CASES)
def test_a_sweep_converges_only_when_the_last_two_models_agree_over_the_grid(
    tolerance, band, length
):
    grid, _, response, sweep = _toy_sweep(length, band, tolerance=tolerance)
    assert sweep.converged
    exact = np.array([response(w) for w in grid])
    # S within the tolerance of the exact response on the whole grid. The last
    # change is no bound of the model's error (a further sample could still
    # move it), so the margin is measured: the agreement check follows the
    # resonators, and S is within 1e-9 here (seed 0; seeds 0-11 stay below
    # 4e-8), far under every case's tolerance
    assert np.abs(sweep.outputs - exact).max() <= tolerance
    # every resonator has a pole of the reduced model within half its
    # linewidth: the exact pole nearest the resonator's frequency sits at
    # ω0 - i g, the linewidth is 2 g
    system, _, _ = _toy(length)
    exact_poles = _poles(_FullModel(system))
    poles = _poles(sweep.model)
    for f in adaptive_toy.RESONATORS:
        pole = exact_poles[np.argmin(np.abs(exact_poles - f))]
        assert np.abs(poles - pole).min() <= abs(pole.imag)


def _fields(matrix, load, basis, grid):
    """Full-length fields of the Galerkin model on ``basis``: ``V (Vᵀ A V)⁻¹ Vᵀ b``.

    Dense and independent of the sweep's reduced operators. A is complex
    symmetric, so the adjoint's solve is the excitation's.
    """
    return np.array(
        [
            basis @ np.linalg.solve(basis.T @ matrix(w) @ basis, basis.T @ load(w))
            for w in grid
        ]
    )


def _last_change(length, grid, samples, *, adjoint_only):
    """The change from the model of all but the last sample to that of ``samples``.

    The models are rebuilt by frozen sweeps (the toy's seeded errors repeat on
    the same calls) and compared as full-length fields, so no leading-block
    embedding is involved: the largest over the columns of the relative l2
    difference, 0 at the sampled frequencies.
    """
    models = []
    for chosen in (samples, samples[:-1]):
        system, matrix, _ = _toy(length, adjoint_only=adjoint_only)
        models.append(
            adaptive_sweep(
                system, grid, tolerance=1, max_samples=60, memory=1, samples=chosen
            ).basis
        )
    ends = system.outputs[0].vectors  # the excitation's and the adjoint's load
    new, old = (
        _fields(
            matrix,
            (lambda _: ends) if adjoint_only else (lambda w: 1j * w * ends),
            basis,
            grid,
        )
        for basis in models
    )
    change = (np.linalg.norm(new - old, axis=1) / np.linalg.norm(new, axis=1)).max(1)
    change[list(samples)] = 0.0
    return change


@pytest.mark.parametrize("adjoint_only", [False, True], ids=["excitation", "adjoint"])
def test_the_first_sample_of_the_check_is_where_the_last_two_models_differ_most(
    adjoint_only,
):
    # adjoint_only: no excitation column, the check reads the outputs' adjoints
    length, band, tolerance, memory = 2.0, (0.7, 1.3), 0.02, 2
    grid = np.linspace(*band, 401)
    system, _, _ = _toy(length, adjoint_only=adjoint_only)
    sweep = adaptive_sweep(
        system, grid, tolerance=tolerance, max_samples=60, memory=memory
    )
    assert sweep.converged
    reached = _streak_reached(sweep.errors, tolerance, memory)
    # the check refused where the rule that stops at the streak would have stopped
    assert len(sweep.samples) > reached
    change = _last_change(
        length, grid, sweep.samples[:reached], adjoint_only=adjoint_only
    )
    chosen = sweep.samples[reached]
    assert chosen == int(np.argmax(change))
    # the check refused: the change there is above the tolerance, and the
    # choice is no near tie (the dense solves round at 1e-12 relative)
    ranked = np.sort(change)
    assert change[chosen] >= tolerance
    assert ranked[-2] <= ranked[-1] * (1 - 1e-9)


def test_a_cap_reached_with_the_streak_but_without_agreement_warns_with_the_change():
    length, band, tolerance, memory = 2.0, (0.7, 1.3), 0.02, 2
    grid = np.linspace(*band, 401)
    system, _, _ = _toy(length)
    free = adaptive_sweep(
        system, grid, tolerance=tolerance, max_samples=60, memory=memory
    )
    reached = _streak_reached(free.errors, tolerance, memory)
    system, _, _ = _toy(length)
    with pytest.warns(gfem.SweepNotConvergedWarning) as caught:
        capped = adaptive_sweep(
            system, grid, tolerance=tolerance, max_samples=reached, memory=memory
        )
    assert not capped.converged
    assert capped.samples == free.samples[:reached]
    (text,) = (str(w.message) for w in caught)
    assert "adaptive_max_samples" in text
    found = re.search(
        r"differ by ([\d.e+-]+) .* at ([\d.e+-]+) Hz against adaptive_tolerance=0.02",
        text,
    )
    assert found, text
    change = _last_change(length, grid, capped.samples, adjoint_only=False)
    index = int(np.argmax(change))
    # the message prints three significant digits of the change and six of the
    # frequency (omega / 2 pi)
    assert float(found[1]) == pytest.approx(change[index], rel=5e-3)
    assert float(found[2]) == pytest.approx(grid[index] / (2 * math.pi), rel=1e-5)


def test_frozen_samples_converge_only_with_the_agreement_of_their_last_two_models():
    length, band, tolerance, memory = 2.0, (0.7, 1.3), 0.02, 2
    grid = np.linspace(*band, 401)
    system, matrix, _ = _toy(length)
    greedy = adaptive_sweep(
        system, grid, tolerance=tolerance, max_samples=60, memory=memory
    )
    assert greedy.converged

    def frozen(samples):
        fresh, _, _ = _toy(length)  # the same seeded errors on the same calls
        return adaptive_sweep(
            fresh,
            grid,
            tolerance=tolerance,
            max_samples=60,
            memory=memory,
            samples=samples,
        )

    again = frozen(greedy.samples)
    assert again.converged
    assert again.samples == greedy.samples
    # the same samples in the same order are the same operations
    np.testing.assert_allclose(again.outputs, greedy.outputs, rtol=0, atol=1e-12)
    # the samples at which the old rule stopped: the errors are under the
    # tolerance, the models do not agree
    reached = _streak_reached(greedy.errors, tolerance, memory)
    assert reached < len(greedy.samples)
    early = frozen(greedy.samples[:reached])
    assert not early.converged
    assert early.samples == greedy.samples[:reached]
    ends = system.outputs[0].vectors
    fields = _fields(matrix, lambda w: 1j * w * ends, early.basis, grid)
    reduced = 2 / np.pi * np.einsum("nj,fnk->fjk", ends, fields)
    # the reduced model's solve in two ways: the dense Galerkin solve and the
    # sweep's, both within conditioning (<= Q = 1e4 near a resonance) times
    # round-off (1e-16, a few operations): below 1e-10 of an output of size 1
    np.testing.assert_allclose(early.outputs, reduced, rtol=0, atol=1e-8)


@pytest.mark.parametrize("memory", [2, 3])
def test_a_smooth_sweep_takes_at_most_one_sample_beyond_the_streak(memory):
    # Four broad poles and a smooth background: once the model predicts a run of
    # samples to 1e-8 it is the field's model, and the check passes on its first
    # asking. Measured: no sample beyond the streak for 5 seeds and memories 2 and 3
    # (8 to 10 samples); the allowance of one is the rule's cost at worst when a
    # check finds a frequency the run missed.
    for seed in range(3):
        system, _, _ = _system(seed=seed)
        sweep = _sweep(system, memory=memory)
        assert sweep.converged
        reached = _streak_reached(sweep.errors, 1e-8, memory)
        assert len(sweep.samples) <= reached + 1


def test_a_nan_in_the_adjoint_part_alone_counts_as_the_largest_change():
    system, _, _ = _system()
    loads = np.random.default_rng(3).standard_normal((N, 2))
    system = dataclasses.replace(
        system, adjoint_loads=lambda _: loads, measure_loads=True
    )
    sweep = _sweep(system, tolerance=1e-3)
    model = sweep.model
    n_old = model.size - 2
    clean, _ = _grid_change(model, GRID, n_old, None)
    assert np.isfinite(clean).all()
    # only the outputs' reduced blocks, which carry the adjoints, turn NaN: the
    # excitation part stays finite and below the NaN-free change
    model.outputs = [np.full_like(r, np.nan) for r in model.outputs]
    change, _ = _grid_change(model, GRID, n_old, None)
    assert np.isnan(change).all()
    worst, index, _ = _agreement(model, GRID, [n_old, model.size], [], None)
    assert worst == math.inf
    assert index == 0


def _toy_with_loads(*, nan_row):
    """The toy with measured adjoint loads, optionally with a third output row of NaN.

    The row has NaN coefficients, as the output of an unexcited port without a
    resistance has (its 1/sqrt(2 r) is not finite): the output reads NaN by
    design and has no adjoint to follow.
    """
    system, _, _ = _toy(3.3)
    ends = system.outputs[0].vectors
    scale = 2 / np.pi
    rows = np.vstack([scale * np.eye(2), np.full((1, 2), np.nan)])
    out = AffineTerm(
        ends, (lambda _: rows) if nan_row else system.outputs[0].coefficients
    )
    return dataclasses.replace(
        system,
        outputs=(out,),
        adjoint_loads=lambda _: scale * ends,
        measure_loads=True,
    )


def test_an_output_with_non_finite_coefficients_has_no_adjoint_to_follow():
    grid = np.linspace(0.9, 1.3, 401)
    kwargs = {"tolerance": 1e-3, "max_samples": 60, "memory": 2}
    clean = adaptive_sweep(_toy_with_loads(nan_row=False), grid, **kwargs)
    nan = adaptive_sweep(_toy_with_loads(nan_row=True), grid, **kwargs)
    assert clean.converged
    assert nan.converged
    # the NaN row changes neither the greedy's choices nor the check: the
    # solves repeat (same seeded generator, same shapes), so the samples are
    # the same ones
    assert nan.samples == clean.samples
    assert np.isnan(nan.outputs[:, 2]).all()
    # the other rows run the same operations on the same columns: equal to
    # round-off, not bitwise, as the row count changes the BLAS blocking
    # (a few eps of a field of order 1, and the 1e-6 solve error is shared)
    assert np.abs(nan.outputs[:, :2] - clean.outputs).max() <= 1e-12
    # frozen samples reach the same verdict
    frozen = {**kwargs, "samples": clean.samples}
    assert adaptive_sweep(_toy_with_loads(nan_row=True), grid, **frozen).converged


# --- the sample that completes the streak goes to the widest gap ---------------------


def test_the_widest_gap_takes_the_unsampled_frequency_nearest_its_middle():
    omegas = np.arange(11.0)
    # gaps 0-2, 2-9 (the widest) and 9-10 (no point inside): the middle of 2-9
    # is 5.5, and 5 and 6 are equally near, so the lower one wins
    assert _widest_gap(omegas, [0, 2, 9, 10]) == 5
    # the order of the samples is free
    assert _widest_gap(omegas, [10, 9, 2, 0]) == 5


def test_the_widest_gap_is_one_in_frequency_not_in_grid_points():
    # six points below 1 and two between 1 and 100: the gap 1-100 holds fewer
    # points and is far wider; its middle is 50.5, nearer to 40 than to 70
    omegas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 40.0, 70.0, 100.0])
    assert _widest_gap(omegas, [0, 6, 9]) == 7


def test_the_widest_gap_follows_the_frequencies_whatever_the_order_of_the_grid():
    ordered = np.array([0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0])
    shuffled = ordered[[3, 6, 0, 5, 2, 4, 1]]
    samples = [int(np.flatnonzero(shuffled == w)[0]) for w in (0.0, 3.0, 10.0)]
    # the widest gap is 3-10, its middle 6.5, and 8 is the nearest point
    assert shuffled[_widest_gap(shuffled, samples)] == 8.0


def test_a_gap_without_an_unsampled_frequency_does_not_count():
    omegas = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 13.0])
    # samples 0, 2, 10, 13: the gap 2-10 is the widest and holds no point; of
    # the others, 10-13 (width 3) beats 0-2 (width 2), its middle 11.5 is
    # equally near 11 and 12, and the lower index wins
    assert _widest_gap(omegas, [0, 2, 3, 6]) == 4


def test_the_lowest_of_two_equal_gaps_wins():
    omegas = np.arange(7.0)
    assert _widest_gap(omegas, [0, 3, 6]) == 1


def test_no_gap_holds_an_unsampled_frequency_when_every_point_is_sampled():
    assert _widest_gap(np.arange(4.0), [0, 1, 2, 3]) is None


@pytest.fixture
def plain_line(monkeypatch):
    """The toy line without its resonators: a long line whose response is smooth."""
    monkeypatch.setattr(adaptive_toy, "RESONATORS", ())
    monkeypatch.setattr(adaptive_toy, "POSITIONS", ())


def _long_line_sweep(**kwargs):
    # exact solves: with a solve error each sample adds a direction of its own
    # and the samples cannot cluster without effect
    grid = np.linspace(0.1, 1.3, 401)
    system, _, response = _toy(20, error=0.0)
    sweep = adaptive_sweep(system, grid, tolerance=1e-3, max_samples=60, **kwargs)
    exact = np.array([response(w) for w in grid])
    return sweep, np.abs(sweep.outputs - exact).max()


@pytest.mark.usefixtures("plain_line")
def test_a_long_line_is_right_when_the_streaks_last_sample_goes_to_the_widest_gap(
    monkeypatch,
):
    # agreement alone: the samples cluster, the last sample of the streak adds
    # nothing to the basis, the check compares the model with itself, and the
    # sweep converges with S off by 2.0 (measured; the bound is far under that)
    with monkeypatch.context() as patch:
        patch.setattr(adaptive, "_widest_gap", lambda *_: None)
        sweep, error = _long_line_sweep(memory=2)
    assert sweep.converged
    assert error > 0.5
    sweep, error = _long_line_sweep(memory=2)
    assert sweep.converged
    # measured 3e-14; the tolerance bounds a relative change of the field and
    # S is at most 1 here
    assert error <= 1e-3


def _spied_sweep(monkeypatch, *, memory, seeds=(), tolerance=1e-3):
    calls = []
    real = adaptive._widest_gap

    def spy(omegas, chosen):
        index = real(omegas, chosen)
        calls.append((list(chosen), index))
        return index

    monkeypatch.setattr(adaptive, "_widest_gap", spy)
    grid = np.linspace(0.7, 1.3, 201)
    system, _, _ = _toy(2.0)
    sweep = adaptive_sweep(
        system, grid, tolerance=tolerance, max_samples=60, memory=memory, seeds=seeds
    )
    return sweep, calls


def test_memory_one_never_places_a_sample_in_the_widest_gap(monkeypatch):
    sweep, calls = _spied_sweep(monkeypatch, memory=1)
    assert sweep.converged
    assert not calls


@pytest.mark.parametrize("memory", [2, 3])
def test_the_sample_that_completes_the_streak_is_the_widest_gap_s(monkeypatch, memory):
    tolerance = 1e-3
    sweep, calls = _spied_sweep(monkeypatch, memory=memory, tolerance=tolerance)
    assert calls
    for chosen, index in calls:
        k = len(chosen)
        # one sample short of the streak: the last memory - 1 errors are below
        # the tolerance and the one before is not (the endpoints' is infinite)
        assert all(e < tolerance for e in sweep.errors[k - memory + 1 : k])
        assert not sweep.errors[k - memory] < tolerance
        # the sample taken is the one the gap names
        assert sweep.samples[k] == index
        assert index not in chosen


def test_seeds_are_solved_before_the_widest_gap_is_asked(monkeypatch):
    seeds = (50, 100, 150)
    sweep, calls = _spied_sweep(monkeypatch, memory=2, seeds=seeds)
    assert sweep.samples[2:5] == seeds
    assert calls
    for chosen, _ in calls:
        assert set(seeds) <= set(chosen)


@pytest.mark.usefixtures("plain_line")
@pytest.mark.parametrize("memory", [2, 3])
def test_close_seeds_do_not_complete_the_streak_before_the_widest_gap_is_asked(
    monkeypatch, memory
):
    calls = []
    real = adaptive._widest_gap

    def spy(omegas, chosen):
        index = real(omegas, chosen)
        calls.append((list(chosen), index))
        return index

    monkeypatch.setattr(adaptive, "_widest_gap", spy)
    # exact solves, and spread seeds first so that the three close ones at the
    # end are predicted by the model (errors 1e-4, 3e-8, 2e-11 measured, all
    # under the tolerance): counted in the run they completed it, and the sweep
    # stopped on the agreement of two models that differ by nothing, without a
    # sample in the widest gap
    spread = tuple(int(i) for i in np.linspace(5, 395, 14))
    seeds = (*spread, 100, 101, 102)
    grid = np.linspace(0.1, 1.3, 401)
    system, _, _ = _toy(10, error=0.0)
    sweep = adaptive_sweep(
        system, grid, tolerance=1e-3, max_samples=80, memory=memory, seeds=seeds
    )
    after = 2 + len(seeds)
    assert all(e < 1e-3 for e in sweep.errors[after - 3 : after])
    assert len(sweep.samples) > after
    assert tuple(calls[0][0]) == sweep.samples[:after]
    assert sweep.samples[after] == calls[0][1]
