r"""The field estimator on periodic cells: a Floquet grating and a Bloch slab.

F2 (`periodic_cases.f2`: an eps 4 lamellar grating on an eps 2.25 substrate,
two periodic pairs, Floquet ports on both faces) is excited through its
specular TE order at a fixed incidence angle theta. The field is solved at
order p and, on the same mesh, at order p + 2; the true error is the distance
of the two in the estimator's norm,

.. math::

    \|\nabla\times e\|^2 + k_0^2\,\|\sqrt{\varepsilon_r}\,e\|^2,

relative to the order-p field's, integrated by a collapsed Gauss rule of 4
points per direction. The integrand is a polynomial of degree 2(p + 2) (the
mass term $|e_{ref}|^2$; 8 at p = 2, 10 at p = 3) times a piecewise-constant
weight, so the rule is not exact; it is chosen by measured sensitivity: the
effectivity moved by under 1 % from 4 to 5 points in `test_open_estimate`,
whose rule this is.

Each case's effectivity (estimate over true error) must lie in the field band
(0.9, 1.8), as the field estimates of the open cases do. Measured (ostau,
1 thread, direct), 576 tets (cells (4, 2, 2, 2, 2)):

    theta 25 deg, order 2    1.168
    theta  0 deg, order 2    1.188 (k = 0: the real recovery)
    theta 50 deg, order 2    1.161
    theta 25 deg, order 3    1.244

and on the Bloch wave-port slab (768 tets, order 2, order 4 reference): 1.164.

The Bloch wave-port slab is `bloch_port_cases.slab_model` (lossy
`MaterialField` permittivities, wave ports on two faces, PEC walls) under the
wave vector `bloch_port_cases.K`; its norm weights the energy by the modulus
of the permittivity, as the estimator does.
"""

import math

import bloch_port_cases as bpc
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const
from scipy.special import roots_jacobi

import gfem
from gfem._engine.coefficients import element_values
from gfem._refine import refine_model

CELLS = (4, 2, 2, 2, 2)
#: The band of every field estimate's effectivity.
FIELD_BAND = (0.9, 1.8)
#: The convergence rate of the estimate over three all-marked bisections (h/2).
RATE_BAND = (1.4, 2.1)
#: All-marked twin bisections of the drop test. Three (4608 tetrahedra, h/2)
#: measured a rate 1.74 but the order-4 reference solve peaked at 6.3 GB and
#: took 5 minutes; two (2304 tetrahedra) take 107 s and 4.0 GB. Measured over
#: two: estimates 0.0750, 0.0561, 0.0329 (rate 1.78), effectivities 1.168 and
#: 1.264 (change +8.2 %).
BISECTIONS = 2


def _options(p: int) -> gfem.SolverOptions:
    return gfem.SolverOptions(order=p, linear_solver="direct", threads=1)


def _gauss(mesh: gfem.Mesh, n: int = 4) -> tuple[np.ndarray, np.ndarray, int]:
    """Points, weights and points per tetrahedron of a collapsed Gauss rule."""
    (a, wa), (b, wb), (c, wc) = (roots_jacobi(n, alpha, 0) for alpha in (2, 1, 0))
    u, v, w = np.meshgrid((a + 1) / 2, (b + 1) / 2, (c + 1) / 2, indexing="ij")
    weights = np.einsum("i,j,k->ijk", wa / 8, wb / 4, wc / 2).ravel()
    reference = np.stack(
        [u.ravel(), ((1 - u) * v).ravel(), ((1 - u) * (1 - v) * w).ravel()], axis=1
    )
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)]
    edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    volume = np.abs(np.linalg.det(edges))
    points = corners[:, None, 0] + np.einsum("tij,qj->tqi", edges, reference)
    return points.reshape(-1, 3), (volume[:, None] * weights).ravel(), len(weights)


def _true_error(model, result, reference, column) -> float:
    """Relative distance of the order-p field to the reference, in the energy norm."""
    f = float(result.frequency[0])
    x, w, per = _gauss(model.mesh)
    omega = 2 * math.pi * f
    k = omega / const.c
    eps = np.repeat(np.abs(np.asarray(element_values(model, "eps_r"))), per)

    def read(res):
        field = res.e_field(f, column)
        return (
            np.asarray(field.at(x)),
            -1j * omega * np.asarray(field.b().at(x)),
        )

    def norm(e, c):
        return float(
            np.sum(
                w
                * (
                    np.sum(np.abs(c) ** 2, axis=1)
                    + k**2 * eps * np.sum(np.abs(e) ** 2, axis=1)
                )
            )
        )

    e, c = read(result)
    e0, c0 = read(reference)
    return math.sqrt(norm(e - e0, c - c0) / norm(e, c))


def _f2_effectivity(directory, theta, p, cells=CELLS) -> float:
    model = pc.f2(pc.f2_mesh(directory, cells=cells))
    k = model.bloch_wave_vector(
        "z_max", pc.F1_FREQUENCY, theta=math.radians(theta), phi=0.0
    )
    problem = gfem.Driven(
        [pc.F1_FREQUENCY], excite=["R0,0_TE"], wave_vector=k, keep_fields=True
    )
    result = gfem.solve(model, problem, options=_options(p))
    reference = gfem.solve(model, problem, options=_options(p + 2))
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    assert estimate.kind == "field"
    return estimate.value / _true_error(model, result, reference, "R0,0_TE")


@pytest.mark.parametrize(("theta", "p"), [(25.0, 2), (0.0, 2), (50.0, 2), (25.0, 3)])
def test_the_field_effectivity_on_a_floquet_grating(tmp_path, theta, p):
    effectivity = _f2_effectivity(tmp_path, theta, p)
    low, high = FIELD_BAND
    assert low <= effectivity <= high, (theta, p, effectivity)


def test_the_field_effectivity_on_a_bloch_wave_port_slab(tmp_path):
    model = bpc.slab_model(bpc.slab_mesh(tmp_path))
    problem = gfem.Driven(
        frequency=bpc.F0, wave_vector=bpc.K, excite=["p1"], keep_fields=True
    )
    result = gfem.solve(model, problem, options=_options(2))
    reference = gfem.solve(model, problem, options=_options(4))
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    effectivity = estimate.value / _true_error(model, result, reference, "p1")
    low, high = FIELD_BAND
    assert low <= effectivity <= high, effectivity


def _f2_cycle(model, p):
    """The solved order-p result of F2 at 25 degrees, and its field estimate."""
    k = model.bloch_wave_vector(
        "z_max", pc.F1_FREQUENCY, theta=math.radians(25.0), phi=0.0
    )
    problem = gfem.Driven(
        [pc.F1_FREQUENCY], excite=["R0,0_TE"], wave_vector=k, keep_fields=True
    )
    result = gfem.solve(model, problem, options=_options(p))
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    return problem, result, estimate.value


@pytest.mark.filterwarnings("ignore:Propagating order")
def test_the_field_estimate_of_a_floquet_grating_drops_under_refinement(tmp_path):
    model = pc.f2(pc.f2_mesh(tmp_path))
    estimates, effectivities = [], []
    for cycle in range(BISECTIONS + 1):
        problem, result, value = _f2_cycle(model, 2)
        estimates.append(value)
        if cycle in (0, BISECTIONS):
            reference = gfem.solve(model, problem, options=_options(4))
            effectivities.append(
                value / _true_error(model, result, reference, "R0,0_TE")
            )
        if cycle < BISECTIONS:
            model, _ = refine_model(model, np.ones(len(model.mesh.tetrahedra), bool))
    # every bisection halves the volume of a tetrahedron, so h shrinks by
    # 2^(1/3) each: the rate in h is 3 log2(ratio) / bisections
    assert np.all(np.diff(estimates) < 0), estimates
    rate = 3 * math.log2(estimates[0] / estimates[-1]) / BISECTIONS
    assert RATE_BAND[0] < rate < RATE_BAND[1], (rate, estimates)
    change = effectivities[1] / effectivities[0] - 1
    # Each level sits in the field band, and the effectivity drifts by +8.2 %
    # over the bisections (measured: the estimate is still pre-asymptotic at 576
    # tets). A broken pairing at the seams reads 7-20 % low per element there
    # and is not shift invariant, so it lands the effectivity under the band
    # or moves it by more than the pre-asymptotic drift; 0.15 leaves a margin
    # of about 1.8 over the measured drift.
    for effectivity in effectivities:
        assert FIELD_BAND[0] < effectivity < FIELD_BAND[1], effectivities
    assert abs(change) < 0.15, effectivities


#: `refine_mesh`'s tolerance on F2, order 2, 25 degrees; cycle 0's estimate is
#: 0.0750 (576 tetrahedra) and the loop stops at cycle 2 with 0.0469 (972).
REFINE_TOLERANCE = 0.05
#: How far the refined S00 may sit from the reference, in multiples of the
#: input mesh's distance. The estimate is of the field in the energy norm and
#: S00 is a functional of it, whose error is not monotone in it: measured,
#: |S00 - S00_ref| is 1.099e-3 on the input mesh and 1.123e-3 on the refined
#: one (ratio 1.02), both about the p = 2 discretization level. The gate is 2,
#: which a broken pairing (an O(1) error in S) fails and the measured ratio
#: passes by a factor 2.
S_RATIO = 2.0


@pytest.mark.filterwarnings("ignore:Propagating order")
def test_refine_mesh_brings_a_floquet_grating_to_its_tolerance(tmp_path):
    def problem(model):
        k = model.bloch_wave_vector(
            "z_max", pc.F1_FREQUENCY, theta=math.radians(25.0), phi=0.0
        )
        return gfem.Driven([pc.F1_FREQUENCY], excite=["R0,0_TE"], wave_vector=k)

    def s00(model, result_or_none, p):
        result = result_or_none or gfem.solve(
            model, problem(model), options=_options(p)
        )
        return complex(result.s["R0,0_TE", "R0,0_TE"][0])

    model = pc.f2(pc.f2_mesh(tmp_path))
    fine = pc.f2(pc.f2_mesh(tmp_path, cells=pc.F2_FINE_CELLS))
    reference = s00(fine, None, 3)
    refinement = gfem.refine_mesh(
        model, problem(model), tolerance=REFINE_TOLERANCE, options=_options(2)
    )
    assert refinement.stop == "tolerance"
    assert refinement.converged
    assert refinement.cycles[0].estimate > REFINE_TOLERANCE
    assert refinement.estimate.value <= REFINE_TOLERANCE
    # the refined model was rebuilt by `Model`, which re-pairs every pair
    assert len(refinement.model._periodic) == len(model._periodic) == 2
    assert len(refinement.model.mesh.tetrahedra) > len(model.mesh.tetrahedra)
    before = abs(s00(model, None, 2) - reference)
    after = abs(s00(refinement.model, refinement.result, 2) - reference)
    assert after <= S_RATIO * before, (before, after)
