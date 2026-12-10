"""The field estimator on a point dipole near a dielectric block.

A dipole's field is singular at its position and has no finite energy, so the
estimate and the true error are both measured outside its source ball: the
sphere about the dipole through the farthest vertex of the tetrahedra holding
it, whose tetrahedra (any vertex in the ball) carry no indicator and no
energy. The model is the unit cube of air (1 um, the vacuum wavelength is
1 um) closed by first-order absorbing walls, a block of eps_r 3 in its middle
third and an electric dipole in the air 0.2 um from the block. The true error is
the distance of the solve to an order p + 2 solve on the same mesh, in the
estimator's norm, || curl e ||^2 + k^2 || e ||^2_eps, over the tetrahedra
outside the ball, relative to the field's; a Gauss rule exact to degree 11
integrates it (the integrand has degree at most 2 (p + 2) = 10).

The source ball follows the mesh: on the uniform meshes below its radius falls
with the cell size, so the estimate does not fall with h (the near field,
whose energy dominates, is measured at a radius that shrinks with h). The
rate check therefore fixes the radius at the coarsest mesh's, as
`refine_mesh` does on its input mesh, through the kernel's cache.

Measured (direct, ostau, 1 thread; cells per um 3, 6; the estimate is
`gfem.error_estimate`, the radius that of each mesh):

    order 2, effectivity                1.03, 1.26 (162, 1296 tets)
    order 3, effectivity                1.17, 1.79

Measured, radius fixed at the 162-tetrahedron mesh's (0.24 um):

    estimate, 3, 6, 12 cells per um     0.236, 0.0828, 0.0281
    observed rate                       1.51, 1.56 (the order is 2)
    true error, 3, 6 cells per um       0.229, 0.0718 (rate 1.67)
    effectivity                         1.03, 1.15

The rate stays under the order: the near field outside the ball varies on the
scale of the ball's radius, not yet resolved at these meshes.

`refine_mesh` marks a source ball whole when its shell's largest indicator
(the tetrahedra around it) would be marked, the ball one entry of the
Dörfler sum: the dipole's load on cells of the ball's size limits the field
outside it, which no indicator outside sees. From 162 tetrahedra, radius
fixed, order 2 (true error in the estimator's norm, DOFs of the solve):

    tetrahedra  DOFs    estimate  true    effectivity
    162         1314    0.236     0.229   1.03
    252         1884    0.203     0.168   1.20
    392         2856    0.153     0.147   1.04
    746         5224    0.113     0.120   0.94
    1296        8786    0.0793    0.0770  1.03
    2204        14968   0.0598    0.0535  1.12

    uniform, cells per um 4, 5, 6, 7
    384         2936    0.175     0.172   1.02
    750         5530    0.120     0.106   1.12
    1296        9324    0.0828    0.0718  1.15
    2058        14546   0.0779    0.0678  1.15

At matched DOFs the adaptive meshes are within 13 % of the uniform ones on
the way (above them at 5224 and 8786 DOFs) and 21 % under at the end. A
ball never marked (indicator zero) stalls: 1860 tetrahedra reach an
estimate of 0.060 for a true error of 0.0975 (effectivity 0.62). A copy of
the shell's largest indicator on each tetrahedron of the ball, so that the
ball weighs its count of tetrahedra in the Dörfler sum, keeps the
effectivity (1.02 to 1.20) but gives the ball half the mesh (1536 of 2930
tetrahedra) and a true error of 0.089 on 10560 DOFs, above the uniform
mesh's 0.0718 on 9324. Marking the balls by a size ratio to their shell
(no larger than 1 or 2 times its smallest tetrahedron) lets the effectivity
fall to 0.82 and 0.63.
"""

import itertools
import math

import numpy as np
import pml_cases as pc
import pytest
import scipy.constants as const
from scipy.special import roots_jacobi

import gfem
from gfem._engine import estimate as kernels

AIR = gfem.Material()
BLOCK = gfem.Material(eps_r=3.0)
POSITION = (0.13e-6, 0.41e-6, 0.87e-6)
DIPOLE = gfem.ElectricDipole("d", position=POSITION, moment=(0.3e-30, 0.5e-30, 1e-30))
UM = 1e-6

#: Asserted effectivity at order 2 and 3 (measured above, with margin; the
#: order-3 band is that of the repository's other order-3 cases).
EFFECTIVITY = {2: (0.9, 1.8), 3: (0.9, 2.0)}
#: The observed rate of the estimate on the fixed ball, from 3 to 6 and 6 to 12
#: cells per um: measured 1.51 and 1.56, order 2 (see the docstring).
RATE = (1.3, 1.8)


def _gauss_points(mesh, n):
    """Points and weights of a collapsed Gauss rule (exact to degree 2n - 1)."""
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
    return points.reshape(-1, 3), (volume[:, None] * weights).ravel()


def _volume(centre):
    return "block" if ((centre > 1 / 3) & (centre < 2 / 3)).all() else "air"


def _model(directory, cells):
    path = pc.box(directory / f"c{cells}.msh", (), cells=cells, volume=_volume)
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "block": BLOCK},
        boundaries=[gfem.Absorbing("outer")],
        background=AIR,
    )


def _solve(model, order):
    return gfem.solve(
        model,
        gfem.Driven(pc.F0, sources=DIPOLE, keep_fields=True),
        options=gfem.SolverOptions(order=order, linear_solver="direct"),
    )


def _distance(result, reference, mesh, balls):
    x, w = _gauss_points(mesh, 6)
    w = w * np.repeat(~balls, len(w) // len(balls))
    eps = np.where(((x > UM / 3) & (x < 2 * UM / 3)).all(axis=1), 3.0, 1.0)
    f, g = result.e_fields[0], reference.e_fields[0]
    omega = complex(np.asarray(f.omega))
    k2 = abs(omega / const.c) ** 2
    e, curl = np.asarray(f.at(x)), -1j * omega * np.asarray(f.b().at(x))
    e0, curl0 = np.asarray(g.at(x)), -1j * omega * np.asarray(g.b().at(x))

    def norm2(a, curl_a):
        return np.sum(
            w
            * (
                np.sum(abs(curl_a) ** 2, axis=1)
                + k2 * eps * np.sum(abs(a) ** 2, axis=1)
            )
        )

    return math.sqrt(norm2(e - e0, curl - curl0) / norm2(e, curl))


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("cells", [3, 6])
def test_the_field_effectivity_of_a_dipole_near_a_block(tmp_path, order, cells):
    model = _model(tmp_path, cells)
    reference = _solve(model, order + 2)
    result = _solve(model, order)
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    balls = kernels.source_balls(model.mesh, result.sources)
    true = _distance(result, reference, model.mesh, balls)
    assert estimate.kind == "field"
    low, high = EFFECTIVITY[order]
    assert low <= estimate.value / true <= high, (order, cells, estimate.value, true)


def test_the_estimate_falls_with_the_cell_size_on_a_fixed_ball(tmp_path):
    values = []
    radius = None
    for cells in (3, 6, 12):
        model = _model(tmp_path, cells)
        if radius is None:
            radius = kernels.source_radius(model.mesh, POSITION)
        result = _solve(model, 2)
        cache = kernels.RecoveryCache({"d": radius})
        values.append(kernels.combine(kernels.driven(model, result, cache=cache))[0][0])
    rates = [math.log2(a / b) for a, b in itertools.pairwise(values)]
    low, high = RATE
    assert all(low <= rate <= high for rate in rates), (values, rates)


def test_the_effectivity_holds_on_a_fixed_ball(tmp_path):
    radius = kernels.source_radius(_model(tmp_path, 3).mesh, POSITION)
    for cells in (3, 6):
        model = _model(tmp_path, cells)
        result = _solve(model, 2)
        cache = kernels.RecoveryCache({"d": radius})
        value = kernels.combine(kernels.driven(model, result, cache=cache))[0][0]
        balls = kernels.source_balls(model.mesh, result.sources, {"d": radius})
        true = _distance(result, _solve(model, 4), model.mesh, balls)
        low, high = EFFECTIVITY[2]
        assert low <= value / true <= high, (cells, value, true)


#: The uniform mesh of 7 cells per um: its DOFs and true error, radius fixed
#: at the 162-tetrahedron mesh's (measured, see the docstring).
UNIFORM_DOFS, UNIFORM_ERROR = 14546, 0.0678


def test_mesh_refinement_beats_the_uniform_mesh_on_a_dipole(tmp_path):
    model = _model(tmp_path, 3)
    radius = kernels.source_radius(model.mesh, POSITION)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    ref = gfem.refine_mesh(
        model,
        gfem.Driven(pc.F0, sources=DIPOLE),
        estimator=gfem.FieldEstimator(),
        tolerance=0.07,
        max_tetrahedra=3000,
        options=options,
    )
    assert ref.stop == "tolerance"
    assert ref.estimate.value <= 0.07
    estimates = [c.estimate for c in ref.cycles]
    assert all(b < a for a, b in itertools.pairwise(estimates))
    balls = kernels.source_balls(ref.model.mesh, ref.result.sources, {"d": radius})
    true = _distance(ref.result, _solve(ref.model, 4), ref.model.mesh, balls)
    low, high = EFFECTIVITY[2]
    assert low <= ref.estimate.value / true <= high
    # matched DOFs: measured 14968, 3 % more than the uniform mesh; from 9324
    # to 14546 DOFs the uniform error falls 6 %, so 5 % more DOFs are worth
    # about 1 % to it, under the 21 % between the two errors (measured)
    assert ref.cycles[-1].dofs <= 1.05 * UNIFORM_DOFS
    assert true < UNIFORM_ERROR
