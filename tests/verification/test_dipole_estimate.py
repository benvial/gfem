"""The field estimator on a point dipole near a dielectric block.

A dipole's field is singular at its position and has no finite energy, so the
estimate and the true error are both measured outside an excluded region
around it. The model is the unit cube of air (1 um, the vacuum wavelength is
1 um) closed by first-order absorbing walls, a block of eps_r 3 in its middle
third and an electric dipole in the air 0.29 um from the block's nearest
edge. The true error is the distance of the solve to an order p + 2 solve on
the same mesh, in the estimator's norm, || curl e ||^2 + k^2 || e ||^2_eps,
over the quadrature points outside the excluded region, relative to the
field's; a Gauss rule exact to degree 11 integrates it (the integrand has
degree at most 2 (p + 2) = 10).

`gfem.error_estimate` excludes the source ball of the mesh it is given: the
tetrahedra with a vertex in the sphere about the dipole through the farthest
vertex of the tetrahedra holding it. That ball shrinks with the cells, so
on uniform meshes its estimate does not fall with h (the near field, whose
energy dominates, is measured ever closer to the dipole). `refine_mesh`
fixes the ball's tetrahedra on its input mesh and carries them to their
children, so every mesh is measured outside one region: on the
162-tetrahedron mesh (3 cells per um) the radius is 0.352 um and the ball
holds 45 tetrahedra, 0.278 um^3. The rate and refinement checks keep that
region: on the uniform meshes of 6 and 12 cells per um, whose Kuhn grids
refine that of 3, the tetrahedra whose centroid lies in it (their volumes
add up to its own); the true error drops every quadrature point inside it,
on any mesh.

Measured (direct, ostau, 1 thread; cells per um 3, 6; the estimate is
`gfem.error_estimate`, the ball that of each mesh):

    order 2, effectivity                1.03, 1.26 (162, 1296 tets)
    order 3, effectivity                1.17, 1.79

Measured outside the 162-tetrahedron mesh's ball:

    estimate, 3, 6, 12 cells per um     0.236, 0.0776, 0.0271
    observed rate                       1.61, 1.52 (the order is 2)
    true error, 3, 6 cells per um       0.229, 0.0677 (rate 1.76)
    effectivity                         1.03, 1.15

The rate stays under the order: the near field outside the ball varies on the
scale of the ball's radius, not yet resolved at these meshes.

`refine_mesh` marks a source ball whole when the largest indicator of its
tetrahedra and of those around it would be marked, the ball one entry of the
Dörfler sum: the dipole's load on cells of the ball's size limits the field
outside it, which no indicator outside sees. From 162 tetrahedra, order 2,
outside that mesh's ball (DOFs of the solve; the uniform meshes are those of
3, 6 and 9 cells per um, the grids on which the block's faces lie, and their
column "ratio" is the adaptive error over the uniform curve, interpolated
linearly in log-log, at the adaptive mesh's DOFs):

    tetrahedra  DOFs    estimate  true    effectivity  ratio
    162         1314    0.236     0.229   1.03         1.00
    252         1884    0.198     0.167   1.18         0.92
    410         2982    0.146     0.140   1.04         1.02
    834         5878    0.105     0.112   0.93         1.25
    1536        10394   0.0742    0.0720  1.03         1.13
    2654        18068   0.0570    0.0503  1.13         1.08

    uniform     DOFs    true
    162         1314    0.229
    1296        9324    0.0677
    4374        30186   0.0347

On this one region the adaptive meshes do not beat the uniform ones: their
error lies 0.92 to 1.25 times the uniform curve's at the same DOFs. The
field outside the ball is smooth but at the block's edges, which the uniform
grids hold on their faces, and the ball, marked whole, spends DOFs where no
error is counted. A ball never marked (indicator zero) stalls: 1936
tetrahedra reach an estimate of 0.054 for a true error of 0.0787
(effectivity 0.69), 1.41 times the uniform curve at its 13120 DOFs. A copy
of the largest indicator on each tetrahedron of the ball, so that the ball
weighs its count of tetrahedra in the Dörfler sum, gives the ball half the
mesh (1536 of 2930 tetrahedra); marking the balls by a size ratio to the
tetrahedra around them lets the effectivity fall to 0.82 and 0.63.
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

#: Asserted effectivity at order 2 (measured above, with margin), per estimate
#: kind then per case.
EFFECTIVITY_BY_KIND = {"field": {"point dipole": (0.9, 1.8)}}
#: At order 3, claimed with order 2 as "<case>, order 3": the band of the
#: repository's other order-3 cases.
ORDER_3_EFFECTIVITY_BY_KIND = {"field": {"point dipole": (0.9, 2.0)}}
#: No case here is an overestimate or unclaimed.
OVERESTIMATES: dict[str, tuple[str, tuple[float, float]]] = {}
WITNESSES: dict[str, tuple[str, tuple[float, float]]] = {}
EFFECTIVITY = {
    2: EFFECTIVITY_BY_KIND["field"]["point dipole"],
    3: ORDER_3_EFFECTIVITY_BY_KIND["field"]["point dipole"],
}
#: The observed rate of the estimate outside the coarsest mesh's ball, from 3
#: to 6 and 6 to 12 cells per um: measured 1.61 and 1.52, order 2 (see the
#: docstring).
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


def _distance(result, reference, mesh, excluded):
    """The relative true error, the quadrature points flagged ``excluded`` left out."""
    x, w = _gauss_points(mesh, 6)
    w = w * ~excluded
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


def _own(mesh, ball):
    """The quadrature points of `_distance` in the tetrahedra ``ball`` of ``mesh``."""
    return np.repeat(ball, len(_gauss_points(mesh, 6)[1]) // len(ball))


#: A point is in a tetrahedron when its barycentric coordinates are at least
#: this: each Gauss point lies inside its own tetrahedron, its smallest
#: barycentric coordinate 2.8e-4 for this rule, and on the nested meshes
#: inside the coarse tetrahedron holding it; round-off of a coordinate is
#: 1e-15, so only a point on a face (none here) could be miscounted.
_INSIDE = -1e-12


def _in_region(points, mesh, ball):
    """Which ``points`` lie in the tetrahedra ``ball`` of ``mesh``, a region."""
    nodes = np.asarray(mesh.nodes)
    inside = np.zeros(len(points), bool)
    for corners in nodes[np.asarray(mesh.tetrahedra)[ball]]:
        lam = np.linalg.solve((corners[1:] - corners[0]).T, (points - corners[0]).T).T
        bary = np.column_stack([1 - lam.sum(axis=1), lam])
        inside |= bary.min(axis=1) >= _INSIDE
    return inside


def _measure(mesh, mask):
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[mask]]
    return float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 6)


@pytest.fixture(scope="module")
def coarse(tmp_path_factory):
    """The 162-tetrahedron mesh and its source ball, the region kept below."""
    model = _model(tmp_path_factory.mktemp("coarse"), 3)
    return model, kernels.source_balls(model.mesh, {"d": DIPOLE})["d"]


def _carried(mesh, coarse):
    """The tetrahedra of a uniform refinement of the coarse mesh inside its ball.

    The Kuhn grids of 6 and 12 cells per um refine that of 3, each tetrahedron
    inside one of the coarse mesh's: a tetrahedron is in the region when its
    centroid is, and their volumes add up to the ball's (checked).
    """
    model, ball = coarse
    centres = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)].mean(axis=1)
    carried = _in_region(centres, model.mesh, ball)
    # the volume of a set of tetrahedra, summed from determinants: rounding
    # of 1e-15 relative each, 1e-12 with margin; a tetrahedron straddling the
    # region's boundary would move it by its own volume, 1e-3 of it or more
    assert _measure(mesh, carried) == pytest.approx(
        _measure(model.mesh, ball), rel=1e-12
    )
    return carried


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("cells", [3, 6])
def test_the_field_effectivity_of_a_dipole_near_a_block(tmp_path, order, cells):
    model = _model(tmp_path, cells)
    reference = _solve(model, order + 2)
    result = _solve(model, order)
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    ball = kernels.source_balls(model.mesh, result.sources)["d"]
    true = _distance(result, reference, model.mesh, _own(model.mesh, ball))
    assert estimate.kind == "field"
    low, high = EFFECTIVITY[order]
    assert low <= estimate.value / true <= high, (order, cells, estimate.value, true)


def _fixed_estimate(model, result, carried):
    """The estimate outside the coarse mesh's region, as `refine_mesh` measures it."""
    cache = kernels.RecoveryCache({"d": carried})
    return kernels.combine(kernels.driven(model, result, cache=cache))[0][0]


def test_the_estimate_falls_with_the_cell_size_on_a_fixed_region(tmp_path, coarse):
    values = []
    for cells in (3, 6, 12):
        model = _model(tmp_path, cells)
        result = _solve(model, 2)
        values.append(_fixed_estimate(model, result, _carried(model.mesh, coarse)))
    rates = [math.log2(a / b) for a, b in itertools.pairwise(values)]
    low, high = RATE
    assert all(low <= rate <= high for rate in rates), (values, rates)


def test_the_effectivity_holds_on_a_fixed_region(tmp_path, coarse):
    for cells in (3, 6):
        model = _model(tmp_path, cells)
        result = _solve(model, 2)
        value = _fixed_estimate(model, result, _carried(model.mesh, coarse))
        x, _ = _gauss_points(model.mesh, 6)
        excluded = _in_region(x, coarse[0].mesh, coarse[1])
        true = _distance(result, _solve(model, 4), model.mesh, excluded)
        low, high = EFFECTIVITY[2]
        assert low <= value / true <= high, (cells, value, true)


#: The uniform meshes' true error outside the 162-tetrahedron mesh's region:
#: (DOFs, error) at 3, 6 and 9 cells per um, the grids on which the block's
#: faces lie (measured, see the docstring).
UNIFORM = ((1314, 0.2285), (9324, 0.0677), (30186, 0.0347))
#: How far above the uniform curve, at its own DOFs, the adaptive error may lie.
#: Along the run the adaptive meshes measured 0.92 to 1.25 times the curve
#: (1.08 at the stop); a Dörfler tie broken otherwise on another platform moves
#: the stop along that run, so its largest ratio bounds the check, plus the
#: curve's interpolation error, under 1 % (its log-log slope moves only from
#: 0.62 to 0.57 over the range): 1.3.
UNIFORM_MARGIN = 1.3


def _uniform_error(dofs):
    """The uniform curve at ``dofs``, interpolated linearly in log-log."""
    n, e = np.log(np.asarray(UNIFORM, float)).T
    return float(np.exp(np.interp(np.log(dofs), n, e)))


#: The refinement's tolerance: measured to stop at 2654 tetrahedra (estimate
#: 0.0570, 12 % under it; the mesh before stood at 0.0742, 14 % over). A ball
#: never marked (indicator zero) stops at 1936 tetrahedra (estimate 0.054,
#: true error 0.0787): effectivity 0.69 and 1.41 times the uniform curve, which
#: both checks catch; at 0.07 or 0.08 it stops on 1300 tetrahedra before it
#: stalls, and neither would.
TOLERANCE = 0.065


def test_mesh_refinement_tracks_the_uniform_mesh_on_a_dipole(coarse):
    model, ball = coarse
    ref = gfem.refine_mesh(
        model,
        gfem.Driven(pc.F0, sources=DIPOLE),
        estimator=gfem.FieldEstimator(),
        tolerance=TOLERANCE,
        max_tetrahedra=6000,
        options=gfem.SolverOptions(order=2, linear_solver="direct"),
    )
    assert ref.stop == "tolerance"
    assert ref.estimate.value <= TOLERANCE
    estimates = [c.estimate for c in ref.cycles]
    assert all(b < a for a, b in itertools.pairwise(estimates))
    # the input ball, carried to its children: the same region on every mesh
    carried = ball[ref.tetrahedron_parents]
    assert _measure(ref.model.mesh, carried) == pytest.approx(
        _measure(model.mesh, ball), rel=1e-12
    )
    x, _ = _gauss_points(ref.model.mesh, 6)
    excluded = _in_region(x, model.mesh, ball)
    true = _distance(ref.result, _solve(ref.model, 4), ref.model.mesh, excluded)
    low, high = EFFECTIVITY[2]
    assert low <= ref.estimate.value / true <= high
    # against the uniform curve at the stop's own DOFs, not a fixed mesh: a
    # Dörfler tie broken otherwise on another platform moves the stop along
    # the curve, not off it
    dofs = ref.cycles[-1].dofs
    assert UNIFORM[0][0] <= dofs <= UNIFORM[-1][0], dofs
    assert true <= UNIFORM_MARGIN * _uniform_error(dofs), (dofs, true)
