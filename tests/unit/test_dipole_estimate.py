"""The field estimate of a point dipole: source balls, and what stays refused.

A dipole's field is singular at its position, so the estimate measures the
error outside its source ball: the sphere about the position through the
farthest vertex of the tetrahedra holding it. The radii below are worked out
on the Kuhn grid of `structured_meshes`, whose six tetrahedra of a cube all
hold its main diagonal, so no solve is needed to know them.
"""

import math

import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem._engine import estimate as kernels

UM = 1e-6
AIR = gfem.Material()
#: The grid step (um) of the unit cube cut in 2 cells per um.
H = 0.5
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = pc.box(tmp_path_factory.mktemp("balls") / "c.msh", (), cells=2)
    return gfem.Mesh.from_gmsh(path)


def _at(*fractions):
    """The point at ``fractions`` of a grid step from the corner (0.5, 0.5, 0.5) um."""
    return tuple((0.5 + H * f) * UM for f in fractions)


# The point sits in the cube [0.5, 1]^3 um. Its tetrahedron (000, 100, 110,
# 111) holds the main diagonal; distances are in grid steps.
# inside: the tetrahedron's centroid (3/4, 1/2, 1/4); its vertices lie at
# sqrt(14)/4 (000 and 111), and sqrt(6)/4 (100 and 110): the radius is sqrt(14)/4.
# face: the centroid (2/3, 2/3, 1/3) of the face (000, 110, 111), shared by two
# tetrahedra whose vertices 000, 100, 010, 110, 111 lie at 1, sqrt(2/3),
# sqrt(2/3), sqrt(1/3) and sqrt(2/3): the radius is 1.
# vertex: the interior vertex (0.5, 0.5, 0.5) um is the 000 corner of the cube
# [0.5, 1]^3, whose tetrahedra all hold the opposite corner at sqrt(3) steps, the
# farthest any vertex of a cube lies from a corner: the radius is sqrt(3).
RADII = {
    "inside a tetrahedron": ((0.75, 0.5, 0.25), math.sqrt(14) / 4),
    "on a face": ((2 / 3, 2 / 3, 1 / 3), 1.0),
}


@pytest.mark.parametrize("case", RADII)
def test_the_source_ball_radius(mesh, case):
    fractions, expected = RADII[case]
    rho = kernels.source_radius(mesh, _at(*fractions))
    # the vertices are on a grid of step 0.5 um in float64: round-off of the
    # distance is a few ulps, 1e-15 relative; 1e-12 leaves orders of margin
    # and is far below the 1e-2 separating the radii of different cases
    assert rho == pytest.approx(expected * H * UM, rel=1e-12)


def test_the_source_ball_radius_of_a_vertex_is_the_cube_diagonal(mesh):
    rho = kernels.source_radius(mesh, (0.5 * UM, 0.5 * UM, 0.5 * UM))
    assert rho == pytest.approx(math.sqrt(3) * H * UM, rel=1e-12)


def _in_ball(mesh, position, rho):
    """Tetrahedra with a vertex within ``rho`` of ``position``, by definition."""
    nodes = np.asarray(mesh.nodes)
    distance = np.linalg.norm(nodes - np.asarray(position), axis=1)
    return (distance[np.asarray(mesh.tetrahedra)] <= rho).any(axis=1)


def test_the_ball_holds_the_tetrahedra_with_a_vertex_in_it(mesh):
    position = _at(2 / 3, 2 / 3, 1 / 3)
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 0, 1e-30))
    rho = kernels.source_radius(mesh, position)
    balls = kernels.source_balls(mesh, {"d": dipole})
    # the vertices on the sphere (000 here, at exactly rho) belong to the ball
    # through the relative slack; the test's own distances carry round-off of
    # 1e-16, so a radius 1e-6 smaller is a different ball
    assert np.array_equal(balls, _in_ball(mesh, position, rho * (1 + 1e-12)))
    smaller = kernels.source_balls(mesh, {"d": dipole}, {"d": rho * (1 - 1e-6)})
    assert smaller.sum() < balls.sum()


def test_the_slack_keeps_a_vertex_on_the_sphere_in_the_ball(mesh):
    position = _at(2 / 3, 2 / 3, 1 / 3)
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 0, 1e-30))
    rho = kernels.source_radius(mesh, position)
    # a radius 1e-12 under the farthest vertex's distance, the size of the
    # round-off of a recomputed distance, still holds it: the relative slack
    # of 1e-9 is 1000 times larger and a thousandth of the 1e-6 above
    near = kernels.source_balls(mesh, {"d": dipole}, {"d": rho * (1 - 1e-12)})
    assert np.array_equal(near, kernels.source_balls(mesh, {"d": dipole}))


def test_sources_that_are_not_dipoles_have_no_ball(mesh):
    wave = gfem.PlaneWave("w", theta=0.0, phi=0.0, polarization="TM")
    assert kernels.source_balls(mesh, {"w": wave}) is None
    assert kernels.source_balls(mesh, {}) is None


# --- the estimate on a solved model -----------------------------------------

DIPOLE = gfem.ElectricDipole(
    "d", position=(0.13e-6, 0.41e-6, 0.87e-6), moment=(0.0, 0.0, 1e-30)
)


def _model(path):
    return gfem.Model(
        gfem.Mesh.from_gmsh(pc.box(path, (), cells=3)),
        materials={"air": AIR},
        boundaries=[gfem.Absorbing("outer")],
        background=AIR,
    )


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    model = _model(tmp_path_factory.mktemp("solved") / "c.msh")
    problem = gfem.Driven(pc.F0, sources=DIPOLE, keep_fields=True)
    return model, problem, gfem.solve(model, problem, options=OPTIONS)


def test_the_tetrahedra_of_the_ball_have_zero_indicators(solved):
    model, _, result = solved
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    balls = kernels.source_balls(model.mesh, result.sources)
    indicators = np.asarray(estimate.indicators)
    assert balls.any()
    assert not balls.all()
    assert (indicators[balls] == 0).all()
    assert (indicators[~balls] > 0).all()
    assert estimate.value > 0


@pytest.mark.filterwarnings("ignore::gfem.errors.MeshRefinementNotConvergedWarning")
def test_refine_mesh_estimates_every_mesh_on_the_radius_it_fixed(solved, monkeypatch):
    from gfem import refinement

    model, problem, _ = solved
    rho = kernels.source_radius(model.mesh, DIPOLE.position)
    # bisection leaves the tetrahedra of the ball alone (their indicators are
    # zero), so the refined meshes' own radius would equal the input's; a fixed
    # radius that is not the mesh's tells the two apart: the loop must use it
    fixed = {"d": 1.5 * rho}
    monkeypatch.setattr(refinement, "_source_radii", lambda *_: fixed)
    ref = gfem.refine_mesh(
        model,
        problem,
        estimator=gfem.FieldEstimator(),
        tolerance=1e-4,
        max_cycles=2,
        options=OPTIONS,
    )
    assert len(ref.model.mesh.tetrahedra) > len(model.mesh.tetrahedra)
    kept = kernels.RecoveryCache(fixed)
    values, _ = kernels.combine(kernels.driven(ref.model, ref.result, cache=kept))
    fresh = gfem.error_estimate(ref.result, gfem.FieldEstimator(), model=ref.model)
    # the same code on the same fields and balls: equal to a few rounding
    # errors of the sums, 1e-10 relative with margin
    assert ref.estimate.value == pytest.approx(values[0], rel=1e-10)
    # the mesh's own radius measures another norm
    assert abs(fresh.value / ref.estimate.value - 1) > 1e-3


# --- admission -------------------------------------------------------------


def test_a_quantity_estimate_of_a_dipole_names_the_field_estimator(solved):
    model, problem, result = solved
    estimator = gfem.QuantityEstimator(
        objective=lambda r, _: abs(r.emitted_power["d"][0])
    )
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError, match=r"use gfem\.FieldEstimator\(\)"
    ) as caught:
        gfem.error_estimate(result, estimator, model=model)
    assert caught.value.feature == "point dipole"
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError, match=r"use gfem\.FieldEstimator\(\)"
    ):
        gfem.refine_mesh(
            model, problem, estimator=estimator, tolerance=1e-2, options=OPTIONS
        )
