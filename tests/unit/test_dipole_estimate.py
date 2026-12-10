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
    balls = kernels.source_balls(mesh, {"d": dipole})["d"]
    # the vertices on the sphere (000 here, at exactly rho) belong to the ball
    # through the relative slack; the test's own distances carry round-off of
    # 1e-16, so a radius 1e-6 smaller is a different ball
    assert np.array_equal(balls, _in_ball(mesh, position, rho * (1 + 1e-12)))
    smaller = kernels.source_balls(mesh, {"d": dipole}, {"d": rho * (1 - 1e-6)})["d"]
    assert smaller.sum() < balls.sum()


def test_the_slack_keeps_a_vertex_on_the_sphere_in_the_ball(mesh):
    position = _at(2 / 3, 2 / 3, 1 / 3)
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 0, 1e-30))
    rho = kernels.source_radius(mesh, position)
    # a radius 1e-12 under the farthest vertex's distance, the size of the
    # round-off of a recomputed distance, still holds it: the relative slack
    # of 1e-9 is 1000 times larger and a thousandth of the 1e-6 above
    near = kernels.source_balls(mesh, {"d": dipole}, {"d": rho * (1 - 1e-12)})
    assert np.array_equal(near["d"], kernels.source_balls(mesh, {"d": dipole})["d"])


def test_sources_that_are_not_dipoles_have_no_ball(mesh):
    wave = gfem.PlaneWave("w", theta=0.0, phi=0.0, polarization="TM")
    assert kernels.source_balls(mesh, {"w": wave}) == {}
    assert kernels.source_balls(mesh, {}) == {}


def _shell(mesh, ball):
    """Tetrahedra outside ``ball`` sharing a vertex with it, by definition."""
    tets = np.asarray(mesh.tetrahedra)
    vertices = np.unique(tets[ball])
    return ~ball & np.isin(tets, vertices).any(axis=1)


@pytest.fixture(scope="module")
def fine(tmp_path_factory):
    """4 cells per um: a ball near a corner leaves most tetrahedra outside its shell."""
    path = pc.box(tmp_path_factory.mktemp("fine") / "c.msh", (), cells=4)
    return gfem.Mesh.from_gmsh(path)


NEAR = gfem.ElectricDipole("a", position=(0.1e-6, 0.15e-6, 0.2e-6), moment=(0, 0, 1))
FAR = gfem.ElectricDipole("b", position=(0.9e-6, 0.85e-6, 0.8e-6), moment=(1, 0, 0))


def test_each_ball_has_its_own_shell(fine):
    balls = kernels.source_balls(fine, {"a": NEAR, "b": FAR})
    a, b = balls["a"], balls["b"]
    assert np.array_equal(a, kernels.source_balls(fine, {"a": NEAR})["a"])
    assert np.array_equal(b, kernels.source_balls(fine, {"b": FAR})["b"])
    assert not (a & b).any()
    shells = kernels.ball_shells(fine, balls)
    assert np.array_equal(shells["a"], _shell(fine, a) & ~b)
    assert np.array_equal(shells["b"], _shell(fine, b) & ~a)
    assert not (a | b | shells["a"] | shells["b"]).all()  # most are neither
    assert kernels.ball_shells(fine, {}) == {}


def _mark(mesh, sources, indicators, fraction=0.5):
    """`refinement._mark` on ``mesh`` with each dipole's own ball."""
    from types import SimpleNamespace

    from gfem import refinement

    balls = kernels.source_balls(mesh, sources)
    return refinement._mark(indicators, SimpleNamespace(mesh=mesh), balls, fraction)


def _ball_and_shell(mesh, sources):
    """The one dipole's ball and shell on ``mesh``."""
    balls = kernels.source_balls(mesh, sources)
    ((name, ball),) = balls.items()
    return ball, kernels.ball_shells(mesh, balls)[name]


def _ramp(mesh):
    """Distinct indicators 1 to 2, rising along x."""
    centres = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)].mean(axis=1)
    return 1.0 + centres[:, 0] / UM


@pytest.mark.parametrize("top", [True, False], ids=["largest", "smallest"])
def test_a_ball_is_marked_whole_with_its_shells_largest_indicator(fine, top):
    sources = {"a": NEAR}
    ball, shell = _ball_and_shell(fine, sources)
    indicators = _ramp(fine)
    indicators[ball] = 0.0
    # the shell holds the largest indicators, or only the smallest
    indicators[shell] = 10.0 if top else 1e-3
    marked = _mark(fine, sources, indicators)
    assert (marked[ball] == top).all()
    assert (marked[shell] == top).all()


def test_a_ball_enters_the_marking_once(fine):
    # Dörfler marks the fewest entries holding half the squared indicators;
    # the ball at the top of the list is one entry, so the tetrahedra outside
    # are marked as if it were one more of them, not one per its tetrahedra
    from gfem import refinement

    sources = {"a": NEAR}
    ball, shell = _ball_and_shell(fine, sources)
    indicators = np.random.default_rng(4).uniform(1.0, 2.0, len(ball))
    indicators[ball] = 0.0
    indicators[shell] *= 2  # the largest lie by the dipole
    marked = _mark(fine, sources, indicators)
    outside = ~ball
    entries = np.append(indicators[outside], indicators[shell].max())
    expected = refinement._dorfler(entries, 0.5)
    assert expected[-1]
    assert marked[ball].all()
    assert np.array_equal(marked[outside], expected[:-1])
    # a copy on each tetrahedron of the ball would mark fewer outside
    copies = indicators.copy()
    copies[ball] = indicators[shell].max()
    assert refinement._dorfler(copies, 0.5)[outside].sum() < marked[outside].sum()


def test_a_ball_is_marked_with_the_largest_indicator_inside_it(fine):
    # another column's field (a port, an incident field, another dipole)
    # holds indicators in the ball: the ball's entry is the largest over its
    # tetrahedra and its shell, so the largest one in it marks it whole
    sources = {"a": NEAR}
    ball, shell = _ball_and_shell(fine, sources)
    indicators = _ramp(fine)
    indicators[shell] = 1e-3
    indicators[ball] = 1e-3
    inside = np.flatnonzero(ball)[0]
    indicators[inside] = 10.0
    marked = _mark(fine, sources, indicators)
    assert marked[ball].all()
    assert not marked[shell].any()


def test_without_dipoles_the_marking_is_dorflers(mesh):
    from gfem import refinement

    indicators = np.linspace(0.0, 1.0, len(mesh.tetrahedra))
    assert np.array_equal(
        _mark(mesh, {}, indicators), refinement._dorfler(indicators, 0.5)
    )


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
    ball = kernels.source_balls(model.mesh, result.sources)["d"]
    indicators = np.asarray(estimate.indicators)
    assert ball.any()
    assert not ball.all()
    assert (indicators[ball] == 0).all()
    assert (indicators[~ball] > 0).all()
    assert estimate.value > 0


TWIN = gfem.ElectricDipole(
    "e", position=(0.83e-6, 0.62e-6, 0.21e-6), moment=(1e-30, 0.0, 0.0)
)
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")


def test_each_dipole_column_is_measured_outside_its_own_ball(solved):
    # an incident field and a second dipole beside the first: each dipole's
    # field is zero in its own ball only, the incident field nowhere
    model, _, _ = solved
    problem = gfem.Driven(pc.F0, sources=(DIPOLE, TWIN, WAVE), keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    balls = kernels.source_balls(model.mesh, result.sources)
    assert not (balls["d"] & balls["e"]).any()
    ((column, labels),) = [
        (fields, [label for _, label in result.kept])
        for fields in kernels.driven(model, result)
    ]
    for label, eta2 in zip(labels, column, strict=True):
        own = balls.get(label, np.zeros(len(eta2), bool))
        assert (eta2[own] == 0).all(), label
        assert (eta2[~own] > 0).all(), label


def _covering(tmp_path):
    """A 2-cell box whose dipole's ball holds every tetrahedron."""
    mesh = gfem.Mesh.from_gmsh(pc.box(tmp_path / "c2.msh", (), cells=2))
    dipole = gfem.ElectricDipole(
        "centre", position=(0.45e-6, 0.52e-6, 0.55e-6), moment=(0, 0, 1e-30)
    )
    assert kernels.source_balls(mesh, {"centre": dipole})["centre"].all()
    model = gfem.Model(
        mesh,
        materials={"air": AIR},
        boundaries=[gfem.Absorbing("outer")],
        background=AIR,
    )
    return model, gfem.Driven(pc.F0, sources=dipole, keep_fields=True)


def test_a_ball_covering_the_solve_domain_raises(tmp_path):
    model, problem = _covering(tmp_path)
    result = gfem.solve(model, problem, options=OPTIONS)
    with pytest.raises(ValueError, match=r"'centre'.*finer near the dipole"):
        gfem.error_estimate(result, gfem.FieldEstimator(), model=model)


def test_refine_mesh_refuses_a_covering_ball_before_any_solve(tmp_path, monkeypatch):
    from gfem import refinement

    model, problem = _covering(tmp_path)

    def no_solve(*_, **__):
        raise AssertionError("solved")

    monkeypatch.setattr(refinement, "_deferred_solve", no_solve)
    with pytest.raises(ValueError, match=r"'centre'.*finer near the dipole"):
        gfem.refine_mesh(model, problem, tolerance=1e-2, options=OPTIONS)


def _volume(mesh, mask):
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[mask]]
    edges = corners[:, 1:] - corners[:, :1]
    return float(np.abs(np.linalg.det(edges)).sum() / 6)


@pytest.mark.filterwarnings("ignore::gfem.errors.MeshRefinementNotConvergedWarning")
def test_refine_mesh_measures_every_mesh_outside_its_input_ball(solved, monkeypatch):
    from gfem import refinement

    model, problem, _ = solved
    rho = kernels.source_radius(model.mesh, DIPOLE.position)
    # a ball that is not the mesh's tells the carried one from the refined
    # mesh's own: the loop must carry it
    fixed = kernels.source_balls(model.mesh, {"d": DIPOLE}, {"d": 1.5 * rho})
    monkeypatch.setattr(refinement, "_source_balls", lambda *_: fixed)
    ref = gfem.refine_mesh(
        model,
        problem,
        estimator=gfem.FieldEstimator(),
        tolerance=1e-4,
        max_cycles=2,
        options=OPTIONS,
    )
    assert len(ref.model.mesh.tetrahedra) > len(model.mesh.tetrahedra)
    carried = fixed["d"][ref.tetrahedron_parents]
    # the bisection is nested: the carried tetrahedra tile the input ball,
    # their volumes summing to its volume to rounding (1e-15 relative per
    # determinant, 1e-12 with margin), while the refined mesh's own ball
    # is smaller
    assert _volume(ref.model.mesh, carried) == pytest.approx(
        _volume(model.mesh, fixed["d"]), rel=1e-12
    )
    own = kernels.source_balls(ref.model.mesh, ref.result.sources)["d"]
    assert _volume(ref.model.mesh, own) < _volume(ref.model.mesh, carried)
    kept = kernels.RecoveryCache({"d": carried})
    values, _ = kernels.combine(kernels.driven(ref.model, ref.result, cache=kept))
    fresh = gfem.error_estimate(ref.result, gfem.FieldEstimator(), model=ref.model)
    # the same code on the same fields and balls: equal to a few rounding
    # errors of the sums, 1e-10 relative with margin
    assert ref.estimate.value == pytest.approx(values[0], rel=1e-10)
    # the mesh's own ball measures another norm
    assert abs(fresh.value / ref.estimate.value - 1) > 1e-3


@pytest.mark.filterwarnings("ignore::gfem.errors.MeshRefinementNotConvergedWarning")
def test_refine_mesh_marks_the_ball_at_its_shells_pace(solved, monkeypatch):
    from gfem import refinement

    model, problem, result = solved
    marked_on = []

    def spy(indicators, error_fraction):
        marked_on.append(np.array(indicators))
        return dorfler(indicators, error_fraction)

    dorfler = refinement._dorfler
    monkeypatch.setattr(refinement, "_dorfler", spy)
    ref = gfem.refine_mesh(
        model,
        problem,
        estimator=gfem.FieldEstimator(),
        tolerance=1e-4,
        max_cycles=1,
        options=OPTIONS,
    )
    estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=model)
    ball, shell = _ball_and_shell(model.mesh, result.sources)
    indicators = np.asarray(estimate.indicators)
    (entries,) = marked_on
    # the tetrahedra outside the ball, then the ball once at the largest of
    # its own and its shell's; the same estimate of the same solve, its sums
    # in another order: equal to a few rounding errors, 1e-10 relative
    expected = np.append(indicators[~ball], indicators[ball | shell].max())
    assert entries == pytest.approx(expected, rel=1e-10)
    # the largest indicator lies by the dipole: the ball is bisected
    assert entries[-1] == entries.max()
    children = np.bincount(ref.tetrahedron_parents, minlength=len(ball))
    assert (children[ball] >= 2).all()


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
