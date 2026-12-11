"""Node gradients of a 2D driven solve, the refusals and the moved-node solves.

An S functional is differentiated through `gfem.solve` by the mesh nodes and
by per-element material values at once, and compared with fourth-order central
differences. The port lines are held, so every direction is zero on them.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import (
    RTOL,
    assert_gradient_matches,
    assert_taylor_second_order,
    unit_directions,
)

import gfem
from gfem._engine import cache
from gfem.errors import NonDifferentiableError

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
#: Above the line mode's cutoff (about 17.7 GHz in the feed) for Ez.
F = 25e9
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: The mesh's segment length on the side line, m.
H = 5e-4
#: Fourth-order central difference at delta = 1e-2 h: truncation about
#: (delta/h)^4-scaled to <= 1e-8 relative (the second-order error measured on
#: this model is <= 3.4e-9 at this step); round-off eps |J| / delta / |dJ| about
#: 1e-9 (S entries are O(1), dJ/dx ~ 1/h). Both sit three orders under RTOL.
STEP = 1e-2 * H
#: Taylor steps along a unit direction of node displacements, m (0.08h .. 0.02h):
#: the remainder s^2 J'' (J'' ~ 1/h^2 ~ 4e6) stays >= 1e-5 against round-off 1e-16.
TAYLOR = (4e-5, 2e-5, 1e-5)
CASES = [(p, o) for p in ("Ez", "Hz") for o in (1, 2)]


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def _lines(mesh, *names):
    return np.unique(
        np.concatenate([mesh.surface_elements[mesh.elements(n)].ravel() for n in names])
    )


def build(mesh, nodes, eps, *, boundaries=None, absorbing_order=1, **kwargs):
    design = gfem.MaterialField(eps_r=eps, tan_delta=jnp.full(eps.shape, 0.02))
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": gfem.Material(eps_r=2.0), "design": design},
        boundaries=(
            (gfem.Absorbing("side", order=absorbing_order),)
            if boundaries is None
            else boundaries
        ),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        **kwargs,
    )


def functional(s):
    return jnp.abs(s[0, 0]) ** 2 + jnp.real((0.3 - 0.7j) * s[1, 0])


def objective_of(mesh, polarization, absorbing_order):
    problem = gfem.Driven(F, polarization=polarization)

    def j(nodes, eps):
        model = build(mesh, nodes, eps, absorbing_order=absorbing_order)
        return functional(gfem.solve(model, problem, options=OPTIONS).s.values[0])

    return j


def direction(mesh, rng, nodes_of):
    """A unit direction moving ``nodes_of`` only (port-line nodes zero)."""
    d = np.zeros((len(mesh.nodes), 2))
    keep = np.setdiff1d(nodes_of, _lines(mesh, "port1", "port2"))
    d[keep] = rng.normal(size=(len(keep), 2))
    return d / np.linalg.norm(d)


@pytest.mark.parametrize(("polarization", "order"), CASES)
def test_s_functional_by_nodes_and_materials_matches_differences(
    mesh, polarization, order
):
    rng = np.random.default_rng(3)
    x0 = jnp.asarray(mesh.imported_nodes)
    eps = jnp.asarray(rng.uniform(3.0, 5.0, len(mesh.elements("design"))))
    j = objective_of(mesh, polarization, order)
    gx, ge = jax.grad(j, argnums=(0, 1))(x0, eps)
    # a PEC-like free edge of the design (interior nodes) and the Absorbing line
    interior = np.setdiff1d(np.arange(len(x0)), _lines(mesh, "side"))
    dirs = [
        direction(mesh, rng, interior),
        direction(mesh, rng, _lines(mesh, "side")),
    ]
    assert_gradient_matches(lambda x: j(x, eps), x0, dirs, step=STEP, rel=RTOL, grad=gx)
    assert_taylor_second_order(
        lambda x: j(x, eps), x0, dirs[1], TAYLOR, grad=gx, tolerance=0.05
    )
    # the material cotangent, traced jointly, is still right
    assert_gradient_matches(
        lambda e: j(x0, e),
        eps,
        unit_directions(rng, eps.shape, 1),
        step=1e-2,
        grad=ge,
    )


def test_a_pec_line_moves_under_ez(mesh):
    rng = np.random.default_rng(4)
    x0 = jnp.asarray(mesh.imported_nodes)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    problem = gfem.Driven(F, polarization="Ez")

    def j(nodes):
        model = build(mesh, nodes, eps, boundaries=(gfem.PEC("side"),))
        return functional(gfem.solve(model, problem, options=OPTIONS).s.values[0])

    d = direction(mesh, rng, _lines(mesh, "side"))
    assert_gradient_matches(j, x0, [d], step=STEP)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_kept_field_value_by_nodes_matches_differences(mesh, polarization):
    rng = np.random.default_rng(5)
    x0 = jnp.asarray(mesh.imported_nodes)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    problem = gfem.Driven(F, polarization=polarization, keep_fields=True)
    # inside a triangle: on an edge the gradient of the P2 field is two-valued
    point = np.array([[0.020137, 0.003173]])

    def j(nodes):
        model = build(mesh, nodes, eps)
        result = gfem.solve(model, problem, options=OPTIONS)
        field = (
            result.e_field(F, "p1") if polarization == "Ez" else result.h_field(F, "p1")
        )
        return jnp.abs(field.at(point)[0]) ** 2

    d = direction(mesh, rng, np.arange(len(x0)))
    assert_gradient_matches(j, x0, [d], step=STEP)


def test_a_moved_port_line_node_raises_in_the_backward(mesh):
    x0 = np.asarray(mesh.imported_nodes, float)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    problem = gfem.Driven(F, polarization="Ez")
    moved = x0.copy()
    moved[_lines(mesh, "port1")[1]] += [0.0, 1e-5]

    def j(nodes):
        model = build(mesh, nodes, eps)
        return functional(gfem.solve(model, problem, options=OPTIONS).s.values[0])

    # the host-side check raises inside JAX's runtime error
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"PortGeometryError: WavePort 'p1'.*holds its line ports' lines",
    ):
        jax.grad(j)(jnp.asarray(moved))


# --- refusals ------------------------------------------------------------------


def _dipole():
    return gfem.ElectricDipole("d", position=(0.0053, 0.0031), moment=(0, 0, 1e-18))


def _layer_model(mesh, nodes, _eps):
    from gfem import design

    grid = design.LayerGrid(mesh, "design", pitch=1e-3)
    field = gfem.MaterialField.interpolate(
        grid.to_elements(jnp.full(grid.shape, 0.5)),
        gfem.Material(eps_r=2.0),
        gfem.Material(eps_r=4.0),
        scheme="linear",
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": gfem.Material(eps_r=2.0), "design": field},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


REFUSALS = {
    "line dipole": (
        build,
        lambda: gfem.Driven(F, excite=(), sources=_dipole(), polarization="Ez"),
        r"ElectricDipole 'd' on a 2D model has no node derivative",
    ),
    "adaptive": (
        build,
        lambda: gfem.Driven(
            [F, 1.1 * F], sweep="adaptive", samples=[F, 1.1 * F], polarization="Ez"
        ),
        r"adaptive sweep of a 2D model has no node derivative.*uniform",
    ),
    "layer grid": (
        _layer_model,
        lambda: gfem.Driven(F, polarization="Ez"),
        r"layer grid of 'design'.*no derivative.*MaterialField",
    ),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_unsupported_configurations_solve_concretely_and_refuse_traced_nodes(
    mesh, name
):
    make, problem, match = REFUSALS[name]
    x0 = np.asarray(mesh.imported_nodes, float)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    problem = problem()
    # concrete moved nodes (a rigid-free interior shift) solve
    moved = x0.copy()
    moved[_interior(mesh)] += 1e-6
    result = gfem.solve(make(mesh, jnp.asarray(moved), eps), problem, options=OPTIONS)
    assert result is not None

    def j(nodes):
        out = gfem.solve(make(mesh, nodes, eps), problem, options=OPTIONS)
        return jnp.abs(out.s.values[0]).sum()

    with pytest.raises(NonDifferentiableError, match=match):
        jax.grad(j)(jnp.asarray(x0))


def _interior(mesh):
    return np.setdiff1d(
        np.arange(len(mesh.nodes)), _lines(mesh, "side", "port1", "port2")
    )


# --- jit, vmap, cache bound ------------------------------------------------------


def _two_sets(mesh, rng):
    x0 = np.asarray(mesh.imported_nodes, float)
    sets = []
    for scale in (0.0, 1.0):
        d = direction(mesh, rng, _interior(mesh)) * 0.05 * H
        sets.append(jnp.asarray(x0 + scale * d))
    return sets


def test_jit_gradient_equals_eager_gradient(mesh):
    rng = np.random.default_rng(6)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    j = objective_of(mesh, "Ez", 1)
    x = _two_sets(mesh, rng)[1]
    eager = jax.grad(j)(x, eps)
    jitted = jax.jit(jax.grad(j))(x, eps)
    # same host computations; only JAX-side reductions may reorder (a few ulp
    # times the conditioning, <= 1e-13 on this model)
    rel = np.linalg.norm(eager - jitted) / np.linalg.norm(eager)
    assert rel < 1e-10


def test_vmap_over_node_sets_equals_separate_solves(mesh):
    rng = np.random.default_rng(7)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    j = objective_of(mesh, "Ez", 1)
    sets = _two_sets(mesh, rng)
    batched = jax.vmap(jax.grad(j), in_axes=(0, None))(jnp.stack(sets), eps)
    for k, x in enumerate(sets):
        alone = jax.grad(j)(x, eps)
        rel = np.linalg.norm(batched[k] - alone) / np.linalg.norm(alone)
        # the same host solves; a few ulp times the conditioning
        assert rel < 1e-10


def test_the_gradients_of_a_sum_over_node_sets_are_the_sums_of_the_gradients(
    mesh, monkeypatch
):
    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)
    rng = np.random.default_rng(8)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    j = objective_of(mesh, "Ez", 1)
    sets = _two_sets(mesh, rng)
    alone = [jax.grad(j)(x, eps) for x in sets]
    both = jax.grad(lambda a, b: j(a, eps) + j(b, eps), argnums=(0, 1))(*sets)
    # same operators and factors, summation order only: round-off times the
    # conditioning (about 1e-12); a stale mesh gives percent-level errors
    for got, ref in zip(both, alone, strict=True):
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-8


def test_a_half_model_with_a_symmetry_plane_refuses_traced_nodes(tmp_path):
    from slab2d import write_slab

    path = write_slab(
        tmp_path / "half.msh", 0.4, 0.4, h_core=0.2, h_clad=0.2, half=True
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    model = gfem.Model(
        mesh,
        materials={"core": gfem.Material(eps_r=4.0), "clad": gfem.Material()},
        boundaries=(gfem.Absorbing("outer"),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        symmetry_planes=gfem.SymmetryPlane("y", "PEC", position=0.0),
    )
    problem = gfem.Driven(3e14, polarization="Ez")
    x0 = np.asarray(mesh.imported_nodes, float)
    moved = x0.copy()
    interior = np.setdiff1d(np.arange(len(x0)), _lines(mesh, "outer", "port1", "port2"))
    moved[interior] *= 1.0 + 1e-6
    # concrete moved nodes solve
    gfem.solve(model.replace(mesh=mesh.with_nodes(moved)), problem, options=OPTIONS)

    def j(nodes):
        solved = gfem.solve(
            model.replace(mesh=mesh.with_nodes(nodes)), problem, options=OPTIONS
        )
        return jnp.abs(solved.s.values[0]).sum()

    with pytest.raises(
        NonDifferentiableError, match=r"symmetry planes.*symmetry_planes out"
    ):
        jax.grad(j)(jnp.asarray(x0))
