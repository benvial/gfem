r"""Gradients of `gfem.electric_energy` on a 2D driven field.

The energy of a region is read at a frozen field (a concrete solve's
coefficients) to isolate its explicit terms, and through the solve for the
chain. Both the node coordinates and the material leaves are differentiated,
for Ez (weight :math:`\mathrm{Re}\,\varepsilon_r`) and Hz (weight
:math:`\mathrm{Re}(1/\varepsilon_c)`).

Finite differences are fourth-order central: the truncation is
:math:`\delta^4 f^{(5)}/30` and the round-off about :math:`1.5\,\epsilon
|f| / \delta`, so a step is chosen where both sit orders below the gate (see
`finite_differences`). The leaves are permittivities of a few, losses of a few
hundredths and conductivities of tenths of S/m, whose scale of variation is
their own magnitude: a unit-norm perturbation of 1e-2 over the 100-odd design
elements is far inside it.
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import (
    RTOL,
    assert_gradient_matches,
    unit_directions,
)

import gfem
from gfem._engine import cache
from gfem.errors import NonDifferentiableError

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
F = 25e9
OMEGA = 2 * np.pi * F
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: The mesh's segment length on the side line, m.
H = 5e-4
#: The node step: a unit direction of node displacements scaled to 1e-2 h
#: (no node moves more than that). Fourth-order truncation is about
#: (delta / h)^4 / 30 times the ratio f^(5) h^4 / f' of the energy's
#: derivatives, order one: 3e-10 at worst, against the 1e-8 gate of the frozen
#: field and 1e-6 through the solve; round-off, eps |f| / (delta |f'|) with
#: |f'| ~ |f| / h per node, is about 1e-13. Measured at most 8e-11 (frozen).
STEP = 1e-2 * H
POLS = ("Ez", "Hz")


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def build(mesh, nodes, eps, *, tan=0.02, sigma=None, mu=None):
    """The line, with the design region's leaves (scalars broadcast to elements)."""
    n = len(mesh.elements("design"))
    ones = jnp.ones(n)
    design = gfem.MaterialField(
        eps_r=eps,
        tan_delta=tan * ones,
        conductivity=None if sigma is None else sigma * ones,
        mu_r=None if mu is None else mu * ones,
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": gfem.Material(eps_r=2.0), "design": design},
        boundaries=(gfem.Absorbing("side", order=1),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def solved(model, pol):
    problem = gfem.Driven(F, polarization=pol, keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    return result.e_field(F, "p1") if pol == "Ez" else result.h_field(F, "p1")


@pytest.fixture(scope="module", params=POLS)
def frozen(request, mesh):
    """A concrete field of each polarization, with the nodes and permittivities."""
    pol = request.param
    x0 = jnp.asarray(mesh.imported_nodes)
    n = len(mesh.elements("design"))
    rng = np.random.default_rng(1)
    eps = jnp.asarray(rng.uniform(3.5, 4.5, n))
    field = solved(build(mesh, x0, eps), pol)
    return pol, field, x0, eps


def energy(field, model, region="design"):
    """The region's energy on the model's mesh, the field's coefficients frozen."""
    return gfem.electric_energy(
        dataclasses.replace(field, mesh=model.mesh), model=model
    )[region]


def lines(mesh, *names):
    return np.unique(
        np.concatenate([mesh.surface_elements[mesh.elements(n)].ravel() for n in names])
    )


def direction(mesh, rng, nodes_of, *, hold_ports=True):
    """A unit direction moving ``nodes_of`` (the port lines held if asked)."""
    d = np.zeros((len(mesh.nodes), 2))
    keep = nodes_of
    if hold_ports:
        keep = np.setdiff1d(nodes_of, lines(mesh, "port1", "port2"))
    d[keep] = rng.normal(size=(len(keep), 2))
    return d / np.linalg.norm(d)


# --- V1, V2, V3: the node partial at a frozen field -----------------------------


def test_node_partial_at_a_frozen_field_matches_differences(mesh, frozen):
    _, field, x0, eps = frozen
    rng = np.random.default_rng(2)

    def w(nodes):
        return energy(field, build(mesh, nodes, eps))

    grad = jax.grad(w)(x0)
    dirs = [direction(mesh, rng, np.arange(len(x0)), hold_ports=False)]
    dirs += [direction(mesh, rng, lines(mesh, "side"), hold_ports=False)]
    # no solve: the only noise is the sum order of the assembly (1e-16), so the
    # gate is three orders under the solve-based ones
    assert_gradient_matches(w, x0, dirs, step=STEP, rel=1e-8, grad=grad)


def test_the_node_partial_is_invariant_under_rigid_motions(mesh, frozen):
    _, field, x0, eps = frozen
    g = np.asarray(
        jax.grad(lambda x: energy(field, build(mesh, x, eps)))(x0), dtype=float
    )
    x = np.asarray(x0)
    # a rigid motion leaves the energy unchanged at a frozen field: the
    # translations (sum of g by axis), the rotation (sum of g . (z x X)). Each
    # sum is of 567 terms of size |g| and cancels to the assembly's round-off
    # (~ eps |g|_max sqrt(N) ~ 1e-14 of sum |g|, times the 1e2 coordinate ratio
    # of the rotation's lever arm); tau = 1e-11 of the sum of the terms' sizes
    tau = 1e-11
    scale = np.abs(g).sum()
    assert np.abs(g.sum(axis=0)).max() <= tau * scale
    lever = np.stack([-x[:, 1], x[:, 0]], axis=1)
    assert abs(np.sum(g * lever)) <= tau * np.abs(g * lever).sum()


def test_uniform_scaling_obeys_euler_homogeneity(mesh, frozen):
    pol, field, x0, eps = frozen
    x = np.asarray(x0)

    def w(s):
        return energy(field, build(mesh, x0 * s, eps))

    g = np.asarray(jax.grad(lambda n: energy(field, build(mesh, n, eps)))(x0))
    along = float(np.sum(g * x))
    # E_z: the integral of w |e|^2 over areas that scale as s^2 at fixed
    # coefficients: dW/ds = 2 W. H_z: |grad h|^2 dA is scale invariant: 0. The
    # sum is of 567 terms |g_i . x_i| that cancel; its round-off, a few
    # 1e-16 of their sum, bounds the check at 1e-11 of that sum (Hz) or of 2W
    terms = np.abs(g * x).sum()
    if pol == "Ez":
        assert along == pytest.approx(2 * float(w(1.0)), rel=1e-11, abs=0)
    else:
        assert abs(along) <= 1e-11 * terms
    # the scalar seen by JAX at the same point agrees with the nodal sum
    direct = float(jax.grad(w)(1.0))
    assert direct == pytest.approx(along, rel=1e-9, abs=1e-11 * terms)


# --- C1: the chain through the solve --------------------------------------------


@pytest.mark.parametrize("pol", POLS)
def test_energy_by_nodes_and_materials_through_the_solve_matches_differences(mesh, pol):
    rng = np.random.default_rng(3)
    x0 = jnp.asarray(mesh.imported_nodes)
    n = len(mesh.elements("design"))
    eps = jnp.asarray(rng.uniform(3.5, 4.5, n))

    def j(nodes, eps):
        model = build(mesh, nodes, eps)
        return 1e12 * energy(solved(model, pol), model)

    gx, ge = jax.grad(j, argnums=(0, 1))(x0, eps)
    interior = np.setdiff1d(np.arange(len(x0)), lines(mesh, "side"))
    dirs = [
        direction(mesh, rng, interior),
        direction(mesh, rng, lines(mesh, "side")),
    ]
    # the solve's noise is the direct factorization's, equal at every sample;
    # the step is that of the S-functional node tests (RTOL = 1e-6 gate)
    assert_gradient_matches(lambda x: j(x, eps), x0, dirs, step=STEP, rel=RTOL, grad=gx)
    assert_gradient_matches(
        lambda e: j(x0, e),
        eps,
        unit_directions(rng, eps.shape, 1),
        step=1e-2,
        rel=RTOL,
        grad=ge,
    )


# --- the material leaves at a frozen field ---------------------------------------

#: Per polarization, the leaves the energy reads, with a base value and the
#: step of its unit-norm direction (fourth-order truncation scale = the leaf's
#: own magnitude: 4 for eps_r, 2e-2 for tan_delta, 0.5 S/m for sigma against
#: omega eps0 = 1.4 S/m).
READ = {
    "Ez": {"eps_r": (4.0, 1e-2)},
    "Hz": {
        "eps_r": (4.0, 1e-2),
        "tan_delta": (0.02, 1e-3),
        "conductivity": (0.5, 2e-2),
    },
}


def with_leaf(mesh, nodes, eps, leaf, p):
    """The line whose design region holds ``p`` as ``leaf`` (the others at base)."""
    n = len(eps)
    design = gfem.MaterialField(
        eps_r=p if leaf == "eps_r" else eps,
        tan_delta=p if leaf == "tan_delta" else jnp.full(n, 0.02),
        conductivity=p if leaf == "conductivity" else None,
        mu_r=p if leaf == "mu_r" else None,
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": gfem.Material(eps_r=2.0), "design": design},
    )


def test_material_leaves_match_differences(mesh, frozen):
    pol, field, x0, eps = frozen
    rng = np.random.default_rng(4)
    for leaf, (base, step) in READ[pol].items():
        p0 = eps if leaf == "eps_r" else jnp.full(len(eps), base)

        def w(p, leaf=leaf):
            return 1e12 * energy(field, with_leaf(mesh, x0, eps, leaf, p))

        assert_gradient_matches(
            w, p0, unit_directions(rng, p0.shape, 2), step=step, rel=RTOL
        )


def test_a_complex_hz_permittivity_has_both_parts_differentiated(mesh, frozen):
    pol, field, x0, eps = frozen
    if pol != "Hz":
        pytest.skip("Ez reads the real part only")
    rng = np.random.default_rng(5)
    p0 = eps - 0.05j * jnp.asarray(rng.uniform(0.5, 1.5, len(eps)))

    def w(p):
        return 1e12 * energy(field, build(mesh, x0, p))

    grad = jax.grad(w)(p0)
    dirs = unit_directions(rng, p0.shape, 1)
    assert_gradient_matches(w, p0, dirs, step=1e-2, grad=grad)
    assert_gradient_matches(w, p0, [1j * d for d in dirs], step=1e-2, grad=grad)


def test_the_unread_leaves_have_exactly_zero_gradient(mesh, frozen):
    pol, field, x0, eps = frozen
    # no energy reads mu_r; Ez reads no loss either
    unread = {"mu_r": 1.0} | (
        {"tan_delta": 0.02, "conductivity": 0.5} if pol == "Ez" else {}
    )
    for leaf, base in unread.items():

        def w(p, leaf=leaf):
            return energy(field, with_leaf(mesh, x0, eps, leaf, p))

        g = jax.grad(w)(jnp.full(len(eps), base))
        assert np.all(np.asarray(g) == 0.0)


# --- the frequency ---------------------------------------------------------------


def test_a_traced_omega_without_conductivity_matches_differences(mesh, frozen):
    pol, field, x0, eps = frozen
    model = build(mesh, x0, eps)

    def w(t):
        moved = dataclasses.replace(field, omega=field.omega * (1 + t))
        return 1e12 * gfem.electric_energy(moved, model=model)["design"]

    t0 = jnp.asarray(0.0)
    grad = jax.grad(w)(t0)
    # Hz: W ~ (1 + t)^-2 at fixed coefficients, derivative -2 W; Ez: no omega
    # at all. The fourth-order difference of (1 + t)^-2 with step 5e-3 has
    # truncation h^4 f^(5) / (30 f') = 5e-3^4 * 720 / 60 = 7.5e-9 relative,
    # round-off eps / h ~ 3e-14
    expected = -2 * float(w(t0)) if pol == "Hz" else 0.0
    assert float(grad) == pytest.approx(expected, rel=1e-12, abs=0)
    if pol == "Hz":
        assert_gradient_matches(w, t0, [np.array(1.0)], step=5e-3, grad=grad)


def test_a_traced_omega_of_a_conductive_hz_region_is_refused(mesh):
    n = len(mesh.elements("design"))
    x0 = jnp.asarray(mesh.imported_nodes)
    model = build(mesh, x0, jnp.full(n, 4.0))
    field = solved(model, "Hz")
    conductive = build(mesh, x0, jnp.full(n, 4.0), sigma=0.5)

    def w(t):
        moved = dataclasses.replace(field, omega=field.omega * (1 + t))
        return gfem.electric_energy(moved, model=conductive)["design"]

    with pytest.raises(NonDifferentiableError, match="omega"):
        jax.grad(w)(jnp.asarray(0.0))
    # the same model closes over a concrete frequency, and the conductivity is
    # differentiated (the frozen-field table above)
    assert float(w(0.0)) > 0


# --- Hz permittivity-law regions ---------------------------------------------------


def law(eps_inf=3.0):
    """A Lorentz law whose resonance, at twice the field's frequency, makes the
    weight vary by order one per octave: the frequency derivative is not lost
    under the round-off of the differences."""
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=2 * F, damping=1e9)],
    )


def law_line(mesh, nodes, eps_feed, eps_inf=3.0):
    feed = dataclasses.replace(
        gfem.MaterialField.uniform("feed", gfem.Material(eps_r=2.0)), eps_r=eps_feed
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": feed, "design": gfem.Material(eps_r=law(eps_inf))},
        boundaries=(gfem.Absorbing("side", order=1),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


@pytest.mark.parametrize("pol", POLS)
def test_a_law_region_energy_by_a_law_free_leaf_through_the_solve(mesh, pol):
    rng = np.random.default_rng(6)
    x0 = jnp.asarray(mesh.imported_nodes)
    n = len(mesh.elements("feed"))
    eps = jnp.asarray(rng.uniform(1.8, 2.2, n))

    def j(eps_feed):
        model = law_line(mesh, x0, eps_feed)
        field = solved(model, pol)
        e = gfem.electric_energy(field, model=model)
        return 1e12 * (e["design"] + e["feed"])

    assert_gradient_matches(j, eps, unit_directions(rng, eps.shape, 2), step=1e-2)


@pytest.mark.parametrize("pol", POLS)
def test_a_law_parameter_is_refused(mesh, pol):
    x0 = jnp.asarray(mesh.imported_nodes)
    n = len(mesh.elements("feed"))
    eps = jnp.full(n, 2.0)
    model = law_line(mesh, x0, eps)
    field = solved(model, pol)

    def j(eps_inf):
        return gfem.electric_energy(field, model=law_line(mesh, x0, eps, eps_inf))[
            "design"
        ]

    with pytest.raises(NonDifferentiableError, match="permittivity-law parameters"):
        jax.grad(j)(jnp.asarray(3.0))


@pytest.mark.parametrize("pol", POLS)
def test_the_frequency_of_a_law_region_is_differentiated_by_jax(mesh, pol):
    x0 = jnp.asarray(mesh.imported_nodes)
    model = law_line(mesh, x0, jnp.full(len(mesh.elements("feed")), 2.0))
    field = solved(model, pol)

    def w(t):
        moved = dataclasses.replace(field, omega=field.omega * (1 + t))
        return 1e12 * gfem.electric_energy(moved, model=model)["design"]

    # the weight varies on the scale of the distance to the resonance (F), as
    # (1 - (f / f0)^2)^-1 with f0 = 2 F: the relative step 5e-3 puts the
    # fourth-order truncation under 1e-8 (measured 1.2e-7 at 1e-2, ~16 times
    # less at 5e-3) and the round-off, eps / 5e-3, near 1e-14
    assert_gradient_matches(w, jnp.asarray(0.0), [np.array(1.0)], step=5e-3)


# --- transformations -------------------------------------------------------------


def test_jit_equals_eager_in_value_and_gradient(mesh, frozen):
    _, field, x0, eps = frozen

    def w(nodes, eps):
        return 1e12 * energy(field, build(mesh, nodes, eps))

    eager = jax.value_and_grad(w, argnums=(0, 1))(x0, eps)
    jitted = jax.jit(jax.value_and_grad(w, argnums=(0, 1)))(x0, eps)
    # one host kernel and one JAX division, staged or not: a few ulp
    assert float(jitted[0]) == pytest.approx(float(eager[0]), rel=1e-10, abs=0)
    for got, ref in zip(jitted[1], eager[1], strict=True):
        got, ref = np.asarray(got), np.asarray(ref)  # noqa: PLW2901
        assert np.linalg.norm(got - ref) <= 1e-10 * np.linalg.norm(ref)


def test_vmap_over_node_sets_equals_separate_evaluations(mesh, frozen):
    _, field, x0, eps = frozen
    rng = np.random.default_rng(7)
    sets = [
        x0 + k * 0.05 * H * direction(mesh, rng, np.arange(len(x0))) for k in range(3)
    ]

    def w(nodes):
        return 1e12 * energy(field, build(mesh, nodes, eps))

    batched = jax.vmap(jax.value_and_grad(w))(jnp.stack(sets))
    for k, x in enumerate(sets):
        value, grad = jax.value_and_grad(w)(x)
        assert float(batched[0][k]) == pytest.approx(float(value), rel=1e-10, abs=0)
        assert np.linalg.norm(batched[1][k] - grad) <= 1e-10 * np.linalg.norm(grad)


def test_the_gradients_of_a_sum_over_node_sets_are_the_sums_of_the_gradients(
    mesh, monkeypatch
):
    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)
    rng = np.random.default_rng(8)
    x0 = np.asarray(mesh.imported_nodes, float)
    eps = jnp.full(len(mesh.elements("design")), 4.0)
    interior = np.setdiff1d(np.arange(len(x0)), lines(mesh, "side"))
    sets = [
        jnp.asarray(x0 + k * 0.05 * H * direction(mesh, rng, interior))
        for k in (0.0, 1.0)
    ]

    def j(nodes):
        model = build(mesh, nodes, eps)
        return 1e12 * energy(solved(model, "Hz"), model)

    alone = [jax.grad(j)(x) for x in sets]
    both = jax.grad(lambda a, b: j(a) + j(b), argnums=(0, 1))(*sets)
    # the same operators and factors, summation order only: the solve's
    # residual times the conditioning (about 1e-12); a stale mesh would give
    # percent-level errors
    for got, ref in zip(both, alone, strict=True):
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-8


# --- refusals --------------------------------------------------------------------


def test_nodes_of_a_model_with_symmetry_planes_are_refused(tmp_path):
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
    result = gfem.solve(
        model, gfem.Driven(3e14, polarization="Ez", keep_fields=True), options=OPTIONS
    )
    field = result.e_field(3e14, "p1")
    x0 = jnp.asarray(mesh.imported_nodes)

    def j(nodes):
        moved = model.replace(mesh=mesh.with_nodes(nodes))
        return gfem.electric_energy(
            dataclasses.replace(field, mesh=moved.mesh), model=moved
        )["core"]

    with pytest.raises(NonDifferentiableError, match="symmetry planes"):
        jax.grad(j)(x0)
