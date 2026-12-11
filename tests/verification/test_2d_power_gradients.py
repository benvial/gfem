r"""Node and material gradients of `gfem.power_flow` and `gfem.dissipated_power` on 2D.

A straight slab of three core regions (left quarter, lossy middle half, right
quarter) between two line ports, as `test_2d_power`. Every check is at order 2
with the direct solver, in both polarizations (Ez loses through a loss
tangent, Hz through a complex permittivity).

Gradients are checked three ways:

- the kernel (V1): the measurement at a frozen field, the field's coefficients
  held while the nodes move (the field is carried by its mesh), against
  fourth-order central differences; and the exact invariances of that partial
  (V2, translation and rotation);
- the chain (C1): through `gfem.solve`, the port lines held in place;
- the discrete identities of `test_2d_power.py`, differentiated: the power
  through a cut does not depend on the cut (C2), and a region absorbs what leaves it
  (C3). The ratio of an identity's gradient to the gradient of its terms is
  the number the tolerance is read against.

The explicit material term of the dissipated power (the region's own
coefficients enter the operator that is contracted) is checked at a frozen
field against differences of the forward.
"""

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import gfem
from gfem import design
from gfem._engine import cache
from gfem.errors import NonDifferentiableError

sys.path.insert(0, str(Path(__file__).parents[1]))
import source2d_cases
from finite_differences import RTOL, assert_gradient_matches, unit_directions
from slab2d import write_slab

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
LENGTH = 2.0e-6
F = c / 1.55e-6
TAN = 0.02
DIRECT = gfem.SolverOptions(order=2, linear_solver="direct")
POLARIZATIONS = ["Ez", "Hz"]
# a discrete identity holds to the direct solver's residual (value identities
# measured 2e-15 on quantities of order one); a quantity that is an Im of a
# cancelling sum has its round-off amplified by stored over absorbed power
# (about 50 here), and its gradient assembles about 1e-14 of round-off per
# term: gate 1e-8 (the 3D network-identity gradient gate), four decades over
# the measured values recorded beside each check
IDENTITY = 1e-8
# an exact invariance of the node partial, relative to the sum of the magnitudes
# of its terms: the terms are Im of cancelling sums (factor about 50 over the
# 1e-14 assembly round-off) and the sum has 4e3 terms of random sign: 1e-9
INVARIANCE = 1e-9


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("power_gradients") / "slab.msh",
        thick=0.22,
        clear=0.6,
        h_core=0.055,
        h_clad=0.165,
        length=2.0,
        n_x=8,
        split_core=True,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _lines(mesh, *names):
    return np.unique(
        np.concatenate([mesh.surface_elements[mesh.elements(n)].ravel() for n in names])
    )


def altitude(mesh) -> float:
    """The smallest triangle altitude, m: the length scale of a node move."""
    x = np.asarray(mesh.imported_nodes, float)
    triangles = np.asarray(mesh.volume_elements)
    a, b, d = (x[triangles[:, k]] for k in range(3))
    u, v = b - a, d - a
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    longest = np.max(
        [np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, d), (d, a))], axis=0
    )
    return float(np.min(2 * area / longest))


def mid_material(pol, eps=3.476**2, tan=TAN):
    """The lossy middle: a loss tangent in Ez, a complex permittivity in Hz."""
    if pol == "Ez":
        return gfem.Material(eps_r=eps, tan_delta=tan)
    base = gfem.MaterialField.uniform("core_mid", gfem.Material(eps_r=eps))
    return dataclasses.replace(base, eps_r=eps * (1 - 1j * tan))


def build(mesh, pol, *, mid=None, left=None, lossy=True):
    if mid is None:
        mid = mid_material(pol, tan=TAN if lossy else 0.0)
        if not lossy:
            mid = gfem.Material(eps_r=3.476**2)
    core = gfem.Material(eps_r=3.476**2)
    return gfem.Model(
        mesh,
        materials={
            "core_left": core if left is None else left,
            "core_mid": mid,
            "core_right": core,
            "clad": gfem.Material(eps_r=1.444**2),
        },
        boundaries=[gfem.PEC("outer")],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )


def solve_field(model, pol):
    problem = gfem.Driven([F], excite="p1", polarization=pol, keep_fields=True)
    result = gfem.solve(model, problem, options=DIRECT)
    return result.e_field(F) if pol == "Ez" else result.h_field(F)


def left_of(x):
    return lambda cent: cent[:, 0] < x * LENGTH


def flow_at(x):
    return lambda f, m: gfem.power_flow(f, left_of(x), model=m)


def flow_of_mid(f, m):
    return gfem.power_flow(f, ["core_mid"], model=m)


def dissipated(f, m):
    return gfem.dissipated_power(f, model=m)["core_mid"]


MEASURES = {
    "power_flow": flow_at(0.5),
    "dissipated_power": dissipated,
}


@pytest.fixture(scope="module", params=POLARIZATIONS)
def solved(request, mesh):
    pol = request.param
    model = build(mesh, pol)
    return pol, model, solve_field(model, pol)


def nodes_read_by(mesh, name):
    """The nodes of the triangles of a region: a direction there is not diluted."""
    return np.unique(np.asarray(mesh.volume_elements)[mesh.elements(name)].ravel())


def direction(mesh, rng, nodes_of=None, *, hold_ports=False):
    """A unit direction moving ``nodes_of`` (all by default), ports held if asked."""
    n = len(mesh.imported_nodes)
    keep = np.arange(n) if nodes_of is None else np.asarray(nodes_of)
    if hold_ports:
        keep = np.setdiff1d(keep, _lines(mesh, "port1", "port2"))
    d = np.zeros((n, 2))
    d[keep] = rng.normal(size=(len(keep), 2))
    return d / np.linalg.norm(d)


# --- V1: the kernel at a frozen field -------------------------------------------


def frozen(measure, mesh, pol, field):
    """The measurement as a function of the nodes, the field's coefficients held."""

    def j(nodes):
        moved = mesh.with_nodes(nodes)
        return measure(dataclasses.replace(field, mesh=moved), build(moved, pol))

    return j


@pytest.mark.parametrize("measure", list(MEASURES))
def test_the_node_partial_at_a_frozen_field_matches_differences(mesh, solved, measure):
    pol, _, field = solved
    j = frozen(MEASURES[measure], mesh, pol, field)
    x0 = jnp.asarray(mesh.imported_nodes)
    rng = np.random.default_rng(1)
    middle = nodes_read_by(mesh, "core_mid")
    directions = [direction(mesh, rng), direction(mesh, rng, middle)]
    # fourth-order central difference at delta = l / 100 (l the smallest
    # altitude): truncation (delta / l)^4 / 30 = 3e-10 relative at most; the
    # frozen field costs no solve, so the round-off is the evaluation's 1e-15
    # times the Im cancellation (about 50) over delta / l, 5e-12: gate 1e-8
    assert_gradient_matches(j, x0, directions, step=altitude(mesh) / 100, rel=1e-8)


@pytest.mark.parametrize("measure", list(MEASURES))
def test_the_node_partial_is_invariant_under_translation_and_rotation(
    mesh, solved, measure
):
    pol, _, field = solved
    x0 = np.asarray(mesh.imported_nodes, float)
    g = np.asarray(jax.grad(frozen(MEASURES[measure], mesh, pol, field))(x0))
    assert np.abs(g).max() > 0
    translation = np.abs(g.sum(axis=0)).max() / np.abs(g).sum()
    centred = x0 - x0.mean(axis=0)
    torque = centred[:, 0] * g[:, 1] - centred[:, 1] * g[:, 0]
    rotation = abs(torque.sum()) / np.abs(torque).sum()
    assert translation <= INVARIANCE
    assert rotation <= INVARIANCE


# --- C1: the chain through the solve --------------------------------------------


def through_solve(measure, mesh, pol, **leaves):
    def j(nodes):
        model = build(mesh.with_nodes(nodes), pol, **leaves)
        return measure(solve_field(model, pol), model)

    return j


@pytest.mark.parametrize("measure", list(MEASURES))
def test_the_node_gradient_through_the_solve_matches_differences(mesh, solved, measure):
    pol = solved[0]
    j = through_solve(MEASURES[measure], mesh, pol)
    x0 = jnp.asarray(mesh.imported_nodes)
    rng = np.random.default_rng(2)
    middle = nodes_read_by(mesh, "core_mid")
    directions = [
        direction(mesh, rng, hold_ports=True),
        direction(mesh, rng, middle, hold_ports=True),
    ]
    # delta = l / 100: truncation 3e-10; the solve's round-off (1e-14 relative
    # to the objective, the factors rebuilt) over delta / l and the directional
    # derivative's dilution over about 1e3 moved nodes: 1e-8, a 1e2 margin
    # under the gate
    assert_gradient_matches(j, x0, directions, step=altitude(mesh) / 100, rel=RTOL)


# --- C2, C3: the differentiated identities --------------------------------------


def _norm(g):
    return float(np.linalg.norm(np.asarray(g)))


def test_a_lossless_slab_has_no_cut_dependence_in_its_node_gradient(mesh, solved):
    pol = solved[0]

    def j(cut):
        def f(nodes):
            model = build(mesh.with_nodes(nodes), pol, lossy=False)
            field = solve_field(model, pol)
            return flow_at(cut)(field, model)

        return f

    x0 = jnp.asarray(mesh.imported_nodes)
    first = jax.grad(j(0.25))(x0)
    difference = jax.grad(lambda x: j(0.25)(x) - j(0.75)(x))(x0)
    # measured ratio recorded in the report; the gradient of an identically
    # zero function is a difference of two assemblies of about 1e-14 each
    assert _norm(difference) <= IDENTITY * _norm(first)


def test_the_cut_difference_has_the_gradient_of_the_absorbed_power(mesh, solved):
    pol = solved[0]

    def terms(nodes):
        model = build(mesh.with_nodes(nodes), pol)
        field = solve_field(model, pol)
        return (
            flow_at(0.25)(field, model) - flow_at(0.75)(field, model),
            dissipated(field, model),
            flow_of_mid(field, model),
        )

    x0 = jnp.asarray(mesh.imported_nodes)
    cuts = jax.grad(lambda x: terms(x)[0] - terms(x)[1])(x0)
    inside = jax.grad(lambda x: terms(x)[1] + terms(x)[2])(x0)
    absorbed = jax.grad(lambda x: terms(x)[1])(x0)
    assert _norm(cuts) <= IDENTITY * _norm(absorbed)
    assert _norm(inside) <= IDENTITY * _norm(absorbed)


def test_the_cut_difference_has_the_gradient_of_the_absorbed_power_by_materials(
    mesh, solved
):
    pol = solved[0]
    n = len(mesh.elements("core_left"))
    eps0 = jnp.full(n, 3.476**2)

    def terms(eps):
        left = dataclasses.replace(
            gfem.MaterialField.uniform("core_left", gfem.Material(eps_r=3.476**2)),
            eps_r=eps,
        )
        model = build(mesh, pol, left=left)
        field = solve_field(model, pol)
        return (
            flow_at(0.25)(field, model) - flow_at(0.75)(field, model),
            dissipated(field, model),
        )

    cuts = jax.grad(lambda e: terms(e)[0] - terms(e)[1])(eps0)
    absorbed = jax.grad(lambda e: terms(e)[1])(eps0)
    assert _norm(absorbed) > 0
    assert _norm(cuts) <= IDENTITY * _norm(absorbed)


# --- the explicit material term at a frozen field --------------------------------


def per_element(_mesh, eps_r, tan_delta, conductivity):
    base = gfem.MaterialField.uniform("core_mid", gfem.Material(eps_r=12.0))
    return dataclasses.replace(
        base, eps_r=eps_r, tan_delta=tan_delta, conductivity=conductivity
    )


@pytest.fixture(scope="module", params=POLARIZATIONS)
def frozen_leaves(request, mesh):
    """A lossy middle with per-element leaves, solved once; the leaves as drawn."""
    pol = request.param
    n = len(mesh.elements("core_mid"))
    rng = np.random.default_rng(0)
    eps = 12.0 + 0.3 * rng.random(n)
    if pol == "Ez":
        # complex permittivity and loss tangent together, passive
        eps = eps - 1j * (0.05 + 0.05 * rng.random(n))
    tan = 0.02 + 0.01 * rng.random(n)
    sigma = (50.0 + 10 * rng.random(n)) if pol == "Ez" else np.zeros(n)
    leaves = {"eps_r": eps, "tan_delta": tan, "conductivity": sigma}
    model = build(mesh, pol, mid=per_element(mesh, eps, tan, sigma))
    return pol, leaves, solve_field(model, pol), n


def _frozen_power(mesh, pol, field, leaf, base):
    def p(x):
        mid = per_element(mesh, **{**base, leaf: x})
        return dissipated(field, build(mesh, pol, mid=mid))

    return p


# each leaf's fourth-order step: the power is linear in every coefficient of the
# Ez form and rational in them in the Hz form, so the truncation
# (step^4 f''''' / 30) is far under 1e-10 relative at steps of a tenth of the
# leaf's scale; the round-off 1e-16 |P| / step is under 1e-10 as well
STEPS = {"eps_r": 1e-2, "tan_delta": 1e-2, "conductivity": 1e-1}


@pytest.mark.parametrize("leaf", ["eps_r", "tan_delta", "conductivity"])
def test_the_direct_share_of_a_leaf_matches_differences(mesh, frozen_leaves, leaf):
    pol, leaves, field, n = frozen_leaves
    if pol == "Hz" and leaf == "conductivity":
        pytest.skip("covered at zero conductivity below")
    p = _frozen_power(mesh, pol, field, leaf, leaves)
    x = jnp.asarray(leaves[leaf])
    rng = np.random.default_rng(3)
    directions = unit_directions(rng, (n,), 2)
    if np.iscomplexobj(leaves[leaf]):
        # the imaginary direction of a complex leaf, base Im passive
        directions = [*directions, 1j * unit_directions(rng, (n,), 1)[0]]
    assert_gradient_matches(p, x, directions, step=STEPS[leaf], rel=RTOL)


def test_hz_conductivity_at_zero_has_its_derivative_through_the_latent_piece(mesh):
    n = len(mesh.elements("core_mid"))
    eps, tan = 12.1, 0.02
    plain = gfem.Material(eps_r=eps, tan_delta=tan)
    field = solve_field(build(mesh, "Hz", mid=plain), "Hz")
    uniform = per_element(mesh, np.full(n, eps), np.full(n, tan), np.zeros(n))

    def traced(sigma):
        mid = dataclasses.replace(uniform, conductivity=sigma)
        return dissipated(field, build(mesh, "Hz", mid=mid))

    # a per-element conductivity is refused in Hz, so the uniform derivative
    # is the sum of the cotangent over the elements, against a plain material
    got = float(np.sum(np.real(jax.grad(traced)(jnp.zeros(n)))))

    def power(sigma):
        mid = gfem.Material(eps_r=eps, tan_delta=tan, conductivity=sigma)
        return float(dissipated(field, build(mesh, "Hz", mid=mid)))

    h = 1.0
    # one-sided, second order: truncation (h / sigma_s)^2 with sigma_s =
    # omega eps0 |eps| = 1.3e5 S/m, 6e-11 relative; round-off 1e-16 / h: the
    # gate leaves four decades
    fd = (-power(2 * h) + 4 * power(h) - 3 * power(0.0)) / (2 * h)
    assert got == pytest.approx(fd, rel=RTOL)


def test_a_leaf_the_loss_does_not_read_has_an_exact_zero_gradient(mesh, frozen_leaves):
    pol, leaves, field, n = frozen_leaves

    def power_by_mu(mu):
        mid = dataclasses.replace(per_element(mesh, **leaves), mu_r=mu)
        return dissipated(field, build(mesh, pol, mid=mid))

    n_left = len(mesh.elements("core_left"))

    def power_by_lossless_eps(eps):
        left = dataclasses.replace(
            gfem.MaterialField.uniform("core_left", gfem.Material(eps_r=3.476**2)),
            eps_r=eps,
        )
        model = build(mesh, pol, mid=per_element(mesh, **leaves), left=left)
        return dissipated(field, model)

    # structurally unread, so the cotangent is zeros and not a small number
    assert np.all(jax.grad(power_by_mu)(jnp.ones(n)) == 0.0)
    assert np.all(jax.grad(power_by_lossless_eps)(jnp.full(n_left, 12.0)) == 0.0)


# --- layer grids, blends and laws, on the line mesh --------------------------------

GHZ = 1e9
F_LINE = 5e9
DRUDE = gfem.PermittivityLaw(
    eps_inf=1.0, terms=[gfem.Drude(plasma_frequency=20 * GHZ, damping=2 * GHZ)]
)
A = gfem.Material(eps_r=2.0, tan_delta=0.01)
B = gfem.Material(eps_r=12.0, tan_delta=0.05)


@pytest.fixture(scope="module")
def line():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def line_model(line, design_field, pol="Ez"):
    return gfem.Model(
        line,
        materials={"feed": gfem.Material(), "design": design_field},
        boundaries=(gfem.PEC("side"),) if pol == "Hz" else (),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def line_field(model, pol):
    problem = gfem.Driven([F_LINE], excite="p1", polarization=pol, keep_fields=True)
    result = gfem.solve(model, problem, options=DIRECT)
    return result.e_field(F_LINE) if pol == "Ez" else result.h_field(F_LINE)


def design_power(field, model):
    return gfem.dissipated_power(field, model=model)["design"]


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_pixels_of_a_layer_grid_have_the_direct_share_of_the_power(line, pol):
    grid = design.LayerGrid(line, "design", pitch=1e-3)
    rng = np.random.default_rng(1)
    rho0 = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))

    def model_of(rho):
        blend = gfem.MaterialField.interpolate(
            grid.to_elements(rho), A, B, scheme="linear"
        )
        return line_model(line, blend, pol)

    field = line_field(model_of(rho0), pol)

    def power(rho):
        return design_power(field, model_of(rho))

    # the power is a quadratic form in the pixels' blend through the
    # interpolated coefficients, smooth: truncation (step^4 f^(5) / 30) under
    # 1e-9 at step 1e-2 on a blend of order one; round-off 1e-16 / step
    assert_gradient_matches(
        power, rho0, unit_directions(rng, grid.shape, 2), step=1e-2, rel=RTOL
    )


def test_an_element_blend_with_a_permittivity_law_end_has_its_direct_share(line):
    n = len(line.elements("design"))
    rng = np.random.default_rng(2)
    rho0 = jnp.asarray(rng.uniform(0.0, 0.3, n))
    law_end = gfem.Material(eps_r=DRUDE)

    def model_of(rho):
        blend = gfem.MaterialField.interpolate(rho, A, law_end, scheme="linear")
        return line_model(line, blend)

    field = line_field(model_of(rho0), "Ez")
    assert_gradient_matches(
        lambda rho: design_power(field, model_of(rho)),
        rho0,
        unit_directions(rng, (n,), 2),
        step=1e-3,
        rel=RTOL,
    )


def test_the_law_parameters_of_a_lossy_region_are_refused(mesh):
    field = solve_field(build(mesh, "Ez"), "Ez")

    def power(plasma):
        law = gfem.PermittivityLaw(
            eps_inf=3.0,
            terms=[gfem.Drude(plasma_frequency=plasma, damping=2 * GHZ)],
        )
        mid = gfem.Material(eps_r=law)
        return dissipated(field, build(mesh, "Ez", mid=mid))

    with pytest.raises(NonDifferentiableError, match="permittivity-law parameters"):
        jax.grad(power)(jnp.asarray(20 * GHZ))


def test_an_hz_material_field_with_a_conductivity_raises_as_the_solve_does(mesh):
    pol = "Hz"
    field = solve_field(build(mesh, pol), pol)
    n = len(mesh.elements("core_mid"))
    mid = per_element(mesh, np.full(n, 12.0), np.full(n, 0.02), np.full(n, 5.0))
    with pytest.raises(NotImplementedError, match="conductivity"):
        dissipated(field, build(mesh, pol, mid=mid))
    # and under a trace, where the values are read in the host: the callback
    # carries the error out as a runtime error
    with pytest.raises(
        (NotImplementedError, jax.errors.JaxRuntimeError), match="conductivity"
    ):
        jax.jit(
            lambda s: dissipated(
                field,
                build(
                    mesh,
                    pol,
                    mid=dataclasses.replace(
                        per_element(
                            mesh, np.full(n, 12.0), np.full(n, 0.02), np.full(n, 5.0)
                        ),
                        conductivity=s * jnp.ones(n),
                    ),
                ),
            )
        )(jnp.asarray(5.0))


# --- losslessness by structure, jit, vmap ------------------------------------------


def lossless_left_power(mesh, field, eps):
    # the other leaves are built outside the trace: a loss tangent staged by
    # jit has no value, so it would count as lossy
    left = dataclasses.replace(LEFT, eps_r=eps)
    model = build(mesh, "Ez", left=left)
    return gfem.dissipated_power(field, model=model)["core_left"]


LEFT = gfem.MaterialField.uniform("core_left", gfem.Material(eps_r=3.476**2))


def test_a_lossless_region_is_exactly_zero_under_jit_with_a_traced_permittivity(
    mesh,
):
    field = solve_field(build(mesh, "Ez"), "Ez")
    value, grad = jax.jit(
        jax.value_and_grad(lambda eps: lossless_left_power(mesh, field, eps))
    )(jnp.asarray(3.476**2))
    # a real traced permittivity is lossless by its dtype: a constant, not a
    # number that happens to be zero
    assert float(value) == 0.0
    assert float(grad) == 0.0


def test_a_complex_traced_permittivity_is_lossy_under_jit(mesh):
    field = solve_field(build(mesh, "Ez"), "Ez")
    mid = float(dissipated(field, build(mesh, "Ez")))
    value = jax.jit(lambda eps: lossless_left_power(mesh, field, eps + 0j))(
        jnp.asarray(3.476**2)
    )
    # lossy by structure at an imaginary part of zero: a round-off number, at
    # most 1e-15 of the lossy region's power (the quadratic form's cancellation)
    assert abs(float(value)) <= 1e-12 * mid


@pytest.mark.parametrize("measure", ["power_flow", "dissipated_power"])
def test_jit_gradients_equal_eager_gradients(mesh, solved, measure):
    pol, _, field = solved
    # a region name keeps the side concrete under jit
    by_region = {
        "power_flow": flow_of_mid,
        "dissipated_power": dissipated,
    }[measure]
    j = frozen(by_region, mesh, pol, field)
    x = jnp.asarray(mesh.imported_nodes)
    eager = jax.grad(j)(x)
    jitted = jax.jit(jax.grad(j))(x)
    # the same host computations; only JAX-side reductions may reorder, a few
    # ulp times the conditioning (<= 1e-13 measured on these models): 1e-10
    rel = np.linalg.norm(eager - jitted) / np.linalg.norm(eager)
    assert rel < 1e-10


def test_the_material_gradient_under_jit_equals_eager(mesh, frozen_leaves):
    pol, leaves, field, _n = frozen_leaves
    p = _frozen_power(mesh, pol, field, "tan_delta", leaves)
    x = jnp.asarray(leaves["tan_delta"])
    eager = jax.grad(p)(x)
    jitted = jax.jit(jax.grad(p))(x)
    assert np.linalg.norm(eager - jitted) / np.linalg.norm(eager) < 1e-10


def _two_sets(mesh, rng):
    x0 = np.asarray(mesh.imported_nodes, float)
    shift = direction(mesh, rng, hold_ports=True) * 0.05 * altitude(mesh)
    return [jnp.asarray(x0), jnp.asarray(x0 + shift)]


@pytest.mark.parametrize("measure", ["power_flow", "dissipated_power"])
def test_vmap_over_node_sets_equals_the_loop(mesh, solved, measure):
    pol, _, field = solved
    j = frozen(
        {"power_flow": flow_of_mid, "dissipated_power": dissipated}[measure],
        mesh,
        pol,
        field,
    )
    sets = _two_sets(mesh, np.random.default_rng(7))
    batched = jax.vmap(jax.grad(j))(jnp.stack(sets))
    for k, x in enumerate(sets):
        alone = jax.grad(j)(x)
        rel = np.linalg.norm(batched[k] - alone) / np.linalg.norm(alone)
        # the same host computations, one set at a time: 1e-10
        assert rel < 1e-10


# --- refusals ------------------------------------------------------------------


@pytest.fixture(scope="module")
def disk():
    return gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(), "um")


def disk_model(mesh, nodes=None):
    air = gfem.Material()
    moved = mesh if nodes is None else mesh.with_nodes(nodes)
    return gfem.Model(
        moved,
        materials={"disk": gfem.Material(eps_r=4.0, tan_delta=0.1), "air": air},
        boundaries=[gfem.Absorbing("outer", order=1)],
        background=air,
    )


def test_the_node_gradients_of_an_incident_column_are_refused(disk):
    import math

    model = disk_model(disk)
    wave = gfem.PlaneWave("w", theta=math.pi / 2, phi=0.3, polarization="TM")
    problem = gfem.Driven(
        2e14, excite=(), sources=wave, polarization="Ez", keep_fields=True
    )
    result = gfem.solve(model, problem, options=DIRECT)
    field = result.e_field(2e14, "w")
    x0 = jnp.asarray(disk.imported_nodes)

    def power(nodes):
        return gfem.power_flow(field, ["disk"], model=disk_model(disk, nodes))

    def sections(nodes):
        return gfem.cross_sections(
            result, "w", model=disk_model(disk, nodes)
        ).extinction[0]

    for objective in (power, sections):
        with pytest.raises(
            NonDifferentiableError,
            match=r"load pairing of an incident column on a 2D model.*node derivative",
        ):
            jax.grad(objective)(x0)
    # the scattered part has no load to pair
    scattered = jax.grad(
        lambda nodes: gfem.power_flow(
            result.e_field(2e14, "w", part="scattered"),
            ["disk"],
            model=disk_model(disk, nodes),
        )
    )(x0)
    assert np.abs(np.asarray(scattered)).max() > 0


def test_a_layer_grid_refuses_the_node_gradient_of_a_measurement(line):
    grid = design.LayerGrid(line, "design", pitch=1e-3)
    rho = jnp.asarray(np.random.default_rng(1).uniform(0.2, 0.8, grid.shape))
    blend = gfem.MaterialField.interpolate(grid.to_elements(rho), A, B, scheme="linear")
    field = line_field(line_model(line, blend), "Ez")
    x0 = jnp.asarray(line.imported_nodes)

    def power(nodes):
        moved = line.with_nodes(nodes)
        return design_power(
            dataclasses.replace(field, mesh=moved), line_model(moved, blend)
        )

    with pytest.raises(NonDifferentiableError, match=r"layer grid of 'design'"):
        jax.grad(power)(x0)


def test_symmetry_planes_refuse_the_node_gradient_of_a_measurement(tmp_path):
    path = write_slab(
        tmp_path / "half.msh", 0.4, 0.4, h_core=0.2, h_clad=0.2, half=True
    )
    half = gfem.Mesh.from_gmsh(path, length_unit="um")
    model = gfem.Model(
        half,
        materials={
            "core": gfem.Material(eps_r=4.0, tan_delta=0.1),
            "clad": gfem.Material(),
        },
        boundaries=(gfem.Absorbing("outer"),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        symmetry_planes=gfem.SymmetryPlane("y", "PEC", position=0.0),
    )
    problem = gfem.Driven(3e14, excite="p1", polarization="Ez", keep_fields=True)
    field = gfem.solve(model, problem, options=DIRECT).e_field(3e14)

    def power(nodes):
        # a model keeps its own mesh object: the topology is the field's
        moved = model.mesh.with_nodes(nodes)
        return gfem.dissipated_power(
            dataclasses.replace(field, mesh=moved), model=model.replace(mesh=moved)
        )["core"]

    with pytest.raises(
        NonDifferentiableError, match=r"symmetry planes.*symmetry_planes out"
    ):
        jax.grad(power)(jnp.asarray(model.mesh.imported_nodes))


# --- the cache bound -------------------------------------------------------------


@pytest.mark.parametrize("measure", ["power_flow", "dissipated_power"])
def test_the_gradients_of_a_sum_over_node_sets_are_the_sums_of_the_gradients(
    mesh, solved, measure, monkeypatch
):
    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)
    pol, _, field = solved
    j = frozen(
        {"power_flow": flow_of_mid, "dissipated_power": dissipated}[measure],
        mesh,
        pol,
        field,
    )
    sets = _two_sets(mesh, np.random.default_rng(8))
    alone = [jax.grad(j)(x) for x in sets]
    both = jax.grad(lambda a, b: j(a) + j(b), argnums=(0, 1))(*sets)
    # the same operators at the same nodes, summation order only: round-off
    # times the conditioning (about 1e-12); a stale mesh gives percent errors
    for got, ref in zip(both, alone, strict=True):
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-8
