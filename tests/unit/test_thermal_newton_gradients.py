r"""Gradients of `gfem.SteadyThermal` with a temperature-dependent conductivity.

The Newton solve differentiates by the transpose of its converged Jacobian: the
heated state and, under a rise cotangent, the source-free state each carry a
multiplier. Every gradient is checked against a fourth-order finite difference
of the whole solve (`finite_differences.assert_gradient_matches`).

Steps. The objective is a region mean of the temperature, $f \sim 3 \times
10^2$ K, so the solve's noise is $\delta_f \sim 64\,\kappa\,\epsilon\,|f|$
at worst (Newton stops its scaled residual at 64 ulp, and the direct solves
add $\kappa\epsilon$); the measured scatter (a fifth difference at a step
far below the truncation scale, divided by its noise gain 16) is a few
$10^{-14}$ K. The fourth-order central difference then errs by

    $h^4 |f^{(5)}| / 30 + 1.5\,\delta_f / h$,

smallest at $h_\mathrm{opt} = (\delta_f / |f^{(5)}|)^{1/5}$ (up to a factor of
order one). Each input here is a multiplier of its nominal value, so
$|f^{(5)}|$ is of the order of the nominal $f$ times the nonlinearity's own
fifth derivative, a few K (measured by a fifth difference at a coarse step: see
`STEPS`); the comments of `STEPS` give the measured values and $h_\mathrm{opt}$.
Each check runs at the step and at half of it: the truncation of the half step
is 16 times smaller and its round-off twice as large, so agreement of both to
the gate shows neither dominates.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches, unit_directions

import gfem

TL = gfem.TemperatureLaw
EPS = float(np.finfo(float).eps)
DIRECT = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)
SECOND = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
T_REF = 300.0
#: Nominal heat source (W/m^3), bottom temperature, convection h (W/(m^2 K)) and
#: ambient, side flux (W/m^2) and face heat on the top (W/m^2).
Q0, TB0, H0, TA0, F0, S0 = 5e14, 300.0, 3e7, 310.0, 5e7, 2e7

LAWS = {
    "linear": lambda p: TL.linear(
        148.0 * p[0], -2e-3 * p[1], reference_temperature=T_REF * p[2]
    ),
    "power": lambda p: TL.power(
        148.0 * p[0], -1.3 * p[1], reference_temperature=T_REF * p[2]
    ),
    "reciprocal_linear": lambda p: TL.reciprocal_linear(
        148.0 * p[0], 2e-3 * p[1], reference_temperature=T_REF * p[2]
    ),
    # knots off the temperatures the boundaries pin (300 K, 310 K) and over the
    # 300 to 327 K the mixed bar reaches (the uniform one stops at 316 K, so its
    # last two values are unread: gradient exactly 0)
    "table": lambda p: TL.table(
        [290.0, 305.0, 315.0, 322.0, 330.0],
        148.0 * p * np.array([1.1, 1.0, 0.95, 0.9, 0.85]),
    ),
}
NOMINAL = {
    "linear": np.ones(3),
    "power": np.ones(3),
    "reciprocal_linear": np.ones(3),
    "table": np.ones(5),
}


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    """A bar of 8 layers: surfaces "bottom", "top", "side"."""
    path = tmp_path_factory.mktemp("newton_gradients") / "bar.msh"
    return gfem.Mesh.from_gmsh(
        sm.write_msh22(path, sm.plate(1.0, 1.0, (("bar", 4.0),), (1, 1, 8)))
    )


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """ "lower" (constant) under "upper" (law)."""
    path = tmp_path_factory.mktemp("newton_gradients") / "stack.msh"
    mesh = sm.plate(1.0, 1.0, (("lower", 2.0), ("upper", 2.0)), (1, 1, 4))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh))


def _material(law):
    """A law's material, or a constant region's differentiable `MaterialField`."""
    if isinstance(law, TL):
        return gfem.Material(eps_r=1.0, thermal_conductivity=law)
    return gfem.MaterialField(thermal_conductivity=law)


def _sheet(mesh, amount):
    face = np.zeros(len(mesh.triangles))
    face[mesh.elements("top")] = 1.0
    return gfem.HeatSource(
        regions=(),
        _kind="electromagnetic",
        _density=jnp.zeros(len(mesh.tetrahedra)),
        _face_density=amount * jnp.asarray(face),
    )


def _boundary_case(mesh, uniform, x, law=None):
    """Model and problem of the bar for the multipliers ``x`` of the nominal values.

    ``x = (q, T_bottom, h, T_ambient, flux, face heat)``; the uniform variant has
    no flux, and its ambient equals the bottom temperature (``x[3]`` is then
    a multiplier of the same 300 K, so it moves the ambient alone).
    """
    law = TL.power(148.0, -1.3, reference_temperature=T_REF) if law is None else law
    if uniform:
        boundaries = [
            gfem.FixedTemperature("bottom", temperature=TB0 * x[1]),
            gfem.Convection("top", coefficient=H0 * x[2], ambient=TB0 * x[3]),
        ]
    else:
        boundaries = [
            gfem.FixedTemperature("bottom", temperature=TB0 * x[1]),
            gfem.Convection("top", coefficient=H0 * x[2], ambient=TA0 * x[3]),
            gfem.HeatFlux("side", flux=F0 * x[4]),
        ]
    model = gfem.Model(mesh, materials={"bar": _material(law)}, boundaries=boundaries)
    heat = [gfem.HeatSource.uniform("bar", power_density=Q0 * x[0])]
    if not uniform:
        heat.append(_sheet(mesh, S0 * x[5]))
    return model, gfem.SteadyThermal(heat)


def _read(result, output):
    """Region means: the temperature, the rise, or a weighted sum of both."""
    t = gfem.region_mean(result.temperature, "bar")
    r = gfem.region_mean(result.rise, "bar")
    return {"temperature": t, "rise": r, "both": 1.0 * t + 0.4 * r}[output]


OUTPUTS = ("temperature", "rise", "both")


def _check(objective, x, axis_steps, rng):
    """Gradient against the difference along each axis and one random direction.

    Each direction is checked at its step and at half of it; the random one,
    which moves every input, takes the smallest step.
    """
    grad = jax.grad(objective)(x)
    axes = np.eye(len(x))
    cases = [(axes[i], step) for i, step in enumerate(axis_steps)]
    cases.append((unit_directions(rng, x.shape, 1)[0], min(axis_steps)))
    for direction, step in cases:
        for h in (step, step / 2):
            assert_gradient_matches(objective, x, [direction], step=h, grad=grad)


# --- sources and boundary values ----------------------------------------------
#
# Inputs are multipliers of the nominal values, in the order of `_boundary_case`:
# source, bottom temperature, h, ambient, flux, face heat. Measured on the bar
# (fifth difference of the region mean of the temperature, at a step of 1e-7
# divided by its noise gain 16, for delta_f; at a step of 0.2 over 0.2^5 for
# f5): delta_f between 7e-14 and 7e-13 K; |f5| = 1e-4, 4e2, 2e1, 4, 1e-6, 4e-9 K
# for the six inputs, so h_opt = (delta_f / |f5|)^(1/5) = 0.02, 0.001, 0.002,
# 0.002, 0.05, 0.2. The gate (1e-6 relative) is far above the optimum's error,
# so each step sits where truncation and round-off are both below 1e-9
# relative, 3 to 10 times h_opt for the strongly curved inputs: the measured
# error of the gradient against the difference is then 1e-12 to 1e-9 (T_b at
# 0.005: 4e-11; h at 0.005: 1e-10; ambient at 0.02: 3e-10; source at 0.05:
# 1e-12). The uniform and mixed bars, the rise and the temperature give the same
# orders of magnitude.
BOUNDARY_STEPS = (0.05, 0.005, 0.005, 0.02, 0.1, 0.1)


@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "mixed"])
@pytest.mark.parametrize("output", OUTPUTS)
def test_sources_and_boundary_values_match_a_difference(bar, uniform, output):
    count = 4 if uniform else 6

    def objective(x):
        model, problem = _boundary_case(bar, uniform, x)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    _check(objective, jnp.ones(count), BOUNDARY_STEPS[:count], np.random.default_rng(1))


# --- the law parameters --------------------------------------------------------
#
# Inputs are multipliers of the nominal value, coefficient or exponent, and
# reference temperature (a table: of each value). Measured as above, for the
# mean of the temperature plus 0.4 times that of the rise: delta_f 1e-13 to
# 1e-12 K; |f5| = 7e2 to 9e2 (value), 1e-5 to 4e-4 (the linear coefficient and
# the exponent, the law bending by a few percent over the 30 K), 5e1 to 1e3
# (reference temperature) so h_opt = 0.001-0.002 (value, reference) and
# 0.01-0.1 (coefficient, exponent). Steps: 0.005 for the value and the
# reference (truncation 1e-9 relative measured, round-off 1e-10), 0.05 for the
# coefficient and the exponent (4e-11 measured).
#
# A table's values are different: its slope jumps at a knot, so a point whose
# temperature crosses a knot between the samples makes the objective's
# derivative jump (the solve's analogue of a point leaving its element). The
# heated bar moves each point by about 30 K per unit multiplier, and the 96 points
# of the mesh spread over 27 K, so the nearest point is within 0.01 K of a
# knot, and a step of 0.005 (measured error 1e-5) crosses it: the table's
# steps are 0.002 (error 1e-10 measured) and half of it. delta_f / (0.001 |g|)
# with |g| >= 0.05 gives round-off below 4e-8.
SMOOTH = (0.005, 0.05, 0.005)
LAW_STEPS = {
    "linear": SMOOTH,
    "power": SMOOTH,
    "reciprocal_linear": SMOOTH,
    "table": (0.002,) * 5,
}


@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "mixed"])
@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("form", list(LAWS))
def test_every_law_parameter_matches_a_difference(bar, form, output, uniform):
    build = LAWS[form]

    def objective(p):
        model, problem = _boundary_case(bar, uniform, np.ones(6), build(p))
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    x = jnp.asarray(NOMINAL[form])
    _check(objective, x, LAW_STEPS[form], np.random.default_rng(2))


@pytest.mark.parametrize("form", ["power", "table"])
def test_a_second_order_solve_matches_a_difference(bar, form):
    build = LAWS[form]

    def objective(p):
        model, problem = _boundary_case(bar, False, np.ones(6), build(p))
        return _read(gfem.solve(model, problem, options=SECOND), "both")

    x = jnp.asarray(NOMINAL[form])
    _check(objective, x, LAW_STEPS[form], np.random.default_rng(3))


# --- a constant region beside a law --------------------------------------------


@pytest.mark.parametrize("output", OUTPUTS)
def test_a_constant_regions_material_field_matches_a_difference(stack, output):
    n = len(stack.elements("lower"))
    law = TL.power(148.0, -1.3, reference_temperature=T_REF)

    def objective(k):
        model = gfem.Model(
            stack,
            materials={
                "lower": gfem.MaterialField(thermal_conductivity=60.0 * k),
                "upper": _material(law),
            },
            boundaries=[
                gfem.FixedTemperature("bottom", temperature=300.0),
                gfem.FixedTemperature("top", temperature=350.0),
            ],
        )
        problem = gfem.SteadyThermal(
            gfem.HeatSource.uniform(["lower", "upper"], power_density=Q0)
        )
        result = gfem.solve(model, problem, options=DIRECT)
        r = gfem.region_mean(result.rise, "lower") + gfem.region_mean(
            result.rise, "upper"
        )
        t = gfem.region_mean(result.temperature, "lower")
        return {"temperature": t, "rise": r, "both": t + 0.4 * r}[output]

    # Measured along the three random unit directions below: delta_f 7e-14 to
    # 2e-13 K, |f5| from 4e-3 to 0.24 K (one multiplier moves the mean by a
    # fraction of a kelvin, the law bending it by a few percent), so h_opt =
    # (delta_f / |f5|)^(1/5) = 0.01 to 0.04. At steps 0.02 and 0.01 the measured
    # error is 1e-9 to 2e-9 and 5e-11 to 2e-10 relative (1e-6 at 0.1).
    x = jnp.ones(n)
    grad = jax.grad(objective)(x)
    assert np.abs(np.asarray(grad)).max() > 0
    rng = np.random.default_rng(4)
    for direction in unit_directions(rng, x.shape, 3):
        for step in (0.02, 0.01):
            assert_gradient_matches(objective, x, [direction], step=step, grad=grad)


# --- a constant law is the linear path ------------------------------------------


def _kappa(mesh):
    """The condition number of the free stiffness of the bar at 300 K (order 1)."""
    from gfem._engine.thermal import SteadyThermalRule, _Conduction
    from gfem._linalg.base import free_mask

    model, problem = _boundary_case(mesh, False, np.ones(6))
    rule = SteadyThermalRule(model, problem, DIRECT)
    space, built = rule._space(model)
    free = free_mask(space.FreeDofs(), space.ndof)
    operator = _Conduction(rule, model, built, space, free)
    try:
        k = operator.stiffness(rule._constant(space, T_REF)).toarray()
        return float(np.linalg.cond(k[np.ix_(free, free)]))
    finally:
        operator.release()


@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "mixed"])
@pytest.mark.parametrize("output", OUTPUTS)
def test_a_constant_laws_gradients_are_the_linear_paths(bar, uniform, output):
    constant = TL.power(148.0, 0.0, reference_temperature=T_REF)

    def with_law(x):
        model, problem = _boundary_case(bar, uniform, x[:6], constant)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    def with_material(x):
        model, problem = _boundary_case(bar, uniform, x[:6], 148.0)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    x = jnp.ones(6)
    got = np.asarray(jax.grad(with_law)(x))
    want = np.asarray(jax.grad(with_material)(x))
    # The forward and the adjoint each solve one matrix that the two paths
    # assemble differently (a point value times a weight against a P0 times
    # the same weight) by a few ulp per entry, and each solve's relative error is
    # kappa * eps; Newton adds its 64 ulp stop (V3 of the forward). The gradient
    # is a product of two such solves, so its error is below 2 * kappa * 64 eps
    # of the largest component (a smaller component carries the larger one's
    # absolute error). Measured: kappa = 119, so the bound is 3.4e-12 relative;
    # the largest difference is 3e-14 relative (6e-13 absolute).
    bound = 2 * _kappa(bar) * 64 * EPS * np.abs(want).max()
    assert np.abs(got - want).max() <= bound
    # the boundary values carry no inert component to compare against 0 / 0
    assert np.abs(want).max() > 0


@pytest.mark.parametrize("output", OUTPUTS)
def test_a_constant_laws_value_gradient_is_the_conductivitys(bar, output):
    """d/d(value) of a constant law is d/dk of the constant material."""

    def with_law(v):
        model, problem = _boundary_case(
            bar, False, np.ones(6), TL.power(v, 0.0, reference_temperature=T_REF)
        )
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    def with_material(v):
        model, problem = _boundary_case(bar, False, np.ones(6), v)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    got = float(jax.grad(with_law)(148.0))
    want = float(jax.grad(with_material)(148.0))
    bound = 2 * _kappa(bar) * 64 * EPS * abs(want)
    assert abs(got - want) <= bound


# --- refusals and transformations -----------------------------------------------


def test_node_gradients_of_a_law_model_are_refused(bar):
    model, problem = _boundary_case(bar, False, np.ones(6))

    def objective(nodes):
        mesh = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(bar), [nodes])
        result = gfem.solve(model.replace(mesh=mesh), problem, options=DIRECT)
        return gfem.region_mean(result.temperature, "bar")

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"mesh node coordinates \(shape gradients\) are not available",
    ):
        jax.grad(objective)(jnp.asarray(bar.nodes))


def test_a_jitted_gradient_matches_the_eager_one(bar):
    def objective(x):
        model, problem = _boundary_case(bar, False, x)
        return _read(gfem.solve(model, problem, options=DIRECT), "both")

    x = jnp.ones(6)
    eager = np.asarray(jax.grad(objective)(x))
    jitted = np.asarray(jax.jit(jax.grad(objective))(x))
    # the same operations on the same data: the two solves differ by the
    # run-dependent order of threaded sums only (one thread here)
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=0)
