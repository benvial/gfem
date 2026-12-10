r"""Gradients of `gfem.ElectroThermal`.

The coupled Newton solve differentiates by the transpose of its converged block
Jacobian: the heated state carries one multiplier $(\lambda_\varphi, \lambda_T,
\lambda_V)$, and under a rise cotangent the source-free temperature carries a
second, thermal one. Every gradient is checked against a fourth-order finite
difference of the whole solve (`finite_differences.assert_gradient_matches`).

Steps. The objectives are region means of the temperature ($f \sim 3 \times
10^2$ K), of the rise, of the potential and the resistance $V/I$ ($f \sim 4$
ohm). The solve's noise is $\delta_f \sim 64\,\kappa\,\epsilon\,|f|$ at worst
(Newton stops its scaled residual at 64 ulp, the direct solves add $\kappa
\epsilon$); the fourth-order central difference then errs by

    $h^4 |f^{(5)}| / 30 + 1.5\,\delta_f / h$,

smallest at $h_\mathrm{opt} = (\delta_f / |f^{(5)}|)^{1/5}$ (up to a factor of
order one). Each input here is a multiplier of its nominal value; the comments
of `DRIVE_STEPS` and `LAW_STEPS` give the measured $\delta_f$, $|f^{(5)}|$ and
$h_\mathrm{opt}$. Each check runs at the step and at half of it: the truncation
of the half step is 16 times smaller and its round-off twice as large, so
agreement of both to the gate shows neither dominates.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine.thermal import SteadyThermalRule, _Conduction
from gfem._linalg.base import free_mask

TL = gfem.TemperatureLaw
EPS = float(np.finfo(float).eps)
DIRECT = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)
SECOND = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
LENGTH = 4.0  # um
T0 = 300.0
SIGMA, K = 1.0e6, 148.0
#: The three drives that give the same state: 0.1 V across R = 4 ohm.
DRIVES = {"voltage": 0.1, "current": 0.025, "power": 2.5e-3}
#: Nominal convection h (W/(m^2 K)), ambient (K), uniform heat (W/m^3) and side
#: flux (W/m^2).
H0, TA0, Q0, F0 = 3e7, 310.0, 2e14, 5e7
TERMINALS = {"a": "bottom"}

SIGMA_LAWS = {
    # rho = rho0 (1 + alpha theta): resistance grows with the temperature
    "reciprocal_linear": lambda p: TL.reciprocal_linear(
        SIGMA * p[0], 4e-3 * p[1], reference_temperature=T0 * p[2]
    ),
    # two knots bracketing the 300 to 342 K the bar reaches: linear in T with no
    # interior knot, so no quadrature point can cross a kink under the FD step
    # (a kink makes the FD error non-monotone in the step, which a smooth-error
    # derivation cannot bound)
    "table": lambda p: TL.table([290.0, 360.0], SIGMA * p * np.array([1.1, 0.85])),
}
K_LAWS = {
    "power": lambda p: TL.power(K * p[0], -1.3 * p[1], reference_temperature=T0 * p[2]),
}
NOMINAL = {"reciprocal_linear": np.ones(3), "table": np.ones(2), "power": np.ones(3)}


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    """A bar of 8 layers: surfaces "bottom", "top", "side"."""
    path = tmp_path_factory.mktemp("et_gradients") / "bar.msh"
    return gfem.Mesh.from_gmsh(
        sm.write_msh22(path, sm.plate(1.0, 1.0, (("bar", LENGTH),), (1, 1, 8)))
    )


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """ "lower" (constant) under "upper" (laws)."""
    path = tmp_path_factory.mktemp("et_gradients") / "stack.msh"
    mesh = sm.plate(1.0, 1.0, (("lower", 2.0), ("upper", 2.0)), (1, 1, 4))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh))


def _material(sigma, k):
    """A law-carrying material, or constants as the differentiable field."""
    if isinstance(sigma, TL) or isinstance(k, TL):
        return gfem.Material(eps_r=1.0, conductivity=sigma, thermal_conductivity=k)
    return gfem.MaterialField(conductivity=sigma, thermal_conductivity=k)


def _read(result, output):
    """A region mean, the resistance, or the dissipated power."""
    return {
        "temperature": lambda: gfem.region_mean(result.temperature, "bar"),
        "rise": lambda: gfem.region_mean(result.rise, "bar"),
        "both": lambda: (
            gfem.region_mean(result.temperature, "bar")
            + 0.4 * gfem.region_mean(result.rise, "bar")
        ),
        "resistance": lambda: result.voltage[0] / result.current[0],
        "potential": lambda: gfem.region_mean(result.potential, "bar"),
        "power": lambda: result.power,
    }[output]()


def _case(mesh, x, drive, sigma, k):
    """Model and problem of the bar for the multipliers ``x`` of the nominal values.

    ``x = (drive, T_bottom, h, T_ambient, q, flux)``: the bottom face is held at
    ``300 x[1]`` K, the top convects, the sides take a flux, a uniform heat adds
    to the Joule heat.
    """
    model = gfem.Model(
        mesh,
        materials={"bar": _material(sigma, k)},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0 * x[1]),
            gfem.Convection("top", coefficient=H0 * x[2], ambient=TA0 * x[3]),
            gfem.HeatFlux("side", flux=F0 * x[5]),
        ],
    )
    problem = gfem.ElectroThermal(
        TERMINALS,
        "top",
        heat=gfem.HeatSource.uniform("bar", power_density=Q0 * x[4]),
        **{drive: DRIVES[drive] * x[0]},
    )
    return model, problem


OUTPUTS = ("temperature", "rise", "resistance", "both")


def _check(objective, x, axis_steps, rng, inert=()):
    """Gradient against the difference along each axis and one random direction.

    Each direction is checked at its step and at half of it; the random one,
    which moves every input, takes the smallest step. An ``inert`` axis has a
    zero gradient by symmetry (a relative difference cannot resolve it): its
    gradient must stay below $10^{-9}$ of the largest other one, the difference
    noise there being $1.5\\,\\delta_f/h \\sim 10^{-10}$ ($\\delta_f \\sim 3 \\times
    10^{-13}$, $h = 0.005$) against gradients of order one.
    """
    grad = jax.grad(objective)(x)
    for i in inert:
        rest = np.delete(np.abs(np.asarray(grad)), list(inert))
        assert abs(float(grad[i])) < 1e-9 * rest.max()
    axes = np.eye(len(x))
    cases = [(axes[i], step) for i, step in enumerate(axis_steps) if i not in inert]
    cases.append((unit_directions(rng, x.shape, 1)[0], min(axis_steps)))
    for direction, step in cases:
        for h in (step, step / 2):
            assert_gradient_matches(objective, x, [direction], step=h, grad=grad)


# --- the drive, the boundary values and the heat source ---------------------------
#
# Inputs are multipliers of the nominal values: drive, bottom temperature, h,
# ambient, uniform heat, side flux. The steps are the measured ones (see the
# module doc; delta_f and |f5| by a fifth difference at 1e-7 and 0.2).
#
# Measured at the nominal point (delta_f 7e-14 to 9e-13, the largest over
# outputs and drives): |f5| up to 5.3e2 (drive), 4.1e2 (T_bottom), 1e2 (h),
# 6.5 (T_ambient), 4e-6 (q), 4e-6 (flux), so h_opt >= 6e-4, 9e-4, 8e-4, 2e-3,
# 0.04, 0.04. The rise of a voltage drive is the worst on T_bottom: 9.4e-9 at
# 0.005 and 2.4e-6 at 0.02, hence 0.005 on the first three axes (truncation
# <= 4e-9 relative, measured), 0.01 on the ambient, 0.1 on the two inert heat
# inputs (whose errors are round-off, 1e-11).
DRIVE_STEPS = (0.005, 0.005, 0.005, 0.01, 0.1, 0.1)


@pytest.mark.parametrize("output", [*OUTPUTS, "potential", "power"])
@pytest.mark.parametrize("drive", list(DRIVES))
def test_drive_boundary_and_heat_gradients_match_a_difference(bar, drive, output):
    if (drive, output) == ("power", "power"):
        pytest.skip(
            "the power is the drive: every gradient but the drive's is 0 to 1e-19, "
            "which a relative difference check cannot resolve"
        )
    sigma = SIGMA_LAWS["reciprocal_linear"](np.ones(3))
    k = K_LAWS["power"](np.ones(3))

    def objective(x):
        model, problem = _case(bar, x, drive, sigma, k)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    _check(objective, jnp.ones(6), DRIVE_STEPS, np.random.default_rng(1))


# --- the law parameters --------------------------------------------------------
LAW_STEPS = {
    # |f5| of the value, the coefficient, the reference: 9.0e3, 3.1e-2, 4.9e-2
    "reciprocal_linear": (0.005, 0.05, 0.005),
    # |f5| 67 and 2.4e4 (sigma at the two knots), delta_f 2e-13: errors <= 1e-7
    "table": (0.005,) * 2,
    # |f5| 3.2e3, 1.1e-2, 6.2e3
    "power": (0.005, 0.05, 0.005),
}


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("drive", list(DRIVES))
@pytest.mark.parametrize("form", list(SIGMA_LAWS))
def test_every_conductivity_law_parameter_matches_a_difference(
    bar, form, drive, output
):
    k = K_LAWS["power"](np.ones(3))

    def objective(p):
        model, problem = _case(bar, np.ones(6), drive, SIGMA_LAWS[form](p), k)
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    _check(
        objective,
        jnp.asarray(NOMINAL[form]),
        LAW_STEPS[form],
        np.random.default_rng(2),
        # at a fixed power a uniform scale of sigma leaves the current density,
        # hence the heat and the temperature, unchanged (the resistance moves)
        inert=(
            (0,)
            if drive == "power"
            and form == "reciprocal_linear"
            and output != "resistance"
            else ()
        ),
    )


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("drive", list(DRIVES))
def test_every_thermal_conductivity_law_parameter_matches_a_difference(
    bar, drive, output
):
    sigma = SIGMA_LAWS["reciprocal_linear"](np.ones(3))

    def objective(p):
        model, problem = _case(bar, np.ones(6), drive, sigma, K_LAWS["power"](p))
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    _check(objective, jnp.ones(3), LAW_STEPS["power"], np.random.default_rng(3))


def test_a_second_order_solve_matches_a_difference(bar):
    sigma = SIGMA_LAWS["reciprocal_linear"](np.ones(3))

    def objective(p):
        model, problem = _case(bar, np.ones(6), "current", sigma, K_LAWS["power"](p))
        return _read(gfem.solve(model, problem, options=SECOND), "both")

    _check(objective, jnp.ones(3), LAW_STEPS["power"], np.random.default_rng(4))


# --- a constant region beside the laws -------------------------------------------


@pytest.mark.parametrize("drive", ["voltage", "current"])
@pytest.mark.parametrize("output", ["temperature", "resistance", "both"])
def test_a_constant_regions_conductivities_match_a_difference(stack, drive, output):
    n = len(stack.elements("lower"))
    sigma = SIGMA_LAWS["reciprocal_linear"](np.ones(3))
    k = K_LAWS["power"](np.ones(3))

    def objective(x):
        model = gfem.Model(
            stack,
            materials={
                "lower": gfem.MaterialField(
                    conductivity=SIGMA * x[:n], thermal_conductivity=K * x[n:]
                ),
                "upper": gfem.Material(
                    eps_r=1.0, conductivity=sigma, thermal_conductivity=k
                ),
            },
            boundaries=[
                gfem.FixedTemperature("bottom", temperature=T0),
                gfem.FixedTemperature("top", temperature=T0),
            ],
        )
        problem = gfem.ElectroThermal(TERMINALS, "top", **{drive: DRIVES[drive]})
        result = gfem.solve(model, problem, options=DIRECT)
        t = gfem.region_mean(result.temperature, "lower") + gfem.region_mean(
            result.temperature, "upper"
        )
        return {
            "temperature": t,
            "resistance": result.voltage[0] / result.current[0],
            "both": t + result.voltage[0] / result.current[0],
        }[output]

    x = jnp.ones(2 * n)
    grad = jax.grad(objective)(x)
    assert np.abs(np.asarray(grad)).max() > 0
    rng = np.random.default_rng(5)
    for direction in unit_directions(rng, x.shape, 3):
        for step in (0.02, 0.01):
            assert_gradient_matches(objective, x, [direction], step=step, grad=grad)


# --- constant laws are the one-way chain ------------------------------------------


def _kappa(mesh):
    """The condition number of the free thermal stiffness of the bar at 300 K."""
    model = _chain_model(mesh, np.ones(5))
    rule = SteadyThermalRule(model, gfem.SteadyThermal(), DIRECT)
    space, built = rule._space(model)
    free = free_mask(space.FreeDofs(), space.ndof)
    operator = _Conduction(rule, model, built, space, free)
    try:
        k = operator.stiffness(rule._constant(space, T0)).toarray()
        return float(np.linalg.cond(k[np.ix_(free, free)]))
    finally:
        operator.release()


def _chain_model(mesh, x):
    return gfem.Model(
        mesh,
        materials={
            "bar": gfem.MaterialField(
                conductivity=SIGMA * x[1], thermal_conductivity=K * x[2]
            )
        },
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0 * x[3]),
            gfem.Convection("top", coefficient=H0 * x[4], ambient=TA0),
        ],
    )


@pytest.mark.parametrize("output", ["temperature", "rise", "resistance"])
def test_constant_materials_have_the_chains_gradients(bar, output):
    """ElectroThermal with constant conductivities against the one-way chain.

    The chain is DCConduction, joule_heating, SteadyThermal.

    Inputs: voltage, sigma, k, bottom temperature, h.
    """

    def coupled(x):
        model = _chain_model(bar, x)
        problem = gfem.ElectroThermal(TERMINALS, "top", voltage=0.1 * x[0])
        return _read(gfem.solve(model, problem, options=DIRECT), output)

    def chain(x):
        model = _chain_model(bar, x)
        dc = gfem.solve(model, gfem.DCConduction(TERMINALS, "top"), options=DIRECT)
        heat = gfem.joule_heating(dc, voltage=0.1 * x[0])
        result = gfem.solve(model, gfem.SteadyThermal(heat), options=DIRECT)
        if output == "resistance":
            return 1.0 / dc.conductance[0, 0]
        return _read_chain(result, output)

    x = jnp.ones(5)
    got = np.asarray(jax.grad(coupled)(x))
    want = np.asarray(jax.grad(chain)(x))
    # The coupled and the chained solves assemble the same matrices and solve the
    # same linear systems (the potential rows do not depend on T, so the block
    # Newton ends in two steps), each to kappa * eps, plus the 64-ulp floor
    # Newton stops at. A gradient is the product of two such solves (state and
    # multiplier), each side's Joule term quadratic in the potential: the bound
    # is 4 kappa 64 eps of the largest component, the smaller ones carrying its
    # absolute error. kappa (thermal) is measured by `_kappa`: 119, so the bound
    # is 6.7e-12
    # of the largest component. Measured differences relative to it: 1.6e-15
    # (temperature), 4.1e-15 (rise), 1.0e-14 (resistance), i.e. 2e-4 to 1.5e-3 of
    # the bound.
    bound = 4 * _kappa(bar) * 64 * EPS * np.abs(want).max()
    assert np.abs(got - want).max() <= bound
    assert np.abs(want).max() > 0


def _read_chain(result, output):
    return {
        "temperature": gfem.region_mean(result.temperature, "bar"),
        "rise": gfem.region_mean(result.rise, "bar"),
    }[output]


# --- refusals ---------------------------------------------------------------------


def test_node_gradients_are_refused(bar):
    model, problem = _case(
        bar, np.ones(6), "voltage", SIGMA_LAWS["reciprocal_linear"](np.ones(3)), K
    )

    def objective(nodes):
        mesh = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(bar), [nodes])
        result = gfem.solve(model.replace(mesh=mesh), problem, options=DIRECT)
        return gfem.region_mean(result.temperature, "bar")

    with pytest.raises(gfem.NonDifferentiableError, match="shape gradients"):
        jax.grad(objective)(jnp.asarray(bar.nodes))


def test_a_jitted_gradient_matches_the_eager_one(bar):
    sigma = SIGMA_LAWS["reciprocal_linear"](np.ones(3))

    def objective(x):
        model, problem = _case(bar, x, "current", sigma, K)
        return _read(gfem.solve(model, problem, options=DIRECT), "both")

    x = jnp.ones(6)
    eager = np.asarray(jax.grad(objective)(x))
    jitted = np.asarray(jax.jit(jax.grad(objective))(x))
    # the same operations on the same data, one thread: the two solves differ by
    # nothing but the run-dependent order of sums
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=0)
