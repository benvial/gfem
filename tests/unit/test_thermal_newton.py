"""`gfem.SteadyThermal` with a temperature-dependent conductivity: the Newton forward.

The bars are structured tetrahedral meshes along z (1 um square cross-section,
lengths in um); the Kirchhoff transform of a power law gives their closed form.
"""

import functools
import logging
import re

import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import newton, points, quadrature
from gfem._engine.thermal import SteadyThermalRule, _Conduction
from gfem._linalg.base import free_mask

TL = gfem.TemperatureLaw
UM = 1e-6
LENGTH = 4.0  # um
LOGGER = "gfem.solver"
EPS = float(np.finfo(float).eps)
K0, T0, EXPONENT = 148.0, 300.0, -1.3
POWER = TL.power(K0, EXPONENT, reference_temperature=T0)


def _direct(order: int = 1) -> gfem.SolverOptions:
    return gfem.SolverOptions(order=order, linear_solver="direct", threads=1)


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    """A bar of 8 layers: surfaces "bottom", "top", "side" (insulated)."""
    path = tmp_path_factory.mktemp("newton") / "bar8.msh"
    mesh = sm.plate(1.0, 1.0, (("bar", LENGTH),), (1, 1, 8))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh))


@pytest.fixture(scope="module")
def two_layers(tmp_path_factory):
    """Two stacked layers, "lower" then "upper", surfaces as `plate`'s."""
    path = tmp_path_factory.mktemp("newton") / "two.msh"
    mesh = sm.plate(1.0, 1.0, (("lower", 2.0), ("upper", 2.0)), (1, 1, 4))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh))


def _model(mesh, material, bottom=T0, top=T0, **kwargs):
    materials = material if isinstance(material, dict) else {"bar": material}
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=bottom),
            gfem.FixedTemperature("top", temperature=top),
        ],
        **kwargs,
    )


def _law_material(law):
    return gfem.Material(eps_r=1.0, thermal_conductivity=law)


def _heat(power_density: float, region: str = "bar") -> gfem.HeatSource:
    # a 1 um x 1 um x LENGTH um region: power = density * volume
    return gfem.HeatSource.uniform(region, power_density=power_density)


def _kirchhoff(z_um, bottom, top):
    """The temperature of the source-free power-law bar (exact).

    $U(T) = k_0 T_0 (T/T_0)^{a+1}/(a+1)$ is linear in z between the ends.
    """
    a = EXPONENT

    def transform(t):
        return K0 * T0 / (a + 1) * (t / T0) ** (a + 1)

    u = transform(bottom) + (transform(top) - transform(bottom)) * z_um / LENGTH
    return T0 * (u * (a + 1) / (K0 * T0)) ** (1 / (a + 1))


# --- V3: a constant law is a constant material --------------------------------


def _kappa(model, order):
    """The 2-norm condition number of the free stiffness of a law model."""
    rule = SteadyThermalRule(model, gfem.SteadyThermal(), _direct(order))
    space, built = rule._space(model)
    free = free_mask(space.FreeDofs(), space.ndof)
    operator = _Conduction(rule, model, built, space, free)
    try:
        full = rule._constant(space, T0)
        k = operator.stiffness(full).toarray()[np.ix_(free, free)]
        return float(np.linalg.cond(k))
    finally:
        operator.release()


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize(
    "law",
    [
        TL.power(2.0, 0.0, reference_temperature=T0),
        TL.linear(2.0, 0.0, reference_temperature=T0),
        TL.reciprocal_linear(2.0, 0.0, reference_temperature=T0),
        TL.table([250.0, 450.0], [2.0, 2.0]),
    ],
    ids=["power", "linear", "reciprocal", "table"],
)
def test_a_constant_law_is_a_constant_material(two_layers, law, order):
    # the upper layer holds the law, the lower a constant: law and constant
    # elements share one solve; boundaries differ so the source-free state is
    # itself a Newton solve
    constant = gfem.Material(eps_r=1.0, thermal_conductivity=2.0)
    lower = gfem.Material(eps_r=1.0, thermal_conductivity=0.5)
    heat = _heat(1e14, "upper")
    problem = gfem.SteadyThermal(heat)
    model_law = _model(
        two_layers, {"lower": lower, "upper": _law_material(law)}, 300.0, 340.0
    )
    model_const = _model(two_layers, {"lower": lower, "upper": constant}, 300.0, 340.0)
    got = gfem.solve(model_law, problem, options=_direct(order))
    want = gfem.solve(model_const, problem, options=_direct(order))
    scale = float(np.abs(np.asarray(want.temperature.coefficients)).max())
    kappa = _kappa(model_law, order)
    # Two linear solves of one matrix up to its assembly round-off (a point
    # value times a weight against a P0 times the same weight: a few ulp per
    # entry) each leave a relative error ~ kappa * eps; Newton stops its
    # residual at 64 ulp of the row scale, so the state is within
    # kappa * 64 eps of it. Measured kappa (order 1, 2): 75 and 3.6e3; the
    # measured difference 2e-13 K and 4e-12 K, against bounds of 4e-10 and
    # 2e-8 K.
    bound = kappa * 64 * EPS * scale
    for name in ("temperature", "rise"):
        a = np.asarray(getattr(got, name).coefficients)
        b = np.asarray(getattr(want, name).coefficients)
        assert np.abs(a - b).max() <= bound


# --- V4: the IRS points are the form's points ---------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_the_rule_points_are_the_forms_points(bar, order):
    import ngsolve as ngs

    model = _model(bar, _law_material(POWER))
    rule = SteadyThermalRule(model, gfem.SteadyThermal(), _direct(order))
    _, built = rule._space(model)
    irs = points.rule_space(model, order, is_complex=False)
    rule_points = quadrature.dx(order)
    # the weights of the points: the IRS mass matrix is diagonal
    mass = ngs.BilinearForm(irs)
    mass += irs.TrialFunction() * irs.TestFunction() * rule_points
    mass.Assemble()
    r, c, v = (np.asarray(t) for t in mass.mat.COO())
    assert not np.any(v[r != c])
    weights = np.zeros(irs.ndof)
    weights[r[r == c]] = v[r == c]
    # a value that differs at every point, integrated element by element by
    # the form (L2 of order 0: one test function 1 per element) ...
    k_q = ngs.GridFunction(irs)
    values = 1.0 + np.random.default_rng(0).random(irs.ndof)
    k_q.vec.FV().NumPy()[:] = values
    cells = ngs.L2(built.mesh, order=0)
    form = ngs.LinearForm(cells)
    form += k_q * cells.TestFunction() * rule_points
    form.Assemble()
    through_form = form.vec.FV().NumPy()
    # ... against the sum of weight times value over the element's points
    per_cell = irs.ndof // built.mesh.ne
    by_points = (weights * values).reshape(-1, per_cell).sum(axis=1)
    # each side sums per_cell terms, each rounded once: 4 ulp of their absolute
    # sum covers both (per_cell <= 24 for the degree-4 tetrahedron rule)
    absolute = (weights * values).reshape(-1, per_cell).sum(axis=1)
    assert np.abs(through_form - by_points).max() <= 4 * EPS * absolute.max() * per_cell


# --- the Newton iteration -------------------------------------------------------


@pytest.fixture
def records(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    return lambda: [r for r in caplog.records if r.name == LOGGER]


def _residuals(read):
    return [r.residual for r in read() if hasattr(r, "iteration")]


def _damping(read):
    return [r.damping for r in read() if hasattr(r, "iteration")]


def _solves(read):
    return [r for r in read() if hasattr(r, "continuation_steps")]


def test_newton_converges_quadratically_on_a_kirchhoff_bar(bar, records):
    model = _model(bar, _law_material(POWER), 300.0, 400.0)
    gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    history = _residuals(records)
    # Quadratic convergence squares the error, so log r grows by a factor
    # near 2 per step while r is above the rounding floor (~ 64 eps ~ 1e-14);
    # measured here: 1.4e-5, 1.6e-9, 8e-16 (log ratio 1.8). 1.5 leaves room
    # for a mesh-dependent constant.
    above = [r for r in history if r > 1e-13]
    assert len(above) >= 2
    for before, after in zip(above, history[1 : len(above) + 1], strict=False):
        assert np.log(after) / np.log(before) >= 1.5
    assert 2 <= len(history) <= 6
    assert min(_damping(records)) == 1.0
    (solve,) = _solves(records)
    assert solve.continuation_steps == 0


def test_a_steep_table_is_damped(bar, records):
    # k falls from 148 to 1 W/(m K) over 20 K: the full step overshoots into
    # the flat part of the table, so backtracking must engage
    steep = TL.table([300.0, 310.0, 320.0], [148.0, 10.0, 1.0])
    model = _model(bar, _law_material(steep))
    with pytest.warns(gfem.TemperatureRangeWarning):
        result = gfem.solve(model, gfem.SteadyThermal(_heat(1e16)), options=_direct())
    assert min(_damping(records)) < 1.0
    # above 320 K the table holds k = 1: the peak is ~ 300 + q L^2 / 8 / 1 =
    # 2.0e4 K (measured 2.03e4 K, the ends being cooler than the flat part)
    assert float(np.asarray(result.temperature.coefficients).max()) > 1e4


# k = k0 (T/T0)^20 rises steeply with T. The first linear solve, k frozen at
# k(T0), puts the bar's middle at T0 + q L^2 / (8 k0) = 1.4e4 K against 416 K
# exact; from there Newton on this convex law closes about 1/21 of the gap
# per step while far (T_{n+1} - T ~ a / (a + 1) (T_n - T)), so the full load
# needs 78 iterations by plain Newton (measured at both orders with the cap
# lifted) against the cap of 50: plain Newton fails, the ramp's steps 1/2
# and 1 then converge (63 iterations in all, measured).
STEEP_RISE = TL.power(K0, 20.0, reference_temperature=T0)
STEEP_RISE_SOURCE = 1e18  # W/m^3


def _kirchhoff_middle(q, exponent):
    r"""The exact temperature in the middle of a bar with both ends at $T_0$.

    $U(T) - U(T_0) = q L^2 / 8$ there, $U = k_0 T_0 (T/T_0)^{a+1} / (a + 1)$.
    """
    w = q * (LENGTH * UM) ** 2 / 8
    return T0 * (1 + (exponent + 1) * w / (K0 * T0)) ** (1 / (exponent + 1))


# Tolerances. Against the closed form: the ends hold a layer of width
# 2 k0 T0 / ((a + 1) q L) ~ 1 nm that no mesh here resolves, so the middle's
# error is the discretization's, measured 0.48 K (order 1) and 0.015 K
# (order 2) on this 8-layer bar, 0.27 K and 0.023 K on 16 layers; the bounds
# are 1.5 times the larger. The ramp's half-load state sits 13 K below, the
# first linear solve 1.4e4 K above, so the check tells them apart.
# Against plain Newton on the same discrete system: both states have
# |R_i| <= 64 eps s_i on every row, so they differ by at most
# 2 * 64 eps ||A^{-1}||_inf max T, A the Jacobian with rows divided by s and
# columns times max T: ||A^{-1}||_inf measured 39 (order 1) and 251
# (order 2), taken as 50 and 300; the difference measured 8.6 and 51
# eps max T.
@pytest.mark.parametrize(
    "case", [(1, 0.75, 50.0), (2, 0.035, 300.0)], ids=["order 1", "order 2"]
)
def test_a_load_plain_newton_misses_is_reached_by_continuation(
    bar, records, monkeypatch, case
):
    order, discretization, inverse_norm = case
    model = _model(bar, _law_material(STEEP_RISE))
    problem = gfem.SteadyThermal(_heat(STEEP_RISE_SOURCE))
    ramped = gfem.solve(model, problem, options=_direct(order))
    (solve,) = _solves(records)
    assert solve.converged
    assert solve.continuation_steps >= 1
    assert solve.smallest_step is not None
    middle = np.array([0.5, 0.5, LENGTH / 2]) * UM
    got = float(np.asarray(ramped.temperature.at(middle)))
    assert abs(got - _kirchhoff_middle(STEEP_RISE_SOURCE, 20.0)) < discretization

    # the same discrete system by plain Newton, its iteration cap lifted
    monkeypatch.setattr(
        newton, "newton", functools.partial(newton.newton, max_iterations=500)
    )
    plain = gfem.solve(model, problem, options=_direct(order))
    _, plain_solve = _solves(records)
    assert plain_solve.converged
    assert plain_solve.continuation_steps == 0
    assert 60 <= plain_solve.iterations <= 100  # 78 measured: beyond the cap
    want = np.asarray(plain.temperature.coefficients)
    np.testing.assert_allclose(
        np.asarray(ramped.temperature.coefficients),
        want,
        rtol=0,
        atol=2 * newton.FLOOR_ULPS * EPS * inverse_norm * float(want.max()),
    )


def test_a_non_uniform_bar_matches_the_kirchhoff_value_on_a_coarse_mesh(bar):
    model = _model(bar, _law_material(POWER), 300.0, 400.0)
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    nodes = np.asarray(bar.nodes)
    inner = (nodes[:, 2] > 1e-9 * UM) & (nodes[:, 2] < (LENGTH - 1e-9) * UM)
    got = np.asarray(result.temperature.at(nodes[inner]))
    error = np.abs(got - _kirchhoff(nodes[inner][:, 2] / UM, 300.0, 400.0)).max()
    # The error is the order 1 discretization's (the Newton floor, ~1e-13 K, is
    # far below it): measured 2.0e-3 K on this 8-layer bar of 1 um by 1 um cells
    # and 3.8e-3 K on 4 layers; the bound is 1.5 times the measured value.
    assert error < 3e-3
    assert error > 1e-4  # the check sees the discretization, not a vacuum


def test_a_uniform_boundary_gives_the_uniform_source_free_state(bar):
    model = _model(bar, _law_material(POWER))
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    np.testing.assert_array_equal(np.asarray(result.rise.coefficients), 0.0)
    np.testing.assert_array_equal(np.asarray(result.temperature.coefficients), T0)


def test_the_rise_is_the_temperature_minus_the_source_free_state(bar):
    model = _model(bar, _law_material(POWER), 300.0, 380.0)
    cold = gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    hot = gfem.solve(model, gfem.SteadyThermal(_heat(1e15)), options=_direct())
    # one source-free state: the hot solve's rise adds back to its temperature
    # to the Newton floor of both solves (64 eps of ~400 K each)
    np.testing.assert_allclose(
        np.asarray(hot.temperature.coefficients) - np.asarray(hot.rise.coefficients),
        np.asarray(cold.temperature.coefficients),
        rtol=0,
        atol=64 * EPS * 400.0 * 10,
    )
    assert float(hot.power) > 0.0


def test_a_law_beside_an_excluded_region_solves(two_layers):
    model = _model(
        two_layers,
        {
            "lower": gfem.Material(eps_r=1.0, thermal_conductivity=1.0),
            "upper": _law_material(POWER),
        },
        300.0,
        300.0,
    )
    # the lower layer is out of the thermal domain; its top face is the end
    sink = gfem.Model(
        two_layers,
        materials=model.materials,
        boundaries=[gfem.FixedTemperature("top", temperature=300.0)],
        excluded={"thermal": ("lower",)},
    )
    result = gfem.solve(
        sink, gfem.SteadyThermal(_heat(1e14, "upper")), options=_direct()
    )
    assert float(np.asarray(result.rise.coefficients).max()) > 0.0


def _law_outside(two_layers, lower):
    """A lower layer excluded from thermal, a constant upper layer kept."""
    return gfem.Model(
        two_layers,
        materials={
            "lower": gfem.Material(
                eps_r=1.0,
                thermal_conductivity=lower,
                mass_density=1.0,
                specific_heat=1.0,
            ),
            "upper": gfem.Material(
                eps_r=1.0, thermal_conductivity=1.0, mass_density=1.0, specific_heat=1.0
            ),
        },
        boundaries=[gfem.FixedTemperature("top", temperature=300.0)],
        excluded={"thermal": ("lower",)},
    )


def test_a_law_in_an_excluded_region_leaves_a_steady_solve_linear(two_layers):
    result = gfem.solve(
        _law_outside(two_layers, POWER),
        gfem.SteadyThermal(_heat(1e14, "upper")),
        options=_direct(),
    )
    assert float(np.asarray(result.rise.coefficients).max()) > 0.0
    other = gfem.solve(
        _law_outside(two_layers, 1.0),
        gfem.SteadyThermal(_heat(1e14, "upper")),
        options=_direct(),
    )
    # the same operations run on the same data (the excluded layer is never
    # read); separate direct solves agree to ~1e-12 relative, 1e-10 leaves margin
    np.testing.assert_allclose(
        np.asarray(result.rise.coefficients),
        np.asarray(other.rise.coefficients),
        rtol=1e-10,
        atol=0.0,
    )


def test_a_law_in_an_excluded_region_leaves_a_transient_solve_running(two_layers):
    problem = gfem.TransientThermal(_heat(1e10, "upper"), duration=1e-6, steps=3)
    result = gfem.solve(_law_outside(two_layers, POWER), problem, options=_direct())
    assert result is not None


def test_a_law_inside_the_thermal_domain_still_refuses_a_transient_solve(two_layers):
    model = _law_outside(two_layers, POWER).replace(excluded={})
    problem = gfem.TransientThermal(_heat(1e10, "upper"), duration=1e-6, steps=3)
    with pytest.raises(NotImplementedError, match="region 'lower'"):
        gfem.solve(model, problem, options=_direct())


# --- ranges, refusals, failure ------------------------------------------------------


def test_a_table_read_outside_its_range_warns_once_with_the_range(bar):
    table = TL.table([300.0, 320.0], [148.0, 100.0])
    model = _model(bar, _law_material(table), 300.0, 400.0)
    with pytest.warns(gfem.TemperatureRangeWarning) as caught:
        gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    assert len(caught) == 1
    text = str(caught[0].message)
    for part in ("'bar'", "thermal_conductivity", "300 to 320 K"):
        assert part in text
    assert re.search(r"solved 30\d(\.\d+)? to 39\d(\.\d+)? K", text)


def test_the_range_check_reads_the_source_free_state_too(bar, monkeypatch):
    # heating raises every point, and a fixed face pins the extremes of both
    # states to the same boundary values, so no run separates the two states'
    # ranges: the check is observed on the temperatures it reads instead
    seen = []
    original = _Conduction.read_ranges

    def spy(self, full):
        seen.append(np.array(full))
        return original(self, full)

    monkeypatch.setattr(_Conduction, "read_ranges", spy)
    table = TL.table([250.0, 450.0], [148.0, 100.0])
    different = _model(bar, _law_material(table), 300.0, 400.0)
    gfem.solve(different, gfem.SteadyThermal(_heat(1e15)), options=_direct())
    # the warning reads the heated state, then the solved source-free one
    assert len(seen) == 2
    assert np.abs(seen[0] - seen[1]).max() > 1.0
    seen.clear()
    same = _model(bar, _law_material(table), 300.0, 300.0)
    gfem.solve(same, gfem.SteadyThermal(_heat(1e15)), options=_direct())
    # a uniform source-free state is a constant no solve reads
    assert len(seen) == 1


def test_a_table_inside_its_range_does_not_warn(bar, recwarn):
    table = TL.table([250.0, 450.0], [148.0, 100.0])
    model = _model(bar, _law_material(table), 300.0, 400.0)
    gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    assert not [
        w for w in recwarn if issubclass(w.category, gfem.TemperatureRangeWarning)
    ]


@pytest.mark.parametrize("solver", ["petsc", "bddc_gmres", "pmg_gmres"])
def test_an_explicit_iterative_solver_raises(bar, solver):
    model = _model(bar, _law_material(POWER), 300.0, 400.0)
    options = gfem.SolverOptions(order=2, linear_solver=solver)
    with pytest.raises(NotImplementedError, match="direct") as caught:
        gfem.solve(model, gfem.SteadyThermal(), options=options)
    assert "'bar'" in str(caught.value)
    assert repr(solver) in str(caught.value)


def test_an_unsolvable_problem_raises_with_the_documented_parts(bar):
    # k falls to zero at 400 K, so a bar can carry at most
    # int k dT = 148 * 100 / 2 W/m: this source asks for four times that
    law = TL.linear(148.0, -0.01, reference_temperature=300.0)
    model = _model(bar, _law_material(law))
    with pytest.raises(gfem.ThermalConvergenceError) as caught:
        gfem.solve(model, gfem.SteadyThermal(_heat(1.5e16)), options=_direct())
    text = str(caught.value)
    for part in (
        "iterations",
        "scaled residual",
        "highest temperature",
        "continuation",
        "smallest step",
        "Lower the heat sources",
        "refine the mesh",
        "range of the temperature laws",
        "'bar'",
    ):
        assert part in text


def test_heat_flow_refuses_a_conductivity_law(bar):
    model = _model(bar, _law_material(POWER), 300.0, 400.0)
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct())
    with pytest.raises(NotImplementedError, match="heat_flow") as caught:
        gfem.heat_flow(result, "top", model=model)
    text = str(caught.value)
    assert "'bar'" in text
    assert "thermal_conductivity" in text
    assert "power" in text


def test_a_law_model_solves_from_the_cache_the_second_time(bar, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gfem.solve_cache")
    model = _model(bar, _law_material(POWER), 300.0, 400.0)
    problem = gfem.SteadyThermal(_heat(1e14))
    first = gfem.solve(model, problem, options=_direct(), cache=tmp_path / "c")
    second = gfem.solve(model, problem, options=_direct(), cache=tmp_path / "c")
    lines = [r.getMessage() for r in caplog.records if r.name == "gfem.solve_cache"]
    assert [line.split()[0] for line in lines] == ["miss", "hit"]
    np.testing.assert_array_equal(
        np.asarray(second.temperature.coefficients),
        np.asarray(first.temperature.coefficients),
    )
    # a different law is a different key
    other = _model(
        bar, _law_material(TL.power(K0, -1.2, reference_temperature=T0)), 300.0, 400.0
    )
    gfem.solve(other, problem, options=_direct(), cache=tmp_path / "c")
    lines = [r.getMessage() for r in caplog.records if r.name == "gfem.solve_cache"]
    assert lines[-1].split()[0] == "miss"
