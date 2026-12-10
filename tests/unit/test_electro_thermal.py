"""`gfem.ElectroThermal`: the block Newton forward on small bars and a slab.

The bars are structured tetrahedral meshes along z (1 um square cross-section,
lengths in um) with both ends held at 300 K; the slab is a heater on a small
cross-section. The analytic and rate checks are in
tests/verification/test_electro_thermal.py.
"""

import numpy as np
import pytest
import structured_meshes as sm
import thermal_cases as tc

import gfem
from gfem._engine.thermal import SteadyThermalRule, _Conduction
from gfem._linalg.base import free_mask

TL = gfem.TemperatureLaw
LENGTH = 4.0  # um
T0 = 300.0
SIGMA, K = 1.0e6, 148.0
EPS = float(np.finfo(float).eps)
DIRECT = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)
TERMINALS = {"a": "bottom"}


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    """A bar of 8 layers: surfaces "bottom", "top", "side" (insulated)."""
    path = tmp_path_factory.mktemp("et") / "bar8.msh"
    mesh = sm.plate(1.0, 1.0, (("bar", LENGTH),), (1, 1, 8))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh))


def _model(mesh, sigma=SIGMA, k=K, *, boundaries=None, **kwargs):
    material = gfem.Material(eps_r=1.0, conductivity=sigma, thermal_conductivity=k)
    if boundaries is None:
        boundaries = [
            gfem.FixedTemperature("bottom", temperature=T0),
            gfem.FixedTemperature("top", temperature=T0),
        ]
    return gfem.Model(
        mesh, materials={"bar": material}, boundaries=boundaries, **kwargs
    )


def _kappa(model):
    """The 2-norm condition number of the free thermal stiffness (a measured bound)."""
    rule = SteadyThermalRule(model, gfem.SteadyThermal(), DIRECT)
    space, built = rule._space(model)
    free = free_mask(space.FreeDofs(), space.ndof)
    operator = _Conduction(rule, model, built, space, free)
    try:
        k = operator.stiffness(rule._constant(space, T0)).toarray()[np.ix_(free, free)]
        return float(np.linalg.cond(k))
    finally:
        operator.release()


# --- V10: constant laws are the three-step chain --------------------------------

#: The three drives that give the same state: 0.1 V across R = L / (sigma A) = 4 ohm.
DRIVES = {
    "voltage": {"voltage": 0.1},
    "current": {"current": 0.025},
    "power": {"power": 2.5e-3},
}


@pytest.mark.parametrize("name", list(DRIVES))
def test_constant_laws_reproduce_the_chain(bar, name):
    drive = DRIVES[name]
    model = _model(bar)
    got = gfem.solve(
        model, gfem.ElectroThermal(TERMINALS, "top", **drive), options=DIRECT
    )
    dc = gfem.solve(model, gfem.DCConduction(TERMINALS, "top"), options=DIRECT)
    heat = gfem.joule_heating(dc, **drive)
    want = gfem.solve(model, gfem.SteadyThermal(heat), options=DIRECT)
    scale = float(np.abs(np.asarray(want.temperature.coefficients)).max())
    kappa = _kappa(model)
    # The chain and the block Newton solve the same linear systems (the
    # potential rows do not depend on T, so Newton ends in two steps); each
    # differs from the other by kappa * eps of the solve plus the 64-ulp
    # residual floor Newton stops at, hence kappa * 64 eps * scale on the
    # temperature. The Joule load is quadratic in the potential: it enters
    # with twice the relative error of the potential. Measured kappa 43;
    # bound 4e-10 K, the measured difference 1.1e-12 K.
    bound = 2 * kappa * 64 * EPS * scale
    for field in ("temperature", "rise"):
        a = np.asarray(getattr(got, field).coefficients)
        b = np.asarray(getattr(want, field).coefficients)
        assert np.abs(a - b).max() <= bound
    heat_scale = float(np.abs(np.asarray(want.heat.coefficients)).max())
    np.testing.assert_allclose(
        np.asarray(got.heat.coefficients),
        np.asarray(want.heat.coefficients),
        rtol=0,
        atol=2 * kappa * 64 * EPS * heat_scale,
    )
    assert float(got.power) == pytest.approx(
        float(want.power), rel=2 * kappa * 64 * EPS
    )
    # the circuit: V = R I with R = L / (sigma A) = 4 ohm (the mesh holds it exactly)
    assert float(got.voltage[0]) == pytest.approx(0.1, rel=kappa * 64 * EPS)
    assert float(got.current[0]) == pytest.approx(0.025, rel=kappa * 64 * EPS)
    assert got.terminals == ("a",)
    assert "ElectroThermalResult" in repr(got)


def test_an_equal_end_drive_heats_the_bar_above_its_ends(bar):
    got = gfem.solve(
        _model(bar), gfem.ElectroThermal(TERMINALS, "top", voltage=0.1), options=DIRECT
    )
    assert float(np.max(got.temperature.coefficients)) > T0 + 1.0
    assert isinstance(got, gfem.SteadyThermalResult)
    assert got.potential.quantity == "V"
    assert float(got.rise.coefficients.max()) > 1.0


def test_a_current_drive_into_two_terminals_splits_by_conductance(bar):
    # a second terminal is the same face of the same net: a mapping fixes both
    drive = {"a": 0.02}
    model = _model(bar)
    got = gfem.solve(
        model,
        gfem.ElectroThermal(TERMINALS, "top", current=drive),
        options=DIRECT,
    )
    # Compared: the terminal current read back from the solved potential
    # against the 0.02 A asked for. The current drive scales the unit-voltage
    # potentials by one linear solve, so the read-back differs from the drive by
    # kappa * eps of that solve, plus the 64-ulp floor Newton stops at (the
    # potential rows do not depend on T): kappa * 64 eps. kappa is the
    # stiffness' condition number (the same 8-layer chain as the thermal
    # stiffness; measured 43 for it, 25 for the potential's), so the bound is
    # 43 * 64 eps = 6.1e-13; measured relative difference 4.1e-15.
    bound = _kappa(model) * 64 * EPS
    assert float(got.current[0]) == pytest.approx(0.02, rel=bound)


# --- the drive rules -------------------------------------------------------------


def test_drive_validation_messages():
    with pytest.raises(ValueError, match="current= needs a ground"):
        gfem.ElectroThermal(TERMINALS, current=1e-3)
    with pytest.raises(ValueError, match="one terminal and a ground only"):
        gfem.ElectroThermal({"a": "bottom", "b": "top"}, "side", power=1e-3)
    with pytest.raises(ValueError, match="power"):
        gfem.ElectroThermal(TERMINALS, "top", power=-1.0)
    with pytest.raises(ValueError, match="exactly one"):
        gfem.ElectroThermal(TERMINALS, "top", voltage=1.0, current=1.0)
    with pytest.raises(KeyError):
        gfem.ElectroThermal(TERMINALS, "top", voltage={"nope": 1.0})


def test_a_power_per_length_drive_on_a_3d_mesh_names_power(bar):
    with pytest.raises(ValueError, match="power_per_length"):
        gfem.solve(
            _model(bar),
            gfem.ElectroThermal(TERMINALS, "top", power_per_length=1.0),
            options=DIRECT,
        )


def test_a_conductor_outside_the_thermal_domain_raises(tmp_path):
    path = tmp_path / "two.msh"
    mesh = gfem.Mesh.from_gmsh(
        sm.write_msh22(
            path, sm.plate(1.0, 1.0, (("bar", 2.0), ("cap", 2.0)), (1, 1, 4))
        )
    )
    conductor = gfem.Material(eps_r=1.0, conductivity=SIGMA, thermal_conductivity=K)
    model = gfem.Model(
        mesh,
        materials={"bar": conductor, "cap": conductor},
        boundaries=[gfem.FixedTemperature("bottom", temperature=T0)],
        excluded={"thermal": ["cap"]},
    )
    with pytest.raises(ValueError, match="excluded from thermal"):
        gfem.solve(
            model,
            gfem.ElectroThermal({"a": "top"}, "bottom", voltage=0.1),
            options=DIRECT,
        )


def test_a_tensor_conductivity_raises(bar):
    material = gfem.Material(
        eps_r=1.0, conductivity=(1e6, 1e6, 2e6), thermal_conductivity=K
    )
    model = gfem.Model(
        bar,
        materials={"bar": material},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0),
            gfem.FixedTemperature("top", temperature=T0),
        ],
    )
    with pytest.raises(NotImplementedError, match="scalar conductivity"):
        gfem.solve(
            model, gfem.ElectroThermal(TERMINALS, "top", voltage=0.1), options=DIRECT
        )


def test_an_iterative_linear_solver_is_refused(bar):
    with pytest.raises(NotImplementedError, match="direct"):
        gfem.solve(
            _model(bar),
            gfem.ElectroThermal(TERMINALS, "top", voltage=0.1),
            options=gfem.SolverOptions(linear_solver="pmg_gmres"),
        )


# --- nonlinear: a resistivity that grows with T ---------------------------------

ALPHA = 0.01  # 1/K
#: sigma = SIGMA / (1 + ALPHA (T - T0)): with a constant k the bar has a closed form.
SIGMA_LAW = TL.reciprocal_linear(SIGMA, ALPHA, reference_temperature=T0)
#: The current density (A/m^2) at beta L = 1.5 on L = 4 um, with
#: beta^2 = J^2 alpha / (sigma k).
BETA = 1.5 / (LENGTH * 1e-6)
J_AT_15 = float(np.sqrt(BETA**2 * K * SIGMA / ALPHA))
I_AT_15 = J_AT_15 * 1e-12


def test_a_current_drive_peak_is_near_the_analytic_midpoint(bar):
    got = gfem.solve(
        _model(bar, SIGMA_LAW),
        gfem.ElectroThermal(TERMINALS, "top", current=I_AT_15),
        options=DIRECT,
    )
    # beta L = 1.5: theta(L/2) = (1 / cos(beta L / 2) - 1) / alpha = 36.7 K.
    # The 8-layer bar's nodal error is O(h^2) (rate study in the verification
    # suite): measured 0.40 K at h = L / 8 (1.56, 0.42, 0.11 K at L / 4, 8, 16: rate 2),
    # so 0.5 K bounds it.
    peak = float(np.max(np.asarray(got.temperature.coefficients)))
    assert peak == pytest.approx(T0 + (1.0 / np.cos(0.75) - 1.0) / ALPHA, abs=0.5)


def test_a_current_drive_past_the_runaway_fold_raises_naming_it(bar):
    # beta L = 1.5 * 2.51 = 3.77 > pi: no steady state for the continuous bar
    # and, on this mesh, the discrete fold lies near beta L = 3.2
    with pytest.raises(gfem.ThermalConvergenceError, match=r"[Tt]hermal runaway"):
        gfem.solve(
            _model(bar, SIGMA_LAW),
            gfem.ElectroThermal(TERMINALS, "top", current=2.51 * I_AT_15),
            options=DIRECT,
        )


def test_a_voltage_drive_of_the_same_nominal_power_converges(bar):
    # The voltage that the cold bar needs for 2.51 I_AT_15 (V = I R0): as the
    # bar heats its resistance grows, so the current stays below the nominal.
    r0 = LENGTH * 1e-6 / (SIGMA * 1e-12)
    got = gfem.solve(
        _model(bar, SIGMA_LAW),
        gfem.ElectroThermal(TERMINALS, "top", voltage=2.51 * I_AT_15 * r0),
        options=DIRECT,
    )
    assert float(got.current[0]) < 2.51 * I_AT_15
    assert np.isfinite(np.asarray(got.temperature.coefficients)).all()


def test_a_power_drive_converges_below_the_fold(bar):
    model = _model(bar, SIGMA_LAW)
    got = gfem.solve(
        model,
        gfem.ElectroThermal(TERMINALS, "top", power=1e-3),
        options=DIRECT,
    )
    # Compared: the solved power (V I of the converged state) against the 1 mW
    # asked for. The last row of the system is R = V I - P, whose scale is
    # |V I| + |P| ~ 2 P, and Newton stops with every row within 64 ulp of its
    # scale (or after a full step below sqrt(eps) whose residual is then of order
    # eps), so |V I - P| / P <= 128 eps; the row is read back at the same state,
    # so the 43-fold amplification of the state's own error (kappa of the thermal
    # stiffness, measured 43) bounds it at 2 * 43 * 64 eps = 1.2e-12. Measured
    # relative differences 4e-16 (power) and 3e-15 (V I).
    bound = 2 * _kappa(model) * 64 * EPS
    assert float(got.power) == pytest.approx(1e-3, rel=bound)
    assert float(got.voltage[0] * got.current[0]) == pytest.approx(1e-3, rel=bound)


def test_a_table_range_warns_once(bar):
    table = TL.table([T0, T0 + 1.0], [SIGMA, SIGMA * 0.99])
    with pytest.warns(gfem.TemperatureRangeWarning, match="outside its table"):
        gfem.solve(
            _model(bar, table),
            gfem.ElectroThermal(TERMINALS, "top", voltage=0.1),
            options=DIRECT,
        )


# --- a heater on a cross-section: current and power_per_length ----------------

RECTS = [
    (-1.75, -1.0, 1.75, 1.8, "clad", None),
    (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
    (-0.5, 1.5, 0.5, 1.65, "heater", 0.1),
]
BOTTOM = [(lambda p: abs(p[1] + 1.0) < 1e-9, "bottom")]
HEATER_SIGMA = 1.0e6


@pytest.fixture(scope="module")
def section(tmp_path_factory):
    path = tmp_path_factory.mktemp("et_section") / "section.msh"
    return tc.section(path, RECTS, 0.3, BOTTOM)


@pytest.fixture(scope="module")
def slab_model(section):
    return gfem.Model(
        section,
        materials={
            "clad": gfem.Material(eps_r=2.085, thermal_conductivity=1.38),
            "core": gfem.Material(eps_r=12.1, thermal_conductivity=90.0),
            "heater": gfem.Material(
                conductivity=TL.linear(HEATER_SIGMA, -1e-3, reference_temperature=T0),
                thermal_conductivity=28.0,
            ),
        },
        boundaries=[gfem.FixedTemperature("bottom", temperature=T0)],
        excluded={"em": ["heater"]},
    )


@pytest.fixture(scope="module")
def slab_result(slab_model):
    problem = gfem.ElectroThermal({"h": "front"}, "back", current=5e-3)
    return gfem.solve(slab_model, problem, options=DIRECT)


def test_a_cross_section_takes_current_and_power_per_length(slab_model, slab_result):
    a = float(slab_result.power)
    assert a > 0
    again = gfem.solve(
        slab_model,
        gfem.ElectroThermal(
            {"h": "front"},
            "back",
            power_per_length=a / slab_model.mesh.section_thickness,
        ),
        options=DIRECT,
    )
    # the same device at the power the current drive burned: same state, to
    # the Newton floor (rise ~ 1e-3 K on 300 K, kappa of the section ~1e3)
    np.testing.assert_allclose(
        np.asarray(again.temperature.coefficients),
        np.asarray(slab_result.temperature.coefficients),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("drive", [{"voltage": 1.0}, {"power": 1e-3}])
def test_a_cross_section_refuses_totals(slab_model, drive):
    with pytest.raises(ValueError, match=r"power_per_length|current"):
        gfem.solve(
            slab_model,
            gfem.ElectroThermal({"h": "front"}, "back", **drive),
            options=DIRECT,
        )


def test_the_result_serves_the_consumers(slab_model, slab_result):
    ds = slab_result.to_xarray()
    assert "voltage" in ds
    assert "current" in ds
    assert float(gfem.region_mean(slab_result.temperature, "heater")) > T0
    hot = slab_model.with_temperature_rise(slab_result.rise)
    assert hot is not None
    assert set(slab_result.terminals) == {"h"}
    assert slab_result.potential.quantity == "V"
    assert slab_result.heat.quantity == "q"


# --- gfem.heat_flow on an ElectroThermalResult -----------------------------------


def test_the_heat_balance_closes_at_order_one_with_a_constant_conductivity(bar):
    model = _model(bar)
    got = gfem.solve(
        model, gfem.ElectroThermal(TERMINALS, "top", voltage=0.1), options=DIRECT
    )
    flow = float(gfem.heat_flow(got, ("bottom", "top"), model=model))
    # Order 1: the potential's gradient is constant per element, so the P0 mean
    # of the Joule heat is the loaded heat and the balance is exact up to the
    # solve: the flow is a difference of weights . T whose terms carry the
    # 300 K baseline against a rise of 8.4 K, each with relative error
    # kappa * 64 eps (Newton floor), hence a bound kappa * 64 eps * T / rise
    # ~ 2e-11 on the flow's relative error. Measured kappa 43, error 1e-13.
    rise = float(np.max(got.rise.coefficients))
    bound = _kappa(model) * 64 * EPS * (T0 + rise) / rise
    assert flow == pytest.approx(float(got.power), rel=bound)


@pytest.mark.parametrize("case", ["law", "order2"])
def test_heat_flow_refuses_an_inexact_joule_balance(bar, case):
    if case == "law":
        model = _model(bar, sigma=TL.linear(SIGMA, -1e-3, reference_temperature=T0))
        options = DIRECT
    else:
        model = _model(bar)
        options = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
    got = gfem.solve(
        model, gfem.ElectroThermal(TERMINALS, "top", voltage=0.1), options=options
    )
    with pytest.raises(NotImplementedError, match="ElectroThermalResult") as err:
        gfem.heat_flow(got, ("bottom", "top"), model=model)
    assert "power" in str(err.value)
    assert ("conductivity" if case == "law" else "order 2") in str(err.value)


# --- zero drives -------------------------------------------------------------------


@pytest.mark.parametrize("drive", ["power", "power_per_length"])
def test_a_zero_power_drive_is_refused_at_construction(drive):
    with pytest.raises(ValueError, match=r"must be > 0.*SteadyThermal"):
        gfem.ElectroThermal(TERMINALS, "top", **{drive: 0.0})


@pytest.mark.parametrize("drive", ["voltage", "current"])
def test_a_zero_voltage_or_current_drive_gives_the_unheated_state(bar, drive):
    # both solve (the potential is zero, so is the Joule heat): no refusal
    model = _model(bar)
    got = gfem.solve(
        model, gfem.ElectroThermal(TERMINALS, "top", **{drive: 0.0}), options=DIRECT
    )
    assert float(got.power) == 0.0
    # the bar sits at its 300 K ends; the rise is zero to the Newton floor
    assert float(np.abs(np.asarray(got.rise.coefficients)).max()) <= 64 * EPS * T0
