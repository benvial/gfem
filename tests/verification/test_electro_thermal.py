"""`gfem.ElectroThermal` against the closed form of a bar of growing resistivity.

A square bar along z, ends held at $T_0$, insulated sides, constant thermal
conductivity $k$ and electrical resistivity $\\rho_0 (1 + \\alpha\\theta)$ with
$\\theta = T - T_0$ (the law `reciprocal_linear`). With the current density $J$
along the bar, $k\\theta'' = -J^2 \\rho_0 (1 + \\alpha\\theta)$, so with $u = 1 +
\\alpha\\theta$ and $\\beta^2 = J^2 \\rho_0 \\alpha / k$

    u(x) = cos(beta (x - L/2)) / cos(beta L / 2),

the potential drop is $V = \\rho_0 J \\int u\\,dx$, and the resistance

    R = V / I = (rho_0 L / A) (2 / (beta L)) tan(beta L / 2).

The solution exists for $\\beta L < \\pi$ only: a current drive past it has no
steady state (thermal runaway), while a voltage drive fixes $\\beta L$ from

    tan(beta L / 2) = V sigma_0 / (2 sqrt(k sigma_0 / alpha)),

which always has a root in $(0, \\pi)$ (V8).

Every mesh refines in all three directions (cells of one size h), because a
bar refined along z alone leaves the in-plane element size fixed.
"""

import itertools

import numpy as np
import pytest
import scipy.optimize
import structured_meshes as sm

import gfem

pytestmark = pytest.mark.verification

TL = gfem.TemperatureLaw
UM = 1e-6
LENGTH = 4.0 * UM
AREA = UM * UM
T0, K, SIGMA, ALPHA = 300.0, 148.0, 1.0e6, 0.01
LAW = TL.reciprocal_linear(SIGMA, ALPHA, reference_temperature=T0)
#: The cells per unit length of the three meshes: h = 1 um, 0.5 um, 0.25 um.
DIVISIONS = (1, 2, 4)
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)


def _theta(x, beta):
    """The exact temperature rise of the bar at height x (m)."""
    return (np.cos(beta * (x - LENGTH / 2)) / np.cos(beta * LENGTH / 2) - 1) / ALPHA


def _resistance(beta):
    return LENGTH / (SIGMA * AREA) * 2 / (beta * LENGTH) * np.tan(beta * LENGTH / 2)


def _current(beta):
    """The current of the bar at ``beta``: J = beta sqrt(k sigma / alpha)."""
    return beta * np.sqrt(K * SIGMA / ALPHA) * AREA


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    directory = tmp_path_factory.mktemp("et_bar")
    out = {}
    for m in DIVISIONS:
        plate = sm.plate(1.0, 1.0, (("bar", 4.0),), (m, m, 4 * m))
        out[m] = gfem.Mesh.from_gmsh(sm.write_msh22(directory / f"bar{m}.msh", plate))
    return out


def _solve(mesh, **drive):
    material = gfem.Material(eps_r=1.0, conductivity=LAW, thermal_conductivity=K)
    model = gfem.Model(
        mesh,
        materials={"bar": material},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0),
            gfem.FixedTemperature("top", temperature=T0),
        ],
    )
    problem = gfem.ElectroThermal({"a": "bottom"}, "top", **drive)
    return gfem.solve(model, problem, options=OPTIONS)


def _nodal_error(result, mesh, beta):
    nodes = np.asarray(mesh.nodes)
    got = np.asarray(result.temperature.at(nodes)) - T0
    return float(np.abs(got - _theta(nodes[:, 2], beta)).max())


def _rates(errors):
    return [np.log2(a / b) for a, b in itertools.pairwise(errors)]


def _assert_second_order(name, errors):
    """The rates of three meshes: a pre-asymptotic first pair, then 2.

    P1 elements give O(h^2) for the nodal error and for functionals of the
    field (the resistance, the current). Measured rates (h = 1, 0.5, 0.25 um):
    V7 nodal 1.89, 1.95; V7 resistance 1.91, 1.97; V8 nodal 1.71, 1.91;
    V8 current 1.97, 1.99. The error is c h^2 (1 + O(h)) here, so the first
    pair may sit below 2 (1.71 at the lowest measured, 1.65 allowed) and the finest
    pair within 0.15 of 2.
    """
    rates = _rates(errors)
    assert all(1.65 <= r <= 2.2 for r in rates), (name, errors, rates)
    assert 1.85 <= rates[-1] <= 2.15, (name, errors, rates)


def test_v7_a_current_drive_converges_at_second_order(meshes):
    beta = 1.5 / LENGTH
    current = _current(beta)
    nodal, resistance = [], []
    for m in DIVISIONS:
        got = _solve(meshes[m], current=current)
        nodal.append(_nodal_error(got, meshes[m], beta))
        resistance.append(
            abs(float(got.voltage[0]) / current / _resistance(beta) - 1.0)
        )
    _assert_second_order("nodal", nodal)
    _assert_second_order("resistance", resistance)


@pytest.mark.parametrize("m", DIVISIONS)
def test_v7_the_current_is_the_drive(meshes, m):
    current = _current(1.5 / LENGTH)
    got = _solve(meshes[m], current=current)
    # Newton stops at 64 ulp of the row scale; the current row is linear in the
    # potential, so its relative error is that times the condition number of
    # the potential block (kappa <~ 1e3 on these meshes), < 1e-11
    assert float(got.current[0]) == pytest.approx(current, rel=1e-11)


def test_v8_a_voltage_drive_follows_the_scalar_root(meshes):
    root = 1.5 / LENGTH
    volts = float(_resistance(root) * _current(root))
    # the voltage of beta by the scalar root of V(beta) - V
    solved = scipy.optimize.brentq(
        lambda b: _resistance(b) * _current(b) - volts,
        1e-3 / LENGTH,
        3.0 / LENGTH,
        xtol=1e-14 / LENGTH,
        rtol=1e-14,
    )
    assert solved * LENGTH == pytest.approx(1.5, rel=1e-12)
    nodal, current = [], []
    for m in DIVISIONS:
        got = _solve(meshes[m], voltage=volts)
        nodal.append(_nodal_error(got, meshes[m], solved))
        current.append(abs(float(got.current[0]) / _current(solved) - 1.0))
    _assert_second_order("nodal", nodal)
    _assert_second_order("current", current)
