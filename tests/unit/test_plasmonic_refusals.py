"""What a plasmonic wave port refuses before any solve.

An eigenmode solve refuses a wave port whose section holds a metal, at the
target or in the port mode sweep's band; a metal in the volume away from the
ports stays. The S estimate and the objectives refuse a driven model whose wave
port section holds a metal (the field estimate is admitted).
"""

import re

import numpy as np
import plasmonic_cases as pc
import pytest
import structured_meshes as sm

import gfem

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
# $\Re \varepsilon$ of the gold law is 1 - (2.183e15 / f)^2: -52.0 at 300 THz,
# -75 at 250.4 THz
EIGEN_TARGET = 300e12
DEEP_F = 2.183e15 / np.sqrt(76.0)


class _SolvedError(Exception):
    """Raised in place of the first solve: every check before it passed."""


@pytest.fixture
def no_eigen_solve(monkeypatch):
    def solve(*_args, **_kwargs):
        raise _SolvedError

    monkeypatch.setattr("gfem._eigen.rule.eigen_ports", solve)


@pytest.fixture
def reaches_solve(monkeypatch):
    def solve(*_args, **_kwargs):
        raise _SolvedError

    monkeypatch.setattr("gfem.refinement._solve", solve)


@pytest.fixture(scope="module")
def mim():
    return pc.layered_slab(pc.MIM_50)


@pytest.fixture(scope="module")
def metal_inside(tmp_path_factory):
    """A guide whose gold fills only the middle third in z: both port faces see air."""
    length, width, depth = 0.3, 0.05, 0.1
    edges = (
        np.linspace(0, depth, 3),
        np.array([0.0, width]),
        np.linspace(0, length, 7),
    )
    tol = 1e-9

    def volume(c):
        return "gold" if length / 3 < c[2] < 2 * length / 3 else "air"

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if min(abs(c[0]), abs(c[0] - depth)) < tol:
            return "pec"
        return "pmc" if min(abs(c[1]), abs(c[1] - width)) < tol else ""

    path = tmp_path_factory.mktemp("inside") / "inside.msh"
    sm.write_msh22(path, sm.structured(edges, volume, surface))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"gold": gfem.Material(eps_r=pc.GOLD), "air": gfem.Material()},
        boundaries=[gfem.PEC("pec"), gfem.PMC("pmc")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


@pytest.mark.usefixtures("no_eigen_solve")
def test_eigenmode_refuses_a_wave_port_through_a_metal(mim):
    with pytest.raises(NotImplementedError) as raised:
        gfem.solve(mim, gfem.Eigenmode(target=EIGEN_TARGET), options=OPTIONS)
    message = str(raised.value)
    assert re.search(
        r"WavePort 'p1' on 'port1', whose cross-section holds a metal "
        r"\(region 'gold' has Re eps = -5\d(\.\d+)? at 300 THz\)",
        message,
    )
    assert "gfem.Driven" in message  # the remedy


@pytest.mark.usefixtures("no_eigen_solve")
def test_eigenmode_refuses_a_metal_reached_in_the_sweep_band(mim):
    # the target 2.6e15 Hz is above the plasma frequency 2.183e15 Hz
    # ($\Re \varepsilon$ = 0.29 > 0), and the band's lower end
    # 0.7 * 2.6e15 = 1.82e15 Hz is below it ($\Re \varepsilon$ = -0.44 < 0)
    with pytest.raises(NotImplementedError, match="holds a metal"):
        gfem.solve(mim, gfem.Eigenmode(target=2.6e15), options=OPTIONS)


@pytest.mark.usefixtures("no_eigen_solve")
def test_eigenmode_keeps_a_metal_away_from_its_ports(metal_inside):
    # the rule passes its static checks and reaches the (patched) port sweep
    with pytest.raises(_SolvedError):
        gfem.solve(metal_inside, gfem.Eigenmode(target=EIGEN_TARGET), options=OPTIONS)


S21 = gfem.QuantityEstimator(s=("p2", "p1"))


@pytest.mark.usefixtures("reaches_solve")
def test_the_s_estimate_refuses_a_plasmonic_wave_port(mim):
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as raised:
        gfem.refine_mesh(mim, gfem.Driven([DEEP_F]), estimator=S21, options=OPTIONS)
    assert raised.value.feature == "plasmonic wave port"
    message = str(raised.value)
    assert "wave port 'p1'" in message
    assert re.search(
        r"region 'gold' has Re eps = -7[45](\.\d+)? at 250(\.\d+)? THz", message
    )
    assert "gfem.FieldEstimator()" in message  # the remedy


@pytest.mark.usefixtures("reaches_solve")
def test_a_field_estimate_is_admitted_on_a_plasmonic_wave_port(mim):
    with pytest.raises(_SolvedError):
        gfem.refine_mesh(
            mim,
            gfem.Driven([DEEP_F]),
            estimator=gfem.FieldEstimator(),
            options=OPTIONS,
        )


@pytest.mark.usefixtures("no_eigen_solve")
def test_eigenmode_refuses_a_metal_in_the_cutoff_bracket_below_the_band(mim):
    # The port mode sweep brackets a cutoff from 0.7 / 1.05 of the target
    # (below the band's own 0.7). Gold is a dielectric at 0.7 t = 2.25e15 Hz and
    # above, and a metal at 0.7 t / 1.05 = 2.14e15 Hz: $\Re \varepsilon$ of the law is
    # 1 - fp^2 / (f^2 + damping^2) with fp = 2.183e15 Hz, so the sign
    # changes at fp (the damping 1.28e13 Hz moves it by 1e-5 relative).
    target = 3.21e15
    assert 0.7 * target > 2.183e15 > 0.7 / 1.05 * target
    with pytest.raises(NotImplementedError, match="holds a metal"):
        gfem.solve(mim, gfem.Eigenmode(target=target), options=OPTIONS)


@pytest.mark.usefixtures("reaches_solve")
def test_a_window_of_eps_below_zero_does_not_shadow_the_wave_port_refusal(mim):
    # gold at 500 THz has $\Re \varepsilon$ about -18, inside the plasmonic window
    # (-20, 0): the wave port's own refusal names the metal beside the port
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as raised:
        gfem.refine_mesh(mim, gfem.Driven([500e12]), estimator=S21, options=OPTIONS)
    assert raised.value.feature == "plasmonic wave port"
    assert re.search(
        r"region 'gold' has Re eps = -1\d(\.\d+)? at 500 THz", str(raised.value)
    )


# An objective of S, and a driven field objective: neither reads the
# estimator's S entries, both are refused as the S estimate is.
OBJECTIVES = {
    "objective of S": lambda result, _model: abs(result.s.values[0, 1, 0]),
    "driven field objective": lambda result, model: gfem.power_flow(
        result.e_field(500e12, "p1"), ["port1"], model=model
    ),
}


@pytest.mark.usefixtures("reaches_solve")
@pytest.mark.parametrize("objective", OBJECTIVES.values(), ids=OBJECTIVES)
def test_an_objective_refuses_a_plasmonic_wave_port_before_any_solve(mim, objective):
    estimator = gfem.QuantityEstimator(objective=objective)
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as raised:
        gfem.refine_mesh(
            mim,
            gfem.Driven([500e12]),
            estimator=estimator,
            tolerance=1e-2,  # in the objective's units; never reached
            options=OPTIONS,
        )
    assert raised.value.feature == "plasmonic wave port"
    assert "wave port 'p1'" in str(raised.value)
