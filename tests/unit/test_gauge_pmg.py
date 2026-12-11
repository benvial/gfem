r"""``pmg_gmres`` through the tree-cotree gauge.

The p-multigrid is built on the gauged system and GMRES stops in the field norm,
so a gauged ``pmg_gmres`` solve keeps the gauged direct solve's digits far below
the low-frequency floor where the ungauged one loses them in the field.

Tolerances. GMRES stops at $\|T D r\| \le \tau \|T D b\|$ and the field error is
that residual amplified by $\kappa = \|T D \hat A^{-1} D^{-1} T^{-1}\| \cdot
\|T D b\| / \|x\|$. Measured over 120 points (3 models, orders 2 and 3,
$k_0 h_{\min}$ from 1e-2 to 1e-8, $\tau$ = 1e-6 and 1e-10) $\kappa \le 1.31$; the
bounds below are $10\tau$, a factor 7 above it for other meshes. The reference
is the gauged direct solve, whose own round-off adds at most 1e-13 (measured
against the closed form); a solve that stopped at the reused-preconditioner
tolerance $0.1\tau$ is tighter, so the same bound holds for it.
"""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm

import gfem
from gfem._engine import driven
from gfem._linalg import base as linalg_base
from gfem._linalg import gauge as linalg_gauge
from gfem._linalg.pmg import DirectSetCount

L, W, H = 10.0, 2.0, 1.0  # mm
EPS = 4.0
R = 50.0
ETA0 = const.mu_0 * const.c
#: round-off of the gauged direct reference against the closed form
ROUND_OFF = 1e-13


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (20, 2, 2)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    path = tmp_path_factory.mktemp("sheet") / "sheet.msh"
    sm.write_msh22(path, sm.sheet_line(8.0, 2.0, 1.0, (16, 2, 2)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"lower": gfem.Material(eps_r=2.0), "upper": gfem.Material()},
        boundaries=[
            gfem.PEC("plate1"),
            gfem.PEC("plate2"),
            gfem.Conductor("sheet", conductivity=5.8e7, thickness=1e-6),
        ],
        ports=[
            gfem.LumpedPort("p1", "port1", "+y", impedance=50.0),
            gfem.LumpedPort("p2", "port2", "+y", impedance=50.0),
        ],
    )


def _frequency(model, k0h):
    """The frequency (Hz) at which ``model``'s k0 h_min is ``k0h``."""
    floor = driven.LowFrequencyFloor.of(model)
    return k0h * const.c / (2 * math.pi * floor.h_min)


def _closed_form(f, eps=EPS):
    """S11 of the line between two R loads, from its ABCD matrix (differentiable)."""
    beta = 2 * math.pi * f / const.c * jnp.sqrt(eps)
    z0 = ETA0 * H / (W * jnp.sqrt(eps))
    length = L * 1e-3
    a = d = jnp.cos(beta * length)
    b = 1j * z0 * jnp.sin(beta * length)
    c = 1j * jnp.sin(beta * length) / z0
    return (a + b / R - c * R - d) / (a + b / R + c * R + d)


def _solve(model, frequency, *, kind, gauge, tolerance=1e-10, **problem):
    options = gfem.SolverOptions(
        order=2, linear_solver=kind, tolerance=tolerance, gauge=gauge
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        return gfem.solve(
            model, gfem.Driven(frequency, keep_fields=True, **problem), options=options
        )


def test_the_gauged_order_1_solve_is_its_direct_level_alone(line, caplog):
    # at order 1 the gauge space's direct set (edges, vertex potentials) is every
    # free DOF: no smoother, and S matches the gauged direct solve to the GMRES
    # tolerance (10 x tau, as above) plus round-off
    tau = 1e-10
    f = _frequency(line, 1e-2)
    caplog.set_level("INFO", logger="gfem.solver")
    options = {"order": 1, "tolerance": tau, "gauge": "tree_cotree"}
    pmg = gfem.solve(
        line,
        gfem.Driven(f),
        options=gfem.SolverOptions(linear_solver="pmg_gmres", **options),
    )
    reference = gfem.solve(
        line,
        gfem.Driven(f),
        options=gfem.SolverOptions(linear_solver="direct", **options),
    )
    (build,) = [r for r in caplog.records if hasattr(r, "direct_set")]
    assert build.smoother is False
    error = np.abs(np.asarray(pmg.s.values) - np.asarray(reference.s.values)).max()
    assert error <= 10 * tau + ROUND_OFF


def _field_error(result, reference, f):
    """The largest relative L2 error of the ports' field coefficients."""
    worst = 0.0
    for port in ("p1", "p2"):
        x = np.asarray(result.e_field(f, excite=port).coefficients)
        y = np.asarray(reference.e_field(f, excite=port).coefficients)
        worst = max(worst, np.linalg.norm(x - y) / np.linalg.norm(y))
    return worst


class _Iterations:
    """The GMRES iterations of every column solved by a Krylov handle."""

    def __init__(self, monkeypatch):
        self.counts: list[int] = []
        solve = linalg_base.NgsHandle.solve_counted

        def counted(handle, B, **kwargs):
            out, its = solve(handle, B, **kwargs)
            self.counts.extend(its)
            return out, its

        monkeypatch.setattr(linalg_base.NgsHandle, "solve_counted", counted)


@pytest.mark.parametrize("k0h", [1e-2, 1e-6])
def test_the_gauged_field_matches_gauged_direct_on_the_line(line, k0h):
    tau = 1e-10
    f = _frequency(line, k0h)
    reference = _solve(line, f, kind="direct", gauge="tree_cotree")
    pmg = _solve(line, f, kind="pmg_gmres", gauge="tree_cotree", tolerance=tau)
    assert _field_error(pmg, reference, f) <= 10 * tau + ROUND_OFF
    assert np.abs(np.asarray(pmg.s.values) - np.asarray(reference.s.values)).max() <= (
        10 * tau + ROUND_OFF
    )


def test_the_ungauged_field_loses_digits_where_the_gauged_one_keeps_them(line):
    # the check above discriminates: the ungauged V-cycle's field is off by 2e-3
    # at k0 h_min = 1e-6 (measured), 1e7 times the gauged bound; 1e3 tau is
    # far under it and far above the gauged 10 tau
    tau = 1e-10
    f = _frequency(line, 1e-6)
    reference = _solve(line, f, kind="direct", gauge="tree_cotree")
    plain = _solve(line, f, kind="pmg_gmres", gauge="none", tolerance=tau)
    assert _field_error(plain, reference, f) > 1e3 * tau


@pytest.mark.parametrize("k0h", [1e-4, 1e-6])
def test_the_field_norm_stop_holds_on_a_thin_conductor_sheet(sheet, k0h):
    # a Euclidean stop on the scaled gauge coordinates gave 24 tau here
    tau = 1e-6
    f = _frequency(sheet, k0h)
    reference = _solve(sheet, f, kind="direct", gauge="tree_cotree")
    pmg = _solve(sheet, f, kind="pmg_gmres", gauge="tree_cotree", tolerance=tau)
    assert _field_error(pmg, reference, f) <= 10 * tau + ROUND_OFF


def test_the_gauged_s_matches_the_closed_form_below_the_floor(line):
    tau = 1e-10
    f = _frequency(line, 1e-6)
    s = _solve(line, f, kind="pmg_gmres", gauge="tree_cotree", tolerance=tau).s.values
    expected = complex(_closed_form(f))
    assert abs(complex(np.asarray(s)[0, 0, 0]) - expected) <= 10 * tau + ROUND_OFF


def test_the_gauged_adjoint_gradient_matches_the_closed_form(line):
    # forward and adjoint errors add, about 2 kappa tau; 10 tau as for the field
    tau = 1e-10
    f = _frequency(line, 1e-6)
    expected = complex(
        jax.jacfwd(lambda e: jnp.real(_closed_form(f, e)))(EPS)
        + 1j * jax.jacfwd(lambda e: jnp.imag(_closed_form(f, e)))(EPS)
    )

    def part(eps, take):
        field = gfem.MaterialField(eps_r=jnp.full(len(line.mesh.tetrahedra), eps))
        model = line.with_material("dielectric", field)
        result = _solve(
            model, f, kind="pmg_gmres", gauge="tree_cotree", tolerance=tau, excite="p1"
        )
        return take(result.s.values[0, 0, 0])

    eps = jnp.float64(EPS)
    grad = jax.grad(part)(eps, jnp.real) + 1j * jax.grad(part)(eps, jnp.imag)
    assert abs(complex(grad) - expected) <= 10 * tau * abs(expected)


def test_a_gauged_sweep_with_preconditioner_reuse_matches_gauged_direct(line):
    tau = 1e-6
    f0 = _frequency(line, 1e-6)
    frequencies = [f0 * 16 ** (i / 8) for i in range(9)]
    reference = _solve(line, frequencies, kind="direct", gauge="tree_cotree")
    pmg = _solve(
        line, frequencies, kind="pmg_gmres", gauge="tree_cotree", tolerance=tau
    )
    error = np.abs(np.asarray(pmg.s.values) - np.asarray(reference.s.values)).max()
    assert error <= 10 * tau


def test_the_gauged_solve_converges_in_20_iterations_at_1e_minus_8(line, monkeypatch):
    # measured 16 at most; the ungauged V-cycle takes 83-107 or breaks down
    iterations = _Iterations(monkeypatch)
    f = _frequency(line, 1e-8)
    _solve(line, f, kind="pmg_gmres", gauge="tree_cotree", tolerance=1e-10)
    assert iterations.counts
    assert max(iterations.counts) <= 20


def test_a_krylov_base_keeps_no_v_pieces_and_takes_no_refinement_step(
    line, monkeypatch
):
    # what the gauged pieces still hold of the driven pieces once they are formed
    kept: list[int] = []
    handles: list[linalg_gauge.GaugedHandle] = []
    build = linalg_gauge.GaugedPieces._build
    init_handle = linalg_gauge.GaugedHandle.__init__

    def counted_build(self):
        build(self)
        kept.append(self._inner.nbytes)

    def keep_handle(self, *args, **kwargs):
        init_handle(self, *args, **kwargs)
        handles.append(self)

    monkeypatch.setattr(linalg_gauge.GaugedPieces, "_build", counted_build)
    monkeypatch.setattr(linalg_gauge.GaugedHandle, "__init__", keep_handle)
    f = _frequency(line, 1e-6)
    _solve(line, f, kind="pmg_gmres", gauge="tree_cotree")
    assert kept
    assert set(kept) == {0}
    assert all(h._residual is None for h in handles)
    kept.clear()
    handles.clear()
    _solve(line, f, kind="direct", gauge="tree_cotree")
    assert all(n > 0 for n in kept)
    assert all(h._residual is not None for h in handles)


def test_the_gauged_estimate_is_twice_the_ungauged_one():
    from gfem import _linalg

    kwargs = {
        "unknowns": 10_000,
        "direct": 3_000,
        "whitney": 1_000,
        "order": 2,
        "in_flight": 2,
    }
    plain = _linalg.pmg_estimate(**kwargs)
    higher = 2 * _linalg.DIRECT_BYTES_PER_UNKNOWN * 2_000
    per_unknown = 2 * _linalg.PMG_BYTES_PER_UNKNOWN[2] * 10_000 * 2
    assert _linalg.pmg_estimate(**kwargs, gauged=True) == per_unknown + higher
    assert _linalg.pmg_estimate(**kwargs, gauged=True) > plain


def test_auto_picks_a_gauged_pmg_where_only_it_fits_and_falls_back_ungauged():
    from gfem import _linalg

    def inputs(limit, *, gauged=True):
        count = DirectSetCount(direct=2_000, whitney=1_000, poor_cells=0)
        return _linalg.PmgInputs(
            2, limit, lambda: count, gauged=gauged, may_ungauge=True
        )

    sizes = {"unknowns": 100_000, "in_flight": 1, "general": False, "budget": 1}
    plain = _linalg.pmg_estimate(
        unknowns=100_000, direct=2_000, whitney=1_000, order=2, in_flight=1
    )
    gauged = _linalg.pmg_estimate(
        unknowns=100_000, direct=2_000, whitney=1_000, order=2, in_flight=1, gauged=True
    )
    assert plain < gauged
    # fits gauged: pmg, gauged
    fits = _linalg.auto_linear_solver("bddc_gmres", pmg=inputs(gauged), **sizes)
    assert (fits.kind, fits.ungauged) == ("pmg_gmres", False)
    assert "gauged p-multigrid est." in fits.reason
    # fits ungauged only: pmg, ungauged, with the reason
    fallback = _linalg.auto_linear_solver("bddc_gmres", pmg=inputs(plain), **sizes)
    assert (fallback.kind, fallback.ungauged) == ("pmg_gmres", True)
    assert "the gauge's memory does not fit beside pmg_gmres" in fallback.reason
    # fits neither: the default
    neither = _linalg.auto_linear_solver("bddc_gmres", pmg=inputs(plain - 1), **sizes)
    assert neither.kind == "bddc_gmres"
    # an explicit gauge never falls back
    pinned = inputs(plain)._replace(may_ungauge=False)
    refused = _linalg.auto_linear_solver("bddc_gmres", pmg=pinned, **sizes)
    assert refused.kind == "bddc_gmres"
