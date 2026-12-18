r"""Driven S, port modes, symmetry and dispersion on plasmonic guides.

Each stack of `plasmonic_cases` (a gap plasmon, an interface plasmon, the
short-range mode of a film) is a straight guide of length $L$ between two
wave ports, so its S matrix is the closed form
$S_{21} = S_{12} = e^{-\gamma L}$ and $S_{11} = S_{22} = 0$, with $\gamma = i k_0 n$ and
$n$ the transfer-matrix root (`plasmonic_cases.closed_form`). The errors are
the discretization's alone, at order 3 with one refinement. Measured relative
errors in $n$ stay below $4.6\times10^{-7}$; measured $|S_{21} - e^{-\gamma L}|$
are $1.6\times10^{-5}$, $6.6\times10^{-6}$ and $5.6\times10^{-6}$ and measured
$|S_{11}|$ are $1.2\times10^{-6}$, $8.3\times10^{-7}$ and $3.1\times10^{-6}$
(gap, interface, film). A refinement lowers every error by a factor 59 to 88
(the $h^6$ rate of order 3), so these are discretization errors; each bound is
twice the measured worst, rounded up, and a drop to $h^4$ (a factor 4) fails
them.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import plasmonic_cases as pc
import pytest

import gfem
from gfem._port_section import port_section
from gfem._sweep.plasmon_estimate import plasmon_estimate

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
FREQUENCIES = (250e12, 350e12, 450e12)
BAND = tuple(np.linspace(250e12, 450e12, 21))

#: Stack name -> (layers, guess of the root at f, S21 bound, S11 bound).
#: The bounds are twice the measured worst, rounded up (module docstring).
STACKS = {
    "MIM_50": (pc.MIM_50, 3e-5, 3e-6),
    "INTERFACE": (pc.INTERFACE, 1.5e-5, 2e-6),
    "FILM_20": (pc.FILM_20, 1.2e-5, 7e-6),
}
IDS = list(STACKS)


def _gold(f: float) -> complex:
    return pc.eps_of(pc.GOLD, f)


def _guess(name: str, f: float) -> complex:
    k0 = 2 * math.pi * f / pc.C0 * pc.UM
    if name == "MIM_50":
        return pc.mim_n(pc.AIR + 0j, _gold(f), 0.05, k0)
    if name == "INTERFACE":
        return pc.spp_n(pc.GLASS + 0j, _gold(f))
    return pc.imi_sr_n(_gold(f), pc.GLASS + 0j, 0.02, k0)


def _closed_form(name: str, f: float) -> complex:
    return pc.closed_form(STACKS[name][0], f, _guess(name, f))


def _gamma(n: complex, f: float) -> complex:
    """$\\gamma = i k_0 n$ per metre."""
    return 1j * 2 * math.pi * f / pc.C0 * n


@pytest.fixture(scope="module")
def driven_by_name():
    """A solver of the 3-frequency run by stack name, cached for the module."""
    cache: dict[str, object] = {}

    def get(name):
        if name not in cache:
            model = pc.layered_slab(STACKS[name][0])
            cache[name] = gfem.solve(
                model, gfem.Driven(frequency=FREQUENCIES), options=OPTIONS
            )
        return cache[name]

    return get


@pytest.fixture(scope="module", params=IDS)
def driven(request, driven_by_name):
    """``(name, result)``: the 3-frequency driven solve of one stack."""
    return request.param, driven_by_name(request.param)


def _s(result) -> np.ndarray:
    return np.asarray(result.s.values)


def test_port_index_matches_the_closed_form(driven):
    name, result = driven
    gamma = np.asarray(result.port_modes["p1"].gamma)
    for i, f in enumerate(FREQUENCIES):
        n_port = gamma[i] / (1j * 2 * math.pi * f / pc.C0)
        n_cf = _closed_form(name, f)
        # discretization error of n at order 3, refine 1: 4.6e-7 measured
        assert abs(n_port - n_cf) <= 1e-6 * abs(n_cf)


def test_s21_is_the_closed_form_propagation(driven):
    name, result = driven
    s = _s(result)
    bound = STACKS[name][1]
    for i, f in enumerate(FREQUENCIES):
        ref = np.exp(-_gamma(_closed_form(name, f), f) * pc.LENGTH * pc.UM)
        assert abs(s[i, 1, 0] - ref) <= bound
        assert abs(s[i, 0, 1] - ref) <= bound


def test_reflection_is_at_the_discretization_level(driven):
    name, result = driven
    s = _s(result)
    bound = STACKS[name][2]
    assert np.abs(s[:, 0, 0]).max() <= bound
    assert np.abs(s[:, 1, 1]).max() <= bound


def test_s_is_reciprocal(driven):
    _, result = driven
    s = _s(result)
    # same direct solve through both ports: 7e-15 measured, 1e-12 ~ 1e3 eps
    assert np.abs(s[:, 1, 0] - s[:, 0, 1]).max() <= 1e-12


@pytest.mark.parametrize("name", ["MIM_50", "FILM_20"])
def test_mirror_ports_reflect_alike(name, driven_by_name):
    s = _s(driven_by_name(name))
    # The stack is symmetric about its centre in x and uniform in z, and the
    # structured mesh is invariant under the point inversion
    # (x, y, z) -> (X - x, Y - y, L - z), which swaps the two ports: the two
    # reflections agree to round-off of the direct solve, 4e-14 measured,
    # 1e-12 ~ 1e3 eps. (Not INTERFACE: its stack is not symmetric in x, and
    # the mesh is mirrored by no reflection or inversion.)
    diff = np.abs(np.abs(s[:, 0, 0]) - np.abs(s[:, 1, 1]))
    assert diff.max() <= 1e-12


def test_s_is_passive(driven):
    _, result = driven
    s = _s(result)
    for matrix in s:
        # strict: measured sigma_max 0.974, 0.9956, 0.9685 (all lossy)
        assert np.linalg.svd(matrix, compute_uv=False).max() <= 1.0


# --- PortMode --------------------------------------------------------------------


def test_portmode_gamma_at_one_frequency():
    f = 350e12
    result = gfem.solve(
        pc.layered_slab(pc.MIM_50), gfem.PortMode("p1", f), options=OPTIONS
    )
    n_cf = _closed_form("MIM_50", f)
    (n,) = np.asarray(result.n_eff).ravel()
    assert abs(n - n_cf) <= 1e-6 * abs(n_cf)
    gamma = np.asarray(result.gamma).ravel()[0]
    assert abs(gamma - _gamma(n_cf, f)) <= 1e-6 * abs(_gamma(n_cf, f))


def test_a_pmc_plane_in_a_film_keeps_its_short_range_mode():
    # the PMC plane through the gold midplane mirrors the film's odd mode: the
    # estimate reads a film of twice the half thickness, so the mode is not
    # slower than its bound (no SlowPortModeWarning)
    f = 350e12
    n_cf = _closed_form("FILM_20", f)
    model = pc.layered_slab(pc.FILM_20, cut_layer="gold", cut_wall="PMC")
    section = port_section(model, model.ports[0])
    estimate = plasmon_estimate(section, f)
    assert estimate is not None
    assert estimate.film == pytest.approx(0.02, abs=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.SlowPortModeWarning)
        half = gfem.solve(model, gfem.PortMode("p1", f), options=OPTIONS)
    (n,) = np.asarray(half.n_eff).ravel()
    # the discretization error of n at order 3: 1.1e-8 measured, bound 10 times that
    assert abs(n - n_cf) <= 1e-7 * abs(n_cf)


def test_a_half_gap_matches_the_full_gap():
    f = 350e12
    n_cf = _closed_form("MIM_50", f)
    full = gfem.solve(
        pc.layered_slab(pc.MIM_50), gfem.PortMode("p1", f), options=OPTIONS
    )
    half = gfem.solve(
        pc.layered_slab(pc.MIM_50, cut_layer="air"),
        gfem.PortMode("p1", f),
        options=OPTIONS,
    )
    g_full = np.asarray(full.gamma).ravel()[0]
    g_half = np.asarray(half.gamma).ravel()[0]
    # each of the two is within 1e-6 of the closed form (discretization error
    # of n at order 3, 4.6e-7 measured), so they are 2e-6 apart; the
    # structured mesh's Kuhn split need not be mirrored, so no round-off match
    g_cf = _gamma(n_cf, f)
    assert abs(g_full - g_cf) <= 1e-6 * abs(g_cf)
    assert abs(g_half - g_cf) <= 1e-6 * abs(g_cf)
    assert abs(g_half - g_full) <= 2e-6 * abs(g_full)


def test_the_interface_plasmon_group_index():
    freqs = (250e12, 450e12)
    result = gfem.solve(
        pc.layered_slab(pc.INTERFACE), gfem.PortMode("p1", freqs), options=OPTIONS
    )
    n_g = np.asarray(result.n_g).ravel()
    for f, got in zip(freqs, n_g, strict=True):
        ref = pc.closed_form_ng(pc.INTERFACE, f, _closed_form("INTERFACE", f))
        # n_g = n + f dn/df: its discretization error is a small multiple of
        # that of n; measured 1.2e-7 (250 THz) and 5.6e-7 (450 THz), the
        # reference derivative is exact to ~1e-10. 1e-5 is an 18x margin; a
        # wrong sign of f dn/df or a missing law term is O(1e-2)
        assert abs(got - ref) <= 1e-5 * abs(ref)


# --- the band --------------------------------------------------------------------


@pytest.fixture(scope="module")
def band():
    model = pc.layered_slab(pc.MIM_50)
    return gfem.solve(model, gfem.Driven(frequency=BAND), options=OPTIONS)


def test_a_band_sweep_reproduces_the_three_frequencies(band, driven_by_name):
    three = _s(driven_by_name("MIM_50"))
    wide = _s(band)
    for i, f in enumerate(FREQUENCIES):
        j = int(np.argmin(np.abs(np.asarray(BAND) - f)))
        assert BAND[j] == pytest.approx(f, rel=1e-12)
        # A reduced mode that passes the guard has a backward error below
        # port_mode_tolerance = 1e-6; the S error it causes is second order
        # in that error, tol^2 = 1e-12 times the mode's conditioning. Measured
        # 1e-14, 1e-11 and 2e-15 at the three frequencies (the 350 THz one is
        # a reduced row: conditioning about 10); 100 tol^2 = 1e-10 is 10 times
        # the worst measured.
        assert np.abs(wide[j] - three[i]).max() <= 100 * 1e-6**2


def test_adaptive_matches_uniform_on_a_band(band):
    model = pc.layered_slab(pc.MIM_50)
    adaptive = gfem.solve(
        model, gfem.Driven(frequency=BAND, sweep="adaptive"), options=OPTIONS
    )
    # S is accurate to about the default adaptive tolerance (1e-3) squared
    diff = np.abs(_s(adaptive) - _s(band)).max()
    assert diff <= 1e-6
    assert adaptive.s.frequency == band.s.frequency
