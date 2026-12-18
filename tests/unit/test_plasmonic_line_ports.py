r"""Hz line ports of 2D plasmonic guides: modes, driven S and refusals.

Each stack of `plasmonic_cases` laid along $x$ in a 2D model
(`plasmonic_cases.layered_line`) is a straight guide of length $L$ between
two line ports. Its Hz mode $H_z(x)$ solves the 1D problem of the slab's TM
mode, so the reference is the same transfer-matrix root $n$
(`plasmonic_cases.closed_form`), and $S_{21} = S_{12} = e^{-\gamma L}$,
$S_{11} = S_{22} = 0$ with $\gamma = i k_0 n$. Gold has 6 cells per 60 nm
(as the gaps of the 3D mode tests), the film 2 cells, order 3.

Measured at 250, 350 and 450 THz (refine 1, the meshes below), the worst of
each stack:

=========  ===================  ===========================  =====================
stack      rel. error of $n$    $|S_{21} - e^{-\gamma L}|$   $|S_{11}|, |S_{22}|$
=========  ===================  ===========================  =====================
MIM 50 nm  $1.27\times10^{-8}$  $4.40\times10^{-7}$          $2.61\times10^{-7}$
interface  $4.27\times10^{-9}$  $3.30\times10^{-6}$          $3.95\times10^{-7}$
SR film    $8.05\times10^{-8}$  $2.83\times10^{-5}$          $4.66\times10^{-8}$
=========  ===================  ===========================  =====================

Splitting every cell in two (refine 2) lowers each of them by a factor 59 to
65, the $h^{2p} = h^6$ rate of order 3: they are discretization errors, far
above the round-off of the direct solves ($10^{-15}$, the reciprocity
residual). The $n$ bound is $10^{-6}$ (a margin of 12 at least; the other
film mode is $8.7\times10^{-2}$ away, relative); each S bound is twice the measured
refine-1 worst, rounded up, which a drop of the rate to $h^4$ would fail.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import plasmonic_cases as pc
import pytest

import gfem
from gfem._line_section import line_section
from gfem._sweep.plasmon_estimate import plasmon_estimate

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
FREQUENCIES = (250e12, 350e12, 450e12)
#: Relative error bound of $n$ (module docstring).
REL = 1e-6

GOLD_60 = pc.Layer("gold", pc.GOLD, 0.06, 6)
MIM = (GOLD_60, pc.Layer("air", pc.AIR, 0.05, 2), GOLD_60)
INTERFACE = (GOLD_60, pc.Layer("glass", pc.GLASS, 0.4, 6))

#: Stack name -> (layers, S21 bound, S11 bound): twice the measured refine-1
#: worst (module docstring), rounded up.
STACKS = {
    "MIM": (MIM, 1e-6, 6e-7),
    "INTERFACE": (INTERFACE, 7e-6, 8e-7),
    "FILM_20": (pc.FILM_20, 6e-5, 1e-7),
}
IDS = list(STACKS)


def _k0(f: float) -> float:
    return 2 * math.pi * f / pc.C0 * pc.UM  # per um


def _gold(f: float) -> complex:
    return pc.eps_of(pc.GOLD, f)


def _closed_form(name: str, f: float) -> complex:
    """The transfer-matrix root of the stack's slowest bound mode at ``f``."""
    if name == "MIM":
        guess = pc.mim_n(pc.AIR + 0j, _gold(f), 0.05, _k0(f))
    elif name == "INTERFACE":
        guess = pc.spp_n(pc.GLASS + 0j, _gold(f))
    else:
        guess = pc.imi_sr_n(_gold(f), pc.GLASS + 0j, 0.02, _k0(f))
    return pc.closed_form(STACKS[name][0], f, guess)


def _gamma(n: complex, f: float) -> complex:
    r"""$\gamma = i k_0 n$ per metre."""
    return 1j * 2 * math.pi * f / pc.C0 * n


def _hz_modes(model, frequencies, **kw):
    problem = gfem.PortMode("p1", frequencies, polarization="Hz", **kw)
    return gfem.solve(model, problem, options=OPTIONS)


# --- port modes -------------------------------------------------------------------


@pytest.mark.parametrize("name", IDS)
def test_the_hz_mode_is_the_closed_form_plasmon(name):
    result = _hz_modes(pc.layered_line(STACKS[name][0]), FREQUENCIES)
    for f, n in zip(FREQUENCIES, np.asarray(result.n_eff).ravel(), strict=True):
        ref = _closed_form(name, f)
        assert abs(n - ref) <= REL * abs(ref)


def test_the_film_ranks_its_short_range_mode_first():
    model = pc.layered_line(pc.FILM_20)
    long_range = _hz_modes(model, FREQUENCIES, mode=2)
    for f, n in zip(FREQUENCIES, np.asarray(long_range.n_eff).ravel(), strict=True):
        guess = pc.imi_lr_n(_gold(f), pc.GLASS + 0j, 0.02, _k0(f))
        ref = pc.closed_form(pc.FILM_20, f, guess)
        # measured 2.4e-9; the short-range mode is 0.14 or more away
        assert abs(n - ref) <= REL * abs(ref)
        assert abs(_closed_form("FILM_20", f) - ref) > 0.05


def test_the_line_estimate_reads_gaps_films_and_pec_ends():
    f = 350e12
    model = pc.layered_line(MIM)
    mim = plasmon_estimate(line_section(model, model.ports[0]), f)
    model = pc.layered_line(pc.FILM_20)
    film = plasmon_estimate(line_section(model, model.ports[0]), f)
    model = pc.layered_line(INTERFACE)
    interface = plasmon_estimate(line_section(model, model.ports[0]), f)
    assert mim is not None
    assert film is not None
    assert interface is not None
    # node coordinates of 0.1 to 0.7 um carry round-off of ~1e-16 um
    assert mim.gap == pytest.approx(0.05, abs=1e-12)
    assert mim.film is None  # each gold layer ends on a PEC line
    assert film.film == pytest.approx(0.02, abs=1e-12)
    assert film.gap == pytest.approx(2 * 0.3, abs=1e-12)  # PEC mirrors 0.3 um
    assert interface.gap == pytest.approx(2 * 0.4, abs=1e-12)
    assert interface.film is None
    # the estimate is the gap plasmon of the semi-infinite metals
    ref = pc.mim_n(pc.AIR + 0j, _gold(f), 0.05, _k0(f)) ** 2
    assert mim.n2 is not None
    assert abs(mim.n2 - ref) <= 1e-9 * abs(ref)


def test_a_dielectric_line_has_no_estimate():
    model = pc.layered_line((pc.Layer("glass", pc.GLASS, 0.4, 6),))
    assert plasmon_estimate(line_section(model, model.ports[0]), 350e12) is None


# --- driven S ---------------------------------------------------------------------


@pytest.fixture(scope="module", params=IDS)
def driven(request):
    """``(name, S)``: the 3-frequency Hz driven solve of one stack."""
    name = request.param
    model = pc.layered_line(STACKS[name][0])
    problem = gfem.Driven(frequency=FREQUENCIES, polarization="Hz")
    return name, np.asarray(gfem.solve(model, problem, options=OPTIONS).s.values)


def test_s21_is_the_closed_form_propagation(driven):
    name, s = driven
    bound = STACKS[name][1]
    for i, f in enumerate(FREQUENCIES):
        ref = np.exp(-_gamma(_closed_form(name, f), f) * pc.LENGTH * pc.UM)
        assert abs(s[i, 1, 0] - ref) <= bound
        assert abs(s[i, 0, 1] - ref) <= bound


def test_reflection_is_at_the_discretization_level(driven):
    name, s = driven
    bound = STACKS[name][2]
    assert np.abs(s[:, 0, 0]).max() <= bound
    assert np.abs(s[:, 1, 1]).max() <= bound


def test_s_is_reciprocal_and_passive(driven):
    _, s = driven
    # one direct solve through both ports: 5e-15 measured, 1e-12 ~ 1e3 eps
    assert np.abs(s[:, 1, 0] - s[:, 0, 1]).max() <= 1e-12
    for matrix in s:
        # strict: measured sigma_max 0.952 to 0.998 (all lossy)
        assert np.linalg.svd(matrix, compute_uv=False).max() <= 1.0


# --- refusals: static, before any exact solve -------------------------------------


def _re_eps(f: float) -> float:
    return _gold(f).real


def test_an_ez_line_with_a_metal_raises(exact_solves):
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': region 'gold' has Re eps = -[\d.]+ at 350 THz in "
        r"the line port's cross-section; an Ez line port with a metal in its "
        r"cross-section is not supported: E along z lies parallel to the metal's "
        r"surface, which binds no surface plasmon there\. Solve the Hz "
        r"polarization \(polarization=\"Hz\"\)",
    ):
        gfem.solve(
            pc.layered_line(MIM),
            gfem.PortMode("p1", 350e12, polarization="Ez"),
            options=OPTIONS,
        )
    assert exact_solves[0] == 0


def test_a_sign_crossing_raises(exact_solves):
    low, high = 300e12, 2.5e15
    assert _re_eps(low) < 0 < _re_eps(high)
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': region 'gold' has Re eps = -[\d.]+ at 300 THz and "
        r"[\d.]+ at 2500 THz in the port's cross-section: a port mode sweep does "
        r"not follow a mode across Re eps = 0\.",
    ):
        _hz_modes(pc.layered_line(MIM), [low, high])
    assert exact_solves[0] == 0


def test_a_metal_only_line_raises(exact_solves):
    model = pc.layered_line((pc.Layer("gold", pc.GOLD, 0.2, 4),))
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': every region of the port's cross-section has "
        r"Re eps <= 0 at 350 THz \(region 'gold': -[\d.]+\): a cross-section with "
        r"no dielectric has no bound mode\.",
    ):
        _hz_modes(model, 350e12)
    assert exact_solves[0] == 0


def test_an_unbound_plasmon_raises(exact_solves):
    # bound only where $\mathrm{Re}\,\varepsilon_m < -\varepsilon_\mathrm{glass}$:
    # 1.3 PHz is past that
    f = 1.3e15
    em = _re_eps(f)
    assert -pc.GLASS < em < 0
    with pytest.raises(
        ValueError,
        match=rf"WavePort 'p1': region 'gold' has Re eps = {em:.3g} at 1300 THz "
        r"beside region 'glass' \(Re eps = 2\.1\d*\) in the port's cross-section: "
        r"a surface plasmon is bound only where .* Leave out the frequencies near "
        r"the surface plasmon resonance, or solve the guide as a 3D model with a "
        r"WavePort\.",
    ):
        _hz_modes(pc.layered_line(INTERFACE), f)
    assert exact_solves[0] == 0


def test_a_bound_plasmon_just_inside_the_condition_is_admitted():
    f = 1.2e15  # $\mathrm{Re}\,\varepsilon_\mathrm{gold} \approx -2.3 < -2.1025$
    assert _re_eps(f) < -pc.GLASS
    model = pc.layered_line(INTERFACE)
    line_section(model, model.ports[0]).check_frequencies([f], "Hz")


def test_an_absorbing_end_on_the_metal_raises(exact_solves):
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': an absorbing end of the line 'port1' meets region "
        r"'gold', which has Re eps = -[\d.]+ at 350 THz: an absorbing end needs a "
        r"propagating medium beside it \(Re eps > 0\)\.",
    ):
        _hz_modes(pc.layered_line(MIM, absorbing="min"), 350e12)
    assert exact_solves[0] == 0


def test_an_absorbing_end_on_the_dielectric_is_admitted():
    model = pc.layered_line(pc.FILM_20, absorbing="min")
    line_section(model, model.ports[0]).check_frequencies([350e12], "Hz")


def test_a_bent_metal_line_raises(exact_solves):
    bend = gfem.Bend(radius=1e-3, outward="+x", at=(0.0, 0.0, 0.0))
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1': a bent line port with a metal in its cross-section "
        r"\(region 'gold', Re eps = -[\d.]+ at 350 THz\) is not supported in this "
        r"version of gfem\. Solve the straight line's mode",
    ):
        _hz_modes(pc.layered_line(MIM), 350e12, bend=bend)
    assert exact_solves[0] == 0


def test_a_magnetic_neighbour_raises(exact_solves):
    model = pc.layered_line(INTERFACE).with_material(
        "glass", gfem.Material(eps_r=pc.GLASS, mu_r=2.0)
    )
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1': the port's cross-section holds a metal \(region "
        r"'gold', Re eps = -[\d.]+ at 350 THz\) and a magnetic region 'glass' "
        r"\(mu_r != 1\); .* Give the section's regions mu_r = 1, or solve the "
        r"guide as a 3D model with a WavePort\.",
    ):
        _hz_modes(model, 350e12)
    assert exact_solves[0] == 0


def test_a_pmc_end_inside_a_film_is_the_short_range_mode():
    # half of FILM_20 (gold 10 nm) with the mirror plane as a PMC end: $H_z = 0$
    # there keeps the odd mode, a film $t = 2s = 20$ nm for the estimate
    half = (pc.Layer("gold", pc.GOLD, 0.01, 2), pc.Layer("glass", pc.GLASS, 0.3, 5))
    model = pc.layered_line(half, mirror=True)
    section = line_section(model, model.ports[0])
    assert section.end_kinds[0] == "pmc"
    est = plasmon_estimate(section, 350e12)
    assert est is not None
    assert est.film == pytest.approx(0.02, abs=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.SlowPortModeWarning)
        result = _hz_modes(model, 350e12)
    ref = _closed_form("FILM_20", 350e12)
    assert abs(np.asarray(result.n_eff).item() - ref) <= REL * abs(ref)
