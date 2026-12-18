r"""Port modes of sections with a metal: shift, rank, climb and window check.

The references are the transfer-matrix roots of the same PEC-backed stacks
(`plasmonic_cases.closed_form`), so a mode's error is the discretization's
alone. Measured on these meshes at order 3, relative in $n$: gaps
$7\times10^{-9}$ (50 nm), $2\times10^{-8}$ (10 nm), $3\times10^{-7}$ (2 nm);
the interface $1.7\times10^{-7}$, $4.2\times10^{-7}$ at 700 THz; the film
$4\times10^{-8}$ (short range), $8\times10^{-11}$ (long range). The bound
$10^{-6}$ covers them with a margin of 2.4 at least; a wrong pick (a
dielectric mode, the other film mode) is off by $4\times10^{-3}$ or more, so
the bound tells the right mode from every wrong one.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import plasmonic_cases as pc
import pytest
import scipy.constants

import gfem
from gfem import _split
from gfem._engine.port_mode import PortModeSpace
from gfem._linalg.superlu import ShiftInvert, backward_error
from gfem._port_section import port_section
from gfem._sweep import port_mode

OPTIONS = gfem.SolverOptions(order=3)
#: Relative error bound of $n$ on the 1D stacks (module docstring).
REL = 1e-6


def _k0(f: float) -> float:
    return 2 * math.pi * f / pc.C0 * pc.UM  # per um


def _gold(f: float) -> complex:
    return pc.eps_of(pc.GOLD, f)


def _gap(d: float) -> tuple[pc.Layer, ...]:
    """Gold 60 nm (6 cells), a gap of air ``d`` um thick (2 cells), gold.

    The error sits in the metal: with 3 cells across each 60 nm of gold
    (`plasmonic_cases.MIM_50`) the 10 and 2 nm gaps measured 1.3e-6 and
    2.1e-6, with 6 cells 2.2e-8 and 3.4e-8 (4 gap cells instead of 2 moved
    neither by 1e-10).
    """
    gold = pc.Layer("gold", pc.GOLD, 0.06, 6)
    return (gold, pc.Layer("air", pc.AIR, d, 2), gold)


def _gap_root(d: float, f: float) -> complex:
    layers = _gap(d)
    return pc.closed_form(layers, f, pc.mim_n(pc.AIR + 0j, _gold(f), d, _k0(f)))


def _n_eff(model, frequency, **kw) -> list[complex]:
    result = gfem.solve(model, gfem.PortMode("p1", frequency, **kw), options=OPTIONS)
    return [complex(n) for n in result.n_eff.ravel()]


@pytest.mark.parametrize("d", [0.05, 0.01, 0.002], ids=["50nm", "10nm", "2nm"])
def test_a_cold_start_finds_the_gap_plasmon(d):
    model = pc.layered_slab(_gap(d))
    for f in (250e12, 450e12):
        (n,) = _n_eff(model, f)
        ref = _gap_root(d, f)
        assert abs(n - ref) <= REL * abs(ref)


def test_a_sweep_tracks_the_gap_plasmon():
    frequencies = np.linspace(250e12, 450e12, 11)
    model = pc.layered_slab(_gap(0.05))
    for f, n in zip(frequencies, _n_eff(model, frequencies), strict=True):
        ref = _gap_root(0.05, f)
        assert abs(n - ref) <= REL * abs(ref)


def _interface_root(f: float) -> complex:
    return pc.closed_form(pc.INTERFACE, f, pc.spp_n(pc.GLASS + 0j, _gold(f)))


@pytest.mark.parametrize("f", [250e12, 450e12])
def test_the_interface_plasmon_is_mode_1(f):
    (n,) = _n_eff(pc.layered_slab(pc.INTERFACE), f)
    ref = _interface_root(f)
    assert abs(n - ref) <= REL * abs(ref)


def test_near_resonance_the_interface_plasmon_is_mode_1():
    f = 700e12
    # $\Re \varepsilon$ of gold is about -8.7 here, still below -3 times
    # that of glass: the
    # plasmon is bound and the mode is slow (n about 2.4)
    assert _gold(f).real <= -3 * pc.GLASS
    (n,) = _n_eff(pc.layered_slab(pc.INTERFACE), f)
    ref = pc.closed_form(pc.INTERFACE, f, pc.spp_n(pc.GLASS + 0j, _gold(f)))
    assert abs(n - ref) <= REL * abs(ref)


@pytest.mark.parametrize("f", [250e12, 450e12])
def test_a_film_ranks_short_range_first(f):
    model = pc.layered_slab(pc.FILM_20)
    k0, em, ed = _k0(f), _gold(f), pc.GLASS + 0j
    short = pc.closed_form(pc.FILM_20, f, pc.imi_sr_n(em, ed, 0.02, k0))
    long = pc.closed_form(pc.FILM_20, f, pc.imi_lr_n(em, ed, 0.02, k0))
    for mode, ref in ((1, short), (2, long)):
        (n,) = _n_eff(model, f, mode=mode)
        assert abs(n - ref) <= REL * abs(ref)


@pytest.mark.parametrize(
    "glass",
    [
        pc.GLASS,
        # a law that stays a dielectric: $\Re \varepsilon$ = 2.1 - (1e14/f)^2 > 0 here
        gfem.PermittivityLaw(
            eps_inf=2.1, terms=(gfem.Drude(plasma_frequency=1e14, damping=1e12),)
        ),
    ],
    ids=["constant", "law"],
)
def test_a_dielectric_section_keeps_its_shift(glass):
    f = 300e12
    model = pc.layered_slab((pc.Layer("glass", glass, 0.3, 3),))
    section = port_section(model, model.ports[0])
    got = port_mode._wavenumbers(section, f)
    # today's formula, as the sweep computed it before a metal had a rule
    k0_si = 2 * math.pi * f / scipy.constants.c
    k0 = k0_si * section.scale
    n2_shift, n2_max = section.index_squared(
        section.max_conductivity * port_mode._Z0 / k0_si, f
    )
    assert got == (k0, math.sqrt(n2_max) * k0, -1.1 * n2_shift * k0**2)
    # and those are the bulk values of the glass: $\Re \varepsilon$ to round-off
    eps = pc.eps_of(glass, f)
    assert got[2] == pytest.approx(-1.1 * eps.real * k0**2, rel=1e-14)
    assert got[1] == pytest.approx(abs(eps) ** 0.5 * k0, rel=1e-14)


# --- knockouts: the estimate without its gap term ----------------------------------


@pytest.fixture
def surface_plasmon_only(monkeypatch):
    """The plasmon estimate with the surface plasmon of gold on air only."""
    estimate = port_mode.plasmon_estimate

    def spp(section, f):
        found = estimate(section, f)
        n2 = pc.spp_n(pc.AIR + 0j, _gold(f)) ** 2
        return dataclasses.replace(found, n2=n2)

    monkeypatch.setattr(port_mode, "plasmon_estimate", spp)


@pytest.mark.usefixtures("surface_plasmon_only")
@pytest.mark.parametrize("d", [0.05, 0.002], ids=["50nm", "2nm"])
def test_a_missing_gap_term_climbs_and_warns(d):
    # The shift starts near n^2 = 1.1, under the gap plasmon (n^2 = 1.9 at
    # 50 nm, 26.5 at 2 nm); the first scan finds it converged above the
    # shift, and the search climbs to it.
    f = 250e12
    model = pc.layered_slab(_gap(d))
    with pytest.warns(gfem.SlowPortModeWarning, match="above the plasmon estimate"):
        (n,) = _n_eff(model, f)
    ref = _gap_root(d, f)
    assert abs(n - ref) <= REL * abs(ref)


@pytest.mark.usefixtures("surface_plasmon_only")
def test_a_climb_at_the_cold_start_is_carried_to_the_sweep(exact_solves):
    # The estimate undershoots the 2 nm gap plasmon (n = 5.2 against 1.0) at
    # every frequency: the cold start's climb raises the other shifts by the
    # same ratio, so the tracked frequencies are not exact solves that climb
    # again. Measured: 4 exact solves of 6 frequencies, 6 of 6 without the carry.
    frequencies = np.linspace(250e12, 300e12, 6)
    layers = _gap(0.002)
    model = pc.layered_slab(layers)
    with pytest.warns(gfem.SlowPortModeWarning):
        n = _n_eff(model, frequencies)
    assert exact_solves[0] < len(frequencies)
    for f, got in zip(frequencies, n, strict=True):
        ref = pc.closed_form(layers, f, pc.mim_n(pc.AIR + 0j, _gold(f), 0.002, _k0(f)))
        assert abs(got - ref) <= REL * abs(ref)


@pytest.mark.usefixtures("surface_plasmon_only")
def test_the_window_check_alone_climbs_to_a_slower_mode(monkeypatch):
    # The first scan is made blind to the gap plasmon: it returns one pair
    # only, at n = 1 (the surface plasmon's index, below the gap plasmon),
    # as a scan whose pairs nearest the shift do not reach the mode would; the
    # converged-pair-above-the-shift test is off. Only the cold start's second
    # scan, at the top of the window (n_max = 2.1), can see the 50 nm gap
    # plasmon (n = 1.37): it must report it, and the climb must reach the mode.
    monkeypatch.setattr(port_mode._Greedy, "_above", lambda *_: None)
    widened = port_mode._Greedy._widened
    blind = [True]

    def first_scan_blind(self, j, pencil, covers=None):
        factor, scan, ranked = widened(self, j, pencil, covers)
        if blind[0]:
            blind[0] = False
            lam = np.array([-(self.k0[j] ** 2) + 0j])
            scan = port_mode._Scan(lam, scan.vecs[:, :1], *(a[:1] for a in scan[2:]))
            ranked = np.array([0])
        return factor, scan, ranked

    monkeypatch.setattr(port_mode._Greedy, "_widened", first_scan_blind)
    found = []
    window = port_mode._Greedy._window

    def spy(self, *args):
        found.append(window(self, *args))
        return found[-1]

    monkeypatch.setattr(port_mode._Greedy, "_window", spy)
    f = 250e12
    with pytest.warns(gfem.SlowPortModeWarning, match="above the plasmon estimate"):
        (n,) = _n_eff(pc.layered_slab(_gap(0.05)), f)
    assert found[0] is not None  # the window scan found the slower mode
    ref = _gap_root(0.05, f)
    assert abs(n - ref) <= REL * abs(ref)


def test_an_estimate_without_a_plasmon_still_finds_the_mode(monkeypatch):
    # the safeguard: the geometry gives no n^2 (every candidate left out), the
    # shift is the bulk one and the search climbs to the gap plasmon
    estimate = port_mode.plasmon_estimate

    def none(section, f):
        return dataclasses.replace(estimate(section, f), n2=None)

    monkeypatch.setattr(port_mode, "plasmon_estimate", none)
    f = 250e12
    with pytest.warns(gfem.SlowPortModeWarning, match="gives no plasmon estimate"):
        (n,) = _n_eff(pc.layered_slab(_gap(0.05)), f)
    ref = _gap_root(0.05, f)
    assert abs(n - ref) <= REL * abs(ref)


@pytest.mark.usefixtures("surface_plasmon_only")
@pytest.mark.parametrize("run", ["miss", "hit"])
def test_the_slow_mode_warning_is_replayed_by_the_cache(
    run,  # noqa: ARG001 - the id of the pair
    tmp_path_factory,
):
    # one directory for the pair of runs, in parameter order: the miss stores
    # its warning, the hit replays it
    directory = _CACHE.setdefault("dir", tmp_path_factory.mktemp("cache"))
    model = pc.layered_slab(_gap(0.05))
    with pytest.warns(gfem.SlowPortModeWarning, match="above the plasmon estimate"):
        gfem.solve(model, gfem.PortMode("p1", 250e12), options=OPTIONS, cache=directory)


_CACHE: dict = {}


def test_the_plasmon_geometry_is_searched_once_for_an_admitted_grid(monkeypatch):
    # the rays read the mesh and the metal mask only; every frequency of the
    # grid has the same mask
    from gfem._sweep import plasmon_estimate as pe

    searches = []
    search = pe._search_geometry
    monkeypatch.setattr(
        pe, "_search_geometry", lambda *a: searches.append(1) or search(*a)
    )
    frequencies = np.linspace(250e12, 450e12, 6)
    _n_eff(pc.layered_slab(_gap(0.05)), frequencies)
    assert len(searches) == 1


@pytest.mark.usefixtures("surface_plasmon_only")
def test_a_missing_gap_term_on_a_2nm_gap_names_the_gap(monkeypatch):
    # Without the climb too, the gap plasmon (n = 5.15) lies above the
    # window's top (n = 2.1) and no candidate is left.
    monkeypatch.setattr(port_mode._Greedy, "_above", lambda *_: None)
    model = pc.layered_slab(_gap(0.002))
    unbound = "no bound mode found below n_eff"
    with pytest.raises(gfem.PortModeError, match=unbound) as e:
        _n_eff(model, 250e12)
    assert "narrowest metal gap is 2 nm" in str(e.value)


@pytest.mark.usefixtures("surface_plasmon_only")
def test_too_many_climbs_raise(monkeypatch):
    f = 250e12
    monkeypatch.setattr(port_mode, "_CLIMBS", 0)
    n_spp = pc.spp_n(pc.AIR + 0j, _gold(f)).real
    with pytest.raises(gfem.PortModeError, match="above its shift") as e:
        _n_eff(pc.layered_slab(_gap(0.05)), f)
    assert f"the plasmon estimate {n_spp:.3g} from the section's geometry" in str(
        e.value
    )


def test_a_window_that_misses_mode_1_raises(monkeypatch):
    def nothing(*_):
        empty = np.zeros(0)
        return port_mode._Scan(empty, np.zeros((0, 0)), empty, empty, empty > 0)

    monkeypatch.setattr(port_mode._Greedy, "_window_scan", nothing)
    with pytest.raises(gfem.PortModeError, match="could not check that mode 1"):
        _n_eff(pc.layered_slab(_gap(0.05)), 250e12)


# --- a 2D section ----------------------------------------------------------------


def test_a_2d_slot_cold_start_finds_the_slowest_mode():
    f = 300e12
    model = pc.slot_slab()
    section = port_section(model, model.ports[0])
    space = PortModeSpace(section, 2)
    lam, _, _, metal = port_mode.lowest_modes(space, f, 1, ports=model.ports[:1])
    assert metal
    k0 = 2 * math.pi * f / scipy.constants.c * section.scale
    first = complex(np.sqrt(-lam[0] + 0j) / k0)
    # Brute force: shifts at 1.5, 3 and 6 times mode 1's $\Re n^2$, 12 pairs
    # each; the slowest converged propagating pair of all of them is mode 1.
    a, b = space.pencil.at(k0)
    slowest = 0.0
    for times in (1.5, 3.0, 6.0):
        factor = ShiftInvert.factor(a, b, -times * (first**2).real * k0**2)
        values, vectors = factor.eigs(12)
        beta = np.sqrt(-values + 0j)
        res = np.array(
            [backward_error(a, b, v, vectors[:, i]) for i, v in enumerate(values)]
        )
        live = port_mode._propagates(beta, k0) & (res < port_mode._UNCONVERGED)
        slowest = max(slowest, beta[live].real.max(initial=0.0) / k0)
    # Mode 1 and the scans solve the same discrete pencil to ARPACK's
    # tolerance 1e-10 (relative): they agree to ~1e-10, measured 1e-15 here;
    # 1e-8 leaves margin, and the next mode is 14 % faster.
    assert abs(slowest - first.real) <= 1e-8 * first.real


# --- the split merge -------------------------------------------------------------


def test_split_sectors_rank_a_metal_by_re_beta():
    shift = -10.0
    # A lossy mode near the shift: $\Re \beta$ = Re sqrt(9 - 3i) = 3.04, larger
    # than sqrt(8) = 2.83 of the other sector's mode, while its
    # Re 1/(lam - shift) = 0.1 is below the other's 0.5.
    lossy = (np.array([-9.0 + 3.0j]), 1)
    lossless = (np.array([-8.0 + 0.0j]), 1)
    assert _split.merge_modes([lossy, lossless], 2, shift=shift, metal=True) == (
        (0, 1),
        (1, 1),
    )
    assert _split.merge_modes([lossy, lossless], 2, shift=shift) == ((1, 1), (0, 1))
