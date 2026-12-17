"""The plasmon estimate read from a port section's geometry, on 1D slabs."""

from __future__ import annotations

import math

import plasmonic_cases as pc
import pytest

from gfem._port_section import port_section
from gfem._sweep.plasmon_estimate import plasmon_estimate

FREQUENCIES = (250e12, 450e12)


def _section(layers):
    model = pc.layered_slab(layers)
    return port_section(model, model.ports[0])


@pytest.mark.parametrize("f", FREQUENCIES)
def test_a_dielectric_section_has_no_estimate(f):
    layers = (pc.Layer("glass", pc.GLASS, 0.3, 3), pc.Layer("air", pc.AIR, 0.3, 3))
    assert plasmon_estimate(_section(layers), f) is None


@pytest.mark.parametrize("f", FREQUENCIES)
def test_an_interface_gives_the_surface_plasmon(f):
    # gold on glass, the far PEC wall 5 um away across the glass
    layers = (pc.Layer("gold", pc.GOLD, 0.06, 3), pc.Layer("glass", pc.GLASS, 5.0, 4))
    estimate = plasmon_estimate(_section(layers), f)
    expected = pc.spp_n(pc.GLASS + 0j, pc.eps_of(pc.GOLD, f)) ** 2
    # The PEC wall images the interface across a gap d = 10 um, whose gap
    # plasmon is slower than the surface plasmon: tanh(k_d d/2) = 1 - 2 e^{-k_d d}
    # moves n^2 by about 4 k_d^2 e^{-k_d d} (k_d in units of k0 inside the
    # square), relative 2.8e-7 at 250 THz (k0 k_d = 1.29/um) and 1e-21 at
    # 450 THz (4.4/um); 1e-6 bounds it with a 3.5x margin.
    assert abs(estimate.n2 - expected) <= 1e-6 * abs(expected)
    assert estimate.gap == pytest.approx(10.0, rel=1e-12)
    assert estimate.film is None


@pytest.mark.parametrize("f", FREQUENCIES)
@pytest.mark.parametrize("d", [0.05, 0.01, 0.002])
def test_a_gap_gives_the_mim_root(f, d):
    gold = pc.Layer("gold", pc.GOLD, 0.06, 3)
    layers = (gold, pc.Layer("air", pc.AIR, d, 2), gold)
    estimate = plasmon_estimate(_section(layers), f)
    k0 = 2 * math.pi * f / pc.C0 * pc.UM  # per um
    expected = pc.mim_n(pc.AIR + 0j, pc.eps_of(pc.GOLD, f), d, k0) ** 2
    # The rays measure the gap exactly on a slab: the node coordinates differ
    # from the layer bounds by round-off of 0.17 um sums (1e-16 um), relative
    # 1e-13 of a 2 nm gap.
    assert estimate.gap == pytest.approx(d, rel=1e-12)
    # Both roots solve the same relation to a Newton step of 1e-12 (the
    # reference's 1e-15) of n^2, so they agree to a few 1e-12; 1e-9 bounds
    # the stopping rules, not the physics.
    assert abs(estimate.n2 - expected) <= 1e-9 * abs(expected)
    assert estimate.film is None


@pytest.mark.parametrize("f", FREQUENCIES)
def test_a_film_gives_the_short_range_root(f):
    estimate = plasmon_estimate(_section(pc.FILM_20), f)
    k0 = 2 * math.pi * f / pc.C0 * pc.UM  # per um
    expected = pc.imi_sr_n(pc.eps_of(pc.GOLD, f), pc.GLASS + 0j, 0.02, k0) ** 2
    # exact rays and Newton stopping rules, as for the gap
    assert estimate.film == pytest.approx(0.02, rel=1e-12)
    assert abs(estimate.n2 - expected) <= 1e-9 * abs(expected)
    # each interface sees its PEC wall 0.3 um away across the glass
    assert estimate.gap == pytest.approx(0.6, rel=1e-12)


@pytest.mark.parametrize("f", FREQUENCIES)
@pytest.mark.parametrize("s", [0.025, 0.005])
def test_a_pec_backed_gap_counts_twice(f, s):
    # gold, then air s thick up to the far PEC wall: the wall is the mirror
    # plane of the even gap mode of a gap 2 s
    layers = (pc.Layer("gold", pc.GOLD, 0.06, 3), pc.Layer("air", pc.AIR, s, 2))
    estimate = plasmon_estimate(_section(layers), f)
    k0 = 2 * math.pi * f / pc.C0 * pc.UM  # per um
    expected = pc.mim_n(pc.AIR + 0j, pc.eps_of(pc.GOLD, f), 2 * s, k0) ** 2
    # exact rays and Newton stopping rules, as for the gap
    assert estimate.gap == pytest.approx(2 * s, rel=1e-12)
    assert abs(estimate.n2 - expected) <= 1e-9 * abs(expected)
    assert estimate.film is None


# The probes' glass had n = 1.5 (eps 2.25), not the cases' 1.45.
PROBE_GLASS = 2.25
_GOLD = pc.Layer("gold", pc.GOLD, 0.06, 3)
_PROBE_FILM = pc.Layer("glass", PROBE_GLASS, 4.0, 4)


@pytest.mark.parametrize(
    ("layers", "expected", "digit"),
    [
        ((_GOLD, pc.Layer("air", pc.AIR, 0.05, 2), _GOLD), 1.90, 0.01),
        ((_GOLD, pc.Layer("air", pc.AIR, 0.01, 2), _GOLD), 5.57, 0.01),
        ((_GOLD, pc.Layer("air", pc.AIR, 0.002, 2), _GOLD), 26.6, 0.1),
        ((_PROBE_FILM, pc.Layer("gold", pc.GOLD, 0.02, 2), _PROBE_FILM), 2.62, 0.01),
        ((_GOLD, pc.Layer("glass", PROBE_GLASS, 3.0, 4)), 2.32, 0.01),
    ],
    ids=["mim-50nm", "mim-10nm", "mim-2nm", "film-20nm", "interface"],
)
def test_the_estimate_matches_the_probe_values(layers, expected, digit):
    estimate = plasmon_estimate(_section(layers), 250e12)
    # the probe values are rounded to the last digit shown: half of it
    assert estimate.n2.real == pytest.approx(expected, abs=digit / 2)


def test_a_root_off_the_real_axis_inside_the_light_line_is_not_bound():
    # n2 = 0.5 + 1j against ed = 1, em = -5: both principal roots of n2 - ed
    # (-0.5 + 1j) and n2 - em (5.5 + 1j) have a positive real part, yet
    # Re n2 = 0.5 < Re ed = 1: the field does not decay into the dielectric
    from gfem._sweep.plasmon_estimate import _bound

    assert not _bound(0.5 + 1j, 1 + 0j, -5 + 0j)
    # a root slower than the light line and decaying on both sides is bound
    assert _bound(3 + 0j, 1 + 0j, -5 + 0j)
