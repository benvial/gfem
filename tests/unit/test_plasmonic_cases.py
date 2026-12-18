"""The plasmonic test cases: closed forms of the layered slabs and the slab builder."""

from __future__ import annotations

import math

import plasmonic_cases as pc
import pytest

import gfem

FREQUENCIES = (250e12, 350e12, 450e12)


def _start(stack: str, f: float) -> complex:
    """The semi-infinite form that seeds each named stack's root."""
    k0 = 2 * math.pi * f / pc.C0 * pc.UM  # per um
    em = pc.eps_of(pc.GOLD, f)
    if stack == "MIM_50":
        return pc.mim_n(1.0 + 0j, em, 0.05, k0)
    if stack == "INTERFACE":
        return pc.spp_n(pc.GLASS + 0j, em)
    if stack == "FILM_SR":
        return pc.imi_sr_n(em, pc.GLASS + 0j, 0.02, k0)
    return pc.imi_lr_n(em, pc.GLASS + 0j, 0.02, k0)


STACKS = {
    "MIM_50": pc.MIM_50,
    "INTERFACE": pc.INTERFACE,
    "FILM_SR": pc.FILM_20,
    "FILM_LR": pc.FILM_20,
}


@pytest.mark.parametrize("stack", STACKS)
@pytest.mark.parametrize("f", FREQUENCIES)
def test_closed_form_roots_reach_round_off(stack, f):
    layers = STACKS[stack]
    n = pc.closed_form(layers, f, _start(stack, f))
    # The relative residual compares D with the two products that cancel in
    # it, so its floor is a few round-offs of the 2x2 products (2.2e-16 each),
    # about 1e-14; the bound is 100x that.
    _, scale = pc._transfer(layers, f, n * n)
    assert abs(pc.dispersion(layers, f, n)) <= 1e-12 * scale
    # The start point is the same mode: the semi-infinite forms differ from the
    # finite stack by the film or wall thickness (a few percent at most here).
    assert abs(n - _start(stack, f)) <= 0.06 * abs(n)


@pytest.mark.parametrize(
    ("stack", "expected"),
    [
        ("MIM_50", 1.3743 - 0.0083j),
        ("INTERFACE", 1.4973 - 0.0014j),
        ("FILM_SR", 1.6138 - 0.0102j),
        ("FILM_LR", 1.4744 - 0.00012j),
    ],
)
def test_closed_forms_match_the_probe_values(stack, expected):
    n = pc.closed_form(STACKS[stack], 250e12, _start(stack, 250e12))
    # The literals are the 40-digit roots rounded to 4 decimals: half a unit
    # of the last decimal, 5e-5, on each part. The long-range Im part is
    # written 0.00012 (two digits, the root is 1.2022e-4): half a unit of
    # its last digit, 5e-6.
    assert abs(n.real - expected.real) <= 5e-5
    assert abs(n.imag - expected.imag) <= (5e-6 if stack == "FILM_LR" else 5e-5)


@pytest.mark.parametrize("f", FREQUENCIES)
def test_far_walls_reach_the_semi_infinite_forms(f):
    em = pc.eps_of(pc.GOLD, f)
    k0 = 2 * math.pi * f / pc.C0 * pc.UM
    # Interface: 1 um of gold (field e^{-2 km t}, below 1e-30) and 5 um of
    # glass; the PEC image of the glass-side tail changes n by about
    # e^{-2 kappa d}, 3e-6 at the weakest (250 THz) in the form's own
    # estimate and measured 1.4e-7 there, so 1e-6 holds at all three.
    wall = (pc.Layer("gold", pc.GOLD, 1.0, 1), pc.Layer("glass", pc.GLASS, 5.0, 1))
    spp = pc.spp_n(pc.GLASS + 0j, em)
    assert abs(pc.closed_form(wall, f, spp) - spp) <= 1e-6 * abs(spp)
    # Gap: 1 um gold walls, no dielectric tail beyond the gap.
    gap = (
        pc.Layer("gold", pc.GOLD, 1.0, 1),
        pc.Layer("air", pc.AIR, 0.05, 1),
        pc.Layer("gold", pc.GOLD, 1.0, 1),
    )
    mim = pc.mim_n(1.0 + 0j, em, 0.05, k0)
    assert abs(pc.closed_form(gap, f, mim) - mim) <= 1e-6 * abs(mim)


@pytest.mark.parametrize("stack", STACKS)
def test_group_index_matches_a_finite_difference(stack):
    layers, f = STACKS[stack], 350e12
    n = pc.closed_form(layers, f, _start(stack, f))
    h = 1e-4 * f

    def k(freq):
        # the wavenumber over 2 pi / c: n_g = c dk/d omega is its f-derivative
        return freq * pc.closed_form(layers, freq, n)

    ng_fd = (k(f + h) - k(f - h)) / (2 * h)
    ng = pc.closed_form_ng(layers, f, n)
    # Central difference: truncation (h/f)^2/6 times the third-derivative
    # scale ~ 1e-9, round-off 1e-14/1e-4 ~ 1e-10; the implicit form's slopes
    # carry (1e-6)^2 and 1e-16/1e-6 ~ 1e-10. Their sum sits far below 1e-7.
    assert abs(ng - ng_fd) <= 1e-7 * abs(ng)


def test_the_slab_builder_makes_a_model_with_two_wave_ports():
    model = pc.layered_slab(pc.MIM_50)
    ports = [p for p in model.ports if isinstance(p, gfem.WavePort)]
    assert [p.name for p in ports] == ["p1", "p2"]
    assert all(p.voltage_path is None for p in ports)
    with_path = pc.layered_slab(pc.MIM_50, voltage_layer="air").ports[0]
    assert isinstance(with_path, gfem.WavePort)
    assert with_path.voltage_path is not None
    # The air layer spans x = 0.06 to 0.11 um.
    (x_lo, _, z_lo), (x_hi, _, _) = with_path.voltage_path
    assert (x_lo, x_hi, z_lo) == pytest.approx((0.06e-6, 0.11e-6, 0.0), abs=1e-15)
    half = pc.layered_slab(pc.MIM_50, cut_layer="air")
    assert half.symmetry_planes[0].wall == "PEC"
    pc.layered_slab(pc.INTERFACE, absorbing="max")
