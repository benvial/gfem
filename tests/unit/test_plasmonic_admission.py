r"""What a metal in a 3D port section admits, and what raises before any solve.

Every refusal is static: it reads laws, grid frequencies and section geometry
only, so it is the same on every rank and needs no per-rank test. Each test
asserts the message (its stable part) and, through the ``exact_solves``
fixture, that no exact port mode solve ran.

The metals are Drude gold (plasma frequency 2.183e15 Hz): its Re eps at a
frequency is read from the law itself (``GOLD(f)``), never hard-coded.
"""

from __future__ import annotations

import dataclasses
import tracemalloc

import designed_section_cases as dc
import numpy as np
import plasmonic_cases as pc
import pytest

import gfem
from gfem._port_section import SectionBend, port_section

FREQUENCIES = (250e12, 350e12, 450e12)


def _port_mode(model, frequencies, **kw):
    return gfem.solve(model, gfem.PortMode("p1", frequencies, **kw))


def _section(model):
    return port_section(model, model.ports[0])


def _re_eps(f: float) -> float:
    return pc.eps_of(pc.GOLD, f).real


def test_a_mim_section_is_admitted(exact_solves):
    section = _section(pc.layered_slab(pc.MIM_50))
    section.check_frequencies(list(FREQUENCIES))  # returns without raising
    assert exact_solves[0] == 0


def _dielectric_law_model():
    r"""A glass-like law, :math:`2.1 - (10^{14}/f)^2`, positive above 100 THz."""
    law = gfem.PermittivityLaw(
        eps_inf=2.1, terms=(gfem.Drude(plasma_frequency=1e14, damping=1e12),)
    )
    return pc.layered_slab((pc.Layer("glass", law, 0.3, 3),))


def test_a_dielectric_grid_reads_no_permittivity_array(monkeypatch):
    # the laws' $\Re \varepsilon$ is one scalar per law and frequency: the
    # triangle arrays (eps_at) are never built for a section with no metal
    section = _section(_dielectric_law_model())
    built = []
    monkeypatch.setattr(
        type(section), "eps_at", lambda _self, f: built.append(f) or (None, None)
    )
    section.check_frequencies(list(np.linspace(250e12, 450e12, 50)))
    assert built == []


def test_a_metal_grid_keeps_no_permittivity_array_per_frequency():
    # A metal grid keeps one boolean mask per frequency, not the permittivity
    # pair (a complex tensor and a complex vector per triangle): the peak is
    # a few pairs, where one pair per frequency (400) was 24 MB. Measured
    # peak 0.64 MB; 20 pairs bound it, 20 x 60800 B = 1.2 MB for this mesh.
    model = pc.slot_slab()
    section = _section(model)
    eps_tt, eps_nn = section.eps_at(300e12)
    pair = eps_tt.nbytes + eps_nn.nbytes
    frequencies = list(np.linspace(250e12, 450e12, 400))
    tracemalloc.start()
    try:
        section.check_frequencies(frequencies)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 20 * pair


def test_a_sign_crossing_raises(exact_solves):
    # gold is a metal at 300 THz and a dielectric above its plasma frequency
    low, high = 300e12, 2.5e15
    assert _re_eps(low) < 0 < _re_eps(high)
    model = pc.layered_slab(pc.MIM_50)
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': region 'gold' has Re eps = -[\d.]+ at 300 THz and "
        r"[\d.]+ at 2500 THz in the port's cross-section: a port mode sweep does "
        r"not follow a mode across Re eps = 0\. Split the band .*between 300 THz "
        r"and 2500 THz",
    ):
        _port_mode(model, [low, high])
    assert exact_solves[0] == 0


def test_a_metal_only_section_raises(exact_solves):
    model = pc.layered_slab((pc.Layer("gold", pc.GOLD, 0.2, 4),))
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': every region of the port's cross-section has "
        r"Re eps <= 0 at 350 THz \(region 'gold': -[\d.]+\): a cross-section with "
        r"no dielectric has no bound mode\. Give the section a dielectric region",
    ):
        _port_mode(model, 350e12)
    assert exact_solves[0] == 0


def test_an_unbound_plasmon_raises(exact_solves):
    # bound only where $\Re \varepsilon_{Au} < -\Re \varepsilon_{glass}$
    # = -2.1025: that is below
    # fp / sqrt(1 + 2.1025) = 1.239 PHz, so 1.3 PHz sits on the wrong side
    f = 1.3e15
    em = _re_eps(f)
    assert -pc.GLASS < em < 0
    model = pc.layered_slab(pc.INTERFACE)
    with pytest.raises(
        ValueError,
        match=rf"WavePort 'p1': region 'gold' has Re eps = {em:.3g} at 1300 THz "
        r"beside region 'glass' \(Re eps = 2\.1\d*\) in the port's cross-section: "
        r"a surface plasmon is bound only where the metal's Re eps is below minus "
        r"the dielectric's \(-2\.1\d* here\)\. Leave out the frequencies",
    ):
        _port_mode(model, f)
    assert exact_solves[0] == 0


def test_a_bound_plasmon_just_inside_the_condition_is_admitted():
    # 1.2 PHz (1200 THz): $\Re \varepsilon_{Au}$ about -2.3 < -2.1025
    f = 1.2e15
    assert _re_eps(f) < -pc.GLASS
    _section(pc.layered_slab(pc.INTERFACE)).check_frequencies([f])


def test_an_absorbing_edge_on_the_metal_raises(exact_solves):
    model = pc.layered_slab(pc.MIM_50, absorbing="min")
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': an absorbing edge of the port's cross-section "
        r"meets region 'gold', which has Re eps = -[\d.]+ at 350 THz: an "
        r"absorbing edge needs a propagating medium beside it \(Re eps > 0\)\. "
        r"Surround the metal",
    ):
        _port_mode(model, 350e12)
    assert exact_solves[0] == 0


def test_an_absorbing_edge_on_the_dielectric_is_admitted():
    model = pc.layered_slab(pc.FILM_20, absorbing="min")
    _section(model).check_frequencies([350e12])


def _with_layer(section, region_name):
    """The section with its triangles of ``region_name`` marked as the layer."""
    names = np.asarray(section.regions)[np.asarray(section.region_index)]
    return dataclasses.replace(section, layer=names == region_name)


def test_a_layer_over_the_metal_raises(exact_solves):
    section = _with_layer(_section(pc.layered_slab(pc.MIM_50)), "gold")
    with pytest.raises(
        ValueError,
        match=r"WavePort 'p1': region 'gold' \(Re eps = -[\d.]+ at 350 THz\) "
        r"reaches the perfectly matched layer of the port's cross-section; a layer "
        r"over a metal is not supported in a port mode\. End the metal before",
    ):
        section.check_frequencies([350e12])
    assert exact_solves[0] == 0


def test_a_layer_over_the_dielectric_only_is_admitted():
    section = _with_layer(_section(pc.layered_slab(pc.MIM_50)), "air")
    section.check_frequencies([350e12])


def test_a_bent_metal_section_raises(exact_solves):
    model = pc.layered_slab(pc.MIM_50)
    bend = gfem.Bend(radius=1e-3, outward="+x", at=(0.0, 0.0, 0.0))
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1': a bent port mode with a metal in its cross-section "
        r"\(region 'gold', Re eps = -[\d.]+ at 350 THz\) is not supported in this "
        r"version of gfem\. Solve the straight guide's PortMode",
    ):
        _port_mode(model, 350e12, bend=bend)
    assert exact_solves[0] == 0


def test_a_bent_dielectric_section_is_not_refused_by_the_metal_rule():
    # the same bend on a section without a metal: the static rule stays silent
    section = _section(pc.layered_slab((pc.Layer("glass", pc.GLASS, 0.4, 6),)))
    bent = dataclasses.replace(
        section, bend=SectionBend(radius=1e-3, outward=(1.0, 0.0), offset=0.0)
    )
    bent.check_frequencies([350e12])


def test_a_magnetic_neighbour_raises(exact_solves):
    model = pc.layered_slab(pc.INTERFACE).with_material(
        "glass", gfem.Material(eps_r=pc.GLASS, mu_r=2.0)
    )
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1': the port's cross-section holds a metal \(region "
        r"'gold', Re eps = -[\d.]+ at 350 THz\) and a magnetic region 'glass' "
        r"\(mu_r != 1\); a plasmonic port mode beside a magnetic material is not "
        r"supported in this version of gfem\. Give the section's regions mu_r = 1",
    ):
        _port_mode(model, 350e12)
    assert exact_solves[0] == 0


def test_a_metal_blend_names_its_new_remedy(exact_solves):
    mesh = dc.guide_mesh()
    rho = np.zeros(len(mesh.elements("air")))
    rho[np.flatnonzero(dc.face_elements(mesh))[0]] = 1.0
    field = dc.blend(rho, gfem.Material(), gfem.Material(eps_r=dc.DRUDE), "linear")
    with pytest.raises(
        ValueError,
        match=r"region 'air', a density blend.*give the elements beside the port "
        r"a region of their own with a gfem\.Material \(a constant one, or a "
        r"metal's PermittivityLaw\)\), or use a LumpedPort\.",
    ):
        dc.modes(dc.guide_model(field, mesh), 10e9)
    assert exact_solves[0] == 0


def test_a_metal_axis_names_its_remedy(exact_solves):
    import anisotropy

    guide = gfem.Mesh.from_gmsh(
        dc.GUIDE, length_unit="mm"
    )  # WR-90, 6.6 GHz first cutoff
    band = gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=6e9, damping=1e8)],
    )
    ordinary = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=1.2, resonance_frequency=30e9, damping=0.0)],
    )
    model = gfem.Model(
        guide,
        materials={
            "air": gfem.Material(
                eps_r=(ordinary, band, ordinary), axes=anisotropy.turned(2, 30.0)
            )
        },
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    with pytest.raises(
        ValueError,
        match=r"region 'air', axis 1 has Re eps = -[\d.]+ at 8 GHz in the port's "
        r"cross-section; a principal axis with Re eps <= 0 \(a hyperbolic or "
        r"anisotropic metal\) is not supported in a port's cross-section\. Give "
        r"the region one isotropic law",
    ):
        _port_mode(model, 8e9)
    assert exact_solves[0] == 0


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    return dc.slab_mesh(tmp_path_factory.mktemp("slab"))


_LINE = (
    r"WavePort 'p1': region 'core' has Re eps = -[\d.]+ at [\d.]+ THz in the line "
    r"port's cross-section; an Ez line port with a metal in its cross-section is "
    r"not supported: E along z lies parallel to the metal's surface, which binds "
    r"no surface plasmon there\. Solve the Hz polarization \(polarization=\"Hz\"\), "
    r"whose mode is the plasmon, or move the port line so that its cross-section "
    r"is dielectric\."
)
_LINE_GRID = (
    r"WavePort 'p1': region 'core', a layer grid with a permittivity-law end, has "
    r"Re eps = -[\d.]+ at [\d.]+ THz in the line port's cross-section; a metal in a "
    r"design is not supported in a port mode\. Keep the design's metal away from "
    r"the port line"
)


def test_an_ez_line_port_with_a_metal_names_hz(slab, exact_solves):
    # the law path
    model = dc.slab_model(gfem.Material(eps_r=dc.SLAB_METAL), slab)
    with pytest.raises(ValueError, match=_LINE):
        dc.slab_modes(model, dc.SLAB_FREQUENCY)
    # the law-end layer-grid path (an Hz line refuses such a grid outright)
    field = dc.grid_field(slab, dc.SLAB_A, dc.SLAB_METAL, 0.5, "linear")
    with pytest.raises(ValueError, match=_LINE_GRID):
        dc.slab_modes(dc.slab_model(field, slab), dc.SLAB_FREQUENCY)
    assert exact_solves[0] == 0


def test_a_section_without_regions_names_a_constant_region():
    # region_index is None when the section has no named region: the message
    # names a neutral "a constant region", never a law's region
    section = _section(pc.layered_slab(pc.MIM_50))
    bare = dataclasses.replace(section, regions=(), region_index=None)
    assert bare._region_name(0) == "a constant region"
