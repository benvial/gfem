r"""Absorbing edges of a port section beside a permeability law.

The stored admittance of such an edge is that at :math:`\mu_\infty`; the
law's own pencil slot scales it by
:math:`ik_0\sqrt{\mu_\infty/\operatorname{Re}\mu(\omega)}`. The reference is a
frozen constant section at the same frequency. A lossless law gives
``Material(mu_r=mu(f0).real)``; a lossy law cannot be frozen exactly, because
the stored admittance of a complex constant :math:`\mu` reads
:math:`1/\operatorname{Re}(1/\mu)`, not :math:`\operatorname{Re}\mu`, so the
lossy law is checked at the scalar.

Tolerances. The pencil of the law section against the frozen one is a
few-term sum per entry, :math:`3\varepsilon(2|\mu|/\mu_\infty + 1)
\approx 1.4\times10^{-14}`; the edge scalar adds one square root and a
quotient (3 ulp): the bound :math:`10^{-13}` leaves 7x.
"""

import json
import math
from pathlib import Path

import anisotropy
import numpy as np
import pytest
import scipy.constants
import structured_meshes as sm

import gfem
from gfem import _codec
from gfem import job as _job  # noqa: F401 - registers the section's codec
from gfem._engine.dispersion import mu_at
from gfem._engine.port_mode import MuLawEdgeScalar, PortModeSpace
from gfem._port_section import PortSection, port_section

C0 = scipy.constants.c
SCALE = 1e-3  # mm
F0 = 16e9
K0 = 2 * math.pi * F0 / C0 * SCALE
EPS = 3.0
PENCIL_RTOL = 1e-13
# measured 4e-9 at worst in test_pencil_scalars (Richardson's truncation)
TOLERANCE = 1e-7

LORENTZ = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=30e9, damping=1e9)],
)
LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30e9, damping=0.0)],
)
EPS_LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=40e9, damping=1e9)],
)


def richardson(fun, k0, rel=5e-3):
    """:math:`c_1, c_2, c_3` of ``fun`` at ``k0`` by central differences."""

    def stencil(h):
        f = {m: complex(fun(k0 + m * h)) for m in (-2, -1, 0, 1, 2)}
        d1 = (f[1] - f[-1]) / (2 * h)
        d2 = (f[1] - 2 * f[0] + f[-1]) / h**2
        d3 = (f[2] - 2 * f[1] + 2 * f[-1] - f[-2]) / (2 * h**3)
        return np.array([d1, d2 / 2, d3 / 6])

    h = rel * k0
    return (4 * stencil(h / 2) - stencil(h)) / 3


@pytest.mark.parametrize("law", [LORENTZ, LOSSLESS], ids=["lossy", "lossless"])
def test_the_edge_scalar_is_ik0_sqrt_mu_inf_over_re_mu(law):
    scalar = MuLawEdgeScalar(law, SCALE)
    mu = mu_at(law, 2 * math.pi * F0)
    # omega from k0 against 2 pi f: a few ulps apart; the factor is
    # logarithmically sensitive to omega with weight of order 1
    want = 1j * K0 * math.sqrt(law.mu_inf / mu.real)
    assert abs(scalar(K0) - want) <= 1e-14 * abs(want)
    taylor = scalar.taylor(K0)
    assert taylor.shape == (4,)
    # c0 is the same closed form through the series type: a few ulps
    # (3e-16 measured)
    assert abs(taylor[0] - scalar(K0)) <= 1e-15 * abs(scalar(K0))
    # c1..c3 against Richardson on the natural scale |c0| / k0^n (round-off
    # eps / 5e-3^3 = 1e-9 and truncation 4e-9 at worst, 25x under the bound)
    reference = richardson(scalar, K0)
    nat = abs(taylor[0])
    errors = [abs(taylor[n] - reference[n - 1]) / (nat / K0**n) for n in (1, 2, 3)]
    assert max(errors) <= TOLERANCE


# --- the section ----------------------------------------------------------------


@pytest.fixture(scope="module")
def open_mesh(tmp_path_factory):
    """WR-28's cross-section with absorbing sides (x = 0, a), 2 mm long."""
    a, b = anisotropy.WR28
    length = 2.0
    edges = (np.linspace(0, a, 9), np.linspace(0, b, 5), np.linspace(0, length, 3))
    tol = 1e-9 * a

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if abs(c[0]) < tol or abs(c[0] - a) < tol:
            return "sides"
        return "walls"

    mesh = sm.structured(edges, lambda _: "fill", surface)
    path = sm.write_msh22(Path(tmp_path_factory.mktemp("open")) / "open.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, material, order=1):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls"), gfem.Absorbing("sides", order=order)],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _space(model, order=2):
    return PortModeSpace(port_section(model, model.ports[0]), order)


def _frozen(law, f):
    return gfem.Material(eps_r=EPS, mu_r=mu_at(law, 2 * math.pi * f).real)


def rel(a, b):
    a, b = a.toarray(), b.toarray()
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.fixture(scope="module")
def pair(open_mesh):
    model = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=LOSSLESS))
    ref = _model(open_mesh, _frozen(LOSSLESS, F0))
    return _space(model), _space(ref)


def test_the_edges_store_the_admittance_at_mu_inf_and_name_their_law(pair):
    space, _ = pair
    s = space.section
    assert len(s.absorbing_edges) > 0
    assert s.absorbing_mu_law.shape == (len(s.absorbing_edges),)
    assert (s.absorbing_mu_law == 0).all()
    assert s.absorbing_law is None
    # sqrt(eps / mu_inf) in both components, one sqrt of one quotient
    np.testing.assert_allclose(
        s.absorbing_admittance, math.sqrt(EPS / LOSSLESS.mu_inf), rtol=1e-15
    )


def test_the_edges_have_one_slot_after_the_mu_law_volume_slot(pair):
    space, _ = pair
    kinds = [type(f).__name__ for f in space.pencil.extra]
    assert kinds == ["MuLawScalar", "MuLawEdgeScalar"]
    slots = {item.slot for item in space.form_items if item.input[0] != "absorbing"}
    assert slots >= {3, 4}
    edge = [i for i in space.form_items if i.input == ("absorbing_mu_law", 0)]
    assert {(i.slot, i.kind, i.region) for i in edge} == {
        (4, "edge_t", "mulaw0"),
        (4, "edge_n", "mulaw0"),
    }
    # no edge is left in the shared admittance slot
    assert not [i for i in space.form_items if i.input == ("absorbing",)]


def test_the_pencil_equals_the_frozen_pencil(pair):
    space, ref = pair
    a, b = space.pencil.at(K0)
    ra, rb = ref.pencil.at(K0)
    # measured below the bound (module docstring)
    assert rel(a, ra) <= PENCIL_RTOL
    assert rel(b, rb) <= PENCIL_RTOL


def test_the_frozen_pencil_has_the_absorbing_edges_in_the_shared_slot(pair):
    _, ref = pair
    assert len(ref.pencil.extra) == 0
    assert any(i.input == ("absorbing",) for i in ref.form_items)


def test_the_series_is_real_axis_only_and_the_slope_refuses(pair):
    space, _ = pair
    taylor = space.pencil.taylor(K0)
    assert taylor.shape == (5, 4)
    with pytest.raises(NotImplementedError, match="absorbing edge beside a dispersive"):
        space.pencil.d_theta(K0 * (1 + 0.01j))


def test_a_section_without_a_mu_law_keeps_its_slot_two(open_mesh):
    model = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    space = _space(model)
    assert space.section.absorbing_mu_law is None
    assert len(space.pencil.extra) == 0
    assert any(i.input == ("absorbing",) and i.slot == 2 for i in space.form_items)
    assert not any(i.region.startswith("mulaw") for i in space.form_items)
    # an eps law beside a constant mu keeps its law edge slot
    law = _space(_model(open_mesh, gfem.Material(eps_r=EPS_LAW, mu_r=1.7)))
    assert law.section.absorbing_mu_law is None
    assert [type(f).__name__ for f in law.pencil.extra] == [
        "LawScalar",
        "LawEdgeScalar",
    ]


def test_a_mu_law_edge_beside_a_constant_eps_region_next_to_an_eps_law_region(
    open_mesh,
):
    """An eps law on one region and a mu law on another keep their own slots."""
    # one region only in this mesh: the mu law with a constant eps is the
    # case; the eps law with a constant mu above is the other
    model = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=LORENTZ))
    space = _space(model)
    assert [type(f).__name__ for f in space.pencil.extra] == [
        "MuLawScalar",
        "MuLawEdgeScalar",
    ]


# --- the codec -------------------------------------------------------------------


def _round_trip(section):
    context = _codec.Context(Path())
    enc = _codec.Encoder(context)
    doc = json.loads(json.dumps(enc.encode(section), allow_nan=False))
    return doc, _codec.Decoder(context, enc.arrays).decode(doc)


def test_the_codec_round_trips_the_edge_law_and_a_constant_section_omits_it(
    open_mesh,
):
    law = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=LORENTZ))
    section = port_section(law, law.ports[0])
    doc, back = _round_trip(section)
    assert isinstance(back, PortSection)
    assert "absorbing_mu_law" in json.dumps(doc)
    np.testing.assert_array_equal(back.absorbing_mu_law, section.absorbing_mu_law)
    assert back.absorbing_mu_law.dtype == section.absorbing_mu_law.dtype
    const = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    doc, back = _round_trip(port_section(const, const.ports[0]))
    assert "absorbing_mu_law" not in json.dumps(doc)
    assert back.absorbing_mu_law is None


# --- refusals --------------------------------------------------------------------


def test_a_second_order_edge_beside_a_mu_law_refuses_before_any_solve(open_mesh):
    model = _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=LORENTZ), order=2)
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1'.*absorbing surface 'sides'.*region 'fill'",
    ):
        gfem.solve(model, gfem.PortMode("p1", frequency=[20e9]))


@pytest.mark.parametrize("order", [1, 2])
def test_an_eps_law_and_a_mu_law_in_one_region_refuse_before_any_solve(
    open_mesh, order
):
    model = _model(open_mesh, gfem.Material(eps_r=EPS_LAW, mu_r=LORENTZ), order=order)
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1'.*absorbing surface 'sides'.*region 'fill'.*"
        r"both a permittivity law and a permeability law",
    ):
        gfem.solve(model, gfem.PortMode("p1", frequency=[20e9]))


#: The grid frequencies where the swept guide meets its frozen models.
CHECKED = (0, 4, 8)
OPEN_GRID = [14e9 + 0.5e9 * i for i in range(9)]


def test_the_open_guide_s_equals_the_frozen_model_s_at_each_checked_frequency(
    open_mesh,
):
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    swept = np.asarray(
        gfem.solve(
            _model(open_mesh, gfem.Material(eps_r=EPS, mu_r=LOSSLESS)),
            gfem.Driven(OPEN_GRID),
            options=options,
        ).s.values
    )
    worst = 0.0
    for i in CHECKED:
        ref = gfem.solve(
            _model(open_mesh, _frozen(LOSSLESS, OPEN_GRID[i])),
            gfem.Driven([OPEN_GRID[i]]),
            options=options,
        )
        worst = max(worst, float(np.abs(swept[i] - np.asarray(ref.s.values)[0]).max()))
    # bound: the sweep reads the same pencil as the frozen model at its own
    # frequency (the edge admittance scales as sqrt(mu_inf / mu) exactly), so
    # the two differ by the port-mode solves and the direct solve only, about
    # 1e-10 each, as in the closed slab; measured 3.9e-12, so 1e-8 leaves a margin
    # of three decades
    assert worst < 1e-8, worst
