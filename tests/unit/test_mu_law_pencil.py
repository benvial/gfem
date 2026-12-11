r"""A port section holds a permeability law as :math:`1/\mu_\infty`, read by the pencil.

The reference of every check is a frozen constant section at the same
frequency: a lossless law gives ``Material(mu_r=mu(f0).real)``, a lossy one
``MaterialField(mu_r=mu(f0))`` (complex), with the same ``eps_r``. The law
section's pencil is :math:`(1/\mu_\infty) K + \theta K` against
:math:`(1/\mu) K`, a few-term sum per entry: it differs by about
:math:`3\varepsilon(2|\mu|/\mu_\infty + 1) \approx 1.4\times10^{-14}` for
:math:`|\mu|/\mu_\infty \le 10`, and the bound :math:`10^{-13}` leaves 7x.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

import anisotropy
import bend_cases as bc
import numpy as np
import pytest
import scipy.constants

import gfem
from gfem import _codec, _pml
from gfem import job as _job  # noqa: F401 - registers the section's codec
from gfem._engine.dispersion import mu_at, nu_shift
from gfem._engine.port_mode import (
    MuLawScalar,
    PortModeSpace,
    mu_law_slope,
)
from gfem._port_section import PortSection, port_section

C0 = scipy.constants.c
SCALE = 1e-3  # mm
F0 = 16e9
K0 = 2 * math.pi * F0 / C0 * SCALE
# the pencil's, forms' and readers' bound: derived in the module docstring
# (about 1.4e-14 worst case); measured 1e-15 at worst over the three laws
# (3e-16 typical)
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
DEBYE = gfem.PermeabilityLaw(
    mu_inf=1.0, terms=[gfem.Debye(delta_eps=1e-3, relaxation_frequency=16e9)]
)
LAWS = {"lorentz": LORENTZ, "lossless": LOSSLESS, "debye": DEBYE}
EPS = 3.0


# --- the scalar ---------------------------------------------------------------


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


@pytest.mark.parametrize("law", LAWS.values(), ids=LAWS.keys())
def test_the_scalar_gives_its_value_slope_and_taylor_coefficients(law):
    scalar = MuLawScalar(law, SCALE)
    slope = mu_law_slope(law, SCALE)
    taylor = scalar.taylor(K0)
    assert taylor.shape == (4,)
    # c0 and the slope are two evaluations of the same closed forms: they differ
    # by a few ulps; measured <= 3e-16 (1e-15 and 1e-14 leave 3x and 30x)
    assert abs(taylor[0] - scalar(K0)) <= 1e-15 * abs(scalar(K0))
    assert abs(taylor[1] - slope(K0)) <= 1e-14 * abs(slope(K0))
    # c1..c3 against Richardson, on the natural scale |c0| / k0^n (the
    # precedent of test_pencil_scalars: round-off eps / 5e-3^3 = 1e-9 and
    # truncation 4e-9 at worst, 25x under the bound)
    reference = richardson(scalar, K0)
    nat = abs(taylor[0])
    errors = [abs(taylor[n] - reference[n - 1]) / (nat / K0**n) for n in (1, 2, 3)]
    assert max(errors) <= TOLERANCE


def test_the_scalar_is_the_inverse_permeability_shift_without_cancellation():
    omega = 2 * math.pi * F0
    for law in LAWS.values():
        theta = MuLawScalar(law, SCALE)(K0)
        mu = mu_at(law, omega)
        # 1/mu - 1/mu_inf: the naive difference carries eps/|theta|*|1/mu|
        # of relative error; compare on the scale of 1/mu_inf
        assert abs(theta - (1 / mu - 1 / law.mu_inf)) <= 4e-16 * (
            1 / abs(mu) + 1 / law.mu_inf
        )
        # omega from k0 against 2 pi f: a few ulps apart, and theta is
        # logarithmically sensitive to omega with a factor of order 1
        assert abs(nu_shift(law, omega) - theta) <= 2e-15 * abs(theta)
    # the weak Debye law, exactly: 1/mu - 1 = -d / (1 + d + i x) with x = f/f_r,
    # in rational arithmetic on the floats. The difference 1/mu - 1 would lose
    # eps/|theta| = 2e-13 relative; the quotient is within a few ulps (measured
    # 2e-16, bound 2e-15 for the Debye term's own rounding)
    d, x = Fraction(1e-3), Fraction(F0) / Fraction(16e9)
    den = (1 + d) ** 2 + x**2
    exact = complex(float(-d * (1 + d) / den), float(d * x / den))
    assert abs(nu_shift(DEBYE, 2 * math.pi * F0) - exact) <= 2e-15 * abs(exact)


def test_the_slope_is_finite_at_a_complex_wavenumber():
    slope = mu_law_slope(LORENTZ, SCALE)(K0 * (1 + 0.01j))
    assert np.isfinite(slope)
    # analytic: the derivative along a complex step equals the real-axis one
    # up to the step's O(h^2) truncation, h = 1e-6 k0, measured below 1e-9
    h = 1e-6 * K0
    scalar = MuLawScalar(LORENTZ, SCALE)
    fd = (scalar(K0 + h) - scalar(K0 - h)) / (2 * h)
    assert abs(mu_law_slope(LORENTZ, SCALE)(K0) - fd) <= 1e-7 * abs(fd)


# --- the WR-28 section -----------------------------------------------------------


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


def _guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def frozen(law, f):
    """The constant material of the law's permeability at ``f``.

    A lossless law gives a real ``Material``, a lossy one a ``MaterialField``
    (a ``Material``'s constant ``mu_r`` is real).
    """
    mu = mu_at(law, 2 * math.pi * f)
    if law is LOSSLESS:
        return gfem.Material(eps_r=EPS, mu_r=mu.real)
    return gfem.MaterialField(eps_r=EPS, mu_r=complex(mu))


class Pair:
    """A law section's space and the frozen one at ``F0``."""

    def __init__(self, mesh, law, order=3):
        self.law = law
        model = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=law))
        self.section = port_section(model, model.ports[0])
        ref = _guide(mesh, frozen(law, F0))
        self.reference = port_section(ref, ref.ports[0])
        self.space = PortModeSpace(self.section, order)
        self.ref_space = PortModeSpace(self.reference, order)
        self.omega = 2 * math.pi * F0
        self.k0 = self.omega / C0 * self.section.scale


@pytest.fixture(scope="module", params=sorted(LAWS))
def pair(request, mesh):
    return Pair(mesh, LAWS[request.param])


def rel(a, b):
    """Max-entry relative difference of two arrays or sparse matrices."""
    if hasattr(a, "toarray"):
        a, b = a.toarray(), b.toarray()
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def test_the_section_stores_mu_inf_and_reads_the_law_at_a_frequency(pair):
    s, r = pair.section, pair.reference
    assert [region for region, _ in s.mu_laws] == ["fill"]
    assert (s.mu_law_index == 0).all()
    np.testing.assert_allclose(s.nu_nn, 1 / pair.law.mu_inf, rtol=1e-15)
    nu_tt, nu_nn = s.nu_at(F0)
    # one inverse of one number against the frozen section's 2x2 inverse
    # (rounding: 1 ulp each): measured 0 to 1e-33
    assert rel(nu_tt, r.nu_tt) <= 1e-15
    assert rel(nu_nn, r.nu_nn) <= 1e-15
    assert s.permeabilities(F0) == [mu_at(pair.law, 2 * math.pi * F0)]
    assert s.mu_law_rows(0).all()


def test_the_pencil_equals_the_frozen_pencil(pair):
    a, b = pair.space.pencil.at(pair.k0)
    ra, rb = pair.ref_space.pencil.at(pair.k0)
    # measured 3e-16 (law, lossless, debye), bound 1e-13 (module docstring)
    assert rel(a, ra) <= PENCIL_RTOL
    assert rel(b, rb) <= PENCIL_RTOL


def _field(space, seed=7):
    rng = np.random.default_rng(seed)
    n = space.space.ndof
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def test_the_integrals_over_a_field_equal_the_frozen_ones(pair):
    coeffs, gamma, w = _field(pair.space), 0.3 + 0.7j, pair.omega
    plane = np.array([[1.0, 1.0], [3.5, 1.7], [5.0, 2.9]])
    # the same bound as the pencil (the same few-term sum of one coefficient);
    # a random field integrates with cancellation, a factor of about sqrt(n) on
    # the relative error of a sum of n terms: measured 8e-16 at worst
    for space in (pair.space, pair.ref_space):
        space.values = {
            "power": space.power(coeffs, gamma, w),
            "pairing": space.pairing(coeffs, gamma, w),
            "gauge": space.gauge(coeffs, gamma, w),
        }
    for read, got in pair.space.values.items():
        want = pair.ref_space.values[read]
        assert abs(got - want) <= PENCIL_RTOL * abs(want), read
    hn, ht = pair.space.magnetic_parts(coeffs, plane, w)
    rn, rt = pair.ref_space.magnetic_parts(coeffs, plane)
    assert rel(hn, rn) <= PENCIL_RTOL
    assert rel(ht, rt) <= PENCIL_RTOL


def test_the_assembled_forms_equal_the_frozen_properties(pair):
    w = pair.omega
    for got, want in zip(
        pair.space.power_forms_at(w), pair.ref_space.power_forms, strict=True
    ):
        assert rel(got, want) <= PENCIL_RTOL
    for got, want in zip(
        pair.space.coupling_forms_at(w), pair.ref_space.coupling_forms, strict=True
    ):
        assert rel(got, want) <= PENCIL_RTOL
    for got, want in zip(
        pair.space.gauge_forms_at(w), pair.ref_space.gauge_forms, strict=True
    ):
        assert rel(got, want) <= PENCIL_RTOL


def test_the_bounds_equal_the_frozen_ones(pair):
    sigma = 0.25
    got = pair.section.index_squared(sigma, F0)
    want = pair.reference.index_squared(sigma, F0)
    # the eigenvalue and the norm of one scalar: 1 ulp of 1/(1/mu); measured 0
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0)
    # without a frequency: mu_inf
    assert pair.section.index_squared() == pair.section.index_squared(0.0, None)


def test_a_reader_without_a_frequency_refuses_a_law_section(pair):
    space = pair.space
    coeffs = _field(space)
    with pytest.raises(NotImplementedError, match="without a frequency"):
        _ = space.power_forms
    with pytest.raises(NotImplementedError, match="without a frequency"):
        _ = space.coupling_forms
    with pytest.raises(NotImplementedError, match="without a frequency"):
        _ = space.gauge_forms
    with pytest.raises(NotImplementedError, match="without a frequency"):
        space.gauge(coeffs, 0.1)
    with pytest.raises(NotImplementedError, match="without a frequency"):
        space.magnetic_parts(coeffs, np.array([[1.0, 1.0]]))


def test_a_section_with_a_law_and_a_constant_region_bounds_both(mesh):
    """Triangles off the law count at their stored values, the law at f."""
    model = gfem.Model(
        mesh,
        materials={"fill": gfem.Material(eps_r=EPS, mu_r=LAWS["lossless"])},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    section = port_section(model, model.ports[0])
    # every triangle is a law triangle: no off-law bound, so the law alone
    mu = mu_at(LAWS["lossless"], 2 * math.pi * F0)
    largest, norm = section.index_squared(0.0, F0)
    assert largest == pytest.approx(EPS * mu.real, rel=1e-14)
    assert norm == pytest.approx(EPS * abs(mu), rel=1e-14)


# --- a constant section is untouched ---------------------------------------------


def test_a_constant_section_reads_its_stored_objects(mesh):
    model = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    section = port_section(model, model.ports[0])
    space = PortModeSpace(section, 2)
    assert section.mu_laws == ()
    assert section.mu_law_index is None
    assert not any(item.input[0] == "mu_law" for item in space.form_items)
    assert len(space.pencil.extra) == 0
    nu_tt, nu_nn = section.nu_at(F0)
    assert nu_tt is section.nu_tt
    assert nu_nn is section.nu_nn
    w = 2 * math.pi * F0
    assert space.nu_tt_at(w) is space._coef["nu_tt"]
    assert space.power_forms_at(w) is space.power_forms
    assert space.coupling_forms_at(w) is space.coupling_forms
    assert space.gauge_forms_at(w) is space.gauge_forms
    assert space.mu_thetas(w).shape == (0,)
    assert section.index_squared(0.1, F0) == section.index_squared(0.1)


# --- the codec -------------------------------------------------------------------


def _round_trip(section):
    context = _codec.Context(Path())
    enc = _codec.Encoder(context)
    doc = json.loads(json.dumps(enc.encode(section), allow_nan=False))
    return doc, _codec.Decoder(context, enc.arrays).decode(doc)


def test_a_law_section_round_trips_and_a_constant_one_omits_the_fields(mesh):
    law_model = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=LORENTZ))
    section = port_section(law_model, law_model.ports[0])
    doc, back = _round_trip(section)
    assert isinstance(back, PortSection)
    assert back.mu_laws == section.mu_laws
    np.testing.assert_array_equal(back.mu_law_index, section.mu_law_index)
    np.testing.assert_array_equal(back.nu_at(F0)[0], section.nu_at(F0)[0])
    constant = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    doc, back = _round_trip(port_section(constant, constant.ports[0]))
    assert "mu_laws" not in doc
    assert "mu_law_index" not in doc
    assert back.mu_laws == ()
    assert back.mu_law_index is None


# --- a bent, layered section: the metric of the slot ------------------------------


def test_the_bend_and_layer_metric_acts_on_a_law_core_as_on_a_constant_one(tmp_path):
    """The slot's coefficient carries the factors `_coefficients` gives ``nu``.

    A core without the metric is 1e-3 off in :math:`\\nu`
    (test_bend_laws); here the pencil entries agree to the bound above.
    """
    path = bc.slab_mesh(tmp_path / "slab.msh", "Ey")
    base = bc.slab_model(path)
    f = bc.SLAB_F
    # lossy and moderate at the slab's 193 THz: the resonance well above it
    law = gfem.PermeabilityLaw(
        mu_inf=1.0,
        terms=[
            gfem.Lorentz(delta_eps=0.3, resonance_frequency=3 * f, damping=0.05 * f)
        ],
    )
    mu = mu_at(law, 2 * math.pi * f)
    with_law = base.with_material("core", gfem.Material(eps_r=4.0, mu_r=law))
    constant = base.with_material(
        "core", gfem.MaterialField(eps_r=4.0, mu_r=complex(mu))
    )
    bend = bc.slab_bend_m(5e-6)
    sections = []
    for model in (with_law, constant):
        stretch = _pml.stretch(model, (f,))
        sections.append(port_section(model, model.ports[0], stretch, bend))
    spaces = [PortModeSpace(s, 2) for s in sections]
    assert sections[0].bend is not None
    assert sections[0].layer is not None
    k0 = 2 * math.pi * f / C0 * sections[0].scale
    got, want = spaces[0].pencil.at(k0), spaces[1].pencil.at(k0)
    # the metric factors multiply both sides identically: the same bound;
    # measured 2e-16 and 6e-17, and 9e-3 and 4e-3 with the slot's coefficient
    # left without the metric
    assert rel(got[0], want[0]) <= PENCIL_RTOL
    assert rel(got[1], want[1]) <= PENCIL_RTOL


def _stub_section(regions):
    from types import SimpleNamespace

    law = object()  # the lookup never reads the law itself
    return SimpleNamespace(
        port=SimpleNamespace(name="p1"),
        mu_laws=tuple((r, law) for r in regions),
    )


def test_a_law_piece_with_an_unknown_region_raises_not_piece_zero():
    from types import SimpleNamespace

    from gfem._engine.port_term import PortTerm

    term = SimpleNamespace(
        ports=[SimpleNamespace(name="p1")],
        _lead=0,
        modes=SimpleNamespace(section=_stub_section(["core"])),
    )

    def piece(name):
        return SimpleNamespace(name=name)  # the lookup reads the name only

    law_of = lambda name: PortTerm._law_of(term, piece(name))  # noqa: E731
    assert law_of("waveport p1") is None
    assert law_of("waveport p1 mu core") is term.modes.section.mu_laws[0][1]
    with pytest.raises(KeyError, match="'clad'"):
        law_of("waveport p1 mu clad")


def test_a_split_solve_refuses_a_law_section_in_its_own_words():
    from gfem._port_section import refuse_mu_laws

    refuse_mu_laws(_stub_section([]))
    with pytest.raises(NotImplementedError, match=r"'core'.*split by a symmetry"):
        refuse_mu_laws(_stub_section(["core"]))
