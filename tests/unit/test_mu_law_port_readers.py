r"""The readers of a port section read a permeability law at each row's frequency.

A law section holds :math:`1/\mu_\infty` and one piece per law; a reader is
piece 0 plus :math:`\theta_g(\omega)` times the law's piece (the conjugate for
the power). The reference of every check is the frozen constant section at the
same frequency: a lossless law gives ``Material(mu_r=mu(f0).real)``, a lossy one
``MaterialField(mu_r=mu(f0))`` (complex), with the same ``eps_r``.

Tolerances. A form entry of the law section is :math:`\nu_\infty K + \theta K`
against :math:`\nu K` for the frozen one: a few-term sum whose round-off is
about :math:`3\varepsilon(2|\mu|/\mu_\infty + 1) \approx 1.4\times10^{-14}` for
:math:`|\mu|/\mu_\infty \le 10`, and the bound ``READER_RTOL = 1e-13`` leaves
7x. Contractions of the forms with a random vector add the cancellation of a
sum of random terms, a factor of about :math:`\sqrt{n}`, which the measured
values (recorded beside each bound) cover.
"""

import dataclasses
import math
from pathlib import Path

import anisotropy
import numpy as np
import pytest
import scipy.constants

import gfem
from gfem._engine import junction
from gfem._engine.dispersion import mu_at, nu_shift
from gfem._engine.mode_derivative import gmres_on, mode_derivative
from gfem._engine.port_mode import FullReduction, PortModeSpace, SectionReduction
from gfem._engine.port_mode_normalization import normalize_rows, normalize_vjp
from gfem._engine.taylor import Taylor
from gfem._linalg.superlu import ShiftInvert
from gfem._port_section import port_section
from gfem._sweep.port_mode import _wavenumbers
from gfem._sweep.port_paths import (
    current_functionals,
    current_pieces,
    path_current,
    planar,
)

C0 = scipy.constants.c
F0 = 16e9
EPS = 3.0
READER_RTOL = 1e-13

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
A, B = (x * 1e-3 for x in anisotropy.WR28[:2])
# a path across the guide, in the global frame of the port at z = 0 (m)
PATH = ((A / 4, B / 2, 0.0), (3 * A / 4, B / 2, 0.0))
FREQUENCIES = (14e9, 16e9, 18e9)


def frozen(law, f):
    """The constant material of the law's permeability at ``f``."""
    mu = mu_at(law, 2 * math.pi * f)
    if law is LOSSLESS:
        return gfem.Material(eps_r=EPS, mu_r=mu.real)
    return gfem.MaterialField(eps_r=EPS, mu_r=complex(mu))


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


def guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


class Pair:
    """A law section's space and the frozen ones, one per frequency."""

    def __init__(self, mesh, law, order=3):
        self.law, self.mesh = law, mesh
        self.model = guide(mesh, gfem.Material(eps_r=EPS, mu_r=law))
        self.space = PortModeSpace(port_section(self.model, self.model.ports[0]), order)
        self.order = order
        self._frozen = {}

    def reference(self, f):
        if f not in self._frozen:
            model = guide(self.mesh, frozen(self.law, f))
            self._frozen[f] = PortModeSpace(
                port_section(model, model.ports[0]), self.order
            )
        return self._frozen[f]


@pytest.fixture(scope="module", params=sorted(LAWS))
def pair(request, mesh):
    return Pair(mesh, LAWS[request.param])


def rel(a, b):
    """Max-entry relative difference of two arrays or sparse matrices."""
    if hasattr(a, "toarray"):
        a, b = a.toarray(), b.toarray()
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def crel(a, b):
    return abs(complex(a) - complex(b)) / abs(complex(b))


def _vector(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def _reductions(space, ref):
    """``(law, frozen)`` pairs of a reduction on a fixed random reduced basis."""
    n = len(space.free)
    v = np.random.default_rng(3).standard_normal((n, 3))
    return {
        "section": (SectionReduction(space, v), SectionReduction(ref, v)),
        "full": (FullReduction(space), FullReduction(ref)),
    }


@pytest.mark.parametrize("kind", ["section", "full"])
def test_r1_a_reduction_combines_its_pieces_as_the_frozen_forms(pair, kind):
    omega = 2 * math.pi * F0
    ref = pair.reference(F0)
    law_red, ref_red = _reductions(pair.space, ref)[kind]
    gamma = 0.3 + 0.7j
    z = _vector(law_red.w.shape[1], 11)
    got, want = law_red.forms(omega), ref_red.forms(omega)
    # measured 1.1e-15 at worst over the three laws (forms, power and gauge),
    # against the bound 1e-13; the mu_inf piece alone is 7e-4 to 1 off
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) <= READER_RTOL
    stored = law_red._g, law_red._t, law_red._ln, law_red._lt
    assert max(rel(a, b) for a, b in zip(stored, want, strict=True)) > 1e-4
    assert crel(law_red.power(z, gamma, omega), ref_red.power(z, gamma, omega)) <= (
        READER_RTOL
    )
    assert crel(law_red.gauge(z, gamma, omega), ref_red.gauge(z, gamma, omega)) <= (
        READER_RTOL
    )
    # a complex omega (a continuation) conjugates 1/omega and theta alike
    w = omega * (1 + 0.01j)
    assert np.isfinite(law_red.power(z, gamma, w))


def test_r1_the_current_pieces_combine_to_the_frozen_current(pair):
    n = pair.space.space.ndof
    basis = np.stack([_vector(n, 5), _vector(n, 6)], axis=1)
    coords = np.array([[1.0, 0.3 - 0.2j], [0.4j, 1.0], [0.7, 0.1]])
    frequency = np.array(FREQUENCIES)
    gamma = np.array([800.0 + 10j, 900.0, 1000.0 - 5j])
    plane = planar(pair.space)
    got = path_current(
        plane,
        basis,
        coords,
        gamma=gamma,
        frequency=frequency,
        path=np.asarray(PATH),
        name="p1",
    )
    want = np.array(
        [
            path_current(
                planar(pair.reference(f)),
                basis,
                coords[i : i + 1],
                gamma=gamma[i : i + 1],
                frequency=frequency[i : i + 1],
                path=np.asarray(PATH),
                name="p1",
            )[0]
            for i, f in enumerate(FREQUENCIES)
        ]
    )
    # measured 7.6e-16 at worst over the three laws, against the bound 1e-13
    assert np.abs(got - want).max() <= READER_RTOL * np.abs(want).max()
    ln, lt = current_pieces(plane, basis, np.asarray(PATH), "p1")
    assert ln.shape == lt.shape == (2, 2)


def _pairings(pair, bend):
    spec = junction._Spec(
        "p1",
        np.array([F0]),
        (junction._Mode(bend, pair.order),) * 2,
        None,
        (),
        (),
    )
    mode = spec.modes[0]
    radius = 0.05
    got = junction._pairing(pair.model, spec, mode, radius)
    ref_model = guide(pair.mesh, frozen(pair.law, F0))
    want = junction._pairing(ref_model, spec, mode, radius)
    return got, want


@pytest.mark.parametrize("bent", [False, True], ids=["straight", "bent"])
def test_r1_the_junction_pairing_combines_its_pieces(pair, bent):
    # measured 6.3e-16 at worst (at, d_gamma, d_radius; straight and bent over
    # the three laws), against the bound 1e-13
    bend = gfem.Bend(0.05, outward="+x", at=(A / 2, 0.0, 0.0)) if bent else None
    got, want = _pairings(pair, bend)
    omega = 2 * math.pi * F0
    gamma = 700.0 + 20j
    assert rel(got.at(gamma, omega), want.at(gamma, omega)) <= READER_RTOL
    assert rel(got.d_gamma(omega), want.d_gamma(omega)) <= READER_RTOL
    if bent:
        got_r, want_r = got.d_radius(gamma, omega), want.d_radius(gamma, omega)
        assert got_r is not None
        assert rel(got_r, want_r) <= READER_RTOL
    else:
        assert got.d_radius(gamma, omega) is None


def test_r1_the_space_pairing_equals_the_frozen_one(pair):
    omega = 2 * math.pi * F0
    coeffs = _vector(pair.space.space.ndof, 7)
    got = pair.space.pairing(coeffs, 0.3 + 0.7j, omega)
    want = pair.reference(F0).pairing(coeffs, 0.3 + 0.7j, omega)
    # measured 3.6e-16 at worst
    assert crel(got, want) <= READER_RTOL


# --- the normalization's cotangent of the frequency ---------------------------------


@dataclasses.dataclass
class Rows:
    fields: FullReduction
    mass: object
    y: np.ndarray
    gamma: np.ndarray
    omega: np.ndarray
    volts: np.ndarray
    probes: tuple[np.ndarray, np.ndarray, np.ndarray]


@pytest.fixture(scope="module")
def rows(mesh):
    # a lossy law: theta and its slope are complex, so that both the power
    # (conjugate theta) and the gauge (theta) terms of the frequency cotangent
    # are non-trivial
    pair = Pair(mesh, LORENTZ)
    space = pair.space
    fields = FullReduction(space)
    n = len(space.free)
    rng = np.random.default_rng(21)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)  # noqa: E731
    y = cplx(3, n)
    gamma = 0.8 + 0.3j + 0.1 * cplx(3)
    omega = 2 * math.pi * np.array(FREQUENCIES)
    probes = (cplx(3, n), cplx(3), cplx(3))
    return Rows(fields, space.mass, y, gamma, omega, cplx(n), probes)


def _objective(norm, probes):
    a, b, c = probes
    return float(
        np.real(np.sum(a * norm.z))
        + np.real(np.sum(b * norm.voltage))
        + np.real(np.sum(c * norm.phase))
    )


def _value(r, *, dy=None, dgamma=None, domega=None, t=0.0):
    y = r.y if dy is None else r.y + t * dy
    gamma = r.gamma if dgamma is None else r.gamma + t * dgamma
    omega = r.omega if domega is None else r.omega + t * domega
    norm = normalize_rows(r.fields, r.mass, y, gamma, omega, volts=r.volts)
    return _objective(norm, r.probes)


def _central(r, step, **direction):
    return (_value(r, t=step, **direction) - _value(r, t=-step, **direction)) / (
        2 * step
    )


def _cotangents(r):
    base = normalize_rows(r.fields, r.mass, r.y, r.gamma, r.omega, volts=r.volts)
    a, b, c = r.probes
    cot = normalize_vjp(
        r.fields,
        r.mass,
        base,
        r.y,
        r.gamma,
        r.omega,
        z_bar=a,
        voltage_bar=b,
        phase_bar=c,
        volts=r.volts,
    )
    return base, cot


def test_r2_the_frequency_cotangent_matches_differences(rows):
    _, cot = _cotangents(rows)
    assert {p.form for p in cot.pairs} == {"power_g", "power_t", "gauge_n", "gauge_t"}
    assert all(p.omega is not None for p in cot.pairs)
    worst = 0.0
    for i in range(3):
        direction = np.zeros(3)
        direction[i] = rows.omega[i]
        # Richardson on the central difference in omega_i, step 1e-5 omega_i:
        # truncation O(h^4) ~ 1e-20 relative; round-off eps |L| / h = 1e-11 of
        # |L| / omega, and |L| exceeds the derivative's scale by the random
        # probes' n^(1/2): the error scales as 1/h (1.6e-8 at h = 1e-6)
        h = 1e-5

        def d(step, direction=direction):
            return _central(rows, step, domega=direction)

        fd = (4 * d(h) - d(2 * h)) / 3 / rows.omega[i]
        worst = max(worst, abs(cot.omega[i] - fd) / abs(fd))
    # measured 1.7e-9 at worst (the gauge row, round-off dominated; 1.4e-10 and
    # 3e-11 on the others), against 1e-8
    assert worst <= 1e-8


def test_r2_without_the_form_slopes_the_frequency_cotangent_is_wrong(rows):
    _, cot = _cotangents(rows)
    r = dataclasses.replace(rows, fields=FullReduction(rows.fields.space))
    r.fields.form_slopes = lambda _omega: None  # type: ignore[method-assign]
    _, without = _cotangents(r)
    # measured 0.25 to 0.51 off here (the lossy law's theta' is large against
    # the 1/omega term), against the 1e-3 floor
    err = np.abs(cot.omega - without.omega) / np.abs(cot.omega)
    assert err.max() > 1e-3


def test_r2_the_other_cotangents_match_differences(rows):
    _, cot = _cotangents(rows)
    rng = np.random.default_rng(11)
    dy = rng.standard_normal(rows.y.shape) + 1j * rng.standard_normal(rows.y.shape)
    dg = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    h = 1e-4

    def d(step):
        return _central(rows, step, dy=dy, dgamma=dg)

    # Richardson cancels the O(h^2) term (the precedent of the normalization
    # tests): left O(h^4) ~ 1e-10 and round-off ~1e-12 relative
    fd = (4 * d(h) - d(2 * h)) / 3
    got = float(np.real(np.sum(cot.y * dy) + np.sum(cot.gamma * dg)))
    # measured 9e-13 at h = 1e-4
    assert got == pytest.approx(fd, rel=1e-9)


# --- dispersion ---------------------------------------------------------------------


def _mu_series(law, k0, scale):
    r""":math:`\mu` along real :math:`k_0`, written out from the law."""
    f = Taylor.variable(k0) * (C0 / (2 * math.pi * scale))
    mu = Taylor.constant(law.mu_inf)
    for t in law.terms:
        f0, g = t.resonance_frequency, t.damping
        mu = mu + t.delta_eps * f0**2 / (f0**2 - f * f + 1j * g * f)
    return mu


@pytest.mark.parametrize("law", [LOSSLESS, LORENTZ], ids=["lossless", "lorentz"])
def test_r5_a_filled_guide_s_dispersion_is_its_closed_form(law):
    mesh = gfem.Mesh.from_gmsh(Path(__file__).parent / "data/waveguide.msh", "mm")
    model = gfem.Model(
        mesh,
        materials={"air": gfem.Material(eps_r=EPS, mu_r=law)},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    space = PortModeSpace(port_section(model, model.ports[0]), 2)
    scale = space.section.scale
    f = 15e9
    k0, _, shift = _wavenumbers(space.section, f)
    a, b = space.pencil.at(k0)
    factor = ShiftInvert.factor(a, b, shift)
    lam, vecs = factor.eigs(6)
    q = int(np.argmax(np.sqrt(-lam + 0j).real))
    pencil = space.pencil
    derivative = mode_derivative(
        pencil.a,
        pencil.b,
        pencil.taylor(k0),
        complex(lam[q]),
        vecs[:, q],
        solve=gmres_on(factor, 1e-10),
        k0=k0,
    )
    n_g, beta_2, beta_3 = derivative.dispersion(scale)
    # the discrete cutoff from the computed gamma, then beta along k0, with
    # the series eps mu(k0) in place of eps(k0): the mode's shape does not move
    # with k0. The precedent's bounds; measured 8.7e-16, 1.0e-15 and 2.2e-15 at
    # worst, for the group index and the second and third dispersion
    eps_mu = EPS * _mu_series(law, k0, scale)
    k = Taylor.variable(k0)
    cutoff = eps_mu.c[0] * k0**2 + complex(lam[q])
    beta = (eps_mu * k * k - cutoff).sqrt()
    rel_ = lambda x, y: abs(x - y) / abs(y)  # noqa: E731
    assert rel_(n_g, beta.c[1]) <= 1e-12
    assert rel_(beta_2, 2 * beta.c[2] * scale / C0**2) <= 1e-10
    assert rel_(beta_3, 6 * beta.c[3] * scale**2 / C0**3) <= 1e-9


# --- guards and bit identity ------------------------------------------------------


def test_r8_a_frequency_free_reader_refuses_a_law_section(pair):
    space = pair.space
    n = space.space.ndof
    for name in ("power_forms", "coupling_forms", "gauge_forms"):
        with pytest.raises(NotImplementedError, match="without a frequency"):
            getattr(space, name)
    with pytest.raises(NotImplementedError, match="without a frequency"):
        space.port_columns(np.ones((n, 2)))
    with pytest.raises(NotImplementedError, match="without a frequency"):
        space.magnetic_parts(_vector(n, 1), np.array([[1.0, 1.0]]))
    with pytest.raises(NotImplementedError, match="without a frequency"):
        current_functionals(planar(space), np.eye(n)[:, :2], np.asarray(PATH), "p1")


def test_r8_without_laws_the_readers_are_main_s_objects(mesh):
    model = guide(mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    space = PortModeSpace(port_section(model, model.ports[0]), 2)
    omega = 2 * math.pi * F0
    for red in (
        FullReduction(space),
        SectionReduction(space, np.eye(len(space.free))[:, :3]),
    ):
        stored = red._g, red._t, red._ln, red._lt
        assert all(a is b for a, b in zip(red.forms(omega), stored, strict=True))
        assert red.form_slopes(omega) is None
    assert space.mu_theta_slopes(omega).shape == (0,)
    (piece,) = space.magnetic_part_pieces(
        np.ones((1, space.space.ndof)), np.array([[1.0, 1.0]])
    )
    hn, ht = space.magnetic_parts(
        np.ones((1, space.space.ndof)), np.array([[1.0, 1.0]])
    )
    assert np.array_equal(piece[0], hn)
    assert np.array_equal(piece[1], ht)


def test_the_theta_slope_is_the_derivative_of_theta(pair):
    omega = 2 * math.pi * F0
    (slope,) = pair.space.mu_theta_slopes(omega)
    (law,) = (law for _, law in pair.space.section.mu_laws)

    # central difference in omega, Richardson-extrapolated: truncation
    # (h/omega)^4 |theta^(5)| / 30 with h = 1e-3 omega is below 1e-13, and the
    # round-off eps |theta| / h = 2e-13 omega |theta|
    def d(h):
        return (nu_shift(law, omega + h) - nu_shift(law, omega - h)) / (2 * h)

    h = 1e-3 * omega
    fd = (4 * d(h / 2) - d(h)) / 3
    assert abs(slope - fd) <= 1e-8 * abs(slope)
