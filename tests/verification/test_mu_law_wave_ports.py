r"""Driven wave ports on a face holding a permeability law.

Twin of `test_dispersive_wave_ports.py` with the law in :math:`\mu_r` and a
constant :math:`\varepsilon_r`. A 10 mm WR-28 guide filled with the law, between
two wave ports, over 14-18 GHz. In a uniform guide TE10 has the closed form
:math:`\gamma = \sqrt{(\pi/a)^2 - \varepsilon\mu(f)k_0^2}` at every frequency,
the guide does not reflect and :math:`S_{21} = e^{-\gamma L}`. The own-mode
reflection is the discriminant of the split Robin term and modal correction:
with either at :math:`\mu_\infty` it would be about
:math:`|1 - \mu_\infty/\mu|/2 \ge 0.1`.

Two fills in vacuum permittivity: a lossless Lorentz law (:math:`\mu_\infty =
2`, :math:`\mu` 3.9 to 4.3 over the band), and a weakly lossy one
(:math:`\mu_\infty = 1.5`, :math:`\mu` 2.8 to 3.1, damping 20 MHz).

The slab is a WR-28 cross-section loaded with a 3 mm core holding the law
and a cladding without: its own driven S against the same model with the law frozen
to :math:`\mu(f)` at each checked frequency.
"""

import math
import warnings

import anisotropy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import structured_meshes as sm
import wave_port_cases as wp
from finite_differences import derivative

import gfem
from gfem._engine.dispersion import mu_at

C0 = scipy.constants.c
LENGTH = 10.0  # mm
A = anisotropy.WR28[0] * 1e-3  # m
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
GRID = np.linspace(14e9, 18e9, 9)
#: The guide's constant permittivity. With 1 the index squared :math:`\mu` is
#: 2.8-4.3, the permittivity twin's 3-4.3, so the 3D mesh (10 cells of order 3
#: along z) resolves the wave as that twin's does and its phase bound carries over.
EPS = 1.0
SLAB_EPS = 8.0

LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30e9, damping=0.0)],
)
LOWLOSS = gfem.PermeabilityLaw(
    mu_inf=1.5,
    terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=30e9, damping=2e7)],
)
LAWS = {"lossless": LOSSLESS, "lowloss": LOWLOSS}
#: The grid frequencies where the slab meets its frozen models.
CHECKED = (0, 4, 8)


def _mu(law, f):
    return complex(mu_at(law, 2 * math.pi * f))


def _te10(law, f):
    """TE10's propagation constant in the filled guide, 1/m, forward wave.

    :math:`\\mathrm{Re}\\,\\gamma > 0`, or :math:`\\mathrm{Im}\\,\\gamma > 0`
    for a lossless law (the sign of the zero real part is not defined).
    """
    k0 = 2 * math.pi * f / C0
    gamma = np.sqrt(complex((math.pi / A) ** 2 - EPS * _mu(law, f) * k0**2))
    if gamma.real < 0 or (gamma.real == 0 and gamma.imag < 0):
        gamma = -gamma
    return gamma


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(
        tmp_path_factory.mktemp("wr28"), length=LENGTH, cells=(8, 4, 10)
    )


def _guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


@pytest.fixture(scope="module", params=sorted(LAWS))
def driven(request, mesh):
    law = LAWS[request.param]
    model = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=law))
    return law, gfem.solve(model, gfem.Driven(GRID), options=OPTIONS)


def test_te10_has_the_closed_form_propagation_constant_at_every_frequency(driven):
    law, result = driven
    gamma = np.asarray(result.port_modes["p1"].gamma)
    expected = np.array([_te10(law, f) for f in GRID])
    # measured (lossless, lowloss): 2.4e-9, 5.7e-9 (the permittivity twin's
    # 4-9e-9)
    np.testing.assert_allclose(gamma, expected, rtol=2e-8)


def test_the_filled_guide_transmits_its_mode_without_reflection(driven):
    law, result = driven
    s = np.asarray(result.s.values)
    expected = np.exp(-np.array([_te10(law, f) for f in GRID]) * LENGTH * 1e-3)
    # measured (lossless, lowloss): |S11| 5.0e-8, 4.7e-8 and |S22| equal (the
    # permittivity twin's lossy 2-4e-4); S21's phase against gamma L 5.0e-6,
    # 1.6e-6 rad and its magnitude 1.2e-8, 2.5e-9. With the Robin term or the
    # correction at mu_inf the reflection would be >= 0.1
    assert np.abs(s[:, 0, 0]).max() < 1e-3
    assert np.abs(s[:, 1, 1]).max() < 1e-3
    assert np.abs(np.angle(s[:, 1, 0] / expected)).max() < 1.5e-5
    assert np.abs(np.abs(s[:, 1, 0]) - np.abs(expected)).max() < 1e-6


# --- the slab: a core with the law, a cladding without ---------------------------

#: The slab's TE10-like mode has its cutoff at 14.3 GHz (with the law): start above it.
SLAB_GRID = np.linspace(15e9, 19e9, 9)
WIDTH, HEIGHT = anisotropy.WR28[:2]  # mm
SLAB_LENGTH, CORE = 4.0, 3.0  # mm


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    edges = (
        np.linspace(0.0, WIDTH, 13),
        np.linspace(0.0, HEIGHT, 3),
        np.linspace(0.0, SLAB_LENGTH, 5),
    )
    tol = 1e-9

    def volume(c):
        return "core" if abs(c[0] - WIDTH / 2) < CORE / 2 else "clad"

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - SLAB_LENGTH) < tol:
            return "port2"
        return "walls"

    mesh = sm.structured(edges, volume, surface)
    path = sm.write_msh22(tmp_path_factory.mktemp("slab") / "slab.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _slab(mesh, core):
    return gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _frozen(law, f):
    mu = _mu(law, f)
    if law is LOSSLESS:
        return gfem.Material(eps_r=SLAB_EPS, mu_r=mu.real)
    return gfem.MaterialField(eps_r=SLAB_EPS, mu_r=mu)


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_slab_s_equals_the_frozen_model_s_at_each_frequency(slab, name):
    law = LAWS[name]
    swept = np.asarray(
        gfem.solve(
            _slab(slab, gfem.Material(eps_r=SLAB_EPS, mu_r=law)),
            gfem.Driven(SLAB_GRID),
            options=OPTIONS,
        ).s.values
    )
    worst = 0.0
    for i in CHECKED:
        ref = gfem.solve(
            _slab(slab, _frozen(law, SLAB_GRID[i])),
            gfem.Driven([SLAB_GRID[i]]),
            options=OPTIONS,
        )
        worst = max(worst, float(np.abs(swept[i] - np.asarray(ref.s.values)[0]).max()))
    # bound: the normalized field agrees to 1e-9 and gamma to 1e-10 relative,
    # |gamma| L about 3 gives 3e-10 of phase, the direct solve adds 1e-11, so
    # about 7x margin on 1e-8; measured (lossless, lowloss): 1.1e-14, 6.2e-15
    assert worst < 1e-8, worst


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_law_matters_s_differs_from_the_model_at_mu_inf(slab, name):
    law = LAWS[name]
    swept = np.asarray(
        gfem.solve(
            _slab(slab, gfem.Material(eps_r=SLAB_EPS, mu_r=law)),
            gfem.Driven(SLAB_GRID),
            options=OPTIONS,
        ).s.values
    )
    constant = np.asarray(
        gfem.solve(
            _slab(slab, gfem.Material(eps_r=SLAB_EPS, mu_r=float(law.mu_inf))),
            gfem.Driven(SLAB_GRID),
            options=OPTIONS,
        ).s.values
    )
    # guard against a vacuous comparison: the law moves S by far more than the
    # 1e-8 the frozen check allows; measured (lossless, lowloss): 1.87, 1.87
    assert np.abs(swept - constant).max() > 1e-3


# --- the adaptive sweep ------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_adaptive_sweep_matches_the_direct_sweep(mesh, name):
    model = _guide(mesh, gfem.Material(eps_r=EPS, mu_r=LAWS[name]))
    direct = np.asarray(gfem.solve(model, gfem.Driven(GRID), options=OPTIONS).s.values)
    adaptive = np.asarray(
        gfem.solve(model, gfem.Driven(GRID, sweep="adaptive"), options=OPTIONS).s.values
    )
    # the greedy's target is adaptive_tolerance (1e-3) relative to the largest
    # entry; measured (lossless, lowloss): 3.3e-14, 5.9e-14 (the basis spans
    # this narrow band, as in the 3D volume-law twin's 5e-14)
    assert np.abs(adaptive - direct).max() < 1e-3 * np.abs(direct).max()


# --- eigenmode wave ports on a face holding the law ------------------------------
#
# A resonator between two wave ports, the law in the two end layers (so both
# faces hold it) and a high-permittivity window between. The eigen operator
# reads the law at the complex eigenfrequency omega*: the Robin term's
# gamma_0(omega) theta_g(omega) pieces and the modal correction's law blocks.
# At the root omega* the problem is that of the same model with
# MaterialField(mu_r=mu(omega*)) held constant, so its root is omega* again.
#
# The law is damped enough (damping 5 GHz against 2 Im omega* of the Q 5
# mode, 2.2 GHz) that mu(omega*) has Im <= 0: a constant material that
# MaterialField accepts as passive. A weaker damping makes the frozen number
# a gain at the decaying root, and no public constant material holds it.

E_EPS = 1.5
E_LAW = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=30e9, damping=5e9)],
)
E_OPTIONS = gfem.SolverOptions(
    order=2,
    linear_solver="direct",
    port_mode_tolerance=1e-10,
    eigen_tolerance=1e-12,
)
E_TARGET = 10e9


def _stack(material):
    return (("a", material, 5.0), ("win", 10.0, 3.0), ("b", material, 5.0))


def _eigen_model(mesh, material):
    materials = {"a": material, "b": material, "win": gfem.Material(eps_r=10.0)}
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("walls")],
        ports=list(wp.TWO_PORTS),
    )


@pytest.fixture(scope="module")
def eigen_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("eigen") / "stack.msh"
    material = gfem.Material(eps_r=E_EPS, mu_r=E_LAW)
    return wp.ported_guide(path, _stack(material), left_port=True, nx=8)


@pytest.fixture(scope="module")
def eigen_roots(eigen_mesh):
    model = _eigen_model(eigen_mesh, gfem.Material(eps_r=E_EPS, mu_r=E_LAW))
    problem = gfem.Eigenmode(target=E_TARGET, n_modes=3)
    with warnings.catch_warnings():
        # two of the three roots are modes trapped between the ports: the
        # unrequested-mode warning is about their Q, not the root
        warnings.simplefilter("ignore", gfem.errors.UnrequestedPortModeWarning)
        result = gfem.solve(model, problem, options=E_OPTIONS)
    return np.asarray(result.omega)


@pytest.mark.parametrize("j", [0, 2])
def test_the_eigen_root_is_the_frozen_models_root_at_its_own_mu(
    eigen_mesh, eigen_roots, j
):
    omega = complex(eigen_roots[j])
    mu = complex(mu_at(E_LAW, omega))
    # the law moves the root: mu(omega*) is far from mu_inf, so a model with
    # the law at mu_inf (or at a real frequency's value) has another root
    assert abs(mu - E_LAW.mu_inf) > 0.1 * E_LAW.mu_inf
    model = _eigen_model(eigen_mesh, gfem.MaterialField(eps_r=E_EPS, mu_r=mu))
    problem = gfem.Eigenmode(target=E_TARGET, n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.errors.UnrequestedPortModeWarning)
        frozen = np.asarray(gfem.solve(model, problem, options=E_OPTIONS).omega)
    found = frozen[int(np.argmin(np.abs(frozen - omega)))]
    error = abs(found - omega) / abs(omega)
    # measured 8.5e-16 (mode 2, Q 4.7), 5.2e-16 (mode 0, Q 120); the two
    # problems agree at omega* up to the eigen tolerance 1e-12 and the port
    # mode tolerance 1e-10 acting on the same reduced model, so 1e-8 leaves
    # four orders over round-off
    assert error <= 1e-8, error


def _eigen_objective(mesh, what):
    """Re omega of a resonator whose law has the traced number ``what``."""

    def objective(x):
        term = gfem.Lorentz(
            delta_eps=x if what == "delta_eps" else 0.5,
            resonance_frequency=30e9,
            damping=5e9,
        )
        law = gfem.PermeabilityLaw(
            mu_inf=x if what == "mu_inf" else E_LAW.mu_inf, terms=[term]
        )
        model = _eigen_model(mesh, gfem.Material(eps_r=E_EPS, mu_r=law))
        result = gfem.solve(
            model, gfem.Eigenmode(target=E_TARGET, n_modes=1), options=E_OPTIONS
        )
        return jnp.real(result.omega[0])

    return objective


@pytest.mark.parametrize("what", ["mu_inf", "delta_eps"])
def test_an_eigen_gradient_by_the_law_at_a_mu_law_port_face_matches_finite_differences(
    eigen_mesh, what
):
    # the eigenfrequency differentiates by the law of the regions at both
    # port faces (the port pass at the complex eigenvalue). A fourth-order
    # central difference at h: round-off 1.5 delta |f| / (h |f'|), delta 1.6e-13
    # (one direct factorization per sample, eigenpair to 1e-12) and |f| / |f'|
    # = 10 (mu_inf), 9 (delta_eps), is 4.8e-10 at h = 5e-3 (the bound; below
    # the truncation there). The error shrinks as h^4 down from 1e-1: 7.7e-7,
    # 2.0e-8, 1.2e-9, 7.8e-11 and 3.5e-12 for mu_inf at h = 5e-2, 2e-2, 1e-2,
    # 5e-3 and 2e-3; 2.1e-6, 5.5e-8, 3.4e-9, 2.1e-10 and 8.3e-12 for delta_eps.
    # h = 5e-3 measures 7.8e-11 and 2.1e-10, so 1e-8 leaves 50 times over
    # both with the platforms' round-off
    x0 = E_LAW.mu_inf if what == "mu_inf" else 0.5
    objective = _eigen_objective(eigen_mesh, what)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.errors.UnrequestedPortModeWarning)
        grad = float(jax.grad(objective)(x0))
        fd = float(derivative(objective, x0, 1.0, 5e-3))
    assert grad != 0.0
    np.testing.assert_allclose(grad, fd, rtol=1e-8)


def test_an_eigen_q_port_with_a_mu_law_port_face_differentiates_off_the_face(
    eigen_mesh,
):
    # the wave port's coupling Q is a mode-field output: the mode energy's
    # magnetic term of the law regions at both faces is carried, so 1 / Q
    # (2e7 on this mode, trapped between the ports) differentiates by the
    # window's permittivity between them. A fourth-order difference at h =
    # 1e-2 of eps 10: round-off 1.5 delta |f| / (h |f'|), delta 1.6e-13 (one
    # direct factorization per sample, eigenpair to 1e-12) and |f| / |f'| =
    # 26, is 6.4e-10, the error measured there; 3.0e-9 at 5e-3 and 1.0e-9 at
    # 2e-2 put the truncation below 1e-9
    def objective(eps):
        material = gfem.Material(eps_r=E_EPS, mu_r=E_LAW)
        materials = {"a": material, "b": material, "win": gfem.MaterialField(eps_r=eps)}
        model = gfem.Model(
            eigen_mesh,
            materials=materials,
            boundaries=[gfem.PEC("walls")],
            ports=list(wp.TWO_PORTS),
        )
        result = gfem.solve(
            model, gfem.Eigenmode(target=E_TARGET, n_modes=1), options=E_OPTIONS
        )
        return jnp.real(1.0 / result.q_port["right"][0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.errors.UnrequestedPortModeWarning)
        grad = float(jax.grad(objective)(10.0))
        fd = float(derivative(objective, 10.0, 1.0, 1e-2))
    assert grad != 0.0
    np.testing.assert_allclose(grad, fd, rtol=1e-6)
