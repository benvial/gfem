r"""Gradients of an eigenmode with wave ports against exact values.

Case A (a short, :math:`\varepsilon_r = 4` for 10 mm, 5 mm of air up to a
WR-90 TE10 port) has an exact complex root, a transmission-line equation
along the guide, so the derivative of the root by the layer's permittivity
is exact too (a fourth-order difference of exact roots, step
:math:`10^{-6}`). The layer does not touch the port face: the port term is
held, and the gradient carries it through :math:`T'(k)` alone. Q is
:math:`\mathrm{Re}\,\omega / 2\,\mathrm{Im}\,\omega`.

B3 (two TE10 ports on separate surfaces, three windows) checks the coupling
Q's gradient where both ports carry power, against central differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches, unit_directions
from gradient_cases import WAVE_A, WAVE_A_ROOT, wave_guide, wave_resonator
from wave_port_cases import A_MM, CASE_B3, ROOT_B3

import gfem

#: d f / d eps_r of the layer (GHz) and d Q / d eps_r, exact.
DF_DEPS = -1.4557073690 - 0.3555345908j
DQ_DEPS = 1.15208486
GHZ = 2 * np.pi * 1e9


def _nearest(omega, root) -> int:
    return int(np.argmin(np.abs(np.asarray(omega) / GHZ - root)))


def test_case_a_frequency_and_q_gradients_match_the_exact_derivative(tmp_path):
    mesh = wave_guide(tmp_path, WAVE_A)
    problem = gfem.Eigenmode(target=11.67e9, n_modes=3)
    options = gfem.SolverOptions(order=3, linear_solver="direct")
    ports = [gfem.WavePort("p1", "port")]

    def omega(eps):
        design = {"dielectric": gfem.MaterialField(eps_r=eps)}
        result = gfem.solve(
            wave_resonator(mesh, WAVE_A, design, ports), problem, options=options
        )
        return result.omega

    eps = jnp.asarray(4.0)
    j = _nearest(omega(eps), WAVE_A_ROOT)
    d_re = jax.grad(lambda e: jnp.real(omega(e)[j]))(eps)
    d_im = jax.grad(lambda e: jnp.imag(omega(e)[j]))(eps)
    df = complex(d_re + 1j * d_im) / GHZ
    d_q = float(
        jax.grad(lambda e: jnp.real(omega(e)[j]) / (2 * jnp.imag(omega(e)[j])))(eps)
    )
    # measured at order 3 on this mesh: 1.1e-5 and 4.7e-5
    assert abs(df - DF_DEPS) <= 1e-4 * abs(DF_DEPS)
    assert abs(d_q - DQ_DEPS) <= 1e-4 * abs(DQ_DEPS)


def test_two_ports_coupling_q_gradients_match_central_differences(tmp_path):
    mesh = wave_guide(tmp_path, CASE_B3, left_port=True)
    problem = gfem.Eigenmode(target=9.97e9, n_modes=3)
    options = gfem.SolverOptions(order=2, linear_solver="direct", eigen_tolerance=1e-12)
    ports = [gfem.WavePort("left", "portl"), gfem.WavePort("right", "port")]

    def solve(eps):
        design = {"air_1": gfem.MaterialField(eps_r=eps)}
        return gfem.solve(
            wave_resonator(mesh, CASE_B3, design, ports), problem, options=options
        )

    eps = jnp.asarray(np.linspace(1.0, 1.2, len(mesh.elements("air_1"))))
    j = _nearest(solve(eps).omega, ROOT_B3)

    def objective(eps):
        q_port = solve(eps).q_port
        return 30.0 / q_port["left"][j] + 300.0 / q_port["right"][j]

    rng = np.random.default_rng(5)
    directions = unit_directions(rng, eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


# --- a design on the region that touches the port face --------------------------
#
# The port's mode moves with such a design, so the gradient needs the mode's
# own derivative at the complex root. The reference is the central difference
# of the same finite element solve, at the step h = FACE_STEP, of a scalar
# f(p): the eigenfrequency in GHz (Re f, Im f, |f| ~ 11.7) or the bulk
# participation (dimensionless). The difference carries
#
#   error <= h^2 |f'''| / 6 + delta |f| / h,
#
# the truncation plus the round-off of two evaluations, each good to
# delta |f| (absolute). The adjoint is the exact derivative of the discrete
# problem, so its own error (a few delta |f'|, below 1e-10 here) is far under
# the difference's and is not budgeted separately. Each gate below is this
# bound for the case's own measured |f'''| (the h^2 fall of the difference
# between h = 4e-4 and 4e-3, rounded up), as an absolute budget, never a
# fraction of the slope: Re f of a permittivity has the smallest slope
# (0.016 GHz), where the 3e-8 GHz budget is 2e-6 of it, so the former
# relative gate of 1e-6 sat below what the derivation supports there.
#
# Frequency: delta = 1e-12, the eigenvalue solve's backward error
# (`eigen_tolerance`), a bound; the measured scatter is far lower (the
# difference at h = 1e-5 is off by 6e-10 GHz for Re f). The step minimises
# the sum, h* = (3 delta |f| / |f'''|)^(1/3), at 3e-4 to 7e-4 over the
# cases (|f'''| from 1.3 down to 0.1 GHz); one step, 4e-4, serves all. The
# round-off term is then 1e-12 * 11.7 / 4e-4 = 2.9e-8 GHz for every part.
#
# Participation: a ratio of quadratic forms of the eigenvector, so its
# round-off is first order in the eigenvector's error, not the eigenvalue's.
# A residual at the tolerance 1e-12 leaves an eigenvector error of
# tolerance / g, with g = 0.11 the smallest relative distance of another root
# (11.52 + 0.043 i and 11.44 + 0.043 i GHz beside 11.65 + 1.31 i), that is
# 9e-12, and P ~ 0.7 moves by 2 * 9e-12 * P = 1.3e-11 per evaluation: the
# round-off term is 1.3e-11 / h = 3.2e-8.
#
# A gradient without the port mode's derivative misses by 2 to 6 orders of
# magnitude (relative error 1.4 for a permittivity, 1.4e-4 without the
# mode-shape term).
FACE_STEP = 4e-4
FACE_P = 0.3
FREQUENCY_DELTA = 1e-12
FREQUENCY_SIZE = 11.7  # |f| in GHz
EIGENVECTOR_ERROR = 9e-12  # eigen_tolerance / g, g = 0.11
PARTICIPATION = 0.7
PROBLEM = gfem.Eigenmode(target=11.67e9, n_modes=1)
OPTIONS = gfem.SolverOptions(
    order=2, linear_solver="direct", eigen_tolerance=1e-12, threads=1
)
PORTS = [gfem.WavePort("p1", "port")]


def _frequency_budget(third: float) -> float:
    """The central difference's error bound (GHz) for a measured third derivative."""
    return FACE_STEP**2 * third / 6 + FREQUENCY_DELTA * FREQUENCY_SIZE / FACE_STEP


def _participation_budget(third: float) -> float:
    """The same bound for the participation, from the eigenvector's accuracy."""
    round_off = 2 * EIGENVECTOR_ERROR * PARTICIPATION / FACE_STEP
    return FACE_STEP**2 * third / 6 + round_off


@pytest.fixture(scope="module")
def face(tmp_path_factory):
    """The WR-90 line, and ``0.5 + x / a`` per element of the face region."""
    mesh = wave_guide(tmp_path_factory.mktemp("face"), WAVE_A)
    nodes = np.asarray(mesh.imported_nodes)
    cx = nodes[np.asarray(mesh.tetrahedra)].mean(axis=1)[mesh.elements("air"), 0]
    return mesh, 0.5 + cx / (A_MM * 1e-3)


def _solve(mesh, design):
    model = wave_resonator(mesh, WAVE_A, design, PORTS)
    return gfem.solve(model, PROBLEM, options=OPTIONS)


def _central(f, p0):
    return (
        float(f(jnp.asarray(p0 + FACE_STEP))) - float(f(jnp.asarray(p0 - FACE_STEP)))
    ) / (2 * FACE_STEP)


def _check(f, p0, budget, label):
    """Adjoint of the scalar ``f`` against the central difference, in ``budget``."""
    got = float(jax.grad(f)(jnp.asarray(p0)))
    fd = _central(f, p0)
    assert abs(got - fd) <= budget, (label, got, fd, abs(got - fd), budget)


def _check_frequency(function, p0, thirds):
    """Adjoint of Re and Im of the frequency (GHz), by their third derivatives."""
    j = _nearest(function(jnp.asarray(p0)), WAVE_A_ROOT)
    for part, third in zip((jnp.real, jnp.imag), thirds, strict=True):

        def f(p, part=part):
            return part(function(p)[j]) / GHZ

        _check(f, p0, _frequency_budget(third), part.__name__)


def test_face_permittivity_field_gradient_matches_central_differences(face):
    mesh, w = face

    def omega(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + p * w)}
        return _solve(mesh, design).omega

    # |f'''| measured: 0.042 (Re f), 0.58 (Im f)
    _check_frequency(omega, FACE_P, (0.05, 0.7))


def test_face_permeability_field_gradient_matches_central_differences(face):
    mesh, w = face

    def omega(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + FACE_P * w, mu_r=1.0 + p * w)}
        return _solve(mesh, design).omega

    # |f'''| measured: 0.28 (Re f), 0.39 (Im f)
    _check_frequency(omega, FACE_P, (0.3, 0.45))


def test_face_permittivity_law_parameter_gradient_matches_central_differences(face):
    mesh, _ = face

    def omega(p):
        law = gfem.PermittivityLaw(
            eps_inf=p, terms=[gfem.Debye(delta_eps=0.3, relaxation_frequency=15e9)]
        )
        return _solve(mesh, {"air": gfem.Material(eps_r=law)}).omega

    # |f'''| measured: 0.22 (Re f), 0.63 (Im f)
    _check_frequency(omega, 1.0, (0.3, 0.8))


def test_face_permeability_law_parameter_gradient_matches_central_differences(face):
    mesh, _ = face

    def omega(p):
        law = gfem.PermeabilityLaw(
            mu_inf=p, terms=[gfem.Debye(delta_eps=0.3, relaxation_frequency=15e9)]
        )
        return _solve(mesh, {"air": gfem.Material(mu_r=law)}).omega

    # |f'''| measured: 0.11 (Re f), 0.29 (Im f)
    _check_frequency(omega, 1.0, (0.15, 0.4))


def test_face_loss_tangent_field_gradient_matches_central_differences(face):
    mesh, w = face

    def omega(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + FACE_P * w, tan_delta=p * w)}
        return _solve(mesh, design).omega

    # |f'''| measured: 1.32 (Re f), 0.13 (Im f)
    _check_frequency(omega, 0.02, (1.5, 0.2))


def test_face_bulk_participation_gradient_matches_central_differences(face):
    mesh, w = face

    def share(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + p * w)}
        # n_modes = 1: the one mode is the root
        return _solve(mesh, design).bulk_participation["dielectric"][0]

    # |P'''| measured: 0.023
    _check(share, FACE_P, _participation_budget(0.03), "participation")


def test_face_frequency_and_participation_in_one_gradient_match_differences(face):
    # Re f and the participation together: both read the same eigenvalue, so
    # the port pass folds the pairs at one wavenumber into one pairing
    mesh, w = face

    def both(p):
        result = _solve(mesh, {"air": gfem.MaterialField(eps_r=1.0 + p * w)})
        share = result.bulk_participation["dielectric"][0]
        return jnp.real(result.omega[0]) / GHZ + share

    budget = _frequency_budget(0.05) + _participation_budget(0.03)
    _check(both, FACE_P, budget, "Re f + participation")
