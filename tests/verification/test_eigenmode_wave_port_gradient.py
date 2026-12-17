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
# of the same finite element solve, of f(p) (the eigenfrequency in GHz,
# |f| ~ 11.7):
#
#   error ~ h^2 |f'''| / 6 + delta |f| / h,
#
# truncation plus the round-off of two evaluations, each good to
# delta = 1e-12 relative (the eigenvalue solve's backward error,
# `eigen_tolerance=1e-12`). Minimising gives
# h* = (3 delta |f| / |f'''|)^(1/3). With |f'''| ~ 0.6 GHz (measured from the
# h^2 fall of the difference at h = 1e-3) this is 4e-4, where the predicted
# error is 1.6e-8 + 2.9e-8 GHz, about 5e-8 of |f'| = 0.86 GHz. The gate 1e-6
# is 20 times that on Im f (|f'| = 0.86 GHz). Re f has the smaller slope
# (0.016 to 0.09 GHz), so the same absolute error is a larger fraction of it:
# measured relative errors are 7e-8 (permittivity), 8e-8 (permeability) and
# 2e-7 (law) on Re f, 2e-8 on Im f and 3e-9 on the participation. A gradient
# without the port mode's derivative misses it by 2 to 6 orders of magnitude
# (relative error 1.4 for a permittivity, 1.4e-4 without the mode-shape term).
FACE_STEP = 4e-4
FACE_GATE = 1e-6
FACE_P = 0.3
PROBLEM = gfem.Eigenmode(target=11.67e9, n_modes=1)
OPTIONS = gfem.SolverOptions(
    order=2, linear_solver="direct", eigen_tolerance=1e-12, threads=1
)
PORTS = [gfem.WavePort("p1", "port")]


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


def _check_frequency(function, p0):
    """Adjoint of Re and Im of the frequency (GHz) against central differences."""
    j = _nearest(function(jnp.asarray(p0)), WAVE_A_ROOT)
    for part in (jnp.real, jnp.imag):

        def f(p, part=part):
            return part(function(p)[j]) / GHZ

        got = float(jax.grad(f)(jnp.asarray(p0)))
        fd = _central(f, p0)
        assert abs(got - fd) <= FACE_GATE * abs(fd), (part.__name__, got, fd)


def test_face_permittivity_field_gradient_matches_central_differences(face):
    mesh, w = face

    def omega(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + p * w)}
        return _solve(mesh, design).omega

    _check_frequency(omega, FACE_P)


def test_face_permeability_field_gradient_matches_central_differences(face):
    mesh, w = face

    def omega(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + FACE_P * w, mu_r=1.0 + p * w)}
        return _solve(mesh, design).omega

    _check_frequency(omega, FACE_P)


def test_face_permittivity_law_parameter_gradient_matches_central_differences(face):
    mesh, _ = face

    def omega(p):
        law = gfem.PermittivityLaw(
            eps_inf=p, terms=[gfem.Debye(delta_eps=0.3, relaxation_frequency=15e9)]
        )
        return _solve(mesh, {"air": gfem.Material(eps_r=law)}).omega

    _check_frequency(omega, 1.0)


def test_face_bulk_participation_gradient_matches_central_differences(face):
    mesh, w = face

    def share(p):
        design = {"air": gfem.MaterialField(eps_r=1.0 + p * w)}
        # n_modes = 1: the one mode is the root
        return _solve(mesh, design).bulk_participation["dielectric"][0]

    got = float(jax.grad(share)(jnp.asarray(FACE_P)))
    fd = _central(share, FACE_P)
    assert abs(got - fd) <= FACE_GATE * abs(fd), (got, fd)
