"""`gfem.interface_participation` on 2D eigenmode results (Ez and Hz).

The fixture is the 20 mm x 10 mm PEC rectangle of `test_2d_eigenmode`
(structured triangles, 8 x 4 cells, order 2). A line region is the surface:
the layer of thickness ``t`` stands on the line, one metre along z. In Ez the
field is along z, tangent to every line, so only the "default" and "SA" kinds
read it. In Hz the in-plane electric field is :math:`\\nabla H_z \\times
\\hat z / (i\\omega\\varepsilon_0\\varepsilon_c)`.

Closed forms (a PEC rectangle, the mode (1, 0), :math:`H_z = H_0
\\cos(\\pi x/a)`; the walls ``y = 0, b`` carry :math:`E_n` only) are compared at
``rtol = 10 |f_h / f - 1|``: the participation is a quadratic form of the
discrete mode, its error is 1.6 to 5.7 times the frequency error on every
mesh and order tried (both converge as :math:`h^{2p}`), so the factor 10 keeps
a margin of at least 1.7 on every platform, whose round-off only moves the
discrete error itself. The floor 1e-10 stands for round-off of the solve
(eigen tolerance 1e-10) when the discrete error is smaller than that.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from finite_differences import assert_gradient_matches, unit_directions
from rect2d import write_rect

import gfem

A_MM, B_MM = 20.0, 10.0
A, B = A_MM * 1e-3, B_MM * 1e-3
OPTIONS = gfem.SolverOptions(order=2)
PEC = tuple(gfem.PEC(s) for s in ("bottom", "east", "top", "west"))
T = 3e-9  # layer thickness, m
EPS_L = 10.0  # layer permittivity
F_10 = const.c / (2 * A)  # cutoff of the (1, 0) mode of a vacuum box
#: Round-off floor of the closed-form tolerance (see the module docstring).
FLOOR = 1e-10


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_rect(tmp_path_factory.mktemp("rect") / "rect.msh", A_MM, B_MM, 8, 4)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def box(mesh, eps=1.0, boundaries=PEC):
    material = gfem.Material(eps_r=eps)
    return gfem.Model(
        mesh,
        materials={"left": material, "right": material},
        boundaries=boundaries,
    )


def solve(model, pol, target, n_modes=1):
    problem = gfem.Eigenmode(target=target, n_modes=n_modes, polarization=pol)
    return gfem.solve(model, problem, options=OPTIONS)


def rtol_of(result, f_exact):
    """``10 |f_h / f - 1|`` of the first mode, floored at round-off."""
    return max(10 * abs(float(result.frequency[0]) / f_exact - 1), FLOOR)


def p(result, surface, kind, **kw):
    kw.setdefault("thickness", T)
    kw.setdefault("eps_r", EPS_L)
    return float(
        gfem.interface_participation(result, surface, kind=kind, **kw).participation[0]
    )


@pytest.fixture(scope="module")
def hz_vacuum(mesh):
    return solve(box(mesh), "Hz", 0.95 * F_10)


@pytest.fixture(scope="module")
def hz_dielectric(mesh):
    return solve(box(mesh, 4.0), "Hz", 0.95 * F_10 / 2), F_10 / 2


@pytest.fixture(scope="module")
def ez_natural(mesh):
    # natural walls: dE_z/dn = 0 there, so E_z = E_0 cos(pi x / a) is a mode
    return solve(box(mesh, boundaries=()), "Ez", 0.95 * F_10)


# --- closed forms ---------------------------------------------------------------


def test_hz_ma_on_a_wall_is_the_normal_field_share(hz_vacuum):
    # E_y = -dH/dx / (i omega eps0) on y = 0: the layer holds
    # (1/2) eps0 t int |E_y|^2 / eps_l dl = (1/2) eps0 |E0|^2 t (a/2) / eps_l,
    # over the mode's (1/2) eps0 |E0|^2 (a b / 2) = 1 J/m
    rtol = rtol_of(hz_vacuum, F_10)
    exact = T / (EPS_L * B)
    np.testing.assert_allclose(p(hz_vacuum, "bottom", "MA"), exact, rtol=rtol, atol=0)
    np.testing.assert_allclose(
        p(hz_vacuum, ("bottom", "top"), "MA"), 2 * exact, rtol=rtol, atol=0
    )


def test_hz_default_and_sa_on_a_wall(hz_vacuum):
    rtol = rtol_of(hz_vacuum, F_10)
    # E_t on the wall is the residual of the natural condition: 5e-6 of the
    # tangential-gradient energy at this mesh, inside rtol
    np.testing.assert_allclose(
        p(hz_vacuum, "bottom", "default"), T * EPS_L / B, rtol=rtol, atol=0
    )
    np.testing.assert_allclose(
        p(hz_vacuum, "bottom", "SA", eps_r=1.0), T / B, rtol=rtol, atol=0
    )


def test_hz_ms_reads_the_substrate_flux_and_ma_has_no_vacuum_side(hz_dielectric):
    result, f_exact = hz_dielectric
    # eps_s = 4 on both areas: D_n = eps_s E_n, so |D_n|^2 / eps_l against the
    # mode's eps_s |E|^2 gives t eps_s / (eps_l b)
    np.testing.assert_allclose(
        p(result, "bottom", "MS"),
        T * 4.0 / (EPS_L * B),
        rtol=rtol_of(result, f_exact),
        atol=0,
    )
    # no vacuum side: a structural mask, exactly zero
    assert p(result, "bottom", "MA") == 0.0


def test_ez_default_and_sa_see_the_field_and_ma_ms_are_exactly_zero(ez_natural):
    rtol = rtol_of(ez_natural, F_10)
    exact = T * EPS_L / B
    np.testing.assert_allclose(
        p(ez_natural, "bottom", "default"), exact, rtol=rtol, atol=0
    )
    np.testing.assert_allclose(p(ez_natural, "bottom", "SA"), exact, rtol=rtol, atol=0)
    # E = E_z z-hat has no component normal to a line: the normal's z component
    # is exactly 0.0, so the product is an exact zero
    assert p(ez_natural, "bottom", "MA") == 0.0
    assert p(ez_natural, "bottom", "MS") == 0.0


def test_a_mirror_half_model_counts_the_images(tmp_path):
    path = write_rect(tmp_path / "half.msh", A_MM, B_MM, 8, 4, half=True)
    half = gfem.Mesh.from_gmsh(path, length_unit="mm")
    walls = tuple(gfem.PEC(s) for s in ("bottom", "top", "west"))
    model = gfem.Model(
        half,
        materials={"left": gfem.Material()},
        boundaries=walls,
        symmetry_planes=gfem.SymmetryPlane("x", "PMC", position=A / 2),
    )
    result = solve(model, "Hz", 0.95 * F_10)
    # the half holds one wall's half; the images factor restores the full wall
    np.testing.assert_allclose(
        p(result, "bottom", "MA"), T / (EPS_L * B), rtol=rtol_of(result, F_10), atol=0
    )
    with pytest.raises(ValueError, match="lies in"):
        p(result, "east", "MA")


# --- the kernel against a reference quadrature -----------------------------------


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_the_kernel_equals_a_gauss_sum_of_field_samples(mesh, pol, hz_vacuum):
    if pol == "Ez":
        result = solve(box(mesh, boundaries=()), "Ez", 0.95 * F_10)
        field = result.e_fields[0]
    else:
        result = hz_vacuum
        field = result.h_fields[0]
    x, w = np.polynomial.legendre.leggauss(8)
    xs = (x + 1) / 2 * (A / 8)  # nodes of the 8 wall segments, then GL on each
    points, weights = [], []
    for k in range(8):
        points.append(k * A / 8 + xs)
        weights.append(w / 2 * (A / 8))
    px, wq = np.concatenate(points), np.concatenate(weights)
    pts = np.stack([px, np.zeros_like(px)], axis=1)
    if pol == "Ez":
        density = EPS_L * np.abs(np.asarray(field.at(pts))) ** 2
        kind = "default"
    else:
        g = np.asarray(gfem._probe.gradient_at(field, pts))
        omega = float(result.omega[0].real)
        e_n = -g[:, 0] / (1j * omega * const.epsilon_0)  # E_y on y = 0
        density = np.abs(e_n) ** 2 / EPS_L
        kind = "MA"
    reference = 0.5 * const.epsilon_0 * T * float(np.sum(density * wq))
    # both are exact quadratures of the same polynomial trace: round-off only
    np.testing.assert_allclose(p(result, "bottom", kind), reference, rtol=1e-10, atol=0)


# --- explicit gradients ------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "kind", "sign"),
    [
        ("hz_vacuum", "MA", -1),
        ("hz_dielectric", "MS", -1),
        ("hz_vacuum", "default", +1),
        ("ez_natural", "default", +1),
        ("ez_natural", "SA", +1),
    ],
)
def test_explicit_gradients_are_the_scaling_laws(request, case, kind, sign):
    result = request.getfixturevalue(case)
    result = result[0] if isinstance(result, tuple) else result
    t, e, d = 3e-9, EPS_L, 2e-3

    def part(t, e, d):
        return gfem.interface_participation(
            result, "bottom", t, e, kind=kind, tan_delta=d
        )

    value = part(t, e, d).participation[0]
    g_t = jax.grad(lambda x: part(x, e, d).participation[0])(t)
    g_e = jax.grad(lambda x: part(t, x, d).participation[0])(e)
    g_d = jax.grad(lambda x: part(t, e, x).inverse_q[0])(d)
    # linear expressions of the energy: each derivative is the value times a
    # power of one argument, equal to round-off (a few ulps of the value)
    np.testing.assert_allclose(g_t, value / t, rtol=1e-12, atol=0)
    np.testing.assert_allclose(g_e, sign * value / e, rtol=1e-12, atol=0)
    np.testing.assert_allclose(g_d, value, rtol=1e-12, atol=0)


# --- through the solve -------------------------------------------------------------


#: The walls that leave a field on "bottom": E_z = 0 on a PEC wall, so an Ez
#: mode reads the natural walls (dE_z/dn = 0); an Hz mode keeps the PEC ones.
WALLS = {"Ez": (), "Hz": PEC}


def field_model(mesh, eps, right=1.0, pol="Hz"):
    """A "left" material field beside a constant "right" area."""
    material = right if isinstance(right, gfem.Material) else gfem.Material(eps_r=right)
    return gfem.Model(
        mesh,
        materials={"left": gfem.MaterialField(eps_r=eps), "right": material},
        boundaries=WALLS[pol],
    )


def ramp(mesh, name, base):
    """A permittivity per triangle of ``name``, not uniform: base to base + 0.1."""
    n = len(mesh.elements(name))
    return jnp.full(n, base) + 0.1 * jnp.arange(n) / n


TARGET = {"Ez": 0.95 * const.c / 2 * math.hypot(1 / A, 1 / B), "Hz": 0.95 * F_10}
THROUGH = [("Ez", "default"), ("Hz", "MA"), ("Hz", "MS"), ("Hz", "default")]


@pytest.mark.parametrize(("pol", "kind"), THROUGH)
def test_the_gradient_through_the_solve_matches_finite_differences(mesh, pol, kind):
    def part(eps):
        result = solve(field_model(mesh, eps, pol=pol), pol, TARGET[pol])
        return gfem.interface_participation(
            result, "bottom", T, EPS_L, kind=kind
        ).participation[0]

    eps = ramp(mesh, "left", 1.5)
    scale = float(part(eps))  # the objective is O(1) after dividing by it
    directions = unit_directions(np.random.default_rng(21), eps.shape, 2)
    # step 1e-2: the response of the mode to eps_r of 1.5 to 1.6 is smooth on
    # a scale of 1 (fourth-order truncation ~1e-8 relative), and 1.5 +- 0.02
    # never reaches the vacuum flag at 1
    assert_gradient_matches(lambda e: part(e) / scale, eps, directions, step=1e-2)


@pytest.mark.parametrize(
    ("pol", "kind", "sign"),
    [("Hz", "MS", 1), ("Hz", "default", -1), ("Ez", "default", -1)],
)
def test_euler_identities_of_a_uniform_permittivity_scaling(mesh, pol, kind, sign):
    # every area a non-uniform field, no vacuum side: eps -> lambda eps keeps the
    # mode's shape, sends omega^2 to omega^2 / lambda and keeps 1 J/m, so
    # p(lambda eps) = lambda^{sign} p(eps) and sum_e eps_e dp/deps_e = sign * p,
    # exact for the discrete problem; 1e-6 is the through-solve gate
    def part(left, right):
        model = gfem.Model(
            mesh,
            materials={
                "left": gfem.MaterialField(eps_r=left),
                "right": gfem.MaterialField(eps_r=right),
            },
            boundaries=WALLS[pol],
        )
        result = solve(model, pol, 0.8 * TARGET[pol] / 1.3)
        return gfem.interface_participation(
            result, "bottom", T, EPS_L, kind=kind
        ).participation[0]

    left, right = ramp(mesh, "left", 1.5), ramp(mesh, "right", 2.0)
    value = part(left, right)
    g_left, g_right = jax.grad(part, argnums=(0, 1))(left, right)
    euler = jnp.sum(left * g_left) + jnp.sum(right * g_right)
    np.testing.assert_allclose(float(euler), sign * float(value), rtol=1e-6, atol=0)


# --- refusals ----------------------------------------------------------------------


def test_a_hz_conductivity_side_refuses_the_traced_permittivity(mesh):
    lossy = gfem.Material(conductivity=1.0)

    def objective(eps):
        result = solve(field_model(mesh, eps, right=lossy), "Hz", TARGET["Hz"])
        return gfem.interface_participation(
            result, "bottom", T, EPS_L, kind="MA"
        ).participation[0]

    with pytest.raises(gfem.NonDifferentiableError, match="energy weight"):
        jax.grad(objective)(ramp(mesh, "left", 1.5))


def test_an_ez_permittivity_law_side_is_refused(mesh):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=60e9, damping=0.0)],
    )
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material(), "right": gfem.Material(eps_r=law)},
        boundaries=PEC,
    )
    result = solve(model, "Ez", TARGET["Ez"])
    with pytest.raises(ValueError, match="permittivity law"):
        p(result, "bottom", "default")


def test_a_volume_region_is_not_a_surface(hz_vacuum):
    with pytest.raises(ValueError, match="volume region"):
        p(hz_vacuum, "left", "MA")
