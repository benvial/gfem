r"""The planes' images of a background stack's test field, and the z refusal.

A reflection :math:`g: x \mapsto R x + t` that maps a stack onto itself maps
its partial-wave field for the direction :math:`\hat r` onto the field of the
direction :math:`R\hat r` (`gfem._engine.far_field.orbit` gives the weights).
The first tests compare the two sides at random points: two independent
transfer-matrix solves, no mesh.

The gate is ``1e-12`` of the largest value. Each side is a
:math:`2n \times 2n` transfer-matrix solve (:math:`n \le 3`, condition number
:math:`\lesssim 10^2`) followed by the phases :math:`e^{-i\mathbf K\cdot x}`
with :math:`|\mathbf K \cdot x| \lesssim 10` rad here, so the discrepancy is
:math:`\lesssim (10^2 + 10)\,\varepsilon \approx 2.5\times10^{-14}`; the gate
keeps a factor 40. A wrong polarization sign or a missing phase is an O(1)
error. Measured 5e-16 to 1.4e-15.
"""

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest
import scipy.constants as const

import gfem
from gfem._engine import far_field as ffe
from gfem._transfer_matrix import StackWave, layer_index

RTOL = 1e-12
FREQUENCY = 2.0e14
UM = 1e-6
GLASS = gfem.Material(eps_r=2.25)
LOSSY = gfem.Material(eps_r=6.0, tan_delta=0.05)
FILM = gfem.Material(eps_r=4.0, tan_delta=0.1)
AIR = gfem.Material()

#: Membrane mirror-symmetric about z = 0.15 um.
MEMBRANE_Z = 0.15 * UM
STACKS = {
    "lossy3": (gfem.Background([GLASS, LOSSY, AIR], interfaces=[-0.1 * UM, 0.15 * UM])),
    "grounded": gfem.Background([LOSSY, AIR], interfaces=[0.2 * UM], ground=-0.1 * UM),
    "membrane": gfem.Background(
        [AIR, FILM, AIR], interfaces=[MEMBRANE_Z - 0.2 * UM, MEMBRANE_Z + 0.2 * UM]
    ),
}


def _wall(axis, position, sign):
    normal = np.zeros(3)
    normal["xyz".index(axis)] = 1.0
    kind = "PEC" if sign < 0 else "PMC"
    return ffe.Ground(point=normal * position, normal=normal, sign=sign, kind=kind)


def _directions(rng, *, below):
    """Random directions off the horizon, plus the pole (and, below, the south one)."""
    theta = rng.uniform(0.05, 1.5, 8)
    if below:
        theta = np.r_[theta, np.pi - rng.uniform(0.05, 1.5, 8)]
    phi = rng.uniform(0, 2 * np.pi, len(theta))
    # the polar axis, with a phi that is not arctan2(0, 0)
    theta = np.r_[theta, 0.0]
    phi = np.r_[phi, 0.7]
    if below:
        theta, phi = np.r_[theta, np.pi], np.r_[phi, 2.1]
    return theta, phi


CASES = [
    ("lossy3", [("x", 0.0, 1), ("y", 0.0, -1)]),
    ("lossy3", [("x", 0.13 * UM, -1), ("y", -0.21 * UM, 1)]),
    ("grounded", [("x", 0.13 * UM, 1)]),
    ("grounded", [("x", 0.0, -1), ("y", -0.21 * UM, 1)]),
    ("membrane", [("x", 0.13 * UM, 1), ("y", -0.21 * UM, -1)]),
    ("membrane", [("z", MEMBRANE_Z, 1)]),
    ("membrane", [("z", MEMBRANE_Z, -1), ("x", 0.1 * UM, -1)]),
]


@pytest.mark.parametrize(("name", "walls"), CASES)
def test_the_image_of_the_stack_test_field_is_the_field_of_the_image_direction(
    name, walls, record_property
):
    stack = STACKS[name]
    planes = tuple(_wall(*w) for w in walls)
    rng = np.random.default_rng(3)
    theta, phi = _directions(rng, below=stack.ground is None)
    rhat = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1
    )
    k0 = 2 * np.pi * FREQUENCY / const.c
    k_s = k0 * np.where(rhat[:, 2] >= 0, 1.0, np.sqrt(np.real(stack.layers[0].eps_r)))
    th, ph, weights = ffe.orbit(rhat, planes, k_s, phi=phi)
    group = [(np.eye(3), np.zeros(3), 1), *ffe.reflections(planes)]
    m, count = len(theta), len(group)
    assert th.shape == ph.shape == (count * m,)
    assert weights.shape == (count, m, 2)
    # a sign and a unit phase times a sign of the polarization: unit phase
    # times dot products of unit vectors, each a few eps (1e-16) off, so
    # 1e-14 keeps about 20x margin
    np.testing.assert_allclose(np.abs(weights), 1.0, rtol=0, atol=1e-14)

    low = stack.ground if stack.ground is not None else -0.3 * UM
    points = rng.uniform(-0.4 * UM, 0.4 * UM, (30, 3))
    points[:, 2] = rng.uniform(low + 0.02 * UM, 0.5 * UM, 30)
    own = StackWave.partial_waves(stack, FREQUENCY, theta, phi)
    worst = 0.0
    for index, (rot, shift, sigma) in enumerate(group):
        moved = points @ rot + shift
        mine = own.electric(moved, layer_index(stack, moved[:, 2]))
        lhs = sigma * np.einsum("ij,dpjc->dpic", rot, mine)
        block = slice(index * m, (index + 1) * m)
        there = StackWave.partial_waves(stack, FREQUENCY, th[block], ph[block])
        rhs = (
            there.electric(points, layer_index(stack, points[:, 2]))
            * (weights[index][:, None, None, :])
        )
        scale = np.abs(rhs).max()
        worst = max(worst, np.abs(lhs - rhs).max() / scale)
    record_property("relative error", str(worst))
    assert worst < RTOL, worst


def test_a_vertical_plane_maps_theta_to_theta_and_phi_to_minus_phi():
    plane = _wall("x", 0.0, 1)
    theta, phi = np.array([0.6, 1.1]), np.array([0.4, 2.5])
    rhat = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1
    )
    th, _, weights = ffe.orbit(rhat, (plane,), np.zeros(2), phi=phi)
    # k_s = 0 switches the phase off: only the signs of the bases remain
    # (dot products of unit vectors, a few eps each: atol 1e-14 keeps ~20x margin)
    np.testing.assert_allclose(weights[0], 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(weights[1][:, 0], 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(weights[1][:, 1], -1.0, rtol=0, atol=1e-14)
    assert th.shape == (4,)


@pytest.fixture(scope="module")
def half_box(tmp_path_factory):
    """A dipole over the plane z = 0 in a coarse box in a PML, solved at order 1."""
    path = pml_cases.box(
        tmp_path_factory.mktemp("zplane") / "box.msh",
        sides=("-x", "+x", "-y", "+y", "+z"),
        thickness=0.5,
        cells=4,
        surface=lambda c: "plane" if abs(c[2]) < 1e-9 else "",
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        background=AIR,
        symmetry_planes=(gfem.SymmetryPlane("z", wall="PMC", position=0.0),),
    )
    dipole = gfem.ElectricDipole(
        "d", position=(0.47e-6, 0.53e-6, 0.2e-6), moment=(1e-30, 0, 1e-30)
    )
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    options = gfem.SolverOptions(order=1, linear_solver="direct")
    return model, gfem.solve(model, problem, options=options)


def test_a_z_plane_over_a_stack_with_traced_heights_is_refused(half_box):
    model, result = half_box

    def objective(t):
        # a membrane that is mirror-symmetric about the plane at t = 0
        stack = gfem.Background(
            [AIR, FILM, AIR], interfaces=[-0.2 * UM - t, 0.2 * UM + t]
        )
        ff = gfem.far_field(
            result, "d", 1.1, 0.4, model=model.replace(background=stack)
        )
        return jnp.abs(ff.e_theta[0])

    with pytest.raises(gfem.NonDifferentiableError, match=r"z symmetry plane"):
        jax.grad(objective)(jnp.asarray(0.0))
