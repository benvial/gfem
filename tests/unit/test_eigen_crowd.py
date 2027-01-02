r"""What tells a crowd of modes that the mesh cannot hold (`gfem.ModeCrowdWarning`)."""

import cmath
import math
from types import SimpleNamespace

import ngsolve as ngs
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from rect2d import write_rect

import gfem
from gfem._engine import dispersion
from gfem._engine.eigen import _dispersive_potentials, element_phase
from gfem._engine.mesh import to_ngsolve

GHZ = 1e9
CELLS = (4, 3, 2)
#: The longest edge of a cell of the box, in mm: its diagonal.
LONGEST = math.sqrt((10 / 4) ** 2 + (8 / 3) ** 2 + (4 / 2) ** 2)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("box") / "box.msh"
    sm.write_msh22(path, sm.plate(10, 8, (("metal", 4), ("air", 4)), CELLS))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def model(mesh, law, air=1.0):
    return gfem.Model(
        mesh,
        materials={"metal": gfem.Material(eps_r=law), "air": gfem.Material(eps_r=air)},
        boundaries=[gfem.PEC(name) for name in ("bottom", "top", "side")],
    )


DRUDE = gfem.PermittivityLaw(
    eps_inf=2.0, terms=[gfem.Drude(plasma_frequency=30 * GHZ, damping=0.0)]
)


@pytest.mark.parametrize(
    ("order", "low", "high"),
    [
        # the element's own slope is exact but for the interpolation
        (2, 0.98, 1.1),
        # the means of order 1 read a slope to a factor of 1.5 either way
        (1, 0.65, 1.5),
    ],
)
@pytest.mark.parametrize("longitudinal", [False, True])
def test_the_phase_of_a_plane_wave(mesh, order, low, high, longitudinal):
    """q h / 2, for a transverse wave and for a gradient field alike."""
    built = to_ngsolve(mesh)
    space = ngs.HCurl(built.mesh, order=order, type1=order == 1, complex=True)
    operator = SimpleNamespace(built=built, space=space, order=order, layout=None)
    phase = element_phase(SimpleNamespace(mesh=mesh, pml=None), operator)
    per_unknown = 1.2
    q = per_unknown * 2 / LONGEST
    along = np.array([0.48, 0.6, 0.64])
    across = np.array([0.8, -0.64, 0.0]) / math.hypot(0.8, 0.64)
    wave = ngs.exp(
        1j
        * q
        * sum(float(a) * x for a, x in zip(along, (ngs.x, ngs.y, ngs.z), strict=True))
    )
    field = ngs.GridFunction(space)
    field.Set(ngs.CF(tuple(map(float, along if longitudinal else across))) * wave)
    slope, size = phase(field.vec.FV().NumPy().copy())
    assert low < math.sqrt(slope / size) / per_unknown < high


def test_surface_waves_crowd_where_the_law_is_minus_its_neighbour(mesh):
    at = 30 / math.sqrt(2.0 + 2.5)
    text = dispersion.surface_crowd(model(mesh, DRUDE, 2.5), 12 * GHZ)
    assert text.startswith(f"at {at:.2f} GHz")
    assert "'metal'" in text
    assert "region 'air'" in text


def test_a_point_out_of_range_is_not_named(mesh):
    at = 30 / math.sqrt(2.0 + 2.5)
    found = model(mesh, DRUDE, 2.5)
    assert dispersion.surface_crowd(found, at / 1.4 * GHZ, within=1.5)
    assert dispersion.surface_crowd(found, at / 1.6 * GHZ, within=1.5) is None


#: mu = -1 at f0 sqrt(1 + strength / 2), with no damping.
MAGNETIC = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[
        gfem.Lorentz(delta_eps=0.5, resonance_frequency=20 * GHZ, damping=0.1 * GHZ)
    ],
)


def _magnetic(mesh):
    return model(mesh, 2.0).replace(
        materials={
            "metal": gfem.Material(eps_r=2.0, mu_r=MAGNETIC),
            "air": gfem.Material(),
        }
    )


def test_surface_waves_crowd_where_the_permeability_is_minus_its_neighbour(mesh):
    found = _magnetic(mesh)
    text = dispersion.surface_crowd(found, 23 * GHZ)
    assert text.startswith(f"at {20 * math.sqrt(1.25):.2f} GHz")
    assert "permeability law of region 'metal'" in text
    assert "Re mu = -1" in text
    # out-of-plane fields: a permeability's surface wave has E out of the plane
    assert dispersion.surface_crowd(found, 23 * GHZ, polarization="Ez") == text
    assert dispersion.surface_crowd(found, 23 * GHZ, polarization="Hz") is None
    metal = model(mesh, DRUDE)
    assert dispersion.surface_crowd(metal, 12 * GHZ, polarization="Ez") is None
    assert dispersion.surface_crowd(metal, 12 * GHZ, polarization="Hz")


def test_a_permeability_law_warns_of_its_crowd(mesh):
    with pytest.warns(gfem.ModeCrowdWarning, match="Re mu = -1"):
        gfem.solve(
            _magnetic(mesh),
            gfem.Eigenmode(target=23 * GHZ, n_modes=2),
            options=gfem.SolverOptions(order=2),
        )


@pytest.mark.parametrize(
    ("metal", "air", "low", "high"),
    [
        (DRUDE, 1.0, 4.0, 4.0),  # the charge of a surface wave lies at z = 4
        ((DRUDE, DRUDE, 3.0), 1.0, 0.0, 4.0),  # no one number divides the tensor
        (DRUDE, DRUDE, None, None),  # one law: no surface
    ],
    ids=["surface", "tensor", "one-law"],
)
def test_the_projection_leaves_these_potentials_alone(mesh, metal, air, low, high):
    """The vertex potentials fixed are those with z from ``low`` to ``high``, in mm."""
    built = to_ngsolve(mesh)
    fixed = _dispersive_potentials(
        model(mesh, metal, air), built, ngs.H1(built.mesh, order=1), None
    )
    z = np.array([v.point[2] for v in built.mesh.vertices]) * 10 / _width(built)
    expected = np.zeros(len(z), bool)
    if low is not None:
        expected = (z > low - 1e-6) & (z < high + 1e-6)
        assert expected.any()
    np.testing.assert_array_equal(fixed, expected)


def _width(built):
    """The box's 10 mm in the units of the built mesh."""
    return max(v.point[0] for v in built.mesh.vertices)


def test_without_a_law_the_projection_keeps_every_potential(mesh):
    built = to_ngsolve(mesh)
    h1 = ngs.H1(built.mesh, order=1)
    assert _dispersive_potentials(model(mesh, 4.0), built, h1, None) is None


def test_a_law_of_positive_permittivity_has_no_surface_waves(mesh):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Debye(delta_eps=1.0, relaxation_frequency=15 * GHZ)],
    )
    assert dispersion.surface_crowd(model(mesh, law), 12 * GHZ) is None


def test_two_regions_of_one_law_have_no_surface_between_them(mesh):
    metal = gfem.Material(eps_r=DRUDE)
    both = model(mesh, DRUDE).replace(materials={"metal": metal, "air": metal})
    assert dispersion.surface_crowd(both, 12 * GHZ) is None


def test_a_law_vanishes_at_its_plasma_frequency(mesh):
    """Lossless Drude: eps = 0 at fp / sqrt(eps_inf)."""
    found = model(mesh, DRUDE)
    zero = 2 * math.pi * 30 * GHZ / math.sqrt(2.0)
    assert dispersion.eps_vanishes(found, zero)
    assert not dispersion.eps_vanishes(found, 1.01 * zero)


def test_the_hz_modes_beside_a_metal_are_the_exact_ones(tmp_path):
    r"""A rectangle half metal, half air: :math:`H_z = \cos(n \pi y / b) X(x)`.

    With :math:`k_i^2 = \varepsilon_i k^2 - (n \pi / b)^2`, the walls and the surface
    ask for the equation below. The target lies nearer the metal's static fields than
    any mode.

    .. math::

        \frac{k_1}{\varepsilon_1} \tan(k_1 a) + k_2 \tan(k_2 a) = 0.
    """
    half, height, cells = 10.0, 10.0, (16, 8)
    path = write_rect(tmp_path / "rect.msh", 2 * half, height, *cells)
    metal = gfem.PermittivityLaw(
        eps_inf=1.5, terms=[gfem.Drude(plasma_frequency=40 * GHZ, damping=0.3 * GHZ)]
    )
    found = gfem.solve(
        gfem.Model(
            gfem.Mesh.from_gmsh(path, length_unit="mm"),
            materials={"left": gfem.Material(eps_r=metal), "right": gfem.Material()},
            boundaries=[gfem.PEC(s) for s in ("bottom", "east", "top", "west")],
        ),
        gfem.Eigenmode(target=8 * GHZ, n_modes=3, polarization="Hz"),
        options=gfem.SolverOptions(order=3),
    )
    f = np.asarray(found.omega) / (2 * math.pi * GHZ)

    def walls(f, n):
        eps = 1.5 - 40**2 / (f * (f - 0.3j))
        k, q = 2 * math.pi * f * GHZ / const.c * 1e-3, n * math.pi / height
        k1, k2 = cmath.sqrt(eps * k**2 - q**2), cmath.sqrt(k**2 - q**2)
        return k1 / eps * cmath.tan(k1 * half) + k2 * cmath.tan(k2 * half)

    def root(z, n):
        y = z * 1.001
        for _ in range(30):
            a, b = walls(z, n), walls(y, n)
            if a == b or abs(y - z) < 1e-13 * abs(y):
                break
            z, y = y, y - b * (y - z) / (b - a)
        return y

    # the lowest three of all roots with n up to 8, listed from a fine grid of starts
    starts = ((13.32 + 0.018j, 0), (13.59 + 0.024j, 1), (18.67 + 0.02j, 1))
    exact = [root(z, n) for z, n in starts]
    # order 3, 8 cells on the height: 1e-6 measured
    np.testing.assert_allclose(np.sort_complex(f), np.sort_complex(exact), rtol=1e-5)
