"""Engine-to-SI factor of a field: the same coefficients read in SI on any length unit.

A coefficient is a circulation (H(curl)), a flux through a face (H(div), 3D) or
through an edge per metre of depth (H(div), 2D), so its unit does not depend on the
mesh's length unit. Reading one gmsh file with ``length_unit="m"`` and ``"um"``
(scale ``s = 1e-6``) must therefore scale the SI values by ``s ** length_power``.
The fields are set directly on the engine spaces, so no solve runs.
"""

import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import fields as engine
from gfem._engine.fields import fe_space, length_power

S = 1e-6  # metres per micrometre
EPS = np.finfo(float).eps
# One field read at the same physical point on two meshes of the same file with two
# length units: the points differ by the exact-in-floating-point-ish factor S, so the
# inverse element maps differ by a few ulps of the coordinates; the reference-element
# basis values and the Piola map add a handful of operations with cancellation
# (condition number below 10 on these structured meshes). 1e3 eps of the field's
# largest value bounds the lot (2e-13), far below any factor error (a wrong power
# changes the ratio by 1e6).
TOL = 1e3 * EPS


def test_the_power_by_space_and_dimension():
    assert length_power("h1", 2) == length_power("l2", 3) == 0
    assert length_power("hcurl", 2) == length_power("hcurl", 3) == -1
    assert length_power("hdiv", 2) == -1
    assert length_power("hdiv", 3) == -2


def _area(c):
    return "left" if c[0] < 2 else "right"


def _outer(c):
    eps = 1e-9
    on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
    return "outer" if on else ""


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """One 2D and one 3D gmsh file, coordinates in file units."""
    root = tmp_path_factory.mktemp("lp")
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    two = sm.write_msh22(root / "face.msh", face)
    three = sm.write_msh22(
        root / "stack.msh", sm.plate(4.0, 3.0, (("oxide", 0.5),), (2, 2, 1))
    )
    return {2: (two, ("left", "right")), 3: (three, ("oxide",))}


def _field(path, support, unit, space, order, *, rng_seed=None, constant=None):
    mesh = gfem.Mesh.from_gmsh(path, length_unit=unit)
    _, fes, _ = fe_space(mesh, support, (), space, order)
    if constant is None:
        coefficients = np.random.default_rng(rng_seed).standard_normal(fes.ndof)
    else:
        gf = ngs.GridFunction(fes)
        gf.Set(ngs.CF(constant))
        coefficients = gf.vec.FV().NumPy().copy()
    return gfem.Field(
        coefficients=coefficients,
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space=space,
        order=order,
        support=support,
    )


# points in file units, inside the meshes (2D: 4 x 3; 3D: 4 x 3 x 0.5)
POINTS = {
    2: np.array([[0.5, 0.5], [3.1, 2.2], [1.7, 1.1], [2.6, 0.4]]),
    3: np.array([[0.5, 0.5, 0.2], [3.1, 2.2, 0.3], [1.7, 1.1, 0.1]]),
}


@pytest.mark.parametrize(
    ("space", "dim", "power"),
    [("hcurl", 2, -1), ("hcurl", 3, -1), ("hdiv", 2, -1), ("hdiv", 3, -2)],
)
def test_at_scales_with_the_length_unit(files, space, dim, power):
    path, support = files[dim]
    in_m = _field(path, support, "m", space, 1, rng_seed=7)
    in_um = _field(path, support, "um", space, 1, rng_seed=7)
    np.testing.assert_array_equal(in_m.coefficients, in_um.coefficients)
    points = POINTS[dim]
    a = np.asarray(in_m.at(points))  # file units = metres
    b = np.asarray(in_um.at(points * S))
    ratio = S**power  # b = a * S**power
    assert ratio == pytest.approx(10.0 ** (-6 * power))
    np.testing.assert_allclose(b, a * ratio, rtol=0, atol=TOL * np.max(np.abs(b)))
    assert np.max(np.abs(b)) > 0


def test_the_read_paths_agree_on_a_2d_hdiv_field_in_um(files):
    path, support = files[2]
    # a constant (1, 2) in the engine unit lies in the lowest-order H(div) space and is
    # its own L2 recovery, so the four readings share one exact value: SI = (1, 2) / S
    field = _field(path, support, "um", "hdiv", 0, constant=(1.0, 2.0))
    expected = np.array([1.0, 2.0, 0.0]) / S
    size = np.max(np.abs(expected))
    # at: the Piola map of a few basis functions (cancellation, condition below 10);
    # recovery adds an L2 projection solve (condition below 1e3 on this mesh)
    tol_at, tol_rec = TOL * size, 1e4 * EPS * size
    points = POINTS[2] * S
    values = np.asarray(field.at(points))
    np.testing.assert_allclose(
        values, np.tile(expected, (len(points), 1)), rtol=0, atol=tol_at
    )
    recovered = np.asarray(field.recovered().at(points))
    np.testing.assert_allclose(recovered, values, rtol=0, atol=tol_rec)

    # the engine sample behind `to_meshio` and the plot
    xy, _cells, data, _ = engine.sample(field, subdivisions=2)
    np.testing.assert_allclose(
        data["E_real"][:, :2] if "E_real" in data else data["E"][:, :2],
        np.tile(expected[:2], (len(xy), 1)),
        rtol=0,
        atol=tol_rec,
    )
    out = field.to_meshio()
    np.testing.assert_allclose(
        out.point_data["E"][:, :2],
        np.tile(expected[:2], (len(out.points), 1)),
        rtol=0,
        atol=tol_rec,
    )
    # gfem.sample on a line
    line = gfem.sample(field, x=np.array([0.5, 1.7, 3.1]) * S, y=1.1 * S)
    np.testing.assert_allclose(
        np.asarray(line.values)[..., :2].reshape(-1, 2),
        np.tile(expected[:2], (3, 1)),
        rtol=0,
        atol=tol_rec,
    )
