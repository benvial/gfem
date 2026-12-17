"""`gfem.plot.field` of a field of a 3D mesh, drawn on a plane cut of its elements.

The fields are set directly on the engine's spaces of a two-layer plate, so no
solve runs. Cut points are read with `gfem._cut.sample` and compared with the
analytic polynomial and with `Field.at`; the drawn artist is compared with those
samples.
"""

from pathlib import Path

import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem import _cut
from gfem._engine.fields import fe_space

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # no display; before any pyplot import
import matplotlib.pyplot as plt  # noqa: E402

import gfem.plot  # noqa: E402

UM = 1e-6
EPS = np.finfo(float).eps
DATA = Path(__file__).parent / "data"
LAYERS = (("oxide", 0.5), ("nitride", 0.25))
SUPPORT = ("oxide", "nitride")
WIDTH, DEPTH, HEIGHT = 4.0, 3.0, 0.75  # um
N_TETS = 2 * 2 * 2 * 6  # two layers of 2 x 2 hexahedra, six tetrahedra each
SIZE = WIDTH * UM  # the mesh's largest extent, m

pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """A 4 x 3 x 0.75 um plate of two layers, "oxide" (z < 0.5 um) and "nitride"."""
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(path, sm.plate(WIDTH, DEPTH, LAYERS, (2, 2, 1)))
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _poly(x, y, z):
    """A quadratic in space, coordinates in m."""
    x, y, z = x / UM, y / UM, z / UM
    return x * x - 2 * x * y + 0.5 * y * z + z * z + x - 3 * z + 1


def _atol(values):
    """Round-off of a degree-p basis evaluated at O(1) barycentric points.

    A few terms of size at most max|F| are summed after a micrometre scaling:
    the relative error is a few hundred machine epsilons.
    """
    return 500 * EPS * float(np.max(np.abs(values)))


def _h1(mesh, planes=(), *, complex_=False, scale=1.0, order=2):
    """The quadratic interpolated in H1 of the given order (exactly for order 2)."""
    built, fes, _ = fe_space(mesh, SUPPORT, (), "h1", order)
    s = built.scale
    gf = ngs.GridFunction(fes)
    gf.Set(_poly(ngs.x * s, ngs.y * s, ngs.z * s))
    real = scale * gf.vec.FV().NumPy().copy()
    return gfem.Field(
        coefficients=(1 - 2j) * real if complex_ else real,
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=order,
        support=SUPPORT,
        omega=2 * np.pi * 1e9 if complex_ else None,
        _symmetry_planes=planes,
    )


def _step(mesh):
    """An L2 field equal to 1 in "oxide" and 3 in "nitride": a jump at z = 0.5 um."""
    built, fes, _ = fe_space(mesh, SUPPORT, (), "l2", 1)
    gf = ngs.GridFunction(fes)
    gf.Set(ngs.IfPos(ngs.z * built.scale - 0.5 * UM, 3.0, 1.0))
    return gfem.Field(
        coefficients=gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="l2",
        order=1,
        support=SUPPORT,
    )


def _hcurl(mesh, seed=0):
    _, fes, _ = fe_space(mesh, SUPPORT, (), "hcurl", 1)
    return gfem.Field(
        coefficients=np.random.default_rng(seed).normal(size=fes.ndof),
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=SUPPORT,
    )


def _tags(mesh, names=SUPPORT):
    return [mesh.region(name).tag for name in names]


def _cut_of(field, axis, c, n=2, names=SUPPORT):
    source = field.field if isinstance(field, gfem.RecoveredField) else field
    return _cut.sample(field, axis, c, n, _tags(source.mesh, names))


def _values(sample, quantity="Ez"):
    data = sample[2]
    if f"{quantity}_real" in data:
        return data[f"{quantity}_real"] + 1j * data[f"{quantity}_imag"]
    return data[quantity]


def _interior(field, axis, c, n=2):
    """Mask of the cut points strictly inside their tetrahedron (not on a face)."""
    pieces = _cut.geometry(
        field.mesh, np.ones(len(field.mesh.tetrahedra), bool), axis, c, n
    )
    # barycentrics are exact to round-off; 1e-3 separates a face from the inside
    return pieces.located.barycentric.min(axis=1) > 1e-3


# 1. exactness and geometry


@pytest.mark.parametrize(("axis", "c"), [("z", 0.3), ("x", 1.1), ("y", 1.3)])
def test_a_polynomial_of_the_space_is_reproduced_at_every_sub_vertex(mesh, axis, c):
    field = _h1(mesh, complex_=True)
    points, cells, _, cell_data = sample = _cut_of(field, axis, c * UM, n=3)
    expected = (1 - 2j) * _poly(*points.T)
    np.testing.assert_allclose(_values(sample), expected, rtol=0, atol=_atol(expected))
    # the points lie on the plane to the round-off of a weighted sum of
    # coordinates of size SIZE
    k = "xyz".index(axis)
    np.testing.assert_allclose(points[:, k], c * UM, rtol=0, atol=16 * EPS * SIZE)
    assert cells.shape[1] == 3
    assert len(cells) == len(cell_data["region"]) == len(cell_data["entity"])
    # a plane inside the plate cuts every layer it crosses: both regions appear
    assert set(cell_data["region"]) <= set(_tags(mesh))


def test_the_cut_covers_the_plate_section_once(mesh):
    # the sub-triangles tile the section: the areas add up to the plate's
    # section, whatever the sub-division; a double count would show as more
    points, cells, _, _ = _cut_of(_h1(mesh), "z", 0.3 * UM, n=3)
    p = points[cells]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]).sum()
    # about 10^2 areas of relative round-off 1e-15 added: 1e-12 is a margin of 1e3
    np.testing.assert_allclose(area, WIDTH * DEPTH * UM**2, rtol=1e-12, atol=0)


def test_sub_division_counts(mesh):
    for n in (1, 2, 4):
        points, cells, _, _ = _cut_of(_h1(mesh), "z", 0.3 * UM, n=n)
        triangles = len(cells) // n**2
        assert len(cells) == triangles * n**2
        assert len(points) == triangles * (n + 1) * (n + 2) // 2
    # the plane z = 0.3 um cuts each of the 2 x 2 x 6 oxide tetrahedra: a
    # triangle or a quadrilateral (two triangles)
    assert 24 <= triangles <= 48


def test_points_belong_to_one_element_each(mesh):
    points, cells, _, _ = _cut_of(_h1(mesh), "x", 1.1 * UM, n=2)
    # no vertex shared between sub-triangles of two elements: every point is in
    # exactly one cell of its own element, so the index set is a partition of
    # `range(len(points))` by elements (6 points per cut triangle)
    assert len(points) % 6 == 0
    assert np.unique(cells).size == len(points)


def test_a_plane_through_a_face_takes_it_from_one_side(mesh):
    z = float(mesh.nodes[np.isclose(mesh.nodes[:, 2], 0.5 * UM), 2][0])
    points, cells, _, cell_data = _cut_of(_h1(mesh), "z", z, n=2)
    # 2 x 2 hexahedra, two interface triangles each, from the side below
    assert len(cells) == 8 * 4
    assert set(cell_data["region"]) == {mesh.region("oxide").tag}
    p = points[cells]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]).sum()
    # one layer of sub-triangles, no duplicate: exactly the section's area
    np.testing.assert_allclose(area, WIDTH * DEPTH * UM**2, rtol=1e-12, atol=0)


def test_a_plane_through_the_highest_face_is_drawn(mesh):
    z = float(mesh.nodes[:, 2].max())
    points, cells, _, cell_data = _cut_of(_h1(mesh), "z", z, n=2)
    assert len(cells) == 8 * 4
    assert set(cell_data["region"]) == {mesh.region("nitride").tag}
    np.testing.assert_allclose(points[:, 2], z, rtol=0, atol=16 * EPS * SIZE)


def _area(points, cells, k):
    p = points[cells]
    return 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, k]).sum()


@pytest.mark.parametrize(
    ("axis", "section"), [("z", WIDTH * DEPTH), ("x", DEPTH * HEIGHT)]
)
def test_a_plane_on_the_lowest_face_draws_it_from_above(mesh, axis, section):
    k = "xyz".index(axis)
    c = float(mesh.nodes[:, k].min())
    points, cells, _, _ = _cut_of(_h1(mesh), axis, c, n=2)
    assert len(cells) > 0
    # the section's area, once: a double count or a hole would change it (about
    # 10^2 areas of relative round-off 1e-15 are added: 1e-12 is a wide margin)
    np.testing.assert_allclose(
        _area(points, cells, k), section * UM**2, rtol=1e-12, atol=0
    )
    # one triangle per face: 2 x 2 hexahedra of the lowest layer (or its wall)
    assert len(cells) % 4 == 0


def test_an_interface_face_is_drawn_from_the_region_alone_or_below(mesh):
    z = float(mesh.nodes[np.isclose(mesh.nodes[:, 2], 0.5 * UM), 2][0])
    field = _step(mesh)
    both = _cut_of(field, "z", z, n=2)
    upper = _cut_of(field, "z", z, n=2, names=("nitride",))
    # both layers drawn: from below (value 1); the upper layer alone: from above
    tol = _atol(np.array([3.0]))
    np.testing.assert_allclose(_values(both), 1.0, rtol=0, atol=tol)
    np.testing.assert_allclose(_values(upper), 3.0, rtol=0, atol=tol)
    assert set(upper[3]["region"]) == {mesh.region("nitride").tag}
    assert len(upper[1]) == len(both[1])
    np.testing.assert_allclose(
        _area(*upper[:2], 2), WIDTH * DEPTH * UM**2, rtol=1e-12, atol=0
    )


# 2. interface


def test_an_interface_is_sharp(mesh):
    field = _step(mesh)
    points, _, _, cell_data = sample = _cut_of(field, "y", 1.3 * UM, n=2)
    values = _values(sample)
    interface = np.abs(points[:, 2] - 0.5 * UM) < 16 * EPS * SIZE
    # the cut crosses the interface: points of the two layers sit on it, each
    # with its own side's exact constant, the jump not averaged
    tol = _atol(values)
    on = values[interface]
    assert np.isclose(on, 1.0, rtol=0, atol=tol).any()
    assert np.isclose(on, 3.0, rtol=0, atol=tol).any()
    margin = 16 * EPS * SIZE  # round-off of a point's coordinate (see above)
    below, above = points[:, 2] < 0.5 * UM - margin, points[:, 2] > 0.5 * UM + margin
    np.testing.assert_allclose(values[below], 1.0, rtol=0, atol=tol)
    np.testing.assert_allclose(values[above], 3.0, rtol=0, atol=tol)
    assert set(cell_data["region"]) == set(_tags(mesh))


def test_regions_keep_the_asked_layer(mesh):
    ax = plt.figure().subplots()
    artist = gfem.plot.field(_step(mesh), ax=ax, y=1.3 * UM, regions="nitride")
    np.testing.assert_allclose(
        np.asarray(artist.get_array()), 3.0, rtol=0, atol=_atol(np.array([3.0]))
    )


# 3. drawing


@pytest.mark.parametrize(
    ("axis", "columns", "labels"),
    [("z", (0, 1), "xy"), ("x", (1, 2), "yz"), ("y", (0, 2), "xz")],
)
def test_the_drawn_axes_are_right_handed_and_labelled(mesh, axis, columns, labels):
    field = _h1(mesh)
    c = {"x": 1.1, "y": 1.3, "z": 0.3}[axis] * UM
    ax = plt.figure().subplots()
    artist = gfem.plot.field(field, ax=ax, **{axis: c})
    points, cells, _, _ = _cut_of(field, axis, c, n=4)
    triangulation = artist._triangulation
    # the drawn coordinates are the sample's columns, copied (no new arithmetic)
    np.testing.assert_array_equal(triangulation.x, points[:, columns[0]])
    np.testing.assert_array_equal(triangulation.y, points[:, columns[1]])
    assert len(artist.get_paths()) == len(cells)
    assert ax.get_xlabel().startswith(f"{labels[0]} (")
    assert ax.get_ylabel().startswith(f"{labels[1]} (")
    assert ax.get_aspect() == 1.0


def test_the_drawn_values_are_the_sample_values(mesh):
    field = _h1(mesh)
    artist = gfem.plot.field(field, ax=plt.figure().subplots(), z=0.3 * UM)
    sample = _cut_of(field, "z", 0.3 * UM, n=4)
    # a real field is drawn as its values (kind "signed": no transformation)
    np.testing.assert_array_equal(np.asarray(artist.get_array()), _values(sample))


def test_a_complex_field_is_drawn_with_its_phase(mesh):
    field = _h1(mesh, complex_=True)
    ax = plt.figure().subplots()
    artist = gfem.plot.field(field, ax=ax, z=0.3 * UM, phase=0.0)
    sample = _cut_of(field, "z", 0.3 * UM, n=4)
    np.testing.assert_allclose(
        np.asarray(artist.get_array()),
        _values(sample).real,
        rtol=0,
        atol=4 * EPS * np.abs(_values(sample)).max(),
    )


def test_component_z_and_magnitude_of_a_vector_field(mesh):
    field = _hcurl(mesh)
    ax = plt.figure().subplots()
    c = 0.3 * UM
    sample = _cut_of(field, "z", c, n=2)
    vector = sample[2]["E"]
    assert vector.shape[1] == 3
    inside = _interior(field, "z", c, n=2)
    # the exact value at points strictly inside their tetrahedron: Field.at
    # locates the same element; both evaluate one basis, so they differ by the
    # barycentric round-off (~50 eps of an element map) times the field's size
    tol = 1e3 * EPS * float(np.abs(vector).max())
    np.testing.assert_allclose(
        vector[inside], np.asarray(field.at(sample[0][inside])), rtol=0, atol=tol
    )
    for component, expected in (
        ("z", vector[:, 2]),
        ("x", vector[:, 0]),
        ("magnitude", np.linalg.norm(vector, axis=1)),
    ):
        artist = gfem.plot.field(field, ax=ax, z=c, subdivisions=2, component=component)
        np.testing.assert_allclose(
            np.asarray(artist.get_array()),
            expected,
            rtol=0,
            atol=4 * EPS * float(np.abs(vector).max()),
        )
    with pytest.raises(ValueError, match="component"):
        gfem.plot.field(field, ax=ax, z=c)
    with pytest.raises(ValueError, match="drop component"):
        gfem.plot.field(_h1(mesh), ax=ax, z=c, component="z")


# 4. recovered and split fields


def test_a_recovered_field_is_read_from_its_components(mesh):
    field = _h1(mesh, complex_=True)
    recovered = field.recovered()
    sample = _cut_of(recovered, "x", 1.1 * UM, n=2)
    values = _values(sample)
    inside = _interior(field, "x", 1.1 * UM, n=2)
    expected = np.asarray(recovered.at(sample[0][inside]))
    # one recovered polynomial per element, read through two barycentric
    # computations: a few hundred eps of the field's size
    np.testing.assert_allclose(values[inside], expected, rtol=0, atol=_atol(values))
    # a P2 field lies in the recovery space (a sparse solve's round-off, 1e-9
    # of its size, bounds the distance to the solved field)
    np.testing.assert_allclose(
        values, (1 - 2j) * _poly(*sample[0].T), rtol=0, atol=1e-9 * np.abs(values).max()
    )


def test_a_recovered_vector_field_is_drawn(mesh):
    recovered = _hcurl(mesh).recovered()
    artist = gfem.plot.field(
        recovered, ax=plt.figure().subplots(), y=1.3 * UM, component="magnitude"
    )
    assert np.isfinite(np.asarray(artist.get_array())).all()


def test_a_split_field_is_the_sum_of_its_parts(mesh):
    a, b = _h1(mesh), _h1(mesh, scale=-0.5)
    split = gfem.SplitField((a, b))
    values = _values(_cut_of(split, "z", 0.3 * UM))
    reference = _values(_cut_of(a, "z", 0.3 * UM)) + _values(_cut_of(b, "z", 0.3 * UM))
    np.testing.assert_allclose(
        values, reference, rtol=0, atol=4 * EPS * np.abs(values).max()
    )
    artist = gfem.plot.field(
        split, ax=plt.figure().subplots(), z=0.3 * UM, subdivisions=2
    )
    assert len(artist.get_array()) == len(values)


# 5. symmetry


def test_a_perpendicular_plane_unfolds_the_cut(mesh):
    plane = gfem.SymmetryPlane("x", "PMC", position=0.0)
    field = _h1(mesh, ((plane, 1),))
    bare = _cut_of(_h1(mesh), "z", 0.3 * UM)
    sample = _cut_of(field, "z", 0.3 * UM)
    assert len(sample[1]) == 2 * len(bare[1])
    assert sample[0][:, 0].min() < 0 < sample[0][:, 0].max()
    # the unfolded cut equals the full device's field read with `at` (which
    # folds the point back): H1 is continuous, so every point is a fair read
    tol = _atol(_values(sample))
    np.testing.assert_allclose(
        _values(sample), np.asarray(field.at(sample[0])), rtol=0, atol=tol
    )


def test_a_parallel_plane_gives_the_mirror_cut_on_the_far_side(mesh):
    plane = gfem.SymmetryPlane("z", "PMC", position=0.0)
    field = _h1(mesh, ((plane, 1),))
    near = _cut_of(field, "z", 0.3 * UM)
    far = _cut_of(field, "z", -0.3 * UM)
    bare = _cut_of(_h1(mesh), "z", 0.3 * UM)
    # the meshed side is unchanged (its mirror image lies at -0.3 um, dropped),
    # the far side is the mirror image of the meshed cut at +0.3 um
    assert len(near[1]) == len(far[1]) == len(bare[1])
    np.testing.assert_allclose(near[0][:, 2], 0.3 * UM, rtol=0, atol=16 * EPS * SIZE)
    np.testing.assert_allclose(far[0][:, 2], -0.3 * UM, rtol=0, atol=16 * EPS * SIZE)
    tol = _atol(_values(far))
    np.testing.assert_allclose(
        _values(far), np.asarray(field.at(far[0])), rtol=0, atol=tol
    )
    ax = plt.figure().subplots()
    gfem.plot.field(field, ax=ax, z=-0.3 * UM)


def test_a_cut_on_a_parallel_plane_is_drawn_once(mesh):
    # the mirror image of the cut across the plane it lies on is the cut itself
    plane = gfem.SymmetryPlane("z", "PMC", position=0.0)
    field = _h1(mesh, ((plane, 1),))
    bare = _cut_of(_h1(mesh), "z", 0.0)
    sample = _cut_of(field, "z", 0.0)
    assert len(sample[1]) == len(bare[1])
    assert len(sample[0]) == len(bare[0])
    # the values are the meshed side's
    tol = _atol(_values(sample))
    np.testing.assert_allclose(
        _values(sample), np.asarray(field.at(sample[0])), rtol=0, atol=tol
    )
    # the outline and the arrows follow
    tags = _tags(mesh)
    outlined = _cut.sample(field, "z", 0.0, 2, tags, outline=True)
    reference = _cut.sample(_h1(mesh), "z", 0.0, 2, tags, outline=True)
    assert len(outlined[4]) == len(reference[4])
    found = _cut.centroids(field, "z", 0.0, tags)
    assert len(found[0]) == len(_cut.centroids(_h1(mesh), "z", 0.0, tags)[0])


def test_a_section_through_a_vertex_averages_its_distinct_corners():
    # the plane z = 0 through the vertex (0, 0, 0) of a tetrahedron with two
    # vertices below and one above: the four crossed edges give the corners
    # v, v, m, m' (v the vertex on the plane), whose distinct mean differs from
    # the mean with v counted twice
    from types import SimpleNamespace

    nodes = np.array([[0, 0, 0], [1, 0, -1], [0, 1, -1], [0.0, 0, 1]])
    tetra = SimpleNamespace(nodes=nodes, tetrahedra=np.array([[0, 1, 2, 3]]))
    bary = np.array(
        [
            [
                [1, 0, 0, 0],  # edge 1-0 at the vertex
                [1, 0, 0, 0],  # edge 2-0 at the vertex
                [0, 0.5, 0, 0.5],  # edge 1-3
                [0, 0, 0.5, 0.5],  # edge 2-3
            ]
        ],
        float,
    )
    located, points, _ = _cut._section_centroids(
        tetra, bary, np.array([4]), np.array([0]), (np.array([0, 0]), np.ones(2))
    )
    # distinct corners: v = e0, m = (e1 + e3) / 2, m' = (e2 + e3) / 2
    expected = (
        np.array([1, 0, 0, 0]) + np.array([0, 0.5, 0, 0.5]) + np.array([0, 0, 0.5, 0.5])
    ) / 3
    np.testing.assert_allclose(located.barycentric[0], expected, rtol=0, atol=4 * EPS)
    np.testing.assert_allclose(points[0], expected @ nodes, rtol=0, atol=4 * EPS)


def test_two_planes_unfold_in_both_ways(mesh):
    planes = (
        (gfem.SymmetryPlane("x", "PMC", position=0.0), 1),
        (gfem.SymmetryPlane("z", "PEC", position=0.0), 1),
    )
    field = _h1(mesh, planes)
    sample = _cut_of(field, "z", -0.3 * UM)
    assert len(sample[1]) == 2 * len(_cut_of(_h1(mesh), "z", 0.3 * UM)[1])
    np.testing.assert_allclose(
        _values(sample),
        np.asarray(field.at(sample[0])),
        rtol=0,
        atol=_atol(_values(sample)),
    )


# 6. refusals


def test_no_plane_or_two_planes_are_refused_naming_the_choices(mesh):
    field = _h1(mesh)
    ax = plt.figure().subplots()
    with pytest.raises(ValueError, match=r"exactly one of x=, y= or z="):
        gfem.plot.field(field, ax=ax)
    with pytest.raises(ValueError, match=r"exactly one of x=, y= or z="):
        gfem.plot.field(field, ax=ax, x=1e-6, z=3e-7)


def test_a_non_finite_position_is_refused(mesh):
    with pytest.raises(ValueError, match="finite"):
        gfem.plot.field(_h1(mesh), ax=plt.figure().subplots(), z=float("nan"))


def test_a_plane_on_a_2d_mesh_field_is_refused(tmp_path):
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, lambda _: "left", lambda _: "outer"))
    mesh2d = gfem.Mesh.from_gmsh(
        sm.write_msh22(tmp_path / "face.msh", face), length_unit="um"
    )
    _, fes, _ = fe_space(mesh2d, ("left",), (), "h1", 1)
    field = gfem.Field(
        coefficients=np.zeros(fes.ndof),
        mesh=mesh2d,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=1,
        support=("left",),
    )
    with pytest.raises(ValueError, match="2D mesh"):
        gfem.plot.field(field, ax=plt.figure().subplots(), x=1e-6)


def test_a_field_sample_refuses_the_plane(mesh):
    sample = gfem.sample(
        _h1(mesh),
        x=np.linspace(0.5, 3.5, 4) * UM,
        y=np.linspace(0.5, 2.5, 3) * UM,
        z=0.3 * UM,
    )
    with pytest.raises(ValueError, match="already chose its component and points"):
        gfem.plot.field(sample, ax=plt.figure().subplots(), z=0.3 * UM)


def test_a_plane_missing_the_support_names_the_span(mesh):
    with pytest.raises(ValueError, match="nothing to draw") as caught:
        gfem.plot.field(_h1(mesh), ax=plt.figure().subplots(), z=10 * UM)
    text = str(caught.value)
    assert "z=1e-05" in text
    assert "[0, 7.5e-07]" in text
    # a layer alone has its own, smaller span
    with pytest.raises(ValueError, match=r"\[5e-07, 7\.5e-07\]"):
        gfem.plot.field(
            _h1(mesh), ax=plt.figure().subplots(), z=0.3 * UM, regions="nitride"
        )


def test_shading_is_refused_on_a_cut(mesh):
    with pytest.raises(ValueError, match="shading"):
        gfem.plot.field(
            _h1(mesh), ax=plt.figure().subplots(), z=0.3 * UM, shading="flat"
        )


def test_a_cut_through_a_curved_element_is_refused():
    cell = gfem.Mesh.from_gmsh(DATA / "cell_order2.msh", length_unit="m")
    from gfem import _curved

    ball = cell.elements("ball")
    first = ball[_curved.curved_tetrahedra(cell)[ball]][0]
    # a plane through the middle of a bent tetrahedron of the ball
    z = float(cell.nodes[cell.tetrahedra[first], 2].mean())
    field = gfem.Field(
        coefficients=np.zeros(1),
        mesh=cell,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=1,
        support=("ball",),
    )
    with pytest.raises(gfem.CurvedMeshUnsupportedError, match="plane cut"):
        _cut.sample(field, "z", z, 2, [cell.region("ball").tag])


# 7. element edge overlay


def _section_edges(mesh, axis, c, names=SUPPORT):
    """The edges of the sections of the plane, by the tet-edge node pairs.

    A face of a cut tetrahedron meets the plane in a segment when two of its
    three edges cross it; the segment is keyed by those two node pairs, which
    two tetrahedra sharing the face agree on. A face is read on its own, so no
    diagonal of a quadrilateral section ever appears. Returns ``{key: face
    nodes}``.
    """
    k = "xyz".index(axis)
    nodes = np.asarray(mesh.nodes, float)
    tets = np.asarray(mesh.tetrahedra)[:, :4]
    tets = tets[np.isin(mesh._topology.volume_tags, _tags(mesh, names))]
    found = {}
    for tet in tets:
        for drop in range(4):
            face = np.delete(tet, drop)
            below = nodes[face, k] < c
            crossing = [
                tuple(sorted((face[a], face[b])))
                for a, b in ((0, 1), (1, 2), (2, 0))
                if below[a] != below[b]
            ]
            if len(crossing) == 2:
                found[frozenset(crossing)] = face
    return found


def _drawn_edges(field, axis, c, **kwargs):
    ax = plt.figure().subplots()
    gfem.plot.field(field, ax=ax, edges=True, **{axis: c}, **kwargs)
    from matplotlib.collections import LineCollection

    assert isinstance(ax.collections[-1], LineCollection)
    return ax, np.asarray(ax.collections[-1].get_segments())


@pytest.mark.parametrize(("axis", "c"), [("z", 0.3), ("x", 1.1), ("y", 1.3)])
def test_edges_count_the_polygon_edges_not_the_fan_diagonals(mesh, axis, c):
    _, segments = _drawn_edges(_h1(mesh), axis, c * UM)
    expected = _section_edges(mesh, axis, c * UM)
    assert len(segments) == len(expected)


def test_edges_default_off_and_the_map_is_returned(mesh):
    ax = plt.figure().subplots()
    gfem.plot.field(_h1(mesh), ax=ax, z=0.3 * UM)
    assert len(ax.collections) == 1
    ax = plt.figure().subplots()
    artist = gfem.plot.field(_h1(mesh), ax=ax, z=0.3 * UM, edges=True)
    assert ax.collections[0] is artist
    assert len(ax.collections) == 2


def test_edges_of_one_region(mesh):
    _, segments = _drawn_edges(_h1(mesh), "z", 0.3 * UM, regions="oxide")
    assert len(segments) == len(_section_edges(mesh, "z", 0.3 * UM, ("oxide",)))


def test_edges_of_a_perpendicular_symmetry_plane_are_drawn_once(mesh):
    plane = gfem.SymmetryPlane("x", "PMC", position=0.0)
    expected = _section_edges(mesh, "z", 0.3 * UM)
    on_plane = sum(
        np.all(np.asarray(mesh.nodes)[face, 0] == 0.0) for face in expected.values()
    )
    assert on_plane > 0
    _, segments = _drawn_edges(_h1(mesh, ((plane, 1),)), "z", 0.3 * UM)
    assert len(segments) == 2 * len(expected) - on_plane


def test_edges_of_the_mirror_cut_on_the_far_side(mesh):
    plane = gfem.SymmetryPlane("z", "PMC", position=0.0)
    _, segments = _drawn_edges(_h1(mesh, ((plane, 1),)), "z", -0.3 * UM)
    assert len(segments) == len(_section_edges(mesh, "z", 0.3 * UM))


def test_edges_of_a_plane_through_nodes_are_drawn(mesh):
    # z = 0.5 um is the interface: sections with coincident corners must not
    # leave zero-length segments
    _, segments = _drawn_edges(_h1(mesh), "z", 0.5 * UM)
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    assert len(segments) > 0
    assert lengths.min() > 1e-3 * UM
