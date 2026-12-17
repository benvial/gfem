"""`gfem.plot.arrows` of a vector field of a 2D mesh or of a plane cut of a 3D one.

The fields are random coefficients of the engine's H(curl) space, so no solve
runs. Each arrow is compared with `Field.at` read at its own anchor, the centroid
of the element drawn (the vertex mean of a triangle of a 2D mesh, the vertex mean
of a section of the cut), and the counts and sizes with the mesh read directly.
"""

import dataclasses

import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine.fields import fe_space
from gfem.plot import _mesh

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # no display; before any pyplot import
import matplotlib.pyplot as plt  # noqa: E402

import gfem.plot  # noqa: E402
from gfem.plot._draw import REGISTRY  # noqa: E402

UM = 1e-6
OMEGA = 2 * np.pi * 1e9
EPS = np.finfo(float).eps
LAYERS = (("oxide", 0.5), ("nitride", 0.25))
SUPPORT3 = ("oxide", "nitride")
SUPPORT2 = ("left", "right")

pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _area(c):
    return "left" if c[0] < 2 else "right"


def _outer(c):
    eps = 1e-9
    on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
    return "outer" if on else ""


def _face(tmp_path_factory, nx, ny):
    edges = (np.linspace(0, 4, nx + 1), np.linspace(0, 3, ny + 1), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    """A 4 x 3 um rectangle of 4 x 3 squares (24 triangles), areas "left"/"right"."""
    return _face(tmp_path_factory, 4, 3)


@pytest.fixture(scope="module")
def fine(tmp_path_factory):
    """18 x 17 squares: 612 triangles, just above the 600 arrows of a picture."""
    return _face(tmp_path_factory, 18, 17)


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """A 4 x 3 x 0.75 um plate of two layers of 2 x 2 hexahedra."""
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (2, 2, 1)))
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _hcurl(mesh, support, *, complex_=True, seed=0, planes=(), quantity="E"):
    _, fes, _ = fe_space(mesh, support, (), "hcurl", 1)
    rng = np.random.default_rng(seed)
    coefficients = rng.normal(size=fes.ndof)
    if complex_:
        coefficients = coefficients + 1j * rng.normal(size=fes.ndof)
    return gfem.Field(
        coefficients=coefficients,
        mesh=mesh,
        quantity=quantity,
        unit="V/m",
        space="hcurl",
        order=1,
        support=support,
        omega=OMEGA if complex_ else None,
        _symmetry_planes=planes,
    )


def _ndof(mesh):
    return fe_space(mesh, SUPPORT2, (), "hcurl", 1)[1].ndof


def _atol(values):
    """Round-off of a degree-1 basis read at O(1) barycentrics, twice.

    The arrow is read through the cut sampler's barycentrics and `Field.at`
    locates the same point again: a few hundred machine epsilons of max|F|, and
    the phase rotation adds two roundings.
    """
    return 500 * EPS * float(np.max(np.abs(values)))


def _triangles(mesh, names=SUPPORT2):
    """Centroids (m) and areas (m^2) of the triangles of ``names``, from the mesh."""
    tags = [mesh.region(n).tag for n in names]
    tri = np.asarray(mesh.volume_elements)[:, :3]
    tri = tri[np.isin(mesh._topology.volume_tags, tags)]
    nodes = np.asarray(mesh.nodes, float)[:, :2]
    corner = nodes[tri]
    d1, d2 = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    return corner.mean(axis=1), 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def _rotate(values, phase):
    return np.real(values * np.exp(1j * phase))


def _uv(quiver):
    return np.asarray(quiver.U), np.asarray(quiver.V)


# 2D mesh


def test_one_arrow_per_triangle_at_its_centroid_with_the_in_plane_field(flat):
    field = _hcurl(flat, SUPPORT2)
    phase = 0.4
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots(), phase=phase)
    centroid, _ = _triangles(flat)
    offsets = np.asarray(quiver.get_offsets())
    assert len(offsets) == len(centroid) == 24
    # both sides sort triangles by their centroid: the order of a mesh is not
    # part of the contract
    order = np.lexsort(offsets.T)
    np.testing.assert_allclose(
        offsets[order],
        centroid[np.lexsort(centroid.T)],
        rtol=0,
        atol=16 * EPS * 4 * UM,  # the reference map and a vertex mean: ulps of 4 um
    )
    u, v = _uv(quiver)
    expected = np.asarray(field.at(offsets))
    np.testing.assert_allclose(
        u, _rotate(expected[:, 0], phase), rtol=0, atol=_atol(expected)
    )
    np.testing.assert_allclose(
        v, _rotate(expected[:, 1], phase), rtol=0, atol=_atol(expected)
    )


def test_a_real_field_draws_its_vector_and_is_static(flat):
    field = _hcurl(flat, SUPPORT2, complex_=False)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots())
    expected = np.asarray(field.at(np.asarray(quiver.get_offsets())))
    u, v = _uv(quiver)
    np.testing.assert_allclose(u, expected[:, 0], rtol=0, atol=_atol(expected))
    np.testing.assert_allclose(v, expected[:, 1], rtol=0, atol=_atol(expected))
    assert REGISTRY[quiver].update is None


def test_the_loop_update_sets_re_f_exp_i_phi(flat):
    field = _hcurl(flat, SUPPORT2)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots())
    expected = np.asarray(field.at(np.asarray(quiver.get_offsets())))
    drawn = REGISTRY[quiver]
    assert (drawn.kind, drawn.complex, drawn.phase) == ("signed", True, 0.0)
    assert drawn.limits is None
    drawn.update(quiver, 0.7)
    u, v = _uv(quiver)
    np.testing.assert_allclose(
        u, _rotate(expected[:, 0], 0.7), rtol=0, atol=_atol(expected)
    )
    np.testing.assert_allclose(
        v, _rotate(expected[:, 1], 0.7), rtol=0, atol=_atol(expected)
    )


def test_loop_animates_the_arrows_of_a_mesh_field(flat):
    field = _hcurl(flat, SUPPORT2)
    ax = plt.figure().subplots()
    quiver = gfem.plot.arrows(field, ax=ax)
    animation = gfem.plot.loop(quiver, frames=4)
    animation._func(1)  # a quarter period
    expected = np.asarray(field.at(np.asarray(quiver.get_offsets())))
    u, _ = _uv(quiver)
    np.testing.assert_allclose(
        u, _rotate(expected[:, 0], np.pi / 2), rtol=0, atol=_atol(expected)
    )


def test_the_longest_arrow_spans_1_6_median_element_sizes(flat):
    field = _hcurl(flat, SUPPORT2)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots())
    _, area = _triangles(flat)
    size = np.median(np.sqrt(2.0 * area))
    expected = np.asarray(field.at(np.asarray(quiver.get_offsets())))
    longest = np.max(np.hypot(np.abs(expected[:, 0]), np.abs(expected[:, 1])))
    length = longest / quiver.scale
    # an arrow of the period's longest, over the scale: quotients of O(1) numbers
    # computed in two ways, a few ulps; the 500 eps of `at` dominate
    np.testing.assert_allclose(length, 1.6 * size, rtol=1e-12, atol=0)
    # a frame never overshoots: |Re(F e^{i phi})| <= |F|
    for phase in (0.3, 1.9, 4.4):
        REGISTRY[quiver].update(quiver, phase)
        u, v = _uv(quiver)
        assert np.max(np.hypot(u, v)) <= quiver.scale * length * (1 + 1e-12)


def test_regions_keep_the_triangles_of_the_asked_region(flat):
    field = _hcurl(flat, SUPPORT2)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots(), regions="left")
    centroid, _ = _triangles(flat, ("left",))
    offsets = np.asarray(quiver.get_offsets())
    assert len(offsets) == len(centroid) == 12
    assert offsets[:, 0].max() < 2 * UM


def test_a_symmetry_plane_adds_the_mirror_images_with_their_signs(flat):
    plane = gfem.SymmetryPlane("x", "PMC", position=0.0)
    field = _hcurl(flat, SUPPORT2, planes=((plane, 1),))
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots())
    offsets = np.asarray(quiver.get_offsets())
    assert len(offsets) == 48
    assert offsets[:, 0].min() < 0 < offsets[:, 0].max()
    expected = np.asarray(field.at(offsets))
    u, v = _uv(quiver)
    np.testing.assert_allclose(u, np.real(expected[:, 0]), rtol=0, atol=_atol(expected))
    np.testing.assert_allclose(v, np.real(expected[:, 1]), rtol=0, atol=_atol(expected))


def test_a_recovered_vector_field_is_drawn(flat):
    recovered = _hcurl(flat, SUPPORT2).recovered()
    quiver = gfem.plot.arrows(recovered, ax=plt.figure().subplots())
    expected = np.asarray(recovered.at(np.asarray(quiver.get_offsets())))
    u, v = _uv(quiver)
    np.testing.assert_allclose(u, np.real(expected[:, 0]), rtol=0, atol=_atol(expected))
    np.testing.assert_allclose(v, np.real(expected[:, 1]), rtol=0, atol=_atol(expected))


def test_a_split_field_is_the_sum_of_its_parts(flat):
    a, b = _hcurl(flat, SUPPORT2, seed=1), _hcurl(flat, SUPPORT2, seed=2)
    split = gfem.SplitField((a, b))
    quiver = gfem.plot.arrows(split, ax=plt.figure().subplots())
    offsets = np.asarray(quiver.get_offsets())
    expected = np.asarray(a.at(offsets)) + np.asarray(b.at(offsets))
    u, _ = _uv(quiver)
    np.testing.assert_allclose(u, np.real(expected[:, 0]), rtol=0, atol=_atol(expected))


# thinning


@pytest.mark.parametrize(
    ("count", "kept"),
    [(1, 1), (24, 24), (600, 600), (601, 301), (612, 306), (1200, 600), (1201, 401)],
)
def test_thinning_keeps_every_ceil_n_over_600_th_element(count, kept):
    keep = _mesh._thin(count)
    assert len(keep) == kept
    assert keep[0] == 0
    stride = -(-count // 600)
    assert set(np.diff(keep)) <= {stride}


def test_above_600_elements_the_picture_is_thinned(fine):
    field = _hcurl(fine, SUPPORT2)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots())
    assert len(np.asarray(quiver.get_offsets())) == 306  # ceil(612 / 600) = 2


# cuts


def _cut_polygons(plate, axis, c, names=SUPPORT3):
    """The number of tetrahedra of ``names`` whose vertices straddle the plane."""
    k = "xyz".index(axis)
    tags = [plate.region(n).tag for n in names]
    tet = np.asarray(plate.tetrahedra)[:, :4]
    tet = tet[np.isin(plate._topology.volume_tags, tags)]
    s = np.asarray(plate.nodes, float)[tet][:, :, k] - c
    return int(np.sum((s.min(axis=1) < 0) & (s.max(axis=1) >= 0)))


@pytest.mark.parametrize(
    ("axis", "c", "columns"),
    [("z", 0.3, (0, 1)), ("x", 1.1, (1, 2)), ("y", 1.3, (0, 2))],
)
def test_a_cut_draws_one_arrow_per_section_with_the_in_plane_field(
    plate, axis, c, columns
):
    field = _hcurl(plate, SUPPORT3)
    phase = -0.9
    quiver = gfem.plot.arrows(
        field, ax=plt.figure().subplots(), phase=phase, **{axis: c * UM}
    )
    offsets = np.asarray(quiver.get_offsets())
    assert len(offsets) == _cut_polygons(plate, axis, c * UM)
    # an anchor lies inside its tetrahedron on the plane: a generic read of `at`
    points = np.empty((len(offsets), 3))
    points[:, columns[0]], points[:, columns[1]] = offsets[:, 0], offsets[:, 1]
    points[:, "xyz".index(axis)] = c * UM
    expected = np.asarray(field.at(points))
    u, v = _uv(quiver)
    np.testing.assert_allclose(
        u, _rotate(expected[:, columns[0]], phase), rtol=0, atol=_atol(expected)
    )
    np.testing.assert_allclose(
        v, _rotate(expected[:, columns[1]], phase), rtol=0, atol=_atol(expected)
    )
    REGISTRY[quiver].update(quiver, 1.1)
    u, v = _uv(quiver)
    np.testing.assert_allclose(
        u, _rotate(expected[:, columns[0]], 1.1), rtol=0, atol=_atol(expected)
    )


def test_a_cut_anchor_is_the_vertex_mean_of_its_section(plate):
    # z = 0.3 um cuts an 0.5 um layer of hexahedra split in tetrahedra: the
    # anchor of a triangle is the mean of its 3 corners, of a quadrilateral the
    # mean of its 4; either way it lies in the convex hull of the section
    field = _hcurl(plate, SUPPORT3)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots(), z=0.3 * UM)
    offsets = np.asarray(quiver.get_offsets())
    assert offsets[:, 0].min() > 0
    assert offsets[:, 0].max() < 4 * UM
    assert offsets[:, 1].min() > 0
    assert offsets[:, 1].max() < 3 * UM


def test_a_cut_longest_arrow_spans_1_6_median_section_sizes(plate):
    field = _hcurl(plate, SUPPORT3)
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots(), z=0.3 * UM)
    areas = np.asarray(
        gfem._cut.centroids(
            field, "z", 0.3 * UM, [plate.region(n).tag for n in SUPPORT3]
        )[3]
    )
    size = np.median(np.sqrt(2.0 * areas))
    # the plane z = const through the plate: the sections tile 4 x 3 um once
    np.testing.assert_allclose(areas.sum(), 12 * UM**2, rtol=1e-12, atol=0)
    # at phase 0 the arrows hold Re F: the period's longest is read from |F|
    expected = np.asarray(
        field.at(
            np.c_[
                np.asarray(quiver.get_offsets()),
                np.full(len(np.asarray(quiver.U)), 0.3 * UM),
            ]
        )
    )
    longest = np.max(np.hypot(np.abs(expected[:, 0]), np.abs(expected[:, 1])))
    np.testing.assert_allclose(longest / quiver.scale, 1.6 * size, rtol=1e-12, atol=0)


def test_a_cut_regions_and_symmetry(plate):
    plane = gfem.SymmetryPlane("x", "PMC", position=0.0)
    field = _hcurl(plate, SUPPORT3, planes=((plane, 1),))
    bare = gfem.plot.arrows(
        _hcurl(plate, SUPPORT3), ax=plt.figure().subplots(), z=0.3 * UM
    )
    quiver = gfem.plot.arrows(field, ax=plt.figure().subplots(), z=0.3 * UM)
    offsets = np.asarray(quiver.get_offsets())
    assert len(offsets) == 2 * len(np.asarray(bare.get_offsets()))
    expected = np.asarray(field.at(np.c_[offsets, np.full(len(offsets), 0.3 * UM)]))
    u, v = _uv(quiver)
    np.testing.assert_allclose(u, np.real(expected[:, 0]), rtol=0, atol=_atol(expected))
    np.testing.assert_allclose(v, np.real(expected[:, 1]), rtol=0, atol=_atol(expected))
    one = gfem.plot.arrows(
        _hcurl(plate, SUPPORT3),
        ax=plt.figure().subplots(),
        x=1.1 * UM,
        regions="nitride",
    )
    assert len(np.asarray(one.get_offsets())) == _cut_polygons(
        plate, "x", 1.1 * UM, ("nitride",)
    )


def test_a_recovered_cut_is_drawn(plate):
    recovered = _hcurl(plate, SUPPORT3).recovered()
    quiver = gfem.plot.arrows(recovered, ax=plt.figure().subplots(), y=1.3 * UM)
    assert np.isfinite(np.asarray(quiver.U)).all()


# refusals


def _refused(call, error=ValueError):
    with pytest.raises(error) as info:
        call()
    return str(info.value)


def test_refusals(flat, plate):
    ax = plt.figure().subplots()
    assert "drop them" in _refused(
        lambda: gfem.plot.arrows(_hcurl(flat, SUPPORT2), ax=ax, z=0.0)
    )
    assert "exactly one of x=, y= or z=" in _refused(
        lambda: gfem.plot.arrows(_hcurl(plate, SUPPORT3), ax=ax)
    )
    assert "gfem.plot.arrows draws a field of a 3D mesh" in _refused(
        lambda: gfem.plot.arrows(_hcurl(plate, SUPPORT3), ax=ax, x=1e-6, y=1e-6)
    )
    scalar = gfem.Field(
        coefficients=np.zeros(fe_space(flat, SUPPORT2, (), "h1", 1)[1].ndof),
        mesh=flat,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=1,
        support=SUPPORT2,
    )
    assert "scalar field" in _refused(lambda: gfem.plot.arrows(scalar, ax=ax))
    assert "no phase" in _refused(
        lambda: gfem.plot.arrows(
            _hcurl(flat, SUPPORT2, complex_=False), ax=ax, phase=0.1
        )
    )
    assert "every arrow is zero" in _refused(
        lambda: gfem.plot.arrows(
            dataclasses.replace(
                _hcurl(flat, SUPPORT2), coefficients=np.zeros(_ndof(flat), complex)
            ),
            ax=ax,
        )
    )


def test_a_sample_refuses_the_plane_and_regions():
    sample = gfem.FieldSample(
        values=np.ones((3, 4, 3)),
        x=np.linspace(0, 1, 4),
        y=np.linspace(0, 1, 3),
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="E",
        unit="V/m",
    )
    ax = plt.figure().subplots()
    for keyword in ({"z": 0.0}, {"x": 0.0}, {"regions": "left"}):
        assert "FieldSample already chose its points" in _refused(
            lambda keyword=keyword: gfem.plot.arrows(sample, ax=ax, **keyword)
        )
    assert len(np.asarray(gfem.plot.arrows(sample, ax=ax).get_offsets())) == 12
