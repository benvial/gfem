r"""`Field.recovered`: per-region smoothing of a solved field.

Cases are small: an exactly reproduced quadratic on a 2D mesh, the potential of
a two-dielectric plate stack (piecewise linear, so the solved field is exact and
the jump of the normal field at the interface is known), and an H(curl)
interpolant of a smooth field on the same stack, which carries a real
discretization error and a jump of its normal component across element faces.
"""

import dataclasses
from pathlib import Path

import jax
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine.fields import fe_space

UM = 1e-6

# --- 2D mesh of two areas ---------------------------------------------------------


def _area(c):
    return "left" if c[0] < 2 else "right"


def _outer(c):
    eps = 1e-9
    on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
    return "outer" if on else ""


@pytest.fixture(scope="module")
def mesh2d(tmp_path_factory):
    """A 4 um x 3 um rectangle of two areas, "left" (x < 2 um) and "right"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


def _quadratic(x, y):
    """A quadratic in the plane, x and y in m."""
    return (x / UM) ** 2 - 2 * (x / UM) * (y / UM) + 0.5 * (y / UM) ** 2 + x / UM - 3


def _scalar2d(mesh, support=("left", "right")):
    """The quadratic interpolated in P2 (exact), as a complex field."""
    built, fes, _ = fe_space(mesh, support, (), "h1", 2)
    gf = ngs.GridFunction(fes)
    gf.Set(_quadratic(ngs.x * built.scale, ngs.y * built.scale))
    return gfem.Field(
        coefficients=(1 - 2j) * gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=2,
        support=support,
    )


# --- 3D plate stack ---------------------------------------------------------------

LAYERS = (("oxide", 0.5), ("nitride", 0.25))
EPS = {"oxide": 3.9, "nitride": 7.5}


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "stack.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (2, 2, 1)))
    materials = {k: gfem.Material(eps_r=v) for k, v in EPS.items()}
    return gfem.Model(gfem.Mesh.from_gmsh(path), materials=materials)


@pytest.fixture(scope="module")
def e_field(stack):
    """E of the potential of the top plate at 1 V over a floating interface."""
    result = gfem.solve(
        stack,
        gfem.Electrostatic(terminals={"top": "top"}, ground="bottom"),
        options=gfem.SolverOptions(order=2),
    )
    return result.potential["top"].e()


def _smooth_hcurl(stack, k=0.5e6):
    r"""The interpolant in order-1 H(curl) of $E=(\cos ky, \sin kz, \sin kx)$, SI."""
    mesh = stack.mesh
    support = ("oxide", "nitride")
    built, fes, _ = fe_space(mesh, support, (), "hcurl", 1)
    s = built.scale
    x, y, z = ngs.x * s, ngs.y * s, ngs.z * s
    gf = ngs.GridFunction(fes)
    # engine value = SI value times the length unit (covariant, 1/length)
    gf.Set(s * ngs.CF((ngs.cos(k * y), ngs.sin(k * z), ngs.sin(k * x))))
    return gfem.Field(
        coefficients=gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=support,
    )


# 1. identity ---------------------------------------------------------------------


def test_recovering_an_h1_field_on_one_region_returns_it(mesh2d):
    field = _scalar2d(mesh2d, support=("left",))
    recovered = field.recovered()
    rng = np.random.default_rng(1)
    points = rng.uniform((0.1 * UM, 0.1 * UM), (1.9 * UM, 2.9 * UM), size=(40, 2))
    # The P2 field lies in the recovery space, so the projection returns it up to
    # the round-off of a sparse Cholesky solve: cond(M) of the hierarchical P2
    # mass matrix on ~1 um triangles is below 1e3, times eps = 2.2e-16 and the
    # field's size (<= 25 V/m times |1-2i|) gives ~1e-11 at worst; 1e-9 leaves
    # a factor 100 for the quadrature-rhs round-off.
    np.testing.assert_allclose(
        recovered.at(points), field.at(points), rtol=0, atol=1e-9
    )
    assert recovered.error_indicator < 1e-12  # sqrt of squared errors of ~1e-12
    assert recovered.order == 2
    assert (recovered.quantity, recovered.unit) == ("Ez", "V/m")
    assert recovered.field is field


def test_a_zero_field_has_a_zero_indicator(mesh2d):
    field = _scalar2d(mesh2d)
    zero = dataclasses.replace(field, coefficients=0 * field.coefficients)
    assert zero.recovered().error_indicator == 0.0


# 2. the interface jump survives --------------------------------------------------


def test_recovered_normal_field_keeps_the_permittivity_ratio(e_field):
    recovered = e_field.recovered()
    # points 0.05 um on each side of the oxide-nitride interface z = 0.5 um
    xy = np.array([[1.1, 0.9], [2.3, 1.7], [3.2, 0.4]]) * UM
    below = np.c_[xy, np.full(3, 0.45 * UM)]
    above = np.c_[xy, np.full(3, 0.55 * UM)]
    e_ox, e_nit = recovered.at(below)[:, 2], recovered.at(above)[:, 2]
    # D_n = eps E_n is continuous and the potential piecewise linear, so the
    # solved P2 field is exact: E_ox = V / (d_ox + d_nit eps_ox / eps_nit)
    d_ox, d_nit = 0.5 * UM, 0.25 * UM
    expected_ox = -1.0 / (d_ox + d_nit * EPS["oxide"] / EPS["nitride"])
    # The system is a well-conditioned P2 Laplacian (cond < 1e4 on 1 um cells)
    # solved directly and projected through a cond < 1e3 mass matrix: a relative
    # error below 1e4 * 1e3 * 2.2e-16 = 2.2e-9 at the very worst, 1e-8 is safe.
    np.testing.assert_allclose(e_ox, expected_ox, rtol=1e-8)
    np.testing.assert_allclose(e_ox / e_nit, EPS["nitride"] / EPS["oxide"], rtol=1e-8)
    assert recovered.error_indicator < 1e-8


# 3. averaging inside a region ----------------------------------------------------


def test_recovery_is_continuous_across_faces_inside_a_region(stack):
    k, h, a = 0.5e6, 1e-6, 1.0
    field = _smooth_hcurl(stack, k)
    recovered = field.recovered()
    # the interior plane x = 2 um is a face of the mesh; stay inside the oxide
    ys = np.array([0.4, 0.7, 1.1, 2.2]) * UM
    zs = np.array([0.15, 0.25, 0.35]) * UM
    yy, zz = np.meshgrid(ys, zs)
    delta = 1e-9
    left = np.c_[np.full(yy.size, 2 * UM - delta), yy.ravel(), zz.ravel()]
    right = left + np.array([2 * delta, 0, 0])
    jump_solved = np.abs(field.at(right)[:, 0] - field.at(left)[:, 0]).max()
    jump_recovered = np.abs(recovered.at(right) - recovered.at(left)).max()
    # The recovered field is continuous and piecewise linear, so its difference over
    # 2 delta is at most 2 delta |grad F*|. F* is within O(h) of the smooth field
    # F, whose gradient is below a k, and the projection's gradient error is
    # O(h |D^2 F|) <= h a k^2: the bound is 2 delta (a k + h a k^2) with a margin 2
    # for the constants of the O(h) terms.
    bound = 2 * 2 * delta * (a * k + h * a * k**2)
    assert jump_recovered <= bound
    # the interpolant's normal component jumps by a share of h |grad F|: far above
    assert jump_solved > 20 * bound
    assert 0 < recovered.error_indicator < 1
    assert np.isfinite(recovered.error_indicator)


# 4. shapes and dtypes ------------------------------------------------------------


def test_2d_scalar_reads_with_field_shapes_and_complex_dtype(mesh2d):
    field = _scalar2d(mesh2d)
    recovered = field.recovered()
    points = np.array([[0.5, 0.5], [3.1, 2.2], [1.7, 1.1]]) * UM
    values = recovered.at(points)
    assert values.shape == (3,)
    assert np.iscomplexobj(values)
    assert recovered.at(points[0]).shape == ()
    # exact P2 data in the recovery space again (see the identity test)
    np.testing.assert_allclose(values, field.at(points), rtol=0, atol=1e-9)


def test_2d_vector_reads_three_components_with_zero_z(mesh2d):
    built, fes, _ = fe_space(mesh2d, ("left", "right"), (), "hcurl", 1)
    gf = ngs.GridFunction(fes)
    gf.Set(ngs.CF((1.0, 2.0)))  # constant in the engine unit (um): SI = 1e6 (1, 2)
    field = gfem.Field(
        coefficients=gf.vec.FV().NumPy().copy(),
        mesh=mesh2d,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=("left", "right"),
    )
    recovered = field.recovered()
    points = np.array([[0.5, 0.5], [3.1, 2.2]]) * UM
    values = np.asarray(recovered.at(points))
    assert values.shape == (2, 3)
    assert np.asarray(recovered.at(points[0])).shape == (3,)
    # a constant is in the order-1 spaces; round-off as in the identity test
    # (cond < 1e3 times eps) on values of 1e6
    expected = np.array([1.0, 2.0, 0.0]) / built.scale
    np.testing.assert_allclose(values, np.tile(expected, (2, 1)), rtol=1e-10, atol=0)


def test_3d_vector_shapes(stack):
    recovered = _smooth_hcurl(stack).recovered()
    points = np.array([[1.1, 0.9, 0.2], [2.3, 1.7, 0.6]]) * UM
    assert recovered.at(points).shape == (2, 3)
    assert recovered.at(points[0]).shape == (3,)
    assert not np.iscomplexobj(recovered.at(points))


# 5. symmetry planes --------------------------------------------------------------


def test_far_side_point_reads_the_signed_image(stack):
    field = _smooth_hcurl(stack)
    plane = gfem.SymmetryPlane("x", "PEC", position=0.0)
    mirrored = dataclasses.replace(field, _symmetry_planes=((plane, 1),))
    recovered = mirrored.recovered()
    near = np.array([[0.7, 1.1, 0.2], [1.3, 2.2, 0.6]]) * UM
    far = near * np.array([-1.0, 1.0, 1.0])
    # E is odd under a PEC plane: the image is -R F(R x) with R flipping x, that
    # is (Fx, -Fy, -Fz). Both readings run the same component reads on the same
    # point, so they agree to round-off of one product.
    signs = np.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(
        recovered.at(far), signs * recovered.at(near), rtol=1e-14, atol=0
    )


# 6. refusals ---------------------------------------------------------------------


def test_traced_field_recovers_with_a_nan_indicator(stack):
    field = _smooth_hcurl(stack)
    box = {}

    def recover(c):
        done = dataclasses.replace(field, coefficients=c).recovered()
        box["done"] = done
        return done.at(_POINTS3)

    out = jax.jit(recover)(field.coefficients)
    assert np.isnan(box["done"].error_indicator)
    assert box["done"]._squares is None
    # the same host recovery: equal to the concrete one to round-off (the reads
    # differ by XLA fusion only, a few ulp of values of order 1)
    expected = field.recovered().at(_POINTS3)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-13)


def test_a_piece_across_ranks_is_refused(stack):
    from gfem import _mpi

    piece = dataclasses.replace(
        _smooth_hcurl(stack), _comm=_mpi.StaticComm(1, object())
    )
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        piece.recovered()
    assert caught.value.feature == "field_export"


# 7. gfem.sample ------------------------------------------------------------------


def test_sample_of_a_recovered_h1_field_equals_the_sample_of_the_field(mesh2d):
    field = _scalar2d(mesh2d)
    x = np.linspace(-1.0, 5.0, 13) * UM  # past both x ends: NaN there
    y = np.linspace(0.2, 2.8, 7) * UM
    smooth = gfem.sample(field.recovered(), x=x, y=y)
    direct = gfem.sample(field, x=x, y=y)
    assert smooth.values.shape == (7, 13)
    assert smooth.dims == ("y", "x")
    assert (smooth.quantity, smooth.unit) == ("Ez", "V/m")
    # the NaN mask is the field's: the same points are off the support
    np.testing.assert_array_equal(np.isnan(smooth.values), np.isnan(direct.values))
    assert np.isnan(smooth.values[:, 0]).all()
    assert np.isfinite(smooth.values[:, 3:10]).all()
    # exact P2 data is in the recovery space (the identity test above): the two
    # reads differ by the projection's round-off, cond < 1e3 times eps on
    # values of at most |(1 - 2j) * 30| ~ 70, so under 1e3 * 2.3e-16 * 70 ~ 2e-11
    np.testing.assert_allclose(smooth.values, direct.values, rtol=0, atol=1e-9)


def test_sample_of_a_recovered_scalar_options(mesh2d):
    recovered = _scalar2d(mesh2d).recovered()
    x = np.linspace(0.3, 3.7, 9) * UM
    y = np.linspace(0.3, 2.7, 5) * UM
    peak = gfem.sample(recovered, x=x, y=y, phase="peak")
    k = int(np.argmax(np.abs(peak.values)))
    big = peak.values.reshape(-1)[k]
    # the peak entry is real and positive by construction: a product by a
    # unit phasor, imaginary part under eps times the modulus
    assert big.real > 0
    assert abs(big.imag) <= 4 * np.finfo(float).eps * abs(big)
    magnitude = gfem.sample(recovered, x=x, y=y, component="magnitude")
    assert magnitude.quantity == "|Ez|"
    assert not np.iscomplexobj(magnitude.values)
    # abs of the same values: the same operation on the same inputs
    plain = gfem.sample(recovered, x=x, y=y)
    np.testing.assert_array_equal(magnitude.values, np.abs(plain.values))


def test_sample_of_a_recovered_vector_plane_and_line(stack):
    recovered = _smooth_hcurl(stack).recovered()
    x = np.linspace(0.2, 3.8, 6) * UM
    y = np.linspace(0.2, 2.8, 4) * UM
    plane = gfem.sample(recovered, x=x, y=y, z=0.3 * UM)
    assert plane.values.shape == (4, 6, 3)
    assert plane.dims == ("y", "x")
    line = gfem.sample(recovered, x=x, y=1.0 * UM, z=0.3 * UM, component="z")
    assert line.values.shape == (6,)
    assert line.quantity == "Ez"
    # the same points through at: one reader, so the same values
    xx, yy = np.meshgrid(x, y)
    pts = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.3 * UM)], axis=1)
    np.testing.assert_array_equal(
        plane.values.reshape(-1, 3), np.asarray(recovered.at(pts))
    )
    magnitude = gfem.sample(recovered, x=x, y=y, z=0.3 * UM, component="magnitude")
    assert magnitude.quantity == "|E|"
    # |F| = sqrt(sum F_i^2) of the same values, recomputed here: a few ulp
    np.testing.assert_allclose(
        magnitude.values,
        np.linalg.norm(plane.values, axis=-1),
        rtol=4 * np.finfo(float).eps,
        atol=0,
    )


def test_sample_of_a_recovered_vector_is_nan_off_the_support(stack):
    recovered = _smooth_hcurl(stack).recovered()
    x = np.linspace(-1.0, 5.0, 7) * UM  # the plate spans 0 to 4 um
    s = gfem.sample(recovered, x=x, y=1.0 * UM, z=0.3 * UM, component="magnitude")
    inside = (x >= 0) & (x <= 4 * UM)
    assert np.isnan(s.values[~inside]).all()
    assert np.isfinite(s.values[inside]).all()


def test_sample_of_a_recovered_field_refuses_a_frequency(mesh2d):
    recovered = _scalar2d(mesh2d).recovered()
    with pytest.raises(ValueError, match="frequency"):
        gfem.sample(recovered, x=np.array([0.5, 1.0]) * UM, y=UM, frequency=1e9)


def test_recovering_an_h1_field_on_a_curved_mesh_returns_it():
    # second-order (curved) tetrahedra: the copy into the component space must
    # stay exact where the Jacobian varies inside an element
    mesh = gfem.Mesh.from_gmsh(
        Path(__file__).parent / "data" / "octant_order2.msh", length_unit="m"
    )
    support = tuple(mesh.volumes)
    _, space, _ = fe_space(mesh, support, (), "h1", 2)
    rng = np.random.default_rng(3)
    field = gfem.Field(
        coefficients=rng.standard_normal(space.ndof),
        mesh=mesh,
        quantity="V",
        unit="V",
        space="h1",
        order=2,
        support=support,
    )
    recovered = field.recovered()
    # The field lies in the recovery space, so only the round-off of the mass
    # solves and quadrature remains: cond(M) of a curved hierarchical P2 mass
    # matrix stays below ~1e4, times eps = 2.2e-16 gives ~2e-12 relative; 1e-10
    # leaves a factor 50. A copy not exact on curved elements measured 5e-7 here.
    assert recovered.error_indicator < 1e-10


# 8. export to ParaView -------------------------------------------------------------


def _off_interface(points):
    """Mask of sampled points off the plate stack's interface z = 0.5 um.

    A sample on the interface carries the value of its own element's region, and
    `at` there picks one side, so those points are left out.
    """
    return np.abs(points[:, 2] - 0.5 * UM) > 1e-9 * UM


def test_recovered_to_meshio_point_data_equals_at_in_2d(mesh2d):
    recovered = _scalar2d(mesh2d).recovered()
    out = recovered.to_meshio()
    points = out.points
    assert out.cells[0].type == "triangle"
    # off the interface x = 2 um between the two areas, where `at` picks a side
    keep = np.abs(points[:, 0] - 2 * UM) > 1e-9 * UM
    expected = np.asarray(recovered.at(points[keep, :2]))
    # Both read the same recovered coefficients at the same points through the same
    # basis; the points differ by the round-off of barycentric weights (a few ulp
    # of coordinates of 1e-6 m, i.e. ~1e-22 m) and the values, of order 10, by
    # a few ulp: 1e-12 absolute is ~100 ulp of slack.
    np.testing.assert_allclose(
        out.point_data["Ez_real"][keep], expected.real, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        out.point_data["Ez_imag"][keep], expected.imag, rtol=0, atol=1e-12
    )
    assert set(out.cell_data) >= {"region", "entity"}


def test_recovered_to_meshio_vector_3d_equals_at(stack):
    recovered = _smooth_hcurl(stack).recovered()
    out = recovered.to_meshio()
    assert out.cells[0].type == "tetra"
    keep = _off_interface(out.points)
    expected = np.asarray(recovered.at(out.points[keep]))
    # The field has unit amplitude (V/m); same reasoning as in 2D: 1e-11 absolute
    # is ~1e5 ulp of slack for order-1 values read through different point sets.
    np.testing.assert_allclose(out.point_data["E"][keep], expected, rtol=0, atol=1e-11)
    assert out.point_data["E"].shape[1] == 3


def test_recovered_to_meshio_unfold_appends_signed_images(stack):
    field = _smooth_hcurl(stack)
    plane = gfem.SymmetryPlane("x", "PEC", position=0.0)
    recovered = dataclasses.replace(field, _symmetry_planes=((plane, 1),)).recovered()
    folded = recovered.to_meshio(unfold=False)
    full = recovered.to_meshio()
    assert len(full.points) == 2 * len(folded.points)
    assert "image" not in folded.cell_data
    assert set(np.unique(full.cell_data["image"][0])) == {0, 1}
    # nodes on the plane are duplicated, each copy carrying its own side's value, so
    # they are left out as well as the interface
    keep = _off_interface(full.points) & (np.abs(full.points[:, 0]) > 1e-9 * UM)
    assert (full.points[keep, 0] < 0).any()
    expected = np.asarray(recovered.at(full.points[keep]))
    np.testing.assert_allclose(full.point_data["E"][keep], expected, rtol=0, atol=1e-11)


def test_recovered_split_field_exports_the_sum_of_its_parts(stack):
    field = _smooth_hcurl(stack)
    plane = gfem.SymmetryPlane("x", "PEC", position=0.0)
    carried = dataclasses.replace(field, _symmetry_planes=((plane, 1),))
    recovered = gfem.SplitField((carried, carried)).recovered()
    out = recovered.to_meshio()
    single = carried.recovered().to_meshio()
    # the two parts are recovered by separate solves of the same local systems, each
    # accurate to ~1e-15 on values of order 1 (observed 1.3e-15): 1e-12 absolute
    np.testing.assert_allclose(
        out.point_data["E"], 2 * single.point_data["E"], rtol=0, atol=1e-12
    )


def test_recovered_to_vtu_round_trips(stack, tmp_path):
    import meshio

    recovered = _smooth_hcurl(stack).recovered()
    path = tmp_path / "recovered.vtu"
    recovered.to_vtu(path)
    back = meshio.read(path)
    expected = recovered.to_meshio()
    # the writer keeps float64 with 17 significant digits (or raw bytes): the
    # round trip is exact to 1 ulp, 2.2e-16 relative; allow 1e-15
    np.testing.assert_allclose(back.points, expected.points, rtol=1e-15, atol=0)
    np.testing.assert_allclose(
        back.point_data["E"], expected.point_data["E"], rtol=1e-15, atol=1e-300
    )
    np.testing.assert_array_equal(back.cells[0].data, expected.cells[0].data)


def test_recovered_export_refuses_a_piece_across_ranks(stack, tmp_path):
    from gfem import _mpi

    recovered = _smooth_hcurl(stack).recovered()
    piece = dataclasses.replace(
        recovered,
        field=dataclasses.replace(recovered.field, _comm=_mpi.StaticComm(1, object())),
    )
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        piece.to_meshio()
    assert caught.value.feature == "field_export"
    with pytest.raises(gfem.DistributedUnsupportedError):
        piece.to_vtu(tmp_path / "x.vtu")


# 9. gradients ----------------------------------------------------------------------

_POINTS3 = np.array([[1.1, 0.9, 0.2], [2.3, 1.7, 0.6], [3.2, 0.4, 0.4]]) * UM
_POINTS2 = np.array([[0.5, 0.5], [3.1, 2.2], [1.7, 1.1]]) * UM
# The recovery solves mass systems with cond(M) < 1e3 (see the identity test) and
# sums a few hundred terms: its relative round-off is below this.
_RECOVERY_EPS = 1e3 * np.finfo(float).eps


def _loss(field, points):
    """Sum of squared moduli of the recovered values, of real a and b: c = a + ib."""

    def loss(a, b):
        c = a + 1j * b if field.is_complex else a
        values = dataclasses.replace(field, coefficients=c).recovered().at(points)
        return (jax.numpy.abs(values) ** 2).sum()

    return loss


@pytest.mark.parametrize("which", ["scalar2d", "hcurl3d"])
def test_recovery_transpose_passes_the_dot_product_test(which, mesh2d, stack):
    field = _scalar2d(mesh2d) if which == "scalar2d" else _smooth_hcurl(stack)
    rng = np.random.default_rng(5)
    u = rng.standard_normal(field.coefficients.shape)

    def raw(c):
        """The stacked component coefficients of the recovery of c."""
        done = dataclasses.replace(field, coefficients=c).recovered()
        return jax.numpy.stack([k.coefficients for k in done._components])

    lu, pullback = jax.vjp(raw, jax.numpy.asarray(u))
    w = rng.standard_normal(lu.shape)
    (ltw,) = pullback(jax.numpy.asarray(w))
    left, right = float(np.sum(np.asarray(lu) * w)), float(np.dot(u, np.asarray(ltw)))
    # <Lu, w> and <u, L^T w> run the same sparse products in two orders of
    # summation: they differ by the recovery's round-off times |Lu| |w|.
    scale = np.linalg.norm(lu) * np.linalg.norm(w)
    assert abs(left - right) <= 50 * _RECOVERY_EPS * scale


@pytest.mark.parametrize("which", ["scalar2d", "hcurl3d", "split"])
def test_grad_matches_a_central_finite_difference(which, mesh2d, stack):
    if which == "scalar2d":
        field, points = _scalar2d(mesh2d), _POINTS2  # complex
    else:
        field, points = _smooth_hcurl(stack), _POINTS3
    if which == "split":
        plane = gfem.SymmetryPlane("x", "PEC", position=0.0)
        base = dataclasses.replace(field, _symmetry_planes=((plane, 1),))

        def loss(a, b):
            del b  # a real field
            parts = (
                dataclasses.replace(base, coefficients=a),
                dataclasses.replace(base, coefficients=2.0 * a + 0.5),
            )
            values = gfem.SplitField(parts).recovered().at(points)
            return (values**2).sum()
    else:
        loss = _loss(field, points)
    a0 = jax.numpy.asarray(np.real(field.coefficients))
    b0 = jax.numpy.asarray(np.imag(field.coefficients))
    ga, gb = jax.grad(loss, argnums=(0, 1))(a0, b0)
    rng = np.random.default_rng(7)
    da = rng.standard_normal(a0.shape)
    db = rng.standard_normal(b0.shape)
    # the loss is a quadratic form (or an affine map squared) of (a, b), so the
    # central difference is exact for any step: only round-off remains. The
    # difference f+ - f- of values of size f carries (f+ + f-) * eps_L, divided by
    # 2h; a large step shrinks that, so h scales the direction to |c|: the step
    # is 1 on a direction normalized to the norm of c.
    norm = np.linalg.norm(np.concatenate([np.real(a0), np.imag(b0)]))
    scale = norm / np.linalg.norm(np.concatenate([da, db]))
    da, db = da * scale, db * scale
    h = 1.0
    fp = float(loss(a0 + h * da, b0 + h * db))
    fm = float(loss(a0 - h * da, b0 - h * db))
    fd = (fp - fm) / (2 * h)
    exact = float(np.dot(np.asarray(ga), da) + np.dot(np.asarray(gb), db))
    bound = 50 * _RECOVERY_EPS * (fp + fm) / (2 * h)
    assert abs(fd - exact) <= bound


def test_jit_grad_equals_eager_grad_and_vmap_works(stack):
    field = _smooth_hcurl(stack)
    loss = _loss(field, _POINTS3)
    a0 = jax.numpy.asarray(field.coefficients)
    eager = jax.grad(loss)(a0, a0)
    jitted = jax.jit(jax.grad(loss))(a0, a0)
    # one host kernel, two XLA programs: they differ by the fusion of the reads
    # (a few ulp of the gradient's size)
    np.testing.assert_allclose(
        jitted, eager, rtol=0, atol=100 * np.finfo(float).eps * np.abs(eager).max()
    )
    batch = jax.numpy.stack([a0, 2 * a0])
    mapped = jax.vmap(lambda a: loss(a, a))(batch)
    # the loss is quadratic: the doubled coefficients give four times the value,
    # up to the round-off of the recovery
    np.testing.assert_allclose(mapped[1], 4 * mapped[0], rtol=50 * _RECOVERY_EPS)


def test_a_field_passed_through_jit_is_recovered_like_a_concrete_one(stack):
    # the mesh nodes are a traced leaf of the jitted field: the recovery reads
    # the topology and the imported nodes for its sizes, and the nodes as input
    field = _smooth_hcurl(stack)
    jitted = jax.jit(lambda g: g.recovered().at(_POINTS3))(field)
    expected = field.recovered().at(_POINTS3)
    # one host recovery, two XLA programs for the reads (as the test above)
    np.testing.assert_allclose(jitted, expected, rtol=0, atol=1e-13)


def test_recovery_has_no_gradient_with_respect_to_the_nodes(stack):
    field = _smooth_hcurl(stack)
    topology = field.mesh._topology

    def loss(nodes):
        moved = dataclasses.replace(
            field, mesh=gfem.Mesh.tree_unflatten(topology, (nodes,))
        )
        return jax.numpy.abs(moved.recovered().at(_POINTS3)).sum()

    with pytest.raises(gfem.NonDifferentiableError, match="field recovery") as caught:
        jax.grad(loss)(jax.numpy.asarray(field.mesh.nodes))
    assert "node" in str(caught.value)
