r"""The kept fields of split symmetry planes against the full mirrored device.

A split model keeps one `gfem.SplitField` per column: the sum of one field per
parity sector, each read with its own walls. The reference is the full device
meshed by mirroring the half cell by cell, so both sides solve the same
discrete problem by different operation sequences.

Tolerances. A direct sparse solve of condition number $\kappa \lesssim 10^{6}$
(a few $10^{3}$ to $10^{4}$ on these 6-cell plates and small slabs) differs
between two operation sequences by $\kappa\epsilon \lesssim 2\times10^{-10}$
per entry, and a recombined column adds at most $2^m \le 8$ parts of weight at
most 1: ``RTOL = 1e-8`` leaves a margin of about 6 over that bound and about
six orders over the measured discrepancies (largest 2.4e-14 over C1 to C5;
every failure message quotes its own). The
absolute floor is ``RTOL`` times the largest reference entry, for the entries
that are zero by parity. The field readings add the same parts in another
order than the reference's single coefficient vector, so they take the same
bound.
"""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from slab2d import write_slab
from symmetry_cases import (
    PLATE_POINT,
    D,
    F,
    L,
    W,
    interior_point,
    plate_mesh,
    split_plate_model,
)

import gfem

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Y_PLATE = gfem.SymmetryPlane("y", "both", position=D / 2)
MOMENT = (1e-15, 2e-15, 3e-15)

#: Generic points of the plate (m): in no face of the structured mesh,
#: diagonals included. The mirror image through x = 0 and through
#: y = D / 2 of each is in a distinct cell of the full mesh, so that the split
#: field is read on both halves of every plane.
PLATE_POINTS = np.array(
    [
        (-0.173 * W, 0.37 * D, 0.61 * L),
        (0.173 * W, 0.37 * D, 0.61 * L),
        (-0.311 * W, 0.63 * D, 0.17 * L),
        (0.311 * W, 0.63 * D, 0.17 * L),
        (-0.137 * W, 0.41 * D, 0.29 * L),
        (0.137 * W, 0.41 * D, 0.29 * L),
    ]
)


def _worst(got, want):
    """The largest entry difference over the largest reference entry."""
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def _same(got, want, label, rtol=RTOL):
    want = np.asarray(want)
    np.testing.assert_allclose(
        np.asarray(got),
        want,
        rtol=rtol,
        atol=rtol * np.max(np.abs(want)),
        err_msg=f"{label}: max relative discrepancy {_worst(got, want):.2e}",
    )


def _walls(field):
    """The wall of each part on each of its planes, in the parts' order."""
    return [
        tuple(plane.wall for plane, _ in part._symmetry_planes) for part in field.parts
    ]


# --- C1: the plate, port and source columns, x and x-and-y planes ------------------


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split_fields")
    full = plate_mesh(folder / "full.msh")
    for point in PLATE_POINTS:
        interior_point(full, point)
    dipole = gfem.ElectricDipole("d", position=PLATE_POINT, moment=MOMENT)
    problem = gfem.Driven(F, sources=[dipole], keep_fields=True)
    reference = gfem.solve(
        split_plate_model(full, (), dipole=PLATE_POINT), problem, options=OPTIONS
    )
    out = {"reference": reference, "problem": problem, "folder": folder}
    for key, half_y, planes in (
        ("half", False, (BOTH_X,)),
        ("quarter", True, (BOTH_X, BOTH_Y_PLATE)),
    ):
        mesh = plate_mesh(folder / f"{key}.msh", half_x=True, half_y=half_y)
        model = split_plate_model(mesh, planes, dipole=PLATE_POINT)
        out[key] = gfem.solve(model, problem, options=OPTIONS)
    return out


@pytest.mark.parametrize("key", ["half", "quarter"])
@pytest.mark.parametrize("column", ["p1", "p2", "d"])
def test_c1_port_and_source_fields_equal_the_full_plates_on_both_halves(
    plates, key, column
):
    result, reference = plates[key], plates["reference"]
    assert result.kept == reference.kept
    for frequency in F:
        field = result.e_field(frequency, column)
        want = np.asarray(reference.e_field(frequency, column).at(PLATE_POINTS))
        assert isinstance(field, gfem.SplitField)
        # the field is not trivially zero at the points
        assert np.max(np.abs(want)) > 0.0
        _same(field.at(PLATE_POINTS), want, f"{key} {column} E at {frequency:g} Hz")
        _same(
            field.b().at(PLATE_POINTS),
            reference.e_field(frequency, column).b().at(PLATE_POINTS),
            f"{key} {column} B at {frequency:g} Hz",
        )


def test_c1_the_parts_are_the_sectors_in_order_and_one_part_is_not_the_field(plates):
    half = plates["half"].e_field(F[0], "d")
    # PMC before PEC, x most significant
    assert _walls(half) == [("PMC",), ("PEC",)]
    quarter = plates["quarter"].e_field(F[0], "d")
    assert _walls(quarter) == [
        ("PMC", "PMC"),
        ("PMC", "PEC"),
        ("PEC", "PMC"),
        ("PEC", "PEC"),
    ]
    # an off-plane dipole radiates into the odd sectors too: the even part
    # alone misses the full field by far more than the round-off bound
    want = np.asarray(plates["reference"].e_field(F[0], "d").at(PLATE_POINTS))
    alone = np.asarray(half.parts[0].at(PLATE_POINTS))
    assert _worst(alone, want) > 1e-3


def test_c1_a_port_lives_in_the_sectors_that_hold_its_mode(plates):
    # the plate's TEM mode is even in x and odd in y: one sector holds each
    # port, with weight 1
    assert _walls(plates["half"].e_field(F[0], "p1")) == [("PMC",)]
    assert _walls(plates["quarter"].e_field(F[0], "p1")) == [("PMC", "PEC")]
    # the labels follow the full device's order: frequency-major, ports, source
    assert [label for _, label in plates["half"].kept] == ["p1", "p2", "d"] * 2


# --- C2: the T splitter, the side port and its image --------------------------------


@pytest.fixture(scope="module")
def tee(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split_fields_tee")
    full = plate_mesh(folder / "full.msh", side=True)
    half = plate_mesh(folder / "half.msh", half_x=True, side=True)
    problem = gfem.Driven(F, keep_fields=True)
    reference = gfem.solve(
        split_plate_model(full, (), side=True), problem, options=OPTIONS
    )
    result = gfem.solve(
        split_plate_model(half, (BOTH_X,), side=True), problem, options=OPTIONS
    )
    return {"reference": reference, "result": result}


@pytest.mark.parametrize(
    ("column", "renamed"),
    [("p1", "p1"), ("p2", "p2"), ("out", "out"), ("out~x", "out_m")],
)
def test_c2_t_splitter_fields_of_the_side_port_and_its_image_equal_the_full_plates(
    tee, column, renamed
):
    result, reference = tee["result"], tee["reference"]
    assert [label for _, label in result.kept][:4] == ["p1", "p2", "out", "out~x"]
    for frequency in F:
        field = result.e_field(frequency, column)
        want = np.asarray(reference.e_field(frequency, renamed).at(PLATE_POINTS))
        assert np.max(np.abs(want)) > 0.0
        _same(field.at(PLATE_POINTS), want, f"{column} E at {frequency:g} Hz")
    # the image column is the meshed port's sector field times parity / orbit:
    # the even part is shared, the odd part has the opposite sign
    even = result.e_field(F[0], "out").parts
    image = result.e_field(F[0], "out~x").parts
    assert _walls(result.e_field(F[0], "out")) == [("PMC",), ("PEC",)]
    point = PLATE_POINTS[:1]
    np.testing.assert_allclose(
        np.asarray(image[0].at(point)),
        np.asarray(even[0].at(point)),
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(np.asarray(even[0].at(point)))),
    )
    np.testing.assert_allclose(
        np.asarray(image[1].at(point)),
        -np.asarray(even[1].at(point)),
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(np.asarray(even[1].at(point)))),
    )


# --- C3: adaptive sweeps -------------------------------------------------------------

ADAPTIVE = gfem.SolverOptions(order=1, linear_solver="direct")
GRID = tuple(float(f) for f in np.linspace(1.5e12, 2.0e12, 9))


def test_c3_adaptive_split_fields_match_the_uniform_sweep_and_are_reduced(plates):
    # Each sector's reduced model reproduces its uniform solve to the adaptive
    # tolerance in the field (a relative l2 error), and a split column adds at
    # most 2^m parts of weight at most 1, so the readings agree within about
    # the tolerance times a modest factor: 10 * tolerance, as for the S entries
    # of the adaptive split sweep. Measured worst 4.7e-10, far under the bound:
    # the bound is the contract, not the observed error.
    half = plate_mesh(plates["folder"] / "half.msh", half_x=True)
    model = split_plate_model(half, (BOTH_X,), dipole=PLATE_POINT)
    dipole = gfem.ElectricDipole("d", position=PLATE_POINT, moment=MOMENT)
    kwargs = {"sources": [dipole], "keep_fields": True}
    uniform = gfem.solve(model, gfem.Driven(GRID, **kwargs), options=ADAPTIVE)
    adaptive = gfem.solve(
        model, gfem.Driven(GRID, sweep="adaptive", **kwargs), options=ADAPTIVE
    )
    bound = 10 * ADAPTIVE.adaptive_tolerance
    assert adaptive.kept == uniform.kept
    worst = 0.0
    for (frequency, label), got, want in zip(
        adaptive.kept, adaptive.e_fields, uniform.e_fields, strict=True
    ):
        assert all(part._reduced for part in got.parts)
        assert not any(part._reduced for part in want.parts)
        error = _worst(got.at(PLATE_POINTS), want.at(PLATE_POINTS))
        worst = max(worst, error)
        assert error <= bound, (
            f"{label} at {frequency:g} Hz: {error:.2e} above 10 * tolerance = "
            f"{bound:.1e}"
        )
    assert worst > 0.0  # the sweep is not a copy of the uniform one


# --- C4: a 2D slab, Ez and Hz, port driven --------------------------------------------

THICK, CLEAR, LENGTH = 0.4, 0.6, 0.8  # um
CENTRE = LENGTH / 2 * 1e-6  # m
#: Generic points (m) of the slab: x on both sides of x = LENGTH / 2, y on both
#: sides of y = 0; none lies on an edge of the structured triangulation.
SLAB_POINTS = np.array(
    [
        (0.151e-6, -0.137e-6),
        (0.151e-6, 0.137e-6),
        (0.263e-6, -0.331e-6),
        (0.263e-6, 0.331e-6),
        (0.537e-6, -0.137e-6),
        (0.649e-6, 0.331e-6),
    ]
)


def _interior_2d(mesh, points, margin=1e-3):
    """Assert each point lies strictly inside one triangle of a 2D mesh."""
    nodes = np.asarray(mesh.imported_nodes, float)[:, :2]
    corners = nodes[np.asarray(mesh.volume_elements)]  # (n, 3, 2)
    edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    for point in points:
        w = np.linalg.solve(edges, (point - corners[:, 0])[..., None])
        bary = np.concatenate([1.0 - w.sum(axis=1), w[..., 0]], axis=1)
        inside = np.flatnonzero(bary.min(axis=1) >= -1e-12)
        assert len(inside) == 1, f"{point!r} lies on an edge"
        assert bary[inside[0]].min() >= margin, f"{point!r} is near an edge"


def _slab_model(mesh, planes, ports):
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=12.0),
            "clad": gfem.Material(eps_r=2.1),
        },
        ports=ports,
        symmetry_planes=planes,
    )


def _line_port(name, surface, x):
    return gfem.WavePort(name, surface, mode=1, polarity=((x, 0.0), "+z"))


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("quarter", [False, True], ids=["x", "x-and-y"])
def test_c4_slab_fields_of_the_port_and_its_image_equal_the_full_slabs(
    tmp_path, polarization, quarter
):
    from scipy.constants import c

    frequency = c / 1.55e-6
    kwargs = {
        "thick": THICK,
        "clear": CLEAR,
        "h_core": 0.1,
        "h_clad": 0.3,
        "length": LENGTH,
        "n_x": 4,
        "mirror": True,
        "mirror_x": True,
    }
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    problem = gfem.Driven([frequency], polarization=polarization, keep_fields=True)
    full = gfem.Mesh.from_gmsh(
        write_slab(tmp_path / "full.msh", **kwargs), length_unit="um"
    )
    half = gfem.Mesh.from_gmsh(
        write_slab(tmp_path / "half.msh", half_x=True, half=quarter, **kwargs),
        length_unit="um",
    )
    _interior_2d(full, SLAB_POINTS)
    planes = (gfem.SymmetryPlane("x", "both", position=CENTRE),)
    if quarter:
        planes = tuple(
            sorted((*planes, gfem.SymmetryPlane("y", "both")), key=lambda p: p.axis)
        )
    x_far = LENGTH * 1e-6
    reference = gfem.solve(
        _slab_model(
            full,
            (),
            [_line_port("p1", "port1", 0.0), _line_port("p2", "port2", x_far)],
        ),
        problem,
        options=options,
    )
    result = gfem.solve(
        _slab_model(half, planes, [_line_port("p1", "port1", 0.0)]),
        problem,
        options=options,
    )
    read = "h_field" if polarization == "Hz" else "e_field"
    other = "e_field" if polarization == "Hz" else "h_field"
    unfilled = "e_fields" if polarization == "Hz" else "h_fields"
    assert len(getattr(result, unfilled)) == 0
    for column, renamed in (("p1", "p1"), ("p1~x", "p2")):
        field = getattr(result, read)(frequency, column)
        assert isinstance(field, gfem.SplitField)
        assert field.quantity == polarization
        want = np.asarray(getattr(reference, read)(frequency, renamed).at(SLAB_POINTS))
        assert np.max(np.abs(want)) > 0.0
        _same(
            field.at(SLAB_POINTS),
            want,
            f"{polarization} {'quarter' if quarter else 'half'} slab {column}",
        )
    with pytest.raises(ValueError, match="solved"):
        getattr(result, other)(frequency, "p1")


# --- C5: exports ---------------------------------------------------------------


def _cells(sample):
    """``(centroids, vertices per cell, point data per cell vertex)`` of a sample."""
    points, cells, data, _ = sample
    vertices = points[cells]  # (n_cells, 4, 3)
    return vertices.mean(axis=1), vertices, {k: v[cells] for k, v in data.items()}


def _match(split, full, label):
    """The full sample's cell data aligned to the split sample's cells, by geometry.

    Matches each split cell to the full cell with the same centroid and its
    vertices to the same coordinates (the exporter samples each cell on its
    own, so a vertex belongs to one cell).
    """
    centroids, vertices, data = _cells(split)
    full_centroids, full_vertices, full_data = _cells(full)
    distance, index = cKDTree(full_centroids).query(centroids)
    # the centroids agree to the rounding of a reflection (1e-21 m at 1e-5 m);
    # the cells are 1e-6 m across
    assert distance.max() < 1e-12, f"{label}: a cell has no twin in the full mesh"
    assert len(set(index.tolist())) == len(index), f"{label}: two cells share a twin"
    twin = full_vertices[index]
    # vertex k of a split cell is the twin's nearest vertex
    gap = np.linalg.norm(vertices[:, :, None, :] - twin[:, None, :, :], axis=-1)
    order = gap.argmin(axis=2)  # (n_cells, 4)
    assert gap.min(axis=2).max() < 1e-12, f"{label}: a vertex has no twin"
    aligned = {
        k: np.take_along_axis(
            full_data[k][index],
            order[..., None] if full_data[k].ndim == 3 else order,
            axis=1,
        )
        for k in full_data
    }
    return data, aligned


@pytest.mark.parametrize("key", ["half", "quarter"])
def test_c5_unfolded_export_equals_the_full_plates_at_the_shared_points(plates, key):
    field = plates[key].e_field(F[0], "d")
    want = plates["reference"].e_field(F[0], "d")
    mesh = field.to_meshio(unfold=True)
    reference = want.to_meshio()
    assert set(mesh.point_data) == set(reference.point_data) == {"E_real", "E_imag"}
    # every cell of the full plate is a cell of the unfolded export
    assert len(mesh.cells[0].data) == len(reference.cells[0].data)
    got, aligned = _match(
        (
            mesh.points,
            mesh.cells[0].data,
            mesh.point_data,
            {},
        ),
        (
            reference.points,
            reference.cells[0].data,
            reference.point_data,
            {},
        ),
        key,
    )
    for name in ("E_real", "E_imag"):
        _same(got[name], aligned[name], f"{key} unfolded {name}")
    assert np.max(np.abs(aligned["E_real"])) > 0.0


@pytest.mark.parametrize("key", ["half", "quarter"])
def test_c5_the_meshed_export_is_the_sum_of_the_parts_samples(plates, key):
    field = plates[key].e_field(F[0], "d")
    meshed = field.to_meshio(unfold=False)
    assert "image" not in meshed.cell_data
    parts = [part.to_meshio(unfold=False) for part in field.parts]
    for name in ("E_real", "E_imag"):
        total = parts[0].point_data[name]
        for part in parts[1:]:
            total = total + part.point_data[name]
        # the same additions in the same order: bit for bit
        np.testing.assert_array_equal(meshed.point_data[name], total)
    # and the meshed cells carry the full plate's field there
    reference = plates["reference"].e_field(F[0], "d").to_meshio()
    got, aligned = _match(
        (meshed.points, meshed.cells[0].data, meshed.point_data, {}),
        (reference.points, reference.cells[0].data, reference.point_data, {}),
        key,
    )
    for name in ("E_real", "E_imag"):
        _same(got[name], aligned[name], f"{key} meshed {name}")


def test_c5_the_export_writes_one_file_of_the_unfolded_field(plates, tmp_path):
    import meshio

    field = plates["half"].e_field(F[0], "d")
    path = tmp_path / "field.vtu"
    field.to_vtu(path)
    back = meshio.read(path)
    expected = field.to_meshio()
    np.testing.assert_array_equal(
        back.point_data["E_real"], expected.point_data["E_real"]
    )
    assert len(back.cells[0].data) == len(expected.cells[0].data)
