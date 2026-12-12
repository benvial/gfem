r"""One periodic pair of lines on a 2D mesh: the pairing, the quasi-periodic space.

The cell is a structured triangle mesh, :math:`a = 0.6\,\mu\text{m}` wide
(lines ``left`` and ``right``) with air above and glass below the line
:math:`y = 0` (areas ``air``, ``glass``; lines ``top``, ``bottom``). Nothing
here needs a source: a 2D periodic cell takes none yet, so the checks read the
space and the operator.
"""

import cmath
import math

import ngsolve as ngs
import numpy as np
import pytest
import scipy.constants
import scipy.sparse as sp

import gfem
from gfem._engine.driven2d import driven2d_operator
from gfem._engine.mesh import to_ngsolve

A = 0.6  # um, the period
NX, NY = 6, 10  # squares along x and y, each split in two triangles
FREQUENCY = scipy.constants.c / 1e-6  # lambda = 1 um
K0 = 2 * math.pi * FREQUENCY / scipy.constants.c  # rad/m
THETA = math.radians(30.0)
KX = K0 * math.sin(THETA)  # rad/m, the specular order in air


def _write_cell(path):
    """A gmsh 2.2 file of the cell in um, triangles and lines only, no gmsh.

    Every square splits along one diagonal, so the left and right lines match
    node for node.
    """
    xs = np.linspace(0.0, A, NX + 1)
    ys = np.linspace(-0.5, 0.5, NY + 1)
    ny = len(ys)

    def node(i, j):
        return 1 + i * ny + j

    names = {1: "air", 2: "glass"}
    lines = {3: "left", 4: "right", 5: "bottom", 6: "top"}
    elements = []
    for i in range(NX):
        for j in range(NY):
            tag = 1 if 0.5 * (ys[j] + ys[j + 1]) > 0 else 2
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            elements += [(2, tag, (a, b, c)), (2, tag, (a, c, d))]
    for j in range(NY):
        elements.append((1, 3, (node(0, j), node(0, j + 1))))
        elements.append((1, 4, (node(NX, j), node(NX, j + 1))))
    for i in range(NX):
        elements.append((1, 5, (node(i, 0), node(i + 1, 0))))
        elements.append((1, 6, (node(i, NY), node(i + 1, NY))))
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    text += [str(len(names) + len(lines))]
    text += [f'2 {t} "{n}"' for t, n in names.items()]
    text += [f'1 {t} "{n}"' for t, n in lines.items()]
    text += ["$EndPhysicalNames", "$Nodes", str((NX + 1) * ny)]
    text += [
        f"{node(i, j)} {float(x)!r} {float(y)!r} 0"
        for i, x in enumerate(xs)
        for j, y in enumerate(ys)
    ]
    text += ["$EndNodes", "$Elements", str(len(elements))]
    for e, (dim, tag, conn) in enumerate(elements, start=1):
        text.append(
            f"{e} {2 if dim == 2 else 1} 2 {tag} {tag} " + " ".join(map(str, conn))
        )
    text += ["$EndElements", ""]
    path.write_text("\n".join(text))
    return path


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = _write_cell(tmp_path_factory.mktemp("cell") / "cell.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def cell(mesh, *, pair=True, eps=2.25):
    boundaries = [gfem.Absorbing("top"), gfem.Absorbing("bottom")]
    if pair:
        boundaries.append(gfem.Periodic(("left", "right")))
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "glass": gfem.Material(eps_r=eps)},
        boundaries=boundaries,
    )


def operator(model, order, polarization="Ez", *, paired=True):
    k = (KX, 0.0, 0.0) if model._periodic and paired else None
    return driven2d_operator(model, order, polarization, wave_vector=k, paired=paired)


# --- the pairing ---------------------------------------------------------------


def test_the_pair_matches_the_lines_node_for_node(mesh):
    model = cell(mesh)
    (pair,) = model._periodic
    x = mesh.imported_nodes
    assert len(pair.first_nodes) == NY + 1
    # the lines are meshed with nodes at exactly 0 and A (um), so the
    # translation is A um up to the rounding of A * 1e-6 m
    assert pair.translation == pytest.approx((A * 1e-6, 0.0, 0.0), abs=1e-18)
    np.testing.assert_allclose(x[pair.first_nodes, 0], 0.0, atol=1e-18)
    np.testing.assert_allclose(x[pair.second_nodes, 0], A * 1e-6, rtol=1e-12)
    np.testing.assert_allclose(x[pair.first_nodes, 1], x[pair.second_nodes, 1])
    assert model.periodic_translations == (pair.translation,)
    (b,) = model.reciprocal_lattice
    assert b == pytest.approx((2 * math.pi / (A * 1e-6), 0.0, 0.0), rel=1e-12)


def test_the_pair_is_the_translation_whatever_the_order_of_the_lines(mesh):
    model = gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "glass": gfem.Material()},
        boundaries=(
            gfem.Absorbing("top"),
            gfem.Absorbing("bottom"),
            gfem.Periodic(("right", "left")),
        ),
    )
    (pair,) = model._periodic
    assert pair.translation[0] == pytest.approx(-A * 1e-6, abs=1e-18)


# --- the space -----------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_the_space_loses_the_paired_vertices_and_edges(mesh, order):
    paired = operator(cell(mesh), order).space.ndof
    plain = operator(cell(mesh, pair=False), order).space.ndof
    # NY + 1 vertices of the right line join their twins, and each of its NY
    # edges its twin's edge: order - 1 interior functions per edge
    assert plain - paired == (NY + 1) + (order - 1) * NY


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_paired_lines_are_never_fixed(mesh, polarization):
    # Hz fixes every exterior edge that no PEC, Absorbing or port line covers
    # (the default PMC): the paired lines are exterior edges too, and fixing
    # them would pin the field to zero across the pair.
    space = operator(cell(mesh), 2, polarization).space
    assert sum(space.FreeDofs()) == space.ndof


def test_hz_still_fixes_an_unpaired_exterior_line(mesh):
    space = operator(cell(mesh, pair=False), 2, "Hz").space
    assert sum(space.FreeDofs()) < space.ndof


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("order", [2, 3])
def test_the_periodic_operator_is_the_expansion_sandwich(mesh, order, polarization):
    r"""$A_\text{periodic} = P^\mathsf{H} A_\text{plain} P$, to round-off."""
    op = operator(cell(mesh), order, polarization)
    plain = operator(cell(mesh), order, polarization, paired=False)
    omega = 2 * math.pi * FREQUENCY
    periodic = _matrix(op.form(omega))
    unpaired = _matrix(plain.form(omega))
    p = op.expansion.matrix
    assert p.shape == (plain.space.ndof, op.space.ndof)
    gap = abs(p.conj().T @ unpaired @ p - periodic).max() / abs(periodic).max()
    # Both sides sum the same few element integrals per entry (at most a few
    # tens), and P holds entries of modulus 1 and 1/2; the sums differ in
    # order only: a few tens of ulp. 1e-12 leaves four orders of margin.
    assert gap < 1e-12
    # the transposed sandwich is another operator: this phase is not real
    wrong = abs(p.T @ unpaired @ p - periodic).max() / abs(periodic).max()
    assert wrong > 1e-3


def _matrix(form):
    form.Assemble()
    rows, cols, values = form.mat.COO()
    n = form.space.ndof
    return sp.csr_matrix((np.array(values), (np.array(rows), np.array(cols))), (n, n))


@pytest.mark.parametrize(
    ("order", "gate"),
    [(2, 5e-2), (3, 5e-3), (4, 4.5e-4)],
)
def test_a_quasi_periodic_field_is_interpolated_at_discretization_level(
    mesh, order, gate
):
    r"""$e^{-i(k_x x + k_y y)}$ lies in the periodic space up to interpolation error.

    Interpolating at equispaced nodes of spacing $h/p$ leaves at most
    $(kh)^{p+1} / (4 (p+1)\,p^{p+1})$ per unit amplitude along a line of
    length $h$, with $h$ the longest edge and $k = 1.5 k_0$
    the wave number in the glass. Here $h = 0.1\sqrt{2}\,\mu\text{m}$,
    so $kh = 1.33$ and the bounds are 2.4e-2, 2.4e-3 and 2.1e-4; the gates
    are twice those, for the second direction of the triangle and the
    $L^2$ mean (the measured errors are 7e-3, 4e-4 and 4e-5, well
    inside). A phase of the wrong sign or an unpaired twin puts an
    $O(1)$ error here.
    """
    model = cell(mesh)
    op = operator(model, order)
    scale = op.built.scale
    ky = math.sqrt((K0 * 1.5) ** 2 - KX**2)
    field = ngs.exp(-1j * (KX * ngs.x + ky * ngs.y) * scale)
    solved = ngs.GridFunction(op.space)
    solved.Set(field)
    # the field in the unpaired space: e = P x
    unpaired = ngs.GridFunction(op.expansion.space)
    unpaired.vec.FV().NumPy()[:] = op.expansion.matrix @ solved.vec.FV().NumPy()
    err = math.sqrt(
        abs(
            ngs.Integrate(
                (unpaired - field) * ngs.Conj(unpaired - field), op.built.mesh
            )
        )
    )
    norm = math.sqrt(abs(ngs.Integrate(1.0 + 0 * ngs.x, op.built.mesh)))
    assert err / norm < gate


def test_the_space_phase_is_the_bloch_phase_first_to_second(mesh):
    op = operator(cell(mesh), 2)
    scale = op.built.scale
    gf = ngs.GridFunction(op.space)
    gf.Set(ngs.exp(-1j * KX * ngs.x * scale))
    # the field at a point of the first line and at its twin: ratio exp(-i k a).
    # Both points are mesh vertices, where the interpolant takes the exponential's
    # own values: the ratio of two unit-modulus numbers, each good to an ulp, with
    # a phase of 1.9 rad, so round-off of a few 1e-16 (measured 6e-16); the gate
    # is 1e-13, two orders above, still far below any wrong phase
    mip = op.built.mesh
    left = complex(gf(mip(0.0, 0.25)))
    right = complex(gf(mip(A, 0.25)))
    assert right / left == pytest.approx(cmath.exp(-1j * KX * A * 1e-6), abs=1e-13)


# --- what a 2D cell refuses -----------------------------------------------------


def _two_pairs(mesh):
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "glass": gfem.Material()},
        boundaries=(
            gfem.Periodic(("left", "right")),
            gfem.Periodic(("bottom", "top")),
        ),
    )


def test_two_pairs_on_a_2d_mesh_refuse_with_the_slab_remedy(mesh):
    with pytest.raises(
        NotImplementedError, match=r"2D mesh.*one.*pair.*from_gmsh_cross_section"
    ):
        _two_pairs(mesh)


def test_a_wave_vector_along_the_pair_is_admitted(mesh):
    # the solve gets past the wave-vector checks and stops at the missing
    # source: a 2D periodic cell takes no source or port yet
    with pytest.raises(ValueError, match="no ports"):
        gfem.solve(
            cell(mesh),
            gfem.Driven(FREQUENCY, polarization="Ez", wave_vector=(KX, 0.0, 0.0)),
        )


def test_conical_incidence_refuses_with_the_slab_remedy(mesh):
    problem = gfem.Driven(FREQUENCY, polarization="Ez", wave_vector=(KX, 0.0, 1e3))
    with pytest.raises(
        NotImplementedError, match=r"2D mesh.*z component.*from_gmsh_cross_section"
    ):
        gfem.solve(cell(mesh), problem)


def test_a_wave_vector_off_the_pair_refuses(mesh):
    problem = gfem.Driven(FREQUENCY, polarization="Ez", wave_vector=(0.0, KX, 0.0))
    with pytest.raises(ValueError, match=r"outside the span"):
        gfem.solve(cell(mesh), problem)


def test_a_wave_vector_without_a_pair_still_refuses(mesh):
    problem = gfem.Driven(FREQUENCY, polarization="Ez", wave_vector=(KX, 0.0, 0.0))
    with pytest.raises(
        NotImplementedError, match=r"normal incidence.*from_gmsh_cross_section"
    ):
        gfem.solve(cell(mesh, pair=False), problem)


def test_a_2d_eigenmode_with_a_pair_still_refuses(mesh):
    problem = gfem.Eigenmode(FREQUENCY, polarization="Ez", wave_vector=(KX, 0.0, 0.0))
    with pytest.raises(NotImplementedError, match=r"2D.*from_gmsh_cross_section"):
        gfem.solve(cell(mesh), problem)


def test_a_wave_port_touching_the_pair_refuses(mesh):
    with pytest.raises(NotImplementedError, match=r"WavePort.*touches.*Periodic"):
        gfem.Model(
            mesh,
            materials={"air": gfem.Material(), "glass": gfem.Material()},
            boundaries=(gfem.Periodic(("left", "right")), gfem.Absorbing("bottom")),
            ports=(gfem.WavePort("p", "top"),),
        )


def test_the_engine_mesh_carries_the_identifications(mesh):
    built = to_ngsolve(mesh, cell(mesh)._periodic)
    assert built.mesh.dim == 2
    assert len(built.pairs) == 1
