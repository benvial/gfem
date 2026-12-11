r"""`gfem.shape.boundary_morph` on a 2D mesh: lines, areas and held line ports.

Geometry only, no solve. The mesh is a box $[-2, 2] \times [-1, 1]$ um with a
silicon-like ridge ``core`` ($[-0.5, 0.5] \times [-1, 0.2]$, standing on the
bottom line) and an excluded disc ``rod`` (radius 0.3 um at (1.2, 0.3)). Lines:
``core_wall`` (sides and top of the ridge), ``rod_wall`` (the circle),
``port1`` ($x=-2$), ``port2`` ($x=2$), ``bottom`` and ``top``.

Tolerances. A moving node is a prescribed unknown, so its displacement is
$u = P\,t$ exactly up to the subtraction of $x_0 \sim 10^{-6}$ m from
$x_0 + u$ ($\epsilon\,|x_0| \sim 2\cdot10^{-22}$ m against $t \sim 10^{-8}$ m,
relative $10^{-14}$): gate $10^{-12}|t|$. A node that is held or sliding has
a displacement that is exactly zero (held) or whose normal part is a few
$\epsilon$ of the extension's displacement (sliding, relative to $t$).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gfem
from gfem.shape import boundary_morph, quality

jax.config.update("jax_enable_x64", True)

UM = 1e-6
R0 = 0.3 * UM
CENTRE = np.array([1.2, 0.3]) * UM
#: Gate on a displacement that must equal a prescription: round-off of the
#: subtraction $(x_0 + u) - x_0$ relative to $t$ (see the module docstring).
TOL = 1e-12


def _build(path, h=0.1):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        occ = gmsh.model.occ
        box = occ.addRectangle(-2, -1, 0, 4, 2)
        core = occ.addRectangle(-0.5, -1, 0, 1, 1.2)
        rod = occ.addDisk(1.2, 0.3, 0, R0 / UM, R0 / UM)
        occ.fragment([(2, box)], [(2, core), (2, rod)])
        occ.synchronize()
        areas = [t for _, t in gmsh.model.getEntities(2)]
        centre = {t: np.array(occ.getCenterOfMass(2, t))[:2] for t in areas}
        core_t = [t for t in areas if np.allclose(centre[t], [0, -0.4], atol=1e-4)]
        rod_t = [t for t in areas if np.allclose(centre[t], [1.2, 0.3], atol=1e-4)]
        clad_t = [t for t in areas if t not in core_t + rod_t]
        for name, tags in (("core", core_t), ("rod", rod_t), ("clad", clad_t)):
            gmsh.model.addPhysicalGroup(2, tags, name=name)
        lines: dict[str, list[int]] = {
            k: [] for k in ("rod_wall", "core_wall", "port1", "port2", "bottom", "top")
        }
        for _, c in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, c)
            near = lambda a, b: abs(a - b) < 1e-5  # noqa: E731
            if x0 > 0.8 and x1 < 1.6:
                lines["rod_wall"].append(c)
            elif near(x0, -2) and near(x1, -2):
                lines["port1"].append(c)
            elif near(x0, 2) and near(x1, 2):
                lines["port2"].append(c)
            elif near(y0, -1) and near(y1, -1):
                lines["bottom"].append(c)
            elif near(y0, 1) and near(y1, 1):
                lines["top"].append(c)
            else:
                lines["core_wall"].append(c)
        for name, tags in lines.items():
            gmsh.model.addPhysicalGroup(1, tags, name=name)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    pytest.importorskip("gmsh")
    path = _build(tmp_path_factory.mktemp("ridge") / "ridge.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _model(mesh, boundaries=None, symmetry_planes=()):
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=12.0),
            "clad": gfem.Material(eps_r=2.0),
        },
        excluded=("rod",),
        ports=(gfem.WavePort("p1", "port1"),),
        boundaries=boundaries
        or (gfem.PEC("bottom"), gfem.PEC("top"), gfem.PEC("port2")),
        symmetry_planes=symmetry_planes,
    )


@pytest.fixture(scope="module")
def model(mesh):
    return _model(mesh)


@pytest.fixture(scope="module")
def absorbing(mesh):
    return _model(
        mesh, boundaries=(gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("port2"))
    )


def _x0(mesh):
    return np.asarray(mesh.imported_nodes)


def _moved(morph, t):
    return np.asarray(morph(t).nodes)


def _sidewalls(p):
    return np.abs(np.abs(p[:, 0]) - 0.5 * UM) < 1e-12


# --- the moving nodes ------------------------------------------------------------


def test_moving_nodes_move_along_their_normals(mesh, model):
    morph = boundary_morph(model, "rod_wall")
    x0 = _x0(mesh)
    assert morph.points.shape == (morph.n_params, 2)
    assert morph.normals.shape == (morph.n_params, 2)
    np.testing.assert_array_equal(morph.points, x0[np.asarray(morph._nodes)])
    t = 0.05 * UM * (1 + np.sin(np.arange(morph.n_params)))  # a different t per node
    dx = (_moved(morph, t) - x0)[np.asarray(morph._nodes)]
    err = np.abs(dx - t[:, None] * morph.normals).max()
    assert err <= TOL * np.abs(t).max()


def test_rod_normals_are_radial_and_a_scalar_sets_the_radius(model):
    # the sign: t > 0 moves a line that bounds the solve domain on one side into
    # it, so the excluded rod grows (normals radial outward)
    morph = boundary_morph(model, "rod_wall")
    r = morph.points - CENTRE
    radial = r / np.linalg.norm(r, axis=1, keepdims=True)
    assert np.abs(morph.normals - radial).max() <= 1e-12
    for dr in (0.02 * UM, 0.1 * UM):
        moved = _moved(morph, dr)[np.asarray(morph._nodes)]
        radius = np.linalg.norm(moved - CENTRE, axis=1)
        # a scalar t puts every circle node on the offset circle: the chord of
        # the imported polygon is not a circle, so compare with the node's own
        # radius plus dr
        assert np.abs(radius - np.linalg.norm(r, axis=1) - dr).max() <= TOL * R0


def test_zero_displacement_returns_the_imported_nodes(mesh, model):
    morph = boundary_morph(model, "rod_wall")
    np.testing.assert_array_equal(_moved(morph, 0.0), _x0(mesh))


def test_a_vertex_between_unequal_segments_takes_the_length_weighted_normal(
    mesh, model
):
    morph = boundary_morph(model, "core_wall", grows="core")
    x0 = _x0(mesh)
    corner = np.array([0.5, 0.2]) * UM
    node = int(np.argmin(np.linalg.norm(x0 - corner, axis=1)))
    assert np.linalg.norm(x0[node] - corner) < 1e-12
    segments = np.asarray(mesh.surface_elements)[mesh.elements("core_wall")]
    here = segments[(segments == node).any(axis=1)]
    assert len(here) == 2
    lengths = []
    outward = []
    for seg in here:
        other = seg[seg != node][0]
        d = x0[other] - x0[node]
        lengths.append(np.linalg.norm(d))
        # the ridge's own side: a segment on the top points outward along +y,
        # one on the side along +x
        outward.append(
            np.array([1.0, 0.0]) if abs(d[0]) < abs(d[1]) else np.array([0.0, 1.0])
        )
    assert lengths[0] != lengths[1]  # unequal, or the test would not tell
    hand = sum(length * n for length, n in zip(lengths, outward, strict=True))
    hand /= np.linalg.norm(hand)
    i = int(np.flatnonzero(np.asarray(morph._nodes) == node)[0])
    assert np.abs(morph.normals[i] - hand).max() <= 1e-12


def test_grows_flips_the_interface_normal(model):
    a = boundary_morph(model, "core_wall", grows="core")
    b = boundary_morph(model, "core_wall", grows="clad")
    np.testing.assert_array_equal(a.points, b.points)
    assert np.abs(a.normals + b.normals).max() <= 1e-12


def test_grows_is_needed_on_an_interface_and_refused_on_a_one_sided_line(model):
    with pytest.raises(ValueError, match="grows="):
        boundary_morph(model, "core_wall")
    with pytest.raises(ValueError, match="no effect"):
        boundary_morph(model, "rod_wall", grows="clad")


# --- held and sliding nodes --------------------------------------------------------


def test_held_nodes_do_not_move(mesh, model, absorbing):
    x0 = _x0(mesh)
    big = 0.1 * UM
    # a wave port's line, a fixed= line and the box corners (where two straight
    # lines meet): structurally unmoved, exactly
    morph = boundary_morph(model, "rod_wall", fixed=("top",))
    dx = _moved(morph, big) - x0
    held = {
        "port1": np.isclose(x0[:, 0], -2 * UM, atol=1e-12),
        "top": np.isclose(x0[:, 1], 1 * UM, atol=1e-12),
    }
    corners = np.isclose(np.abs(x0[:, 0]), 2 * UM, atol=1e-12) & np.isclose(
        np.abs(x0[:, 1]), 1 * UM, atol=1e-12
    )
    corners |= np.isclose(np.abs(x0[:, 0]), 2 * UM, atol=1e-12) & np.isclose(
        x0[:, 1], -1 * UM, atol=1e-12
    )
    assert corners.sum() == 4
    for name, on in {**held, "corners": corners}.items():
        assert on.any(), name
        assert np.all(dx[on] == 0.0), name
    # a held node is never a parameter, even on the moving line
    assert not np.isin(np.flatnonzero(held["port1"]), morph._nodes).any()
    # the truncation layer: the triangles touching an Absorbing line
    morph = boundary_morph(absorbing, "rod_wall")
    cells = np.asarray(mesh.volume_elements)
    on_line = np.isclose(x0[:, 0], 2 * UM, atol=1e-12)
    layer = np.unique(cells[on_line[cells].any(axis=1)])
    dx = _moved(morph, big) - x0
    assert len(layer) > 0
    assert np.all(dx[layer] == 0.0)
    # while the free rod nodes did move
    assert np.abs(dx).max() > 0.5 * big


def test_a_fully_held_selection_raises(model):
    with pytest.raises(ValueError, match="Every selected node of 'port1'"):
        boundary_morph(model, "port1")
    # the top line's end on the wave port's line is held: with where= on it
    # alone, nothing can move
    with pytest.raises(ValueError, match="Every selected node of 'top'"):
        boundary_morph(model, "top", where=lambda p: p[:, 0] < -1.99 * UM)


def test_corners_and_curved_non_moving_lines_are_held(mesh, model):
    x0 = _x0(mesh)
    morph = boundary_morph(model, "core_wall", where=_sidewalls, grows="core")
    dx = _moved(morph, 0.025 * UM) - x0
    # the circle (a curved line that is not moving) keeps every node, but for
    # what the extension does to the nodes of its own line: nothing, they are held
    circle = np.abs(np.linalg.norm(x0 - CENTRE, axis=1) - R0) < 1e-9 * UM
    assert circle.sum() > 8
    assert np.all(dx[circle] == 0.0)


def test_straight_non_held_lines_slide(mesh, model):
    x0 = _x0(mesh)
    t = 0.025 * UM
    morph = boundary_morph(model, "core_wall", where=_sidewalls, grows="core")
    dx = _moved(morph, t) - x0
    bottom = np.isclose(x0[:, 1], -1 * UM, atol=1e-12) & ~np.isclose(
        np.abs(x0[:, 0]), 2 * UM, atol=1e-12
    )
    top = np.isclose(x0[:, 1], 1 * UM, atol=1e-12) & ~np.isclose(
        np.abs(x0[:, 0]), 2 * UM, atol=1e-12
    )
    # the box corners are held; the other nodes of a straight line keep their
    # normal coordinate to round-off of the extension (a few eps of |u| <= t)
    for line in (bottom, top):
        assert line.sum() > 10
        assert np.abs(dx[line, 1]).max() <= TOL * t
    # and they do slide: the nodes next to the moving junction follow it in x
    assert np.abs(dx[bottom, 0]).max() > 1e-3 * t


def test_the_ridge_widens_by_the_edge_bias(mesh, model):
    x0 = _x0(mesh)
    dw = 0.05 * UM
    morph = boundary_morph(model, "core_wall", where=_sidewalls, grows="core")
    x = _moved(morph, dw / 2)
    sides = np.asarray(morph._nodes)
    width0 = np.ptp(x0[sides, 0])
    width = np.ptp(x[sides, 0])
    assert abs(width - width0 - dw) <= TOL * dw * 1e3  # two prescribed nodes: eps|x|/dw
    # the top line keeps y, sliding in x
    top = np.isclose(x0[:, 1], 0.2 * UM, atol=1e-12) & (
        np.abs(x0[:, 0]) < 0.5 * UM - 1e-12
    )
    assert top.sum() > 3
    assert np.abs(x[top, 1] - x0[top, 1]).max() <= TOL * dw


def test_a_symmetry_line_keeps_its_nodes_on_it(mesh):
    plane = gfem.SymmetryPlane("y", "PEC", position=-1 * UM)
    model = _model(
        mesh, boundaries=(gfem.PEC("top"), gfem.PEC("port2")), symmetry_planes=plane
    )
    x0 = _x0(mesh)
    t = 0.025 * UM
    morph = boundary_morph(model, "core_wall", where=_sidewalls, grows="core")
    dx = _moved(morph, t) - x0
    on = np.isclose(x0[:, 1], -1 * UM, atol=1e-12)
    assert np.abs(dx[on, 1]).max() <= TOL * t
    # the moving junctions on the plane move by t n_t / |n_t|^2 = (+-t, 0)
    junction = np.asarray(morph._nodes)
    junction = junction[on[junction]]
    assert len(junction) == 2
    assert np.abs(np.abs(dx[junction, 0]) - t).max() <= TOL * t


# --- the extension -----------------------------------------------------------------


def test_the_extension_is_linear_and_keeps_positive_areas(mesh, model):
    x0 = _x0(mesh)
    morph = boundary_morph(model, "rod_wall")
    big = 0.1 * UM  # the largest displacement that keeps the mesh valid
    u1 = _moved(morph, big / 3) - x0
    u2 = _moved(morph, big) - x0
    # same factorization, a scaled right-hand side: forward error ~ cond * eps
    # on a stiffened P1 operator of this size, far below 1e-12 of |u|
    assert np.abs(u2 - 3 * u1).max() <= TOL * np.abs(u2).max()
    moved = morph(big)
    q = np.asarray(quality(moved))
    assert np.isfinite(q).all()
    assert q.min() > 0.0
    area = np.asarray(
        _signed_areas(np.asarray(moved.nodes), np.asarray(mesh.volume_elements))
    )
    assert area.min() > 0.0 or area.max() < 0.0  # one orientation: nothing flipped
    assert np.sign(area).std() == 0.0


def _signed_areas(x, cells):
    e1 = x[cells[:, 1]] - x[cells[:, 0]]
    e2 = x[cells[:, 2]] - x[cells[:, 0]]
    return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


def test_the_laplace_extension_also_runs(mesh, model):
    x0 = _x0(mesh)
    morph = boundary_morph(model, "rod_wall", extension="laplace")
    t = 0.05 * UM
    u = _moved(morph, t) - x0
    nodes = np.asarray(morph._nodes)
    assert np.abs(u[nodes] - t * morph.normals).max() <= TOL * t
    assert np.isfinite(np.asarray(quality(morph(t)))).all()
    assert np.asarray(quality(morph(t))).min() > 0.0
    # the elastic and the harmonic extensions differ inside
    elastic = boundary_morph(model, "rod_wall")
    assert np.abs(_moved(elastic, t) - _moved(morph, t)).max() > 1e-3 * t


# --- what stays refused --------------------------------------------------------------


def test_sliding_ports_are_refused_on_a_2d_mesh(model):
    with pytest.raises(NotImplementedError, match="2D mesh") as info:
        boundary_morph(model, "rod_wall", sliding_ports=("p1",))
    assert "where=" in str(info.value)
    assert "from_gmsh_cross_section" in str(info.value)


def test_the_gradient_of_a_node_loss_matches_a_central_difference(model):
    morph = boundary_morph(model, "rod_wall")

    def loss(r):
        moved = morph((r - R0) * jnp.ones(morph.n_params))
        return jnp.sum(jnp.sin(moved.nodes / UM))

    g = float(jax.grad(loss)(R0))
    # central difference, step h = 3e-4 um: truncation (h/um)^2/6 ~ 1.5e-8 of the
    # slope (the loss is a sum of sin(x/um) and the map is linear in r), round-off
    # eps um / h ~ 3e-13 of it: gate 1e-6 relative to the slope scale 1/um
    h = 1e-3 * R0
    fd = (float(loss(R0 + h)) - float(loss(R0 - h))) / (2 * h)
    assert abs(g - fd) <= 1e-6 * max(abs(fd), 1.0 / UM)
