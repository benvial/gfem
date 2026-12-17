r"""Plane cuts of the fields of a 3D mesh, sampled in the engine's sample format.

A plane :math:`x_a = c` cuts each tetrahedron in a triangle or a quadrilateral.
The vertices of the section are the points where the plane crosses an edge, known
by their barycentric coordinates in the tetrahedron, so the field is read there
exactly (a basis evaluation at a known point, never an interpolation). Each
section triangle is cut into :math:`n^2` sub-triangles on the lattice
:math:`(i, j)/n`. Every element has its own points, so a jump between two elements
stays sharp.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

from gfem import _curved, _probe, _symmetry
from gfem._engine.fields import _triangle_lattice
from gfem._field import SplitField

if TYPE_CHECKING:
    from gfem.mesh import Mesh

_AXES = ("x", "y", "z")
#: The six edges of a tetrahedron, as pairs of its vertices.
_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
#: Round-off allowed on a section triangle's area, in units of the squared size of
#: its tetrahedron: below, the plane only grazes the tetrahedron.
_DEGENERATE = 16 * np.finfo(float).eps
#: Relative tolerance of the coordinate of a point on the drawn plane, times the
#: largest size involved (mirror images are computed as :math:`2 s - x`).
_ON_PLANE = 1e-12


@dataclasses.dataclass(frozen=True)
class Cut:
    """The cut triangles of a plane, with their sub-triangle lattice.

    Attributes:
        points: ``(N, 3)`` lattice points in m, each element's own.
        cells: ``(M, 3)`` sub-triangles as point indices.
        located: the point of each row of ``points`` as (gfem tetrahedron,
            barycentric coordinates).
        tetrahedra: ``(M,)`` gfem tetrahedron of each sub-triangle.
        segments: ``(S, 2, 3)`` end points in m of the edges of the sections (the
            outline of each triangle or quadrilateral, never the diagonal that
            cuts a quadrilateral in two).
        segment_tetrahedra: ``(S,)`` gfem tetrahedron of each segment.
        polygons: the vertex centroid of each section (a triangle or a
            quadrilateral, drawn in part at least), as (gfem tetrahedron,
            barycentric coordinates): the mean of the barycentrics of its corners.
        polygon_points: ``(Q, 3)`` those centroids in m.
        polygon_areas: ``(Q,)`` the areas of the sections in square metres.
    """

    points: np.ndarray
    cells: np.ndarray
    located: Any
    tetrahedra: np.ndarray
    segments: np.ndarray
    segment_tetrahedra: np.ndarray
    polygons: Any = None
    polygon_points: Any = None
    polygon_areas: Any = None


#: The edges of a fan triangle, as pairs of its corners.
_FAN_EDGES = np.array([(0, 1), (1, 2), (2, 0)])


def _fan(
    bary: np.ndarray,
    corners: np.ndarray,
    count: np.ndarray,
    owners: np.ndarray,
    size: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """The sections as triangles: one, and a second for a quadrilateral.

    Returns the corner barycentrics ``(T, 3, 4)``, the tetrahedron of each
    triangle, its corners ``(T, 3, 3)``, which of its three edges
    ``(0, 1)``, ``(1, 2)``, ``(2, 0)`` are edges of the section (not the
    diagonal between the two triangles of a quadrilateral), the section (row
    of ``bary``) each triangle belongs to and its area, those triangles of an
    area below round-off dropped. A diagonal whose partner is dropped is an
    edge of the section.
    """
    fan = (((0, 1, 2), np.ones(len(owners), bool)), ((0, 2, 3), count == 4))
    parts = [(np.array(f), np.flatnonzero(used)) for f, used in fan]
    tri_bary = np.concatenate([bary[u][:, f] for f, u in parts])
    tri_corner = np.concatenate([corners[u][:, f] for f, u in parts])
    tri_owner = np.concatenate([owners[u] for _, u in parts])
    tri_size = np.concatenate([size[u] for _, u in parts])
    tri_section = np.concatenate([u for _, u in parts])
    d1, d2 = tri_corner[:, 1] - tri_corner[:, 0], tri_corner[:, 2] - tri_corner[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(d1, d2), axis=1)
    alive = area > _DEGENERATE * tri_size**2
    first, second = alive[: len(owners)], alive[len(owners) :]
    quads = parts[1][1]
    diagonal_first = np.ones(len(owners), bool)
    diagonal_first[quads] = ~second
    diagonal_second = ~first[quads]
    yes = np.ones
    outline = np.concatenate(
        [
            np.stack([yes(len(owners), bool)] * 2 + [diagonal_first], axis=1),
            np.stack([diagonal_second, *[yes(len(quads), bool)] * 2], axis=1),
        ]
    )
    return (
        tri_bary[alive],
        tri_owner[alive],
        tri_corner[alive],
        outline[alive],
        tri_section[alive],
        area[alive],
    )


def _from_above(
    ids: np.ndarray, s: np.ndarray, negative: np.ndarray, cut: np.ndarray
) -> np.ndarray:
    """The tetrahedra giving a face on the plane that none below gives.

    A tetrahedron with three vertices on the plane and the fourth over it gives
    its face when no cut tetrahedron holds the same face (the same sorted node
    triple).
    """
    flat = (s == 0).sum(axis=1) == 3

    def face(t: Any) -> tuple:
        return tuple(sorted(ids[t][s[t] == 0]))

    held = {face(t) for t in np.flatnonzero(cut & flat)}
    above = [
        t for t in np.flatnonzero(flat & ~negative.any(axis=1)) if face(t) not in held
    ]
    return np.array(above, dtype=int)


def _lift(s: np.ndarray) -> np.ndarray:
    """Barycentrics ``(E, 4, 4)`` of the three vertices on the plane (``s == 0``)."""
    lift = np.zeros((len(s), 4, 4))
    on = np.argsort(s != 0, axis=1, kind="stable")[:, :3]
    lift[np.arange(len(s))[:, None], np.arange(3), on] = 1.0
    return lift


def _section_centroids(
    mesh: Mesh,
    bary: np.ndarray,
    count: np.ndarray,
    owners: np.ndarray,
    sections: tuple[np.ndarray, np.ndarray],
) -> tuple[Any, np.ndarray, np.ndarray]:
    """The vertex centroid of each drawn section, its point in m and its area.

    The centroid is the mean of the barycentrics of the distinct corners of the
    section (the first ``count`` of its ordered points, a vertex met by two
    crossed edges counted once), as (tetrahedron, barycentrics).
    ``sections`` are the section and the area of each triangle of the fan.
    """
    tri_section, tri_area = sections
    nodes = np.asarray(mesh.nodes, float)
    drawn = np.unique(tri_section)
    used = np.arange(4) < count[drawn, None]
    # a plane through a vertex gives that vertex at the end of each edge it
    # meets: a corner counts once. The ratios t = s_a / (s_a - s_b) are exactly
    # 0 or 1 at a vertex and carry a relative error of a few eps elsewhere, so
    # two corners are one when their barycentrics differ by under 16 eps.
    close = (
        np.abs(bary[drawn][:, :, None, :] - bary[drawn][:, None, :, :]).max(axis=3)
        <= 16 * np.finfo(float).eps
    )  # (D, 4, 4)
    earlier = np.tril(np.ones((4, 4), bool), k=-1)  # q < p
    repeated = (close & earlier & used[:, None, :]).any(axis=2)
    used &= ~repeated
    centroid_bary = (bary[drawn] * used[:, :, None]).sum(axis=1) / used.sum(
        axis=1, keepdims=True
    )
    centroid_owner = owners[drawn]
    points = np.einsum(
        "pv,pvd->pd",
        centroid_bary,
        nodes[np.asarray(mesh.tetrahedra)[centroid_owner, :4]],
    )
    area = np.bincount(
        np.searchsorted(drawn, tri_section), weights=tri_area, minlength=len(drawn)
    )
    return _probe.engine().Located(centroid_owner, centroid_bary), points, area


def geometry(mesh: Mesh, mask: np.ndarray, axis: str, c: float, n: int) -> Cut:
    r"""The cut of the tetrahedra ``mask`` by the plane ``axis = c``.

    With :math:`s_i` the signed distances of a tetrahedron's vertices to the
    plane, it is cut when :math:`\min s < 0 \le \max s`: a plane through a face
    takes it from the tetrahedron below it, never twice. When no tetrahedron of
    ``mask`` lies below the face (the lowest face of the support, or a region
    that is drawn alone), the one above it gives the face. A section of area
    below round-off is dropped. This is the cut of the meshed tetrahedra: the
    mirror image of a cut across a parallel symmetry plane (`sample`) takes its
    face from the tetrahedron above the drawn plane, being the image of the cut
    from below the meshed one.

    Args:
        mesh: A 3D mesh.
        mask: ``(n_tetrahedra,)`` which tetrahedra to cut.
        axis: ``"x"``, ``"y"`` or ``"z"``.
        c: The position of the plane in m.
        n: The number of cuts of each section edge.
    """
    k = _AXES.index(axis)
    ref, sub = _triangle_lattice(n)
    nodes = np.asarray(mesh.nodes, float)
    owners = np.flatnonzero(mask)
    ids = np.asarray(mesh.tetrahedra)[owners, :4]
    xyz = nodes[ids]  # (T, 4, 3)
    s = xyz[:, :, k] - c
    negative = s < 0
    cut = negative.any(axis=1) & ~negative.all(axis=1)
    extra = _from_above(ids, s, negative, cut)
    extra_owners, extra_xyz, extra_s = owners[extra], xyz[extra], s[extra]
    owners, xyz, s, negative = owners[cut], xyz[cut], s[cut], negative[cut]

    i, j = _EDGES[:, 0], _EDGES[:, 1]
    crossing = negative[:, i] != negative[:, j]  # (K, 6): 3 or 4 per tetrahedron
    slot = np.cumsum(crossing, axis=1) - 1
    rows, edges = np.nonzero(crossing)
    column = np.full((len(owners), 4), -1)
    column[rows, slot[rows, edges]] = edges
    valid = column >= 0

    # barycentric of each crossing point: (1 - t) e_i + t e_j with
    # t = s_i / (s_i - s_j), the denominator nonzero (one end is below the plane)
    bary = np.zeros((len(owners), 4, 4))
    for p in range(4):
        have = np.flatnonzero(valid[:, p])
        e = column[have, p]
        a, b = i[e], j[e]
        t = s[have, a] / (s[have, a] - s[have, b])
        bary[have, p, a] = 1 - t
        bary[have, p, b] = t
    lift = _lift(extra_s)
    bary = np.concatenate([bary, lift])
    valid = np.concatenate([valid, np.tile([True, True, True, False], (len(extra), 1))])
    owners = np.concatenate([owners, extra_owners])
    xyz = np.concatenate([xyz, extra_xyz])
    corners = np.einsum("kpv,kvd->kpd", bary, xyz)  # (K, 4, 3)

    # order the points of a section around its centroid, in the plane
    keep = [d for d in range(3) if d != k]
    count = valid.sum(axis=1)
    centre = (corners * valid[:, :, None]).sum(axis=1) / count[:, None]
    offset = corners[:, :, keep] - centre[:, None, keep]
    angle = np.where(valid, np.arctan2(offset[:, :, 1], offset[:, :, 0]), np.inf)
    order = np.argsort(angle, axis=1)
    bary = np.take_along_axis(bary, order[:, :, None], axis=1)
    corners = np.take_along_axis(corners, order[:, :, None], axis=1)

    size = np.ptp(xyz, axis=1).max(axis=1)  # of each tetrahedron
    tri_bary, tri_owner, tri_corner, outline, tri_section, tri_area = _fan(
        bary, corners, count, owners, size
    )

    weights = np.stack([1 - ref.sum(axis=1), ref[:, 0], ref[:, 1]], axis=1)
    lattice = np.einsum("pw,twv->tpv", weights, tri_bary)  # (T, P, 4)
    count_points = len(ref)
    where = nodes[np.asarray(mesh.tetrahedra)[tri_owner, :4]]
    points = np.einsum("tpv,tvd->tpd", lattice, where).reshape(-1, 3)
    cells = (
        sub[None] + count_points * np.arange(len(tri_owner))[:, None, None]
    ).reshape(-1, 3)
    located = _probe.engine().Located(
        np.repeat(tri_owner, count_points), lattice.reshape(-1, 4)
    )
    return Cut(
        points,
        cells,
        located,
        np.repeat(tri_owner, len(sub)),
        tri_corner[:, _FAN_EDGES][outline],  # (T, 3, 2, 3) -> (S, 2, 3)
        np.broadcast_to(tri_owner[:, None], outline.shape)[outline],
        *_section_centroids(mesh, bary, count, owners, (tri_section, tri_area)),
    )


def _leaves(obj: Any) -> list[Any]:
    """The fields whose sum is ``obj``: each has one set of symmetry planes."""
    if isinstance(obj, SplitField):
        return list(obj.parts)
    if getattr(obj, "_parts", ()):
        return list(obj._parts)  # noqa: SLF001
    return [obj]


def _solved(leaf: Any) -> Any:
    """The `Field` a leaf reads its support, mesh and symmetry planes from."""
    return leaf.field if hasattr(leaf, "_components") else leaf


def _read(leaf: Any, located: Any) -> np.ndarray:
    """The values of ``leaf`` at ``located``: ``(N,)`` or ``(N, 3)``, SI."""
    solved = _solved(leaf)
    mesh = solved.mesh
    if hasattr(leaf, "_components"):
        columns = [
            np.asarray(
                _probe.evaluate(c.coefficients[None], mesh, _probe.layout(c), located)[
                    0, :, 0
                ]
            )
            for c in leaf._components  # noqa: SLF001
        ]
        if leaf._vector:  # noqa: SLF001
            columns += [np.zeros_like(columns[0])] * (3 - len(columns))
            return np.stack(columns, axis=-1)
        return columns[0]
    values = np.asarray(
        _probe.evaluate(
            solved.coefficients[None], mesh, _probe.layout(solved), located
        )[0]
    )
    return values if _probe.COMPONENTS[solved.space] == 3 else values[:, 0]


def _unfold_segments(
    segments: np.ndarray, planes: tuple[Any, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """The segments and their images across ``planes``, as `_symmetry.unfold_sample`.

    Returns ``(S * 2**n, 2, 3)`` end points and the index of the source segment
    of each.
    """
    axes = [_AXES.index(p.axis) for p in planes]
    where = [p.position for p in planes]
    out = []
    for mask in range(2 ** len(planes)):
        mirrored = segments.copy()
        for i, (k, s) in enumerate(zip(axes, where, strict=True)):
            if (mask >> i) & 1:
                mirrored[..., k] = 2.0 * s - mirrored[..., k]
        out.append(mirrored)
    return np.concatenate(out), np.tile(np.arange(len(segments)), 2 ** len(planes))


def _setting(
    leaf: Any, axis: str, c: float, tags: list[int]
) -> tuple[Any, Any, np.ndarray, list[float], float]:
    """What a leaf's cut of the plane needs: its meshed planes, tetrahedra and sizes.

    Returns the solved field, its sorted symmetry planes, the tetrahedra to cut,
    the positions of the planes cut (the drawn one and the mirror images of the
    meshed cuts) and the length within which a point lies on the drawn plane.
    """
    solved = _solved(leaf)
    mesh = solved.mesh
    size = float(np.ptp(np.asarray(mesh.nodes, float), axis=0).max())
    topology = mesh._topology  # noqa: SLF001
    planes = _symmetry.sorted_planes(tuple(p for p, _ in solved._symmetry_planes))  # noqa: SLF001
    supported = _probe.engine().in_support(mesh, _probe.layout(solved))
    mask = supported & np.isin(topology.volume_tags, tags)
    parallel = [p.position for p in planes if p.axis == axis]
    # a drawn plane on the far side of a parallel plane is the mirror image of
    # the meshed cut at 2 s - c; one at s itself is its own image
    centres = [c] + [2.0 * s - c for s in parallel if s != c]
    tolerance = _ON_PLANE * (
        size + abs(c) + max((abs(s) for s in parallel), default=0.0)
    )
    return solved, planes, mask, centres, tolerance


def _on_plane(planes: tuple[Any, ...], axis: str, c: float) -> int:
    """The bits of the planes parallel to the cut and on it.

    The image of a cut across the plane it lies on is the cut itself: its images
    with these bits set are dropped, so each triangle is drawn once.
    """
    return sum(
        1 << i for i, p in enumerate(planes) if p.axis == axis and p.position == c
    )


def _leaf_sample(leaf: Any, axis: str, c: float, n: int, tags: list[int]) -> Any:
    """One leaf's cut of the plane, unfolded across its symmetry planes."""
    solved, planes, mask, centres, tolerance = _setting(leaf, axis, c, tags)
    mesh = solved.mesh
    topology = mesh._topology  # noqa: SLF001
    pieces = []
    for centre in centres:
        found = geometry(mesh, mask, axis, centre, n)
        if len(found.cells) == 0:
            continue
        _curved.refuse_tets(
            mesh,
            "point_read",
            np.unique(found.located.tetrahedra),
            f"A plane cut at {axis}={centre:g} m",
        )
        values = _read(leaf, found.located)
        if np.iscomplexobj(values):
            data = {
                f"{solved.quantity}_real": values.real,
                f"{solved.quantity}_imag": values.imag,
            }
        else:
            data = {solved.quantity: values}
        cell_data = {
            "region": topology.volume_tags[found.tetrahedra],
            "entity": topology.volume_entities[found.tetrahedra],
        }
        sample = _symmetry.unfold_sample(
            (found.points, found.cells, data, cell_data), planes, solved.quantity
        )
        on = np.abs(sample[0][:, _AXES.index(axis)] - c) <= tolerance
        kept = on[sample[1]].all(axis=1)
        segments, source = _unfold_segments(found.segments, planes)
        segment_on = np.abs(segments[..., _AXES.index(axis)] - c) <= tolerance
        coincident = _on_plane(planes, axis, c)
        if coincident:
            kept &= (sample[3]["image"] & coincident) == 0
            image = np.repeat(np.arange(2 ** len(planes)), len(found.segments))
            segment_on &= ((image & coincident) == 0)[:, None]
        regions = topology.volume_tags[found.segment_tetrahedra][source]
        pieces.append(
            (
                sample,
                kept,
                segments[segment_on.all(axis=1)],
                regions[segment_on.all(axis=1)],
            )
        )
    if not pieces:
        return None
    points = np.concatenate([p[0][0] for p in pieces])
    shifts = np.cumsum([0] + [len(p[0][0]) for p in pieces[:-1]])
    cells = np.concatenate(
        [p[0][1][p[1]] + shift for p, shift in zip(pieces, shifts, strict=True)]
    )
    data = {
        key: np.concatenate([p[0][2][key] for p in pieces]) for key in pieces[0][0][2]
    }
    cell_data = {
        key: np.concatenate([p[0][3][key][p[1]] for p in pieces])
        for key in pieces[0][0][3]
    }
    # the images off the drawn plane leave points no cell uses
    used, inverse = np.unique(cells, return_inverse=True)
    data = {key: values[used] for key, values in data.items()}
    segments = np.concatenate([p[2] for p in pieces])
    segment_regions = np.concatenate([p[3] for p in pieces])
    return (
        points[used],
        inverse.reshape(cells.shape),
        data,
        cell_data,
        segments,
        segment_regions,
    )


def _span(obj: Any, axis: str, tags: list[int]) -> tuple[float, float]:
    """The extent along ``axis`` of the drawn support, symmetry images included."""
    solved = _solved(_leaves(obj)[0])
    mesh = solved.mesh
    topology = mesh._topology  # noqa: SLF001
    supported = _probe.engine().in_support(mesh, _probe.layout(solved))
    mask = supported & np.isin(topology.volume_tags, tags)
    k = _AXES.index(axis)
    nodes = np.asarray(mesh.nodes, float)[np.asarray(mesh.tetrahedra)[mask, :4], k]
    lo, hi = float(nodes.min()), float(nodes.max())
    for plane, _ in solved._symmetry_planes:  # noqa: SLF001
        if plane.axis == axis:
            lo, hi = min(lo, 2 * plane.position - hi), max(hi, 2 * plane.position - lo)
    return lo, hi


def _miss(obj: Any, axis: str, c: float, tags: list[int]) -> None:
    lo, hi = _span(obj, axis, tags)
    msg = (
        f"nothing to draw: the plane {axis}={c:g} m misses the drawn support, "
        f"which spans [{lo:g}, {hi:g}] m along {axis}"
    )
    raise ValueError(msg)


def sample(
    obj: Any, axis: str, c: float, n: int, tags: list[int], *, outline: bool = False
) -> Any:
    r"""The field's cut by the plane ``axis = c``, as the engine's sample.

    Args:
        obj: A `gfem.Field`, `gfem.SplitField` or `gfem.RecoveredField` of a 3D
            mesh, concrete and on one process.
        axis: ``"x"``, ``"y"`` or ``"z"``.
        c: The position of the plane in m.
        n: The number of cuts :math:`n` of each section edge.
        tags: The region tags to cut.
        outline: Also return the outline of the sections.

    Returns:
        ``(points (N, 3), cells (M, 3), point_data, cell_data)`` of the full
        device: the cut at :math:`c` and, for a symmetry plane parallel to the
        cut, the mirror image of the cut at :math:`2 s - c`, each unfolded across
        the model's planes; only the cells on the drawn plane are kept. A split or
        recovered split field is the sum of its parts', each unfolded with its own
        signs. With ``outline``, ``(points, cells, point_data, cell_data, segments
        (S, 2, 3), segment_regions (S,))``: the end points in m and the region
        tag of the edges of each section (a triangle or a quadrilateral, never
        the diagonal of a quadrilateral), unfolded as the cells; an edge shared
        by two sections or images is listed once per section.

    Raises:
        ValueError: The plane misses the drawn support.
        gfem.CurvedMeshUnsupportedError: The plane cuts a curved tetrahedron.
    """
    samples = [_leaf_sample(leaf, axis, c, n, tags) for leaf in _leaves(obj)]
    head = samples[0]
    if head is None or len(head[1]) == 0:
        _miss(obj, axis, c, tags)
    points, cells, data, cell_data = head[:4]
    data = dict(data)
    for other in samples[1:]:
        if other is None or other[0].shape != points.shape:
            msg = (
                "the parts of a field were cut at different points; this is a "
                "bug in gfem, please report it"
            )
            raise RuntimeError(msg)
        for key, values in other[2].items():
            data[key] = data[key] + values
    if outline:
        return points, cells, data, cell_data, head[4], head[5]
    return points, cells, data, cell_data


def _leaf_centroids(leaf: Any, axis: str, c: float, tags: list[int]) -> Any:
    """One leaf's section centroids, unfolded across its symmetry planes."""
    solved, planes, mask, centres, tolerance = _setting(leaf, axis, c, tags)
    mesh = solved.mesh
    topology = mesh._topology  # noqa: SLF001
    pieces = []
    for centre in centres:
        found = geometry(mesh, mask, axis, centre, 1)
        if len(found.cells) == 0:
            continue
        where = found.polygons
        _curved.refuse_tets(
            mesh,
            "point_read",
            np.unique(where.tetrahedra),
            f"A plane cut at {axis}={centre:g} m",
        )
        values = _read(leaf, where)
        if np.iscomplexobj(values):
            data = {
                f"{solved.quantity}_real": values.real,
                f"{solved.quantity}_imag": values.imag,
            }
        else:
            data = {solved.quantity: values}
        cell_data = {"region": topology.volume_tags[where.tetrahedra]}
        # the unfolding reflects points and signs; a point is a degenerate cell
        # of two equal indices, whose order an odd reflection may swap
        index = np.arange(len(found.polygon_points))
        sample = _symmetry.unfold_sample(
            (
                found.polygon_points,
                np.stack([index, index], axis=1),
                data,
                cell_data,
            ),
            planes,
            solved.quantity,
        )
        on = np.abs(sample[0][:, _AXES.index(axis)] - c) <= tolerance
        coincident = _on_plane(planes, axis, c)
        if coincident:
            on &= (sample[3]["image"] & coincident) == 0
        pieces.append((sample, on, np.tile(found.polygon_areas, 2 ** len(planes))))
    if not pieces:
        return None
    return (
        np.concatenate([p[0][0][p[1]] for p in pieces]),
        {
            key: np.concatenate([p[0][2][key][p[1]] for p in pieces])
            for key in pieces[0][0][2]
        },
        np.concatenate([p[0][3]["region"][p[1]] for p in pieces]),
        np.concatenate([p[2][p[1]] for p in pieces]),
    )


def centroids(obj: Any, axis: str, c: float, tags: list[int]) -> Any:
    r"""The field read at the centroid of each section of the plane ``axis = c``.

    A section is the triangle or quadrilateral where the plane cuts a
    tetrahedron, as in `sample`; its centroid is the mean of the barycentric
    coordinates of its corners, and the field is read there exactly, in its
    tetrahedron. The model's symmetry planes are unfolded as in `sample`.

    Args:
        obj: As for `sample`.
        axis: ``"x"``, ``"y"`` or ``"z"``.
        c: The position of the plane in m.
        tags: The region tags to cut.

    Returns:
        ``(points (E, 3), point_data, regions (E,), areas (E,))``: the centroids
        in m, the values in the engine's sample format, the region tag and the
        area (:math:`\mathrm{m}^2`) of each section.

    Raises:
        ValueError: The plane misses the drawn support.
        gfem.CurvedMeshUnsupportedError: The plane cuts a curved tetrahedron.
    """
    found = [_leaf_centroids(leaf, axis, c, tags) for leaf in _leaves(obj)]
    head = found[0]
    if head is None or len(head[0]) == 0:
        _miss(obj, axis, c, tags)
    points, data, regions, areas = head
    data = dict(data)
    for other in found[1:]:
        if other is None or other[0].shape != points.shape:
            msg = (
                "the parts of a field were cut at different points; this is a "
                "bug in gfem, please report it"
            )
            raise RuntimeError(msg)
        for key, values in other[1].items():
            data[key] = data[key] + values
    return points, data, regions, areas
