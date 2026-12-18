"""A field of a 2D mesh drawn on its mesh, or of a 3D mesh on a plane cut."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

import gfem
from gfem import _cut, _probe
from gfem._checks import is_traced
from gfem._field import Field
from gfem.plot._colormaps import ramp_name
from gfem.plot._draw import (
    ARROW_LENGTH,
    LENGTH_SCALES,
    PI_LABELS,
    PI_TICKS,
    REGISTRY,
    Drawn,
    _axes,
    _check_kind,
    _infer_kind,
    _label_of,
    _log_label,
    _scale_options,
    _scaled_axis,
    _shown,
    _turn,
)
from gfem.plot._rules import limits
from gfem.plot._scene import _regions

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import TriMesh
    from matplotlib.quiver import Quiver

AXES = ("x", "y", "z")
#: Most arrows drawn on a mesh; above, every k-th element is kept.
MAX_ARROWS = 600
#: The edges of a triangle, as pairs of its corners.
_TRIANGLE_EDGES = np.array([(0, 1), (1, 2), (2, 0)])


def _subdivisions(subdivisions: Any, order: int) -> int:
    if subdivisions is None:
        # two segments per polynomial degree (a curved element is already at
        # least two: order 1 gives 2)
        return 2 * max(order, 1)
    if (
        isinstance(subdivisions, (bool, np.bool_))
        or not isinstance(subdivisions, (int, np.integer))
        or subdivisions < 1
    ):
        msg = f"subdivisions must be an int >= 1, got {subdivisions!r}"
        raise ValueError(msg)
    return int(subdivisions)


def _values(source: Field, data: dict[str, np.ndarray]) -> np.ndarray:
    q = source.quantity
    if source.is_complex:
        return np.asarray(data[f"{q}_real"]) + 1j * np.asarray(data[f"{q}_imag"])
    return np.asarray(data[q])


def _pick(values: np.ndarray, component: str | None) -> np.ndarray:
    """The drawn scalar of vector values: one in-plane component or the magnitude."""
    if component is None:
        return values
    if component == "magnitude":
        return np.sqrt(np.sum(np.abs(values) ** 2, axis=-1))
    return values[:, AXES.index(component)]


def _plane(
    source: Field, x: Any, y: Any, z: Any, name: str = "field"
) -> tuple[str, float] | None:
    """The cut plane ``(axis, position)`` of a 3D mesh's field, ``None`` on a 2D one."""
    given = {name: v for name, v in (("x", x), ("y", y), ("z", z)) if v is not None}
    if source.mesh.dim == 2:
        if given:
            msg = (
                "x=, y= and z= cut a field of a 3D mesh; a field of a 2D mesh is "
                "drawn on its mesh: drop them"
            )
            raise ValueError(msg)
        return None
    if len(given) != 1:
        msg = (
            f"gfem.plot.{name} draws a field of a 3D mesh on a plane cut: pass "
            f"exactly one of x=, y= or z= (metres), got {len(given)}"
        )
        raise ValueError(msg)
    ((axis, position),) = given.items()
    try:
        value = float(position)
    except (TypeError, ValueError):
        value = float("nan")
    if isinstance(position, (bool, np.bool_)) or not np.isfinite(value):
        msg = f"{axis}= must be a finite position in metres, got {position!r}"
        raise ValueError(msg)
    return axis, value


def _check_component(source: Field, component: str | None, *, cut: bool) -> None:
    vector = _probe.COMPONENTS[source.space] == 3
    if component is not None and component not in (*AXES, "magnitude"):
        msg = f"component must be 'x', 'y', 'z', 'magnitude' or None, got {component!r}"
        raise ValueError(msg)
    if component is not None and not vector:
        msg = f"{source.quantity} is a scalar field; drop component="
        raise ValueError(msg)
    if component == "z" and not cut:
        msg = (
            "a 2D mesh's vector field has no z component (it is zero); "
            "pick 'x', 'y' or 'magnitude'"
        )
        raise ValueError(msg)
    if component is None and vector:
        msg = (
            "gfem.plot.field draws a scalar; pick component='x', 'y' or "
            "'magnitude' of a vector field"
        )
        raise ValueError(msg)


def _check(
    obj: Any,
    source: Field,
    *,
    kind: str | None,
    phase: float,
    component: str | None,
    regions: Any,
    subdivisions: Any,
    x: Any,
    y: Any,
    z: Any,
    kwargs: dict[str, Any],
) -> tuple[list[str], int, str, str, bool, tuple[str, float] | None]:
    """Every check that needs no data, in the documented order.

    Returns the region names, the cuts, the drawn quantity, the kind, whether
    the drawn scalar is complex and the cut plane (``None`` on a 2D mesh).
    """
    plane = _plane(source, x, y, z)
    source._refuse_export()  # noqa: SLF001
    if is_traced(source):
        msg = (
            "gfem.plot.field needs concrete values and cannot run under "
            "jax.jit, jax.grad or jax.vmap; draw the field outside the "
            "transformed function."
        )
        raise TypeError(msg)
    _check_component(source, component, cut=plane is not None)
    names = _regions(source, regions)
    n = _subdivisions(subdivisions, obj.order)
    if "shading" in kwargs:
        msg = (
            "shading= is not a keyword of a field on its mesh (it is Gouraud-shaded "
            "on sub-triangles); use subdivisions= for finer detail"
        )
        raise ValueError(msg)
    quantity = source.quantity
    is_complex = bool(source.is_complex)
    if component == "magnitude":
        quantity, is_complex = f"|{quantity}|", False
    elif component is not None:
        quantity += component
    drawn = _check_kind(
        kind, _infer_kind(is_complex, quantity, source.unit), is_complex, phase
    )
    return names, n, quantity, drawn, is_complex, plane


def _triangle_edges(
    points: np.ndarray, cells: np.ndarray, region: np.ndarray, tags: list[int], n: int
) -> np.ndarray:
    """The ``(S, 2, 3)`` end points of the edges of the drawn triangles.

    The sample lists each element's lattice contiguously, :math:`(n + 1)(n + 2) / 2`
    points per element, whose corners are the lattice points ``(0, 0)``,
    ``(n, 0)`` and ``(0, n)``: the first, the ``n + 1``-th and the last.
    """
    size = (n + 1) * (n + 2) // 2
    elements = np.unique(cells[np.isin(region, tags), 0] // size)
    corner = points[elements[:, None] * size + np.array([0, n, size - 1])]
    return corner[:, _TRIANGLE_EDGES]


def _draw_edges(ax: Axes, segments: np.ndarray, zorder: float) -> None:
    """Add the distinct ``(S, 2, 2)`` segments, shared ones once, to ``ax``."""
    import matplotlib as mpl
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    ends = segments.reshape(-1, segments.shape[-1])
    # corners of one node differ by round-off of the reference map (about
    # 1e-15 of the extent, one to four ulps), while an element is never a
    # millionth of the drawing across: that gap separates "same node" from
    # "two nodes"
    scale = float(np.ptp(ends, axis=0).max())
    tree = KDTree(ends)
    pairs = tree.query_pairs(1e-6 * scale, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ends),) * 2
    )
    _, node = connected_components(graph, directed=False)
    keys = np.sort(node.reshape(-1, 2), axis=1)
    keys = np.unique(keys[keys[:, 0] != keys[:, 1]], axis=0)
    first = np.full(node.max() + 1, -1)
    first[node[::-1]] = np.arange(len(node))[::-1]  # one representative per node
    collection = LineCollection(
        ends[first[keys]],
        linewidths=0.3,
        colors=[to_rgba(mpl.rcParams["text.color"], 0.35)],
        zorder=zorder,
    )
    ax.add_collection(collection)


def _sampled(
    obj: Any, plane: tuple[str, float] | None, n: int, tags: list[int], *, edges: bool
) -> tuple[Any, ...]:
    """The sample of the mesh or the cut, the outline segments and the drawn axes."""
    if plane is None:
        points, cells, data, cell_data = obj._sampled(True, n)  # noqa: SLF001
        segments = (
            _triangle_edges(points, cells, cell_data["region"], tags, n)
            if edges
            else None
        )
        return points, cells, data, cell_data, segments, (0, 1)
    points, cells, data, cell_data, segments, _ = _cut.sample(
        obj, *plane, n, tags, outline=True
    )
    # right-handed drawn axes: z=c draws (x, y), x=c (y, z), y=c (x, z)
    return (
        points,
        cells,
        data,
        cell_data,
        segments,
        tuple(k for k in range(3) if AXES[k] != plane[0]),
    )


def mesh_field(
    obj: Any,
    *,
    ax: Axes | None,
    kind: str | None,
    log: bool,
    phase: float,
    colorbar: bool,
    component: str | None,
    regions: Any,
    subdivisions: Any,
    x: Any = None,
    y: Any = None,
    z: Any = None,
    edges: bool = False,
    kwargs: dict[str, Any],
) -> TriMesh:
    """Draw ``obj`` (see `gfem.plot.field`)."""
    source = obj.field if isinstance(obj, gfem.RecoveredField) else obj
    names, n, quantity, drawn_kind, is_complex, plane = _check(
        obj,
        source,
        kind=kind,
        phase=phase,
        component=component,
        regions=regions,
        subdivisions=subdivisions,
        x=x,
        y=y,
        z=z,
        kwargs=kwargs,
    )
    tags = [source.mesh.region(name).tag for name in names]
    points, cells, data, cell_data, segments, columns = _sampled(
        obj, plane, n, tags, edges=edges
    )
    values = _pick(_values(source, data), component)
    cells = cells[np.isin(cell_data["region"], tags)]
    used, inverse = np.unique(cells, return_inverse=True)
    cells = inverse.reshape(cells.shape)
    points, values = points[used], values[used]
    if not np.isfinite(values).any():
        msg = (
            "nothing to draw: no sample point lies where the field is defined (all NaN)"
        )
        raise ValueError(msg)
    found = limits(values, drawn_kind, log=log)

    from matplotlib.tri import Triangulation

    ax = _axes(ax)
    label = _label_of(quantity, source.unit, is_complex, drawn_kind)
    if found["norm"] == "log":
        label = _log_label(label)
    shown = _shown(values, drawn_kind, phase)
    if np.ma.isMaskedArray(shown):
        # tripcolor drops a mask: weak phases are drawn NaN (the bad colour)
        shown = np.ma.filled(shown.astype(float), np.nan)
    if found["norm"] == "log":
        shown = np.maximum(shown, found["vmin"])  # below the span: the floor colour
    triangulation = Triangulation(points[:, columns[0]], points[:, columns[1]], cells)
    options: dict[str, Any] = {
        "cmap": ramp_name(drawn_kind),
        **_scale_options(found, kwargs),
        **kwargs,
    }
    artist = ax.tripcolor(triangulation, shown, shading="gouraud", **options)
    if edges:
        _draw_edges(ax, segments[..., columns], artist.get_zorder() + 1)
    ax.set_aspect("equal")
    ax.grid(visible=False)  # a grid over a map hides the data
    peak = float(np.max(np.abs(points[:, columns])))
    _scaled_axis(ax.xaxis, AXES[columns[0]], peak, LENGTH_SCALES)
    _scaled_axis(ax.yaxis, AXES[columns[1]], peak, LENGTH_SCALES)
    if colorbar:
        bar = ax.figure.colorbar(artist, ax=ax, label=label)
        if drawn_kind == "phase":
            bar.set_ticks(PI_TICKS)
            bar.set_ticklabels(PI_LABELS)
    registered = Drawn(drawn_kind, bool(np.iscomplexobj(values)), phase, None, found)
    if drawn_kind == "signed" and registered.complex:

        def update(artist: Any, angle: float) -> None:
            artist.set_array(_turn(values, angle))

        registered.update = update
    REGISTRY[artist] = registered
    return artist


def _thin(count: int) -> np.ndarray:
    """The elements kept of ``count``: every ``ceil(count / MAX_ARROWS)``-th."""
    return np.arange(0, count, max(1, math.ceil(count / MAX_ARROWS)))


def _elements(
    obj: Any, plane: tuple[str, float] | None, tags: list[int]
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray] | None, tuple[int, int]]:
    """The centroids ``(E, 3)``, areas, point data and drawn axes of the elements.

    The data are ``None`` for a 2D mesh, whose values ``obj.at`` reads.
    """
    if plane is None:
        points, cells, _, cell_data = obj._sampled(True, 1)  # noqa: SLF001
        cells = cells[np.isin(cell_data["region"], tags)]
        corner = points[cells]  # (E, 3, 3)
        area = 0.5 * np.abs(
            np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])[:, 2]
        )
        return corner.mean(axis=1), area, None, (0, 1)
    points, data, _, area = _cut.centroids(obj, *plane, tags)
    first, second = (k for k in range(3) if AXES[k] != plane[0])
    return points, area, data, (first, second)


def mesh_arrows(
    obj: Any,
    *,
    ax: Axes | None,
    phase: float,
    regions: Any,
    x: Any = None,
    y: Any = None,
    z: Any = None,
    kwargs: dict[str, Any],
) -> Quiver:
    """Draw the in-plane vectors of ``obj`` at its elements' centroids."""
    import matplotlib as mpl

    source = obj.field if isinstance(obj, gfem.RecoveredField) else obj
    plane = _plane(source, x, y, z, "arrows")
    source._refuse_export()  # noqa: SLF001
    if is_traced(source):
        msg = (
            "gfem.plot.arrows needs concrete values and cannot run under "
            "jax.jit, jax.grad or jax.vmap; draw the field outside the "
            "transformed function."
        )
        raise TypeError(msg)
    if _probe.COMPONENTS[source.space] != 3:
        msg = (
            f"{source.quantity} is a scalar field; gfem.plot.arrows draws a vector "
            "field (draw a scalar with gfem.plot.field)"
        )
        raise ValueError(msg)
    is_complex = bool(source.is_complex)
    if phase != 0.0 and not is_complex:
        msg = "a real field has no phase: it is static or time-averaged"
        raise ValueError(msg)
    tags = [source.mesh.region(name).tag for name in _regions(source, regions)]
    centroid, area, data, columns = _elements(obj, plane, tags)
    if not len(centroid):
        msg = "nothing to draw: no element in the drawn regions"
        raise ValueError(msg)
    if data is None:
        values = np.asarray(obj.at(centroid[:, :2]))
    else:
        values = _values(source, data)
    # the size of an element is the side of the right isosceles triangle of its area
    size = float(np.median(np.sqrt(2.0 * area)))
    keep = _thin(len(centroid))
    centroid, values = centroid[keep], values[keep]
    fu, fv = values[:, columns[0]], values[:, columns[1]]
    if not (np.isfinite(fu) & np.isfinite(fv)).any():
        msg = (
            "nothing to draw: no sample point lies where the field is defined (all NaN)"
        )
        raise ValueError(msg)
    longest = float(np.nanmax(np.hypot(np.abs(fu), np.abs(fv))))
    if longest == 0.0:
        msg = "nothing to draw: every arrow is zero"
        raise ValueError(msg)
    ax = _axes(ax)
    options: dict[str, Any] = {
        "angles": "xy",
        "scale_units": "xy",
        "scale": longest / (ARROW_LENGTH * size),
        "pivot": "mid",
        "width": 0.004,
        "color": mpl.rcParams["text.color"],
        **kwargs,
    }
    quiver = ax.quiver(
        centroid[:, columns[0]],
        centroid[:, columns[1]],
        _turn(fu, phase),
        _turn(fv, phase),
        **options,
    )
    ax.set_aspect("equal")
    ax.grid(visible=False)
    peak = float(np.max(np.abs(centroid[:, columns])))
    _scaled_axis(ax.xaxis, AXES[columns[0]], peak, LENGTH_SCALES)
    _scaled_axis(ax.yaxis, AXES[columns[1]], peak, LENGTH_SCALES)

    def update(artist: Any, angle: float) -> None:
        artist.set_UVC(_turn(fu, angle), _turn(fv, angle))

    REGISTRY[quiver] = Drawn(
        "signed", is_complex, phase, update if is_complex else None
    )
    return quiver
