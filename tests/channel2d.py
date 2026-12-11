"""A structured-triangle channel with two line ports and a body, as a gmsh file."""

import itertools
from pathlib import Path

import numpy as np


def _axis(points: list[float], h: float) -> np.ndarray:
    """Coordinates through ``points``, cells at most ``h`` between consecutive ones."""
    out: list = [points[0]]
    for a, b in itertools.pairwise(points):
        n = max(1, int(np.ceil((b - a) / h - 1e-9)))
        out += list(np.linspace(a, b, n + 1)[1:])
    return np.array(out)


def write_channel(  # noqa: PLR0912
    path: Path | str,
    *,
    length: float,
    height: float,
    block: tuple[float, ...],
    h: float,
) -> Path:
    """A ``length`` x ``height`` channel with a rectangular body, a gmsh msh 2.2 file.

    ``block`` is ``(x0, x1)`` for a body spanning the full height or ``(x0,
    x1, y0, y1)``. Cells are at most ``h`` and conform to the body's sides;
    the diagonals alternate. Areas "air" and "block"; lines "port1" (x = 0),
    "port2" (x = ``length``), "walls" (y = 0 and y = ``height``, the body's
    top and bottom included) and "face" (every edge between the body and the
    air; nothing refers to it unless a test gives it a boundary condition).
    Coordinates are in the file's unit (read it with ``length_unit``).
    """
    x0, x1 = block[:2]
    y0, y1 = block[2:] if len(block) == 4 else (0.0, height)
    xs = _axis(sorted({0.0, x0, x1, length}), h)
    ys = _axis(sorted({0.0, y0, y1, height}), h)
    nx, ny = len(xs) - 1, len(ys) - 1

    def nid(i: int, j: int) -> int:
        return j * (nx + 1) + i + 1

    def inside(i: int, j: int) -> bool:
        xm, ym = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
        return x0 < xm < x1 and y0 < ym < y1

    tris, lines = [], []
    for j in range(ny):
        for i in range(nx):
            tag = 2 if inside(i, j) else 1
            n00, n10, n11, n01 = (
                nid(i, j),
                nid(i + 1, j),
                nid(i + 1, j + 1),
                nid(i, j + 1),
            )
            if (i + j) % 2:
                tris += [(tag, (n00, n10, n11)), (tag, (n00, n11, n01))]
            else:
                tris += [(tag, (n00, n10, n01)), (tag, (n10, n11, n01))]
    for j in range(ny):
        lines.append((11, (nid(0, j + 1), nid(0, j))))
        lines.append((12, (nid(nx, j), nid(nx, j + 1))))
    for i in range(nx):
        lines.append((13, (nid(i, 0), nid(i + 1, 0))))
        lines.append((13, (nid(i + 1, ny), nid(i, ny))))
    # the body's sides: an edge between a body cell and an air cell
    for j in range(ny):
        for i in range(nx):
            if inside(i, j):
                continue
            if i > 0 and inside(i - 1, j):
                lines.append((14, (nid(i, j), nid(i, j + 1))))
            if i < nx - 1 and inside(i + 1, j):
                lines.append((14, (nid(i + 1, j + 1), nid(i + 1, j))))
            if j > 0 and inside(i, j - 1):
                lines.append((14, (nid(i + 1, j), nid(i, j))))
            if j < ny - 1 and inside(i, j + 1):
                lines.append((14, (nid(i, j + 1), nid(i + 1, j + 1))))
    names = {
        (2, 1): "air",
        (2, 2): "block",
        (1, 11): "port1",
        (1, 12): "port2",
        (1, 13): "walls",
        (1, 14): "face",
    }
    els = [f"2 2 {t} {t} {' '.join(map(str, c))}" for t, c in tris]
    els += [f"1 2 {t} {t} {' '.join(map(str, c))}" for t, c in lines]
    nodes = [(x, y) for y in ys for x in xs]
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
        *(f'{d} {t} "{n}"' for (d, t), n in names.items()),
        "$EndPhysicalNames",
        "$Nodes",
        str(len(nodes)),
        *(f"{i} {float(x)!r} {float(y)!r} 0" for i, (x, y) in enumerate(nodes, 1)),
        "$EndNodes",
        "$Elements",
        str(len(els)),
        *(f"{i} {e}" for i, e in enumerate(els, 1)),
        "$EndElements",
        "",
    ]
    path = Path(path)
    path.write_text("\n".join(text), encoding="utf-8")
    return path
