r"""Shared cells of the 2D Floquet tests, written without gmsh.

Lines ``left`` and ``right`` are paired, ``top`` and ``bottom`` are open (a
Floquet port each), areas ``air`` above and ``glass`` below the line
$y = 0$, and for a grating a ridge of glass on that line.
"""

import math

import numpy as np
import scipy.constants as const

import gfem

UM = 1e-6
FREQUENCY = const.c / UM  # lambda = 1 um
K0 = 2 * math.pi * FREQUENCY / const.c  # rad/m
EPS_GLASS = 2.25
#: The pair, the polarization of each field and the port polarization it reads.
PORT_POLARIZATION = {"Ez": "TE", "Hz": "TM"}


def _write_cell(path, *, a, nx, y0=-0.5, y1=0.5, ny=10, ridge=None, split=False):
    """A gmsh 2.2 file of the cell in um, triangles and lines only.

    Every square splits along one diagonal, so the left and right lines match
    node for node. Areas ``air`` (y > 0), ``glass`` (y < 0) and, where
    ``ridge = (width, height)`` is given, ``ridge`` (0 < y < height,
    x < width) of the glass's material; lines ``left``, ``right``, ``bottom``,
    ``top``. With ``split`` the bottom line is two lines, ``bottom_a`` (the
    left half of the period) and ``bottom_b``.
    """
    xs = np.round(np.linspace(0.0, a, nx + 1), 9)
    ys = np.round(np.linspace(y0, y1, ny + 1), 9)
    ny1 = len(ys)

    def node(i, j):
        return 1 + i * ny1 + j

    names = {1: "air", 2: "glass"}
    if ridge is not None:
        names[3] = "ridge"
    lines = {4: "left", 5: "right", 6: "bottom", 7: "top"}
    if split:
        lines = {4: "left", 5: "right", 6: "bottom_a", 8: "bottom_b", 7: "top"}
    elements = []
    for i in range(nx):
        for j in range(ny):
            xm, ym = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            tag = 1 if ym > 0 else 2
            if ridge is not None and 0 < ym < ridge[1] and xm < ridge[0]:
                tag = 3
            p, q, r, s = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            elements += [(2, tag, (p, q, r)), (2, tag, (p, r, s))]
    for j in range(ny):
        elements.append((1, 4, (node(0, j), node(0, j + 1))))
        elements.append((1, 5, (node(nx, j), node(nx, j + 1))))
    for i in range(nx):
        half = split and xs[i] >= 0.5 * a - 1e-12
        elements.append((1, 8 if half else 6, (node(i, 0), node(i + 1, 0))))
        elements.append((1, 7, (node(i, ny), node(i + 1, ny))))
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    text += [str(len(names) + len(lines))]
    text += [f'2 {t} "{n}"' for t, n in names.items()]
    text += [f'1 {t} "{n}"' for t, n in lines.items()]
    text += ["$EndPhysicalNames", "$Nodes", str((nx + 1) * ny1)]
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


def _materials(ridge=False):
    out = {"air": gfem.Material(), "glass": gfem.Material(eps_r=EPS_GLASS)}
    if ridge:
        out["ridge"] = gfem.Material(eps_r=EPS_GLASS)
    return out


def _ports(polarization, orders=(0,), *, offset=0.0):
    return [
        gfem.FloquetPort(
            f"{tag}{m}",
            surface,
            order=(m, 0),
            polarization=polarization,
            offset=offset,
        )
        for tag, surface in (("R", "top"), ("T", "bottom"))
        for m in orders
    ]


def _model(mesh, ports, *, ridge=False):
    return gfem.Model(
        mesh,
        materials=_materials(ridge),
        boundaries=[gfem.Periodic(("left", "right"))],
        ports=ports,
    )
