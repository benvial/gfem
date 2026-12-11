"""Smoke test of the conda package: a 2D waveguide solve on a tiny mesh.

A straight 220 nm silicon slab in silica, 1 um long, between two line ports,
written as a gmsh msh 2.2 file by hand (no gmsh, no rich: core dependencies
only). At 1.55 um the guide carries the Ez fundamental mode. The guide is
lossless and uniform, so the transmission |S21|^2 is close to 1 and the
reflection |S11|^2 close to 0, up to the discretisation error of this coarse mesh.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.constants import c

import gfem

# the recipe passes the version it builds, so the test follows the release
assert gfem.__version__ == sys.argv[1], (gfem.__version__, sys.argv[1])


def write_slab(path, thick=0.22, clear=0.6, length=1.0, h_core=0.055, h_clad=0.165):
    """A structured triangle mesh in um (regions core, clad; lines port1-2, outer)."""
    half = thick / 2
    n_core = max(1, int(np.ceil(half / h_core - 1e-9)))
    n_clad = max(1, int(np.ceil(clear / h_clad - 1e-9)))
    up = np.concatenate(
        [np.linspace(0, half, n_core + 1), half + np.linspace(0, clear, n_clad + 1)[1:]]
    )
    ys = np.concatenate([-up[::-1], up[1:]])
    xs = np.array([0.0, length / 2, length])
    ny = len(ys)

    def node(i, j):
        return 1 + i * ny + j

    nodes = [(node(i, j), x, y) for i, x in enumerate(xs) for j, y in enumerate(ys)]
    elements = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            tag = 1 if abs(0.5 * (ys[j] + ys[j + 1])) < half else 2
            a, b, d = node(i, j), node(i + 1, j), node(i, j + 1)
            cc = node(i + 1, j + 1)
            elements += [(2, tag, (a, b, cc)), (2, tag, (a, cc, d))]
    for j in range(ny - 1):
        elements.append((1, 4, (node(0, j), node(0, j + 1))))
        elements.append((1, 5, (node(len(xs) - 1, j + 1), node(len(xs) - 1, j))))
    for i in range(len(xs) - 1):
        elements.append((1, 3, (node(i + 1, 0), node(i, 0))))
        elements.append((1, 3, (node(i, ny - 1), node(i + 1, ny - 1))))
    names = [
        (2, 1, "core"),
        (2, 2, "clad"),
        (1, 3, "outer"),
        (1, 4, "port1"),
        (1, 5, "port2"),
    ]
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
    ]
    text += [f'{dim} {tag} "{name}"' for dim, tag, name in names]
    text += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    text += [f"{k} {float(x)!r} {float(y)!r} 0" for k, x, y in nodes]
    text += ["$EndNodes", "$Elements", str(len(elements))]
    for e, (dim, tag, conn) in enumerate(elements, start=1):
        text.append(
            f"{e} {2 if dim == 2 else 1} 2 {tag} {tag} " + " ".join(map(str, conn))
        )
    text += ["$EndElements", ""]
    Path(path).write_text("\n".join(text))
    return path


with tempfile.TemporaryDirectory() as tmp:
    mesh = gfem.Mesh.from_gmsh(write_slab(Path(tmp) / "slab.msh"), length_unit="um")
    model = gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=3.476**2),
            "clad": gfem.Material(eps_r=1.444**2),
        },
        boundaries=[gfem.PEC("outer")],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )
    frequency = c / 1.55e-6
    problem = gfem.Driven([frequency], excite="p1", polarization="Ez")
    result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    s11 = complex(np.asarray(result.s["p1", "p1"])[0])
    s21 = complex(np.asarray(result.s["p2", "p1"])[0])

assert np.isfinite([s11, s21]).all()
print(f"|S11|^2 = {abs(s11) ** 2:.4g}, |S21|^2 = {abs(s21) ** 2:.4g}")
# Sanity bounds, not accuracy claims: measured |S11|^2 = 0.0092 and |S21|^2 = 0.966
# on this coarse mesh (the rest, 2.5%, goes to the projection onto the port mode
# and the discretisation); the bounds leave 2x margin across BLAS builds.
assert abs(s21) ** 2 > 0.9, abs(s21) ** 2
assert abs(s11) ** 2 < 0.05, abs(s11) ** 2
# a passive guide never gains power
assert abs(s11) ** 2 + abs(s21) ** 2 < 1 + 1e-6
