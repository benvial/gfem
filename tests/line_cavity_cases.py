"""A dielectric line and a closed cavity, a coarse mesh, and the order-1 resonance.

The cavity (11 to 20 mm) is behind a metal wall; the line (0 to 10 mm) has two
lumped ports. A `pmg_gmres` solve near the cavity's lowest resonance at order 1 is
what its order-1 level, factored by a direct solve, cannot do on so coarse a mesh:
that level is nearly singular there. The model is built from a directory, so a
function launched on ranks can build it from arguments that pickle.
"""

from pathlib import Path

import numpy as np
import structured_meshes as sm

import gfem

#: The order of the solve; the p-multigrid's lowest level is order 1.
ORDER = 2
#: Cells of the line and the cavity along x, y and z at ``refine=1``: 4 and 3, 3, 2.
CELLS = (4, 3, 2)


def _edges(refine: int):
    return (
        np.concatenate(
            [
                np.linspace(0, 10, CELLS[0] * refine + 1),
                np.linspace(11, 20, 3 * refine + 1),
            ]
        ),
        np.linspace(0, 7, CELLS[1] * refine + 1),
        np.linspace(0, 5, CELLS[2] * refine + 1),
    )


def _volume(c):
    return "line" if c[0] < 10 else "metal" if c[0] < 11 else "cav"


def _surface(c):
    for x, name in ((0, "port1"), (10, "port2"), (11, "wall"), (20, "wall")):
        if abs(c[0] - x) < 1e-6:
            return name
    for z, name in ((0, "bottom"), (5, "top")):
        if abs(c[2] - z) < 1e-6:
            return name if c[0] < 10 else "wall"
    return "side" if c[0] < 10 else "wall"


def model(directory: Path, refine: int = 1) -> gfem.Model:
    """The line and the cavity, the metal between them excluded."""
    path = Path(directory) / f"line_cavity_{refine}.msh"
    if not path.exists():
        sm.write_msh22(path, sm.structured(_edges(refine), _volume, _surface))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"line": gfem.Material(eps_r=4.0), "cav": gfem.Material()},
        excluded=["metal"],
        boundaries=[gfem.PEC(s) for s in ("bottom", "top", "wall")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def resonance(m: gfem.Model, order: int = 1) -> float:
    """The lowest resonance of the lossless mode of ``m`` at ``order``, in Hz.

    The mode with the smallest damping among four modes found next to 27 GHz.
    """
    options = gfem.SolverOptions(linear_solver="direct", order=order, gauge="none")
    omega = np.asarray(
        gfem.solve(m, gfem.Eigenmode(2.7e10, n_modes=4), options=options).omega
    )
    return float((omega.real / 2 / np.pi)[np.argmin(np.abs(omega.imag / omega.real))])


def scattering(m: gfem.Model, frequency: float, solver: str, **kwargs) -> np.ndarray:
    """The first S matrix of a driven solve at ``frequency`` with ``solver``."""
    options = gfem.SolverOptions(linear_solver=solver, order=ORDER)
    result = gfem.solve(m, gfem.Driven(float(frequency)), options=options, **kwargs)
    return np.asarray(result.s.values)[0]
