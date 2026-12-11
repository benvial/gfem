"""A split symmetry plane through the real `gfem.solve` across ranks.

The V5 T splitter (its side port imaged by a "both" plane) solved on ranks
against the same solve in pytest's one process. Each rank merges the sectors'
port modes on rank 0's answer (`gfem._split.plan_ports`), so the sector plan
is the same on every rank: S then agrees bit for bit across ranks
(`on_ranks`), and with one process to `S_GATE`.
"""

import numpy as np
import pytest
from ranks import on_ranks
from symmetry_cases import (
    BOX_F,
    F,
    L,
    plate_mesh,
    source_box_mesh,
    source_box_model,
    split_plate_model,
)

import gfem
from gfem import _petsc

#: Relative to the largest entry of the one-process S: the rank gate of the
#: other launched solves (a direct solve per sector differs only by the
#: distributed sums' order, round-off times conditioning, far below it).
S_GATE = 1e-9
BOTH_X = gfem.SymmetryPlane("x", "both")
#: The torque's arm scale, m: the block's half diagonal (as in the serial test).
ARM = 1e-6 * float(np.hypot(0.4, 0.2))

#: A direct solve above one rank needs the MPI PETSc stack.
pytestmark = pytest.mark.skipif(not _petsc.has_mpi(), reason="needs the MPI stack")


def _tee(directory):
    from pathlib import Path

    half = plate_mesh(Path(directory) / "half.msh", half_x=True, side=True)
    model = split_plate_model(half, (BOTH_X,), side=True)
    result = gfem.solve(
        model,
        gfem.Driven(F),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )
    return result.s.ports, np.asarray(result.s.values)


@pytest.mark.parametrize("ranks", [2, 3])
def test_the_split_t_splitter_on_ranks_is_the_one_process_s(tmp_path, ranks):
    ports_one, s_one = _tee(tmp_path)
    (ports, s), *_ = on_ranks(_tee, tmp_path, ranks=ranks, limit=300)
    assert ports == ports_one == ("p1", "p2", "out", "out~x")
    assert np.abs(s_one).max() > 0.1  # a transmitting splitter
    error = np.abs(s - s_one).max() / np.abs(s_one).max()
    print(f"split V5 ranks={ranks} S error={error:.3g}")  # noqa: T201
    assert error < S_GATE, f"S off by {error:.3g} relative"


def _near_port1(c):
    """The stretch towards port 1, two elements clear of the side ports' surfaces."""
    return c[:, 2] < L / 6


def _tee_power_flow(directory):
    from pathlib import Path

    half = plate_mesh(Path(directory) / "half.msh", half_x=True, side=True)
    model = split_plate_model(half, (BOTH_X,), side=True)
    result = gfem.solve(
        model,
        gfem.Driven(F, keep_fields=True),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )
    return np.array(
        [
            [
                float(
                    gfem.power_flow(result.e_field(f, name), _near_port1, model=model)
                )
                for name in ("p1", "p2", "out", "out~x")
            ]
            for f in F
        ]
    )


def test_the_split_t_splitters_power_flow_on_ranks_is_the_one_process_value(tmp_path):
    # the kept field is a sum of parts, each read collectively in the parts' fixed
    # order; the rank-gate reasoning of `S_GATE` applies to each part's reading
    one = _tee_power_flow(tmp_path)
    flow, *_ = on_ranks(_tee_power_flow, tmp_path, ranks=2, limit=300)
    assert np.abs(one).max() > 1e-3  # power crosses the surface
    error = np.abs(flow - one).max() / np.abs(one).max()
    print(f"split power_flow ranks=2 error={error:.3g}")  # noqa: T201
    assert error < S_GATE, f"power flow off by {error:.3g} relative"


def _box_force(directory):
    """The force and torque on a block of the source box, a dipole off the plane."""
    from pathlib import Path

    half = source_box_mesh(Path(directory) / "box.msh", half_x=True, block=True)
    model = source_box_model(half, (BOTH_X,))
    dipole = gfem.ElectricDipole(
        "d", position=(-0.337e-6, -0.413e-6, 0.737e-6), moment=(1e-15, 2e-15, 3e-15)
    )
    result = gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=[dipole], keep_fields=True),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )
    out = gfem.optical_force(result.e_field(BOX_F, "d"), "block", model=model)
    return np.concatenate([np.asarray(out.force), np.asarray(out.torque)])


def test_the_split_force_on_ranks_is_the_one_process_value(tmp_path):
    # the images are read in a fixed order, each a collective call; the rank-gate
    # reasoning of `S_GATE` applies to the sums of each image
    one = _box_force(tmp_path)
    force, *_ = on_ranks(_box_force, tmp_path, ranks=2, limit=300)
    assert abs(one[0]) > 1e-3 * np.abs(one[:3]).max()  # the split normal is live
    error = np.abs(force[:3] - one[:3]).max() / np.abs(one[:3]).max()
    print(f"split optical_force ranks=2 error={error:.3g}")  # noqa: T201
    assert error < S_GATE, f"force off by {error:.3g} relative"
    # the torque is the shell sum of r x f about the origin, so its rank-to-rank
    # round-off is the force's times the lever arm: the gate is S_GATE of the
    # largest force times ARM (the serial test's scale), not of the torque's own
    # largest entry, which a cancelling sum may leave far below that
    error = np.abs(force[3:] - one[3:]).max() / (np.abs(one[:3]).max() * ARM)
    print(f"split optical_torque ranks=2 error={error:.3g}")  # noqa: T201
    assert error < S_GATE, f"torque off by {error:.3g} of |F| ARM"
