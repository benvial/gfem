"""`pmg_gmres` through the real `gfem.solve` across MPI ranks.

NGSolve's distributed mesh gives rank 0 no volume elements, so ``ranks=2`` is one
partition of the mesh, ``ranks=3`` two. Every test compares ranks with the same
solve in pytest's one process: S bit for bit across ranks (`on_ranks`), and S to
absolute gates derived below, since a passive model has $|S| \\le 1$ and a PML
model's S11 is only about $10^{-2}$, so a relative gate would fail on its small
entries. The Krylov iterations are compared too: a smoother that lost its
interface layer still converges to the right S, and only the count shows it.

The direct level is MUMPS across ranks on the MPI PETSc stack and NGSolve's master
inverse on rank 0 without it; both routes run here (the second is forced on the
stack), and neither changes the iterations or S beyond round-off.

The periodic cell is `periodic_cases.c1` (one x pair, lossy, two lumped ports). Its
parts cut the long x axis, so the pair's two surfaces sit on two ranks: their DOFs
are shared, and the seam is solved on the direct level with the interface. With
the MPI PETSc stack its S is also held against the ranked direct solve. The Bloch
case is the same cell at `periodic_cases.C1_K`: a general operator, smoothed by
dense blocks, its direct level factored by LU on both routes.
"""

import logging
from pathlib import Path

import numpy as np
import periodic_cases
import pml_cases as pc
import pytest
import structured_meshes as sm
from ranks import on_ranks

import gfem
from gfem import _petsc
from gfem._engine.driven import DrivenRule
from gfem._linalg import pmg, pmg_ranks

#: GMRES stops at this relative preconditioned residual.
TOLERANCE = 1e-10
#: The strip line's cells: 19 734 unknowns at order 2, a few seconds a launch.
CELLS = (30, 6, 3)
FREQUENCY = 5e9
#: One partition against one process: the same arithmetic up to the direct level's
#: factorization and the summation order, so it holds a round-off gate (measured
#: 6e-15), not the tolerance's.
ONE_PARTITION_GATE = 1e-12
#: Against the one-process direct solve: ranked pmg is one GMRES solve to
#: `TOLERANCE`, which one-process pmg already meets (0.05-0.36 of it measured), and
#: |S| <= 1 makes the absolute error the preconditioned residual's bound. Measured
#: 0.58 of it at 2 to 8 partitions.
DIRECT_GATE = TOLERANCE
#: Against one-process pmg: two independent solves, each within `TOLERANCE` of the
#: exact S. Measured 0.54 of it.
PMG_GATE = 2 * TOLERANCE
#: Iterations a ranked solve may add per column: the allowance for a changed but
#: equivalent preconditioner. Interface DOFs alone, without the layer, add 3 to 9.
EXTRA_ITERATIONS = 2
#: The periodic cell's cells along x, y, z: 864 cells, 24 along the pair's axis.
CELL = (24, 3, 2)

needs_stack = pytest.mark.skipif(not _petsc.has_mpi(), reason="needs the MPI stack")


def _line(directory):
    path = Path(directory) / "line.msh"
    if not path.exists():
        sm.write_msh22(path, sm.strip_line(10.0, 2.0, 1.0, CELLS))
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    return model, gfem.Driven(FREQUENCY)


def _pml(directory):
    path = Path(directory) / "pml.msh"
    if not path.exists():
        pc.tem_line(path, cells=10)
    air = gfem.Material(eps_r=1.0)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": air, "pml": air},
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml", target_reflection=1e-2),
    )
    return model, gfem.Driven((pc.F0,))


def _cell(directory, *, bloch=False):
    path = Path(directory) / "cell.msh"
    if not path.exists():
        edges = tuple(
            np.linspace(0.0, size, n + 1)
            for size, n in zip(
                (periodic_cases.C1_A, periodic_cases.C1_W, periodic_cases.C1_H),
                CELL,
                strict=True,
            )
        )
        sm.write_msh22(
            path,
            sm.periodic_cell(
                edges,
                sheets=(
                    ("sheet1", periodic_cases.C1_X1),
                    ("sheet2", periodic_cases.C1_X2),
                ),
            ),
        )
    model = periodic_cases.c1(gfem.Mesh.from_gmsh(path, length_unit="mm"))
    k = periodic_cases.C1_K if bloch else None
    return model, gfem.Driven(periodic_cases.C1_FREQUENCY, wave_vector=k)


def _bloch(directory):
    return _cell(directory, bloch=True)


CASES = {"line": _line, "pml": _pml, "cell": _cell, "bloch": _bloch}


class _Records(logging.Handler):
    """The solver log's records of one solve."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _solve(directory, case, solver, *, route="auto", order=2):
    """S, iterations, the p-multigrid's builds and whether MUMPS held its direct level.

    ``route="rank0"`` puts the direct level on NGSolve's master inverse, also on
    the MPI PETSc stack.
    """
    model, problem = CASES[case](directory)
    options = gfem.SolverOptions(
        order=order, linear_solver=solver, tolerance=TOLERANCE, threads=1
    )
    seen = {}
    forward = DrivenRule.forward
    uses_mumps = pmg_ranks.uses_mumps

    def spy(self, model, *, keep, request=None):
        outputs, entry = forward(self, model, keep=keep, request=request)
        seen["iterations"] = np.asarray(outputs["iterations"])
        return outputs, entry

    handler = _Records()
    logger = logging.getLogger("gfem.solver")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    DrivenRule.forward = spy
    if route == "rank0":
        pmg_ranks.uses_mumps = lambda *_, **__: False
    try:
        result = gfem.solve(model, problem, options=options)
    finally:
        DrivenRule.forward = forward
        pmg_ranks.uses_mumps = uses_mumps
        logger.removeHandler(handler)
        logger.setLevel(level)
    builds = [
        {
            key: getattr(r, key)
            for key in ("direct_set", "rule", "interface", "layer", "smoother")
            if hasattr(r, key)
        }
        for r in handler.records
        if hasattr(r, "direct_set")
    ]
    # whether the MUMPS level said so: the same on every rank
    on_mumps = any(
        r.getMessage().startswith(f"{pmg_ranks.LABEL}: ") for r in handler.records
    )
    return np.asarray(result.s.values), seen["iterations"], builds, on_mumps


def _assert_agrees(directory, case, ranks, *, route="auto", ranked_direct=False):
    """Ranked pmg against one-process direct and pmg; ranked direct on the stack."""
    s_direct, *_ = _solve(directory, case, "direct")
    s_one, iterations_one, builds_one, _ = _solve(directory, case, "pmg_gmres")
    (s, iterations, builds, on_mumps), *_ = on_ranks(
        _solve, directory, case, "pmg_gmres", route=route, ranks=ranks, limit=300
    )
    if ranked_direct and _petsc.has_mpi():
        (s_ranked, *_), *_ = on_ranks(
            _solve, directory, case, "direct", ranks=ranks, limit=300
        )
        error_ranked = np.abs(s - s_ranked).max()
        gap = error_ranked / TOLERANCE
        print(f"{case} ranks={ranks}: |dS| {gap:.2g} tau vs ranked direct")  # noqa: T201
        assert error_ranked < DIRECT_GATE, f"S off ranked direct by {error_ranked:.3g}"
    error_direct = np.abs(s - s_direct).max()
    error_pmg = np.abs(s - s_one).max()
    gap_direct, gap_pmg = error_direct / TOLERANCE, error_pmg / TOLERANCE
    print(  # noqa: T201
        f"{case} ranks={ranks} {route}: |dS| {gap_direct:.2g} tau vs direct, "
        f"{gap_pmg:.2g} tau vs one-process pmg, iterations {iterations.tolist()} "
        f"(one process {iterations_one.tolist()})"
    )
    assert error_direct < DIRECT_GATE, f"S off the direct solve by {error_direct:.3g}"
    assert error_pmg < PMG_GATE, f"S off one-process pmg by {error_pmg:.3g}"
    assert (iterations <= iterations_one + EXTRA_ITERATIONS).all(), (
        f"{iterations.tolist()} iterations against {iterations_one.tolist()}"
    )
    (build,), (build_one,) = builds, builds_one
    # the one-process rule, OR-ed over holders, is the one-process direct set
    assert build["rule"] == build_one["direct_set"]
    assert build["direct_set"] >= build_one["direct_set"]
    assert build["interface"] > 0
    assert build["layer"] > 0
    return on_mumps


@pytest.mark.parametrize("case", sorted(CASES))
def test_one_partition_reproduces_one_process_pmg(tmp_path, case):
    # rank 0 holds no cells: two ranks are one part, which shares nothing
    s_one, iterations_one, *_ = _solve(tmp_path, case, "pmg_gmres")
    (s, iterations, builds, _), *_ = on_ranks(
        _solve, tmp_path, case, "pmg_gmres", ranks=2, limit=300
    )
    assert np.abs(s - s_one).max() < ONE_PARTITION_GATE
    np.testing.assert_array_equal(iterations, iterations_one)
    assert builds[0]["interface"] == 0
    assert builds[0]["layer"] == 0


@pytest.mark.parametrize("ranks", [3, 4])
def test_lumped_line_matches_direct_and_one_process_pmg(tmp_path, ranks):
    _assert_agrees(tmp_path, "line", ranks)


def test_a_pml_model_matches_direct_and_one_process_pmg(tmp_path):
    _assert_agrees(tmp_path, "pml", 3)


@pytest.mark.parametrize("ranks", [3, 4])
@pytest.mark.parametrize("case", ["cell", "bloch"])
def test_a_periodic_cell_matches_direct_and_one_process_pmg(tmp_path, case, ranks):
    _assert_agrees(tmp_path, case, ranks, ranked_direct=True)


@pytest.mark.parametrize("case", ["cell", "bloch"])
def test_a_periodic_cell_on_the_rank_0_route_gives_the_same_solve(tmp_path, case):
    _assert_agrees(tmp_path, case, 3, route="rank0")


def _split_pairs(directory):
    """How many of this rank's identified point pairs have one point off its cells."""
    seen = []
    direct_set = pmg.direct_set

    def spy(space, nodes, tets, elements, pml=None, *, pairs=()):
        held = np.zeros(len(nodes), dtype=bool)
        held[tets.ravel()] = True
        seen.append(sum(int(np.sum(held[a] != held[b])) for a, b in pairs))
        return direct_set(space, nodes, tets, elements, pml, pairs=pairs)

    pmg.direct_set = spy
    try:
        _solve(directory, "cell", "pmg_gmres")
    finally:
        pmg.direct_set = direct_set
    # rank 0 holds no cells and never reads a direct set
    return seen[0] if seen else 0


@pytest.mark.parametrize("ranks", [3, 4])
def test_the_periodic_cell_s_pair_is_split_across_parts(tmp_path, ranks):
    # the rows above test a seam whose two sides sit on two ranks only if the
    # parts cut the pair's axis: some rank then holds a point whose twin lies on
    # none of its cells
    split = on_ranks(_split_pairs, tmp_path, ranks=ranks, limit=300, replicated=False)
    assert sum(split) > 0, split


def _pml_cells(directory):
    """S, and this rank's cells and PML cells as its direct set read them."""
    seen = []
    direct_set = pmg.direct_set

    def spy(space, nodes, tets, elements, pml=None, **kwargs):
        seen.append((len(tets), 0 if pml is None else int(np.sum(pml))))
        return direct_set(space, nodes, tets, elements, pml, **kwargs)

    pmg.direct_set = spy
    try:
        s, *_ = _solve(directory, "pml", "pmg_gmres")
    finally:
        pmg.direct_set = direct_set
    # rank 0 holds no cells and never reads a direct set
    return s, seen[0] if seen else (0, 0)


def test_a_rank_without_pml_cells_builds_its_direct_set_alone(tmp_path):
    # the closure of the marked cells assembles a form on the ranks that hold
    # some, alone: a collective in it would hang the ranks without PML cells
    s_direct, *_ = _solve(tmp_path, "pml", "direct")
    s_one, *_ = _solve(tmp_path, "pml", "pmg_gmres")
    values = on_ranks(_pml_cells, tmp_path, ranks=4, limit=300, replicated=False)
    s = values[0][0]
    for other, _ in values[1:]:
        np.testing.assert_array_equal(other, s)
    counts = [cells for _, cells in values]
    # the line is cut along its axis: a part away from the layer holds none of it
    assert any(n > 0 and pml == 0 for n, pml in counts), counts
    assert any(pml > 0 for _, pml in counts), counts
    assert np.abs(s - s_direct).max() < DIRECT_GATE
    assert np.abs(s - s_one).max() < PMG_GATE


def test_the_rank_0_route_gives_the_same_solve(tmp_path):
    # the route a wheel-only install takes, forced on the MPI stack too
    _assert_agrees(tmp_path, "line", 3, route="rank0")


@needs_stack
def test_the_direct_level_runs_on_mumps_with_the_stack(tmp_path):
    assert _assert_agrees(tmp_path, "line", 3)


def test_the_direct_level_names_no_mumps_on_the_rank_0_route(tmp_path):
    assert not _assert_agrees(tmp_path, "line", 3, route="rank0")


def test_order_1_is_the_direct_level_alone(tmp_path):
    # the direct set is every free DOF: no smoother, and the one GMRES step's S
    s_direct, *_ = _solve(tmp_path, "line", "direct", order=1)
    (s, iterations, builds, _), *_ = on_ranks(
        _solve, tmp_path, "line", "pmg_gmres", order=1, ranks=3, limit=300
    )
    assert builds[0]["smoother"] is False
    assert builds[0]["direct_set"] > 0
    assert np.abs(s - s_direct).max() < DIRECT_GATE
    assert (iterations <= 2).all()
