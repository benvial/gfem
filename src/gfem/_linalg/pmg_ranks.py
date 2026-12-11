r"""The p-multigrid across MPI ranks.

`gfem._linalg.pmg.PmgHandle` builds `RankVCycle` instead of `VCycle` when its
operator has a layout. Its V-cycle is the one-process cycle, with three changes.

NGSolve's distributed mesh gives rank 0 no volume elements, so $N$ ranks hold
$N - 1$ parts of the mesh.

**The direct set.** Each rank marks the direct set of its own cells by the
one-process rule (`gfem._linalg.pmg.direct_set`: Whitney DOFs, PML closures, poor
cells), and the marks are OR-ed over each DOF's holders. A shared DOF (held by
several ranks) has a partial row in a rank's unassembled matrix, so no local
smoother may touch it: every shared free DOF joins the direct set, which makes
the rank interface part of it. Cutting the shared DOFs out of the vertex stars
truncates the stars of interface vertices, and the gradients of higher-order
functions on interface edges and faces then lie in no block and not in the
direct set. The iterations grow 1.6 to 3 times. The closure of every local cell
that holds a shared DOF joins the direct set too (the interface layer), so that
every such gradient lies in it. Iterations then stay within 2 (order 2) or 3
(order 3) of one process, and the direct set grows by about a cell layer on
each side of an interface: its share falls with the size of a part.

**The smoother.** Block Gauss-Seidel on each rank's local matrix, in symmetric
storage, over the vertex stars cut to the free DOFs that are not shared. Rows of
those DOFs are complete in the local matrix, and the non-shared DOFs of two ranks
never couple, so the sweep is an exact block Gauss-Seidel of the global matrix
(in another block order) and needs no communication. A hybrid or restricted
additive smoother over the interface would need matrix entries from the
neighbours and would lose symmetry. A general operator (a Bloch phase) has dense
block inverses on its own local matrix, as on one process.

**The direct level.** The operator on the direct set is factored as BDDC's coarse
problem is (`gfem._linalg.coarse`): by MUMPS across ranks with the MPI PETSc
stack, by NGSolve's master inverse on rank 0 without it. The two routes give the
same iterations and the same $S$ to round-off, so the route is never an option.
A general operator is factored by LU on both routes: MUMPS's, and on rank 0
PARDISO's or UMFPACK's, never sparse Cholesky.

**Periodic pairs.** Each rank's mesh holds its pairs' point identifications
(`rank_cells`), so the direct set is counted on the rank's identified cells, and
the stars of the vertices a pair identifies on that rank merge into one block, as
on one process. A periodic DOF whose identified copies sit on two ranks is shared:
it joins the direct set with the interface, and its cells join the layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import ngsolve as ngs
import numpy as np

from gfem import _mpi, _petsc, _timing
from gfem._linalg import coarse, pmg, report
from gfem._linalg.base import equals_its_transpose, free_mask, host_bytes
from gfem._linalg.direct import GENERAL_INVERSE
from gfem._linalg.pardiso import pardiso_inverse

if TYPE_CHECKING:
    from gfem._linalg.pmg import PmgHandle

#: What the MUMPS route calls the direct level in logs and errors.
LABEL = "the p-multigrid's direct level"


def rank_cells(
    space: ngs.FESpace, pml_names: tuple[str, ...] = (), *, periodic: bool = False
) -> pmg.Cells:
    """This rank's cells that carry ``space``'s DOFs, as `gfem._linalg.pmg.Cells`.

    A rank without cells (rank 0 of NGSolve's distributed mesh) has none, and so
    has an empty direct set.

    Args:
        space: The rank's local first-kind Nédélec space.
        pml_names: The names of the perfectly matched layer's regions; the
            local mesh's materials carry them.
        periodic: Whether ``space`` is the periodic space of its mesh's pairs;
            the cells then carry the pairs the rank's mesh identifies
            (`local_pairs`).
    """
    mesh = space.mesh
    ngmesh = mesh.ngmesh
    nodes = np.asarray(ngmesh.Coordinates(), dtype=float).reshape(-1, 3)
    elements = np.fromiter(
        (element.nr for element in space.Elements(ngs.VOL)), dtype=np.int64
    )
    everything = ngmesh.Elements3D().NumPy()
    if len(elements) == 0:
        return pmg.Cells(nodes, np.zeros((0, 4), np.int64), elements)
    tets = np.asarray(everything["nodes"][elements, :4], dtype=np.int64) - 1
    pml = None
    if pml_names:
        names = np.array(mesh.GetMaterials(), dtype=object)
        pml = np.isin(names[np.asarray(everything["index"][elements]) - 1], pml_names)
    pairs = local_pairs(ngmesh) if periodic else ()
    return pmg.Cells(nodes, tets, elements, pml, pairs)


def local_pairs(ngmesh: object) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """The periodic pairs a rank's netgen mesh identifies (`pmg.Cells.pairs`).

    One ``(first, second)`` per identification number, in the local vertex
    numbering: the pairs whose two points this rank holds, in the orientation the
    mesh was distributed with, which is the one NGSolve's periodic space reads.
    """
    identified = ngmesh.GetIdentifications()  # ty: ignore[unresolved-attribute]
    n = len(identified)
    if n == 0:
        return ()
    first = np.fromiter((p[0].nr0 for p in identified), np.int64, n)
    second = np.fromiter((p[1].nr0 for p in identified), np.int64, n)
    number = np.fromiter((p[2] for p in identified), np.int64, n)
    return tuple((first[number == k], second[number == k]) for k in np.unique(number))


def uses_mumps(comm: Any, *, is_complex: bool) -> bool:
    """Whether the direct level is factored by MUMPS across ranks.

    True with a complex operator and the MPI PETSc stack usable on every rank
    (as BDDC's coarse problem, `gfem._linalg.bddc`); else rank 0 factors it.
    """
    if not is_complex:
        return False
    return _mpi.agree_all(comm, flag=_petsc.mpi_stack_usable())


def master_inverse(symmetry: Any, *, is_complex: bool) -> str:
    """The inverse NGSolve gathers the direct level on rank 0 with.

    Its master inverse where the operator has $A^T = A$. A general operator (a Bloch
    phase) names its LU instead, PARDISO's with the ``mkl`` extra and UMFPACK's
    without, as BDDC's coarse problem on rank 0 does: NGSolve gathers the matrix on
    rank 0 for any inverse but MUMPS, and the master inverse factors it with the
    build's default inverse, which is sparse Cholesky where PARDISO is missing. A
    Cholesky factor reads one triangle of a matrix that has two: on a general
    operator its residual is of order one, where an LU's is round-off.
    """
    if equals_its_transpose(symmetry, is_complex=is_complex):
        return "masterinverse"
    return pardiso_inverse(symmetry, is_complex=is_complex) or GENERAL_INVERSE


class _NoSmoother:
    """The smoother of a rank without blocks: it changes nothing."""

    def Smooth(self, y: Any, x: Any) -> None:  # noqa: N802
        """Nothing to smooth."""

    def SmoothBack(self, y: Any, x: Any) -> None:  # noqa: N802
        """Nothing to smooth."""


class RankVCycle(ngs.BaseMatrix):
    r"""One symmetric V-cycle of the p-multigrid on a distributed operator.

    As `gfem._linalg.pmg.VCycle`, with the smoother on each rank's local vectors:
    $y = 0$ (cumulated); a forward sweep of the local block Gauss-Seidel; the
    residual $r = x - A y$, the only exchange; the direct correction, cumulated;
    a backward sweep; $y$ cumulated. For a general operator (a Bloch phase) the
    blocks are dense inverses of the local matrix itself and the cycle is not
    symmetric, which GMRES does not need.

    Attributes:
        form: The form the cycle was built on.
        direct: DOFs on the direct set, summed over the ranks' owned DOFs.
    """

    def __init__(  # noqa: PLR0917 - the pieces `set_up` built
        self,
        form: ngs.BilinearForm,
        symmetric: ngs.BilinearForm | None,
        smoother: Any,
        inverse: Any,
        band: int,
        direct: int,
        *,
        is_complex: bool,
    ) -> None:
        """Hold the pieces `set_up` built."""
        super().__init__()
        self.form = form
        self._matrix = form.mat
        self._symmetric = symmetric
        self._smoother = smoother
        self._inverse = inverse
        self._band = band
        self._complex = is_complex
        self.direct = direct
        self._r = form.mat.CreateColVector()
        self._z = form.mat.CreateColVector()

    @property
    def mat(self) -> ngs.BaseMatrix:
        """The cycle: what a Krylov solve applies."""
        return self

    def IsComplex(self) -> bool:  # noqa: N802 - NGSolve's name
        return self._complex

    def Height(self) -> int:  # noqa: N802
        return int(self._matrix.height)

    def Width(self) -> int:  # noqa: N802
        return int(self._matrix.width)

    def CreateRowVector(self) -> ngs.BaseVector:  # noqa: N802  # ty: ignore[invalid-method-override]
        return self._matrix.CreateRowVector()

    def CreateColVector(self) -> ngs.BaseVector:  # noqa: N802  # ty: ignore[invalid-method-override]
        return self._matrix.CreateColVector()

    def Mult(self, x: ngs.BaseVector, y: ngs.BaseVector) -> None:  # noqa: N802
        """``y = M x`` (see the class docstring)."""
        cumulated = ngs.la.PARALLEL_STATUS.CUMULATED
        r, z = self._r, self._z
        if self._smoother is None:
            # the direct level alone is exact: there is nothing to smooth
            y.data = self._inverse * x
            y.SetParallelStatus(cumulated)
            return
        y[:] = 0
        y.SetParallelStatus(cumulated)
        self._smoother.Smooth(y.local_vec, x.local_vec)
        r.data = x - self._matrix * y
        z.data = self._inverse * r
        y.data += z
        self._smoother.SmoothBack(y.local_vec, x.local_vec)
        y.SetParallelStatus(cumulated)

    @property
    def nbytes(self) -> int:
        """This rank's host memory: symmetric matrix, block factors, direct level.

        A general operator has no symmetric copy.
        """
        # the master inverse holds its factors on rank 0 and reports no size
        inverse = int(getattr(self._inverse, "nbytes", 0))
        twin = (
            0 if self._symmetric is None else host_bytes(self._symmetric.mat.local_mat)
        )
        return twin + self._band + inverse


def _shared(layout: Any, ndof: int) -> np.ndarray:
    """Per local DOF, whether another rank holds it too."""
    return np.real(layout.exchange(np.ones(ndof))) > 1.5


def _interface_layer(space: ngs.FESpace, shared: np.ndarray) -> np.ndarray:
    """The DOFs on the closure of every local cell that holds a shared DOF."""
    layer = np.zeros(len(shared), dtype=bool)
    for element in space.Elements(ngs.VOL):
        dofs = np.asarray(element.dofs, dtype=np.int64)
        dofs = dofs[dofs >= 0]
        if shared[dofs].any():
            layer[dofs] = True
    return layer


def _smoother(
    form: ngs.BilinearForm, blocks: list, *, general: bool, is_complex: bool
) -> tuple[ngs.BilinearForm | None, Any, int]:
    r"""The local block Gauss-Seidel over ``blocks``: its symmetric form, itself, bytes.

    Band $L D L^\mathsf{T}$ blocks on a copy of the operator in symmetric storage
    where $A^T = A$; dense block inverses on the local matrix itself for a general
    operator, which has no symmetric copy: the band factors of one would be those
    of another operator.
    """
    if general:
        local = form.mat.local_mat
        symmetric = None
        size = pmg._dense_bytes(blocks, is_complex=is_complex)  # noqa: SLF001
    else:
        symmetric = ngs.BilinearForm(form.space, symmetric=True, symmetric_storage=True)
        for integrator in form.integrators:
            symmetric += integrator
        symmetric.Assemble()
        local = symmetric.mat.local_mat
        size = pmg._band_bytes(blocks, is_complex=is_complex)  # noqa: SLF001
    if not blocks:
        return symmetric, _NoSmoother(), size
    return symmetric, local.CreateBlockSmoother(blocks, parallel=True), size


def set_up(
    handle: PmgHandle, form: ngs.BilinearForm
) -> tuple[RankVCycle, coarse.CoarseMumps | None]:
    """Build the distributed V-cycle on ``form``; also the MUMPS factors it holds.

    Every rank calls this together. ``handle`` gives the layout, the free DOFs,
    the rank cells and the columns one setup serves.

    Returns:
        The cycle, and its direct level's `gfem._linalg.coarse.CoarseMumps` on
        the MUMPS route (the handle gives it back to the pool), else ``None``.
    """
    with _timing.phase("assemble"):
        form.Assemble()
    space = form.space
    layout = handle.layout
    comm = layout.comm
    ndof = int(space.ndof)
    is_complex = bool(space.is_complex)
    free = free_mask(handle._freedofs, ndof)  # noqa: SLF001
    general = not equals_its_transpose(handle.symmetry, is_complex=is_complex)
    cells = pmg.mesh_cells(space.mesh) if handle._cells is None else handle._cells()  # noqa: SLF001
    # a rank without cells (rank 0 of NGSolve's distributed mesh) has no DOFs and an
    # empty direct set; it still takes part in every exchange below
    if len(cells.tets):
        base = pmg.direct_set(space, *cells[:4], pairs=cells.pairs)
        local, poor_cells = free_mask(base.dofs, ndof), base.poor_cells
    else:
        local, poor_cells = np.zeros(ndof, dtype=bool), 0
    rule = layout.held_by_any(local) & free
    # cells belong to one rank each, so the poor cells add up
    poor = int(_mpi.reduce_bcast(comm, np.array([float(poor_cells)]))[0])
    shared = _shared(layout, ndof)
    layer = layout.held_by_any(_interface_layer(space, shared))
    mask = (rule | shared | layer) & free
    dofs = ngs.BitArray(mask.tolist())

    owned = layout.owners
    counts = _mpi.reduce_bcast(
        comm,
        np.array(
            [
                float((owned & free).sum()),
                float((owned & mask).sum()),
                float((owned & rule).sum()),
                float((owned & shared & free).sum()),
                float((owned & layer & ~shared & free).sum()),
            ]
        ),
    )
    # the direct level is then exact on every rank: no smoother, so no copy or stars
    whole = int(counts[1]) == int(counts[0])
    symmetric, smoother, block_bytes = None, None, 0
    if not whole:
        # the stars of the vertices a pair identifies on this rank merge; a pair
        # split across ranks is shared, so it is in the direct set, not in a block
        blocks = pmg.vertex_stars(space, free & ~shared, cells.pairs)
        symmetric, smoother, block_bytes = _smoother(
            form, blocks, general=general, is_complex=is_complex
        )

    held = None
    if uses_mumps(comm, is_complex=is_complex):
        held = coarse.CoarseMumps(
            form.mat, dofs, comm, symmetric=not general, label=LABEL
        )
        held.columns = handle._expected_columns  # noqa: SLF001
        held.set_up()
        inverse = held
    else:
        inverse = form.mat.Inverse(
            dofs, inverse=master_inverse(handle.symmetry, is_complex=is_complex)
        )

    report.pmg_build(
        direct=int(counts[1]),
        pml_dofs=None,
        poor_cells=poor,
        unknowns=int(counts[0]),
        frequency=handle._frequency,  # noqa: SLF001
        smoother=not whole,
        rule=int(counts[2]),
        interface=int(counts[3]),
        layer=int(counts[4]),
    )
    cycle = RankVCycle(
        form,
        symmetric,
        smoother,
        inverse,
        block_bytes,
        int(counts[1]),
        is_complex=is_complex,
    )
    return cycle, held
