"""One exact factorization per operator, from NGSolve or PETSc.

The mechanical eigenmode and piezoelectric engines build their own handles (they
replace free DOFs, keep factors, and solve transposed systems), so they take the
solver from here: `gfem._linalg.direct.DirectHandle` for ``"direct"`` and
``"auto"``, and `gfem._linalg.petsc.PetscHandle` with ``ksp_type preonly`` for
``"petsc"``. Neither engine can use a Krylov method: shift-invert at a shift a
few $10^{-8}$ from an eigenvalue, and states that must satisfy
$(Ax)_f = 0$ for their gradients, need factors, not a tolerance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gfem._linalg import ResolvedLinearSolver
from gfem._linalg.direct import DirectHandle

if TYPE_CHECKING:
    import ngsolve as ngs

    from gfem._linalg import Handle
    from gfem._linalg.base import Symmetry
    from gfem.options import SolverOptions


def resolve_exact(options: SolverOptions, *, problem: str) -> ResolvedLinearSolver:
    """The linear solver of ``options`` for an engine that needs exact solves.

    Raises:
        ValueError: ``linear_solver="petsc"`` with a Krylov ``ksp_type`` in
            ``petsc_options``.
        gfem.SolverUnavailableError: ``linear_solver="petsc"`` and PETSc cannot
            be used.
    """
    if options.linear_solver == "petsc":
        # before PETSc is needed: the refusal does not depend on the stack
        ksp = dict(options.petsc_options).get("ksp_type", "preonly")
        if str(ksp).lower() != "preonly":
            raise ValueError(
                f"SolverOptions.petsc_options['ksp_type'] = {ksp!r}: a {problem} "
                "solve takes exact factorizations only (its shift-invert and its "
                "gradients are exact solves, not tolerances); leave ksp_type at "
                "preonly with pc_type lu or cholesky."
            )
    return ResolvedLinearSolver.resolve(options, default="direct", problem=problem)


def exact_handle(
    linear: ResolvedLinearSolver,
    matrix: ngs.BaseMatrix,
    freedofs: ngs.BitArray,
    symmetry: Symmetry,
    *,
    is_complex: bool,
    cholesky: bool = False,
) -> Handle:
    """An exact factorization of the free block of ``matrix``.

    ``cholesky`` asks the direct handle for NGSolve's sparse Cholesky of an
    operator equal to its transpose; PETSc's MUMPS takes :math:`L D L^T` there
    on its own.
    """
    if linear.kind == "petsc":
        from gfem._linalg.petsc import PetscHandle

        return PetscHandle(
            matrix,
            freedofs,
            symmetry,
            is_complex=is_complex,
            tolerance=linear.tolerance,
            options=linear.petsc_options,
        )
    return DirectHandle(
        matrix, freedofs, symmetry, is_complex=is_complex, cholesky=cholesky
    )
