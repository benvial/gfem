"""A Krylov solve on a held preconditioner, kept across a sweep.

`KrylovHandle` is what the ``bddc_gmres`` and ``pmg_gmres`` handles
(`gfem._linalg.bddc`, `gfem._linalg.pmg`) do apart from building their
preconditioner: the Krylov method, the initial guess,
the preconditioner reuse across a sweep's frequencies and its iteration-count
rules. A subclass builds and holds one preconditioner (`KrylovHandle._set_up`).

The Krylov method follows the operator: conjugate gradients for a Hermitian
(real symmetric positive definite) operator, NGSolve's on one process,
otherwise gfem's GMRES (`gfem._linalg.gmres`). GMRES stops on the preconditioned
residual, so every GMRES solve is then held to its true one, corrected above it and
refused where that fails (`KrylovHandle._corrected`).

Across a sweep the handle keeps its preconditioner (`KrylovHandle.refactorize`)
once a solve on it measured a reference iteration count, solves on the reused
preconditioner to a tolerance `REUSED_TOLERANCE` times tighter, caps every
warm solve there from that count, and sets it up again when GMRES iterations
grow past one setup's worth. A frequency sweep also sets it up again before a
step an octave from its setup's frequency, and when a reused step costs as
much as the mean per step since the setup (`_chain_ended`). A GMRES solve
without an initial guess on a preconditioner reused across a sweep's
frequencies (an adjoint solve of a multi-frequency backward) runs that warm
path from a zero guess; after a refactorization at no stated frequency (an
eigen reshift) it sets the preconditioner up at the new operator first. A
handle prepared without reuse sets it up at each `KrylovHandle.refactorize`.

`KrylovHandle.last_action` and `last_reason` say what the last step did and
why (`gfem._linalg.report`): ``factorized`` (set up: ``first``,
``rebuild rule``, ``octave`` (a sweep step an octave from the setup's
frequency), ``chain`` (a reused step as costly as the mean since the setup), or
``cold solve`` for a CG solve, or a GMRES solve after an eigen reshift, on a reused
preconditioner), ``reused``, or ``reused,
capped, refactorized`` (``capped``: a warm column set the preconditioner up
inside the solve).

Under ranks GMRES runs on owned entries (`gfem._linalg.gmres`), CG is gfem's
on agreed products (`gfem._linalg.cg`), and every decision above reads an
agreed value: the iterations, the residuals and the norms of
`gfem._linalg.layout`.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, ClassVar, Protocol

import ngsolve as ngs
import numpy as np

from gfem import _timing
from gfem._linalg import Operator, Symmetry, report
from gfem._linalg.base import NgsHandle, host_bytes, local_matrix
from gfem._linalg.cg import Cg
from gfem._linalg.gmres import Gmres, StopNorm
from gfem.errors import LinearSolverConvergenceError

if TYPE_CHECKING:
    from gfem._linalg.krylov_update import LowRank

#: Krylov iterations a preconditioner setup is worth, summed over the right-hand
#: sides of a solve: on the driven references (order 2) one BDDC setup took as long as
#: about 30 GMRES iterations of one right-hand side.
SETUP_ITERATIONS = 30
#: Factor on the tolerance of a solve on a reused preconditioner. GMRES stops
#: at ``tolerance * |P b|``, and a preconditioner set up at another frequency
#: measures the error less well: on the driven references (r8_abc1, r4_abc1,
#: r8_wp; 1e-6) reused solves ended 10-20x less accurate in S than fresh ones
#: (up to 1.1e-5 against 3e-7 to 6e-7). One more decade gave fresh accuracy
#: for about 10 more iterations per column.
REUSED_TOLERANCE = 0.1
#: A preconditioner is set up again before a sweep step at a frequency this
#: factor above, or its inverse below, the one it was set up at. The penalty
#: of a stale preconditioner grows with the change in electrical size (about
#: its square), not with the relative step, so no fixed relative threshold
#: serves both an electrically small and a large model; two to three
#: wavelengths of change cost about 4x a fresh solve at the factor 2.
OCTAVE = 2.0
#: How far above the tolerance the true relative residual
#: :math:`\lVert b - A x \rVert / \lVert b \rVert` of a GMRES solve may lie. GMRES
#: stops on the preconditioned residual, and the two differ by what the preconditioner
#: does to the load: sound solves end up to about 10 tolerances away.
TRUE_RESIDUAL = 100.0
#: The true relative residual that no solve is corrected below, however tight its
#: tolerance: an S-parameter is off by about that much.
TRUE_RESIDUAL_FLOOR = 1e-8
#: Corrections of a solve above that bound, each one more solve.
CORRECTIONS = 5
#: How far a correction may move the state, relative to it, where the residual above
#: that bound is round-off (`KrylovHandle._at_roundoff`). A state that round-off alone
#: moves further is not determined by the system, as at a lossless resonance.
ROUNDOFF_CHANGE = 1e-2
#: The largest residual, relative to :math:`a \lVert x \rVert + \lVert b \rVert`, that
#: is round-off (`KrylovHandle._at_roundoff`): four orders above the :math:`10^{-16}` of
#: a stable solve.
BACKWARD_ERROR = 1e-12


def _slack(columns: int) -> int:
    """Extra iterations per column a reused preconditioner may cost: ``Δ``."""
    return max(1, round(SETUP_ITERATIONS / columns))


def _reused_reference(n_ref: int, measured: float, tolerance: float) -> int:
    """``n_ref``, measured at ``measured``, scaled to a reused solve's tolerance.

    GMRES gains about the same digits per iteration, so ``n_ref`` iterations
    to ``measured`` are ``n_ref * log(REUSED_TOLERANCE * tolerance) /
    log(measured)`` to the tighter tolerance of a reused solve at
    ``tolerance``.
    """
    if not 0 < measured < 1:
        return n_ref
    scale = math.log(REUSED_TOLERANCE * tolerance) / math.log(measured)
    return math.ceil(n_ref * max(scale, 1.0))


def _chain_ended(costs: list[float]) -> bool:
    """Whether a chain of steps on one preconditioner has run its course.

    ``costs`` are the Krylov iterations per column of the steps since the
    last setup (columns differ from step to step: a forward and an adjoint
    solve), the first on the fresh preconditioner, which also counts its
    setup, `SETUP_ITERATIONS` shared by its columns. The chain ends when the
    last reused step costs at least the mean per step: setting up again then
    lowers the mean cost, the amortized rule of the direct solver in
    iterations.
    """
    if len(costs) < 2:
        return False
    return costs[-1] * len(costs) >= sum(costs)


class Preconditioner(Protocol):
    """What a setup gives a Krylov solve: an NGSolve preconditioner, or its like."""

    @property
    def mat(self) -> ngs.BaseMatrix:
        """The preconditioner as a matrix: its product applies it."""
        ...


class KrylovHandle(NgsHandle):
    """One preconditioner, reused by a Krylov solve per right-hand side.

    A subclass builds the preconditioner (`_set_up`), and may check the
    operator first (`_check_operator`) and drop what a setup holds besides
    the preconditioner (`_drop_setup`).

    `refactorize` swaps in another operator and keeps the preconditioner
    (preconditioner reuse across a sweep) when a solve on it measured a
    reference iteration count, setting it up again when reusing it costs
    more than a setup: a `gfem._linalg.Refactorable` handle. With
    ``reuse=False`` it sets the preconditioner up at every refactorization.
    Every setup is told the columns one setup is expected to serve:
    ``width * solves`` with reuse, ``width`` without it; a `refactorize` may
    state its own ``solves``, which later setups count until another
    `refactorize` states one.
    """

    #: A matrix summed with the held one for the solves of `updated`, else ``None``.
    _update: LowRank | None = None
    #: The preconditioner's name in a convergence error.
    preconditioner_name: ClassVar[str]
    #: The remedies a convergence error ends with.
    convergence_remedy: ClassVar[str] = (
        "Use linear_solver='direct', or a looser tolerance."
    )
    #: The remedies of an error on the true residual (`_corrected`), where a looser
    #: tolerance would only hide the wrong solution.
    residual_remedy: ClassVar[str] = (
        "The frequency may lie on a resonance of a lossless model. Use "
        "linear_solver='direct', or refine the mesh."
    )

    def __init__(
        self,
        operator: Operator,
        symmetry: Symmetry,
        *,
        tolerance: float,
        maxiter: int,
        reuse: bool = True,
        width: int = 1,
        solves: int = 1,
    ) -> None:
        """Set the preconditioner up on the form, and the Krylov solver on it.

        ``reuse=False`` sets the preconditioner up again at every
        `refactorize`. ``width`` right-hand-side columns per solve and
        ``solves`` solve calls are expected; they reach the setups only.
        """
        form = self._form_of(operator)
        if operator.layout is not None:
            self.layout = operator.layout
        self._check_operator(operator)
        self._width = width
        self.reuse = reuse
        self._expected_columns = self._columns_per_setup(solves)
        self.symmetry = symmetry
        # the held operator's frequency (Hz), which a setup may log
        self._frequency = operator.frequency
        self._near_null = operator.near_null
        preconditioner = self._set_up(form)
        is_complex = bool(form.space.is_complex)
        super().__init__(form.mat, operator.freedofs, symmetry, is_complex=is_complex)
        self.tolerance = tolerance
        self.maxiter = maxiter
        self._hold(form, preconditioner)
        #: What the last step did, and why (see the module docstring).
        self.last_action: str | None = "factorized"
        self.last_reason: str | None = "first"

    def _check_operator(self, operator: Operator) -> None:
        """Hook: refuse an operator the preconditioner cannot serve."""

    def _form_of(self, operator: Operator) -> ngs.BilinearForm:
        """The form the handle assembles and solves: ``operator``'s own.

        A piece sum that offers one (``krylov_form``, the gauged piece sum's
        `gfem._linalg.gauge.GaugedForm`) gives its own, whose matrix is the sum.
        """
        pieces = getattr(operator.piece_sum, "pieces", None)
        make = getattr(pieces, "krylov_form", None)
        return operator.form if make is None else make(operator)

    def _set_up(self, form: ngs.BilinearForm) -> Preconditioner:
        """Assemble ``form`` and set the preconditioner up on it.

        Returns the preconditioner: its ``mat`` applies it. The setup may
        read ``self._expected_columns``, the columns it is expected to serve.
        """
        raise NotImplementedError

    def _drop_setup(self) -> None:
        """Hook: drop what a setup holds besides the preconditioner."""

    def expect_solves(self, solves: int) -> None:
        """Restate the solve calls the next setups serve, as `refactorize` does.

        For the setups only; the held preconditioner stays.
        """
        with self._lock:
            self._expected_columns = self._columns_per_setup(solves)

    @property
    def reference_iterations(self) -> int | None:
        """``n_ref`` of the held preconditioner (see `refactorize`), or ``None``."""
        return self._reference_iterations

    def assume_reference(self, iterations: int) -> None:
        """Take ``iterations`` as ``n_ref`` of a fresh preconditioner not yet measured.

        For a solve from the previous design's solution: it takes
        fewer iterations than a cold solve, and would set ``n_ref`` so low
        that the next frequencies' reused solves cap and set the
        preconditioner up again. The ``n_ref`` the previous design measured
        stands in.
        """
        with self._lock:
            if not self._reused and self._reference_iterations is None:
                self._reference_iterations = int(iterations)

    def _columns_per_setup(self, solves: int) -> int:
        """The columns one setup serves when ``solves`` solve calls are expected.

        Without reuse every refactorization sets the preconditioner up for one solve.
        """
        return self._width * (solves if self.reuse else 1)

    def _hold(self, form: ngs.BilinearForm, preconditioner) -> None:
        """Solve ``form``'s matrix on a preconditioner just set up from it."""
        self._form = form
        self._preconditioner = preconditioner
        self._matrix = form.mat
        self._solver = self._krylov(form.mat, preconditioner)
        self._reused = False
        #: Iterations per column of the steps since this setup, the first
        #: counting the setup too (`_chain_ended`), and of the open step.
        self._chain: list[float] = []
        self._step_iterations = 0
        self._step_columns = 0
        #: The frequency (Hz) this preconditioner was set up at, if known.
        self._built_at = self._frequency
        #: Whether the reuse came from a refactorization at a sweep's frequency.
        self._swept = False
        self._reference_iterations: int | None = None
        self._rebuild = False

    def _build(self, form: ngs.BilinearForm) -> None:
        """Set the preconditioner up again on ``form`` (assembled again); hold it."""
        with _timing.phase("setup") as span:
            # release the old setup first
            self._solver = self._preconditioner = self._matrix = self._form = None
            self._drop_setup()
            self._hold(form, self._set_up(form))
            if span.enabled:
                span.set(solver=self.kind, action="factorized", nbytes=self.nbytes)

    def _held(self) -> tuple[ngs.BaseMatrix, Preconditioner, ngs.BilinearForm]:
        """The matrix, its preconditioner and its form.

        Inside `updated` the matrix is the held one plus the update: every
        Krylov product, the bad-guess test and the restart read the operator
        that is solved, while the preconditioner stays that of the held matrix.

        Raises:
            RuntimeError: The handle was freed.
        """
        matrix, pre, form = self._matrix, self._preconditioner, self._form
        if self._solver is None or matrix is None or pre is None or form is None:
            raise RuntimeError("This solver handle was freed.")
        # read once: a caller outside the lock (the form lookup of a solve
        # waiting for it) must not see the update end between check and use
        update = self._update
        if update is not None:
            matrix = matrix + update.bind(matrix)
        return matrix, pre, form

    @property
    def takes_update(self) -> bool:
        """Whether `updated` takes an update: complex GMRES.

        Conjugate gradients need a Hermitian operator, which a general update
        breaks; a real handle solves a complex right-hand side as two real
        solves.
        """
        return self.symmetry != "hermitian" and self._complex

    @contextlib.contextmanager
    def updated(self, update: LowRank) -> Generator[None]:
        """Solve on the held matrix plus ``update`` inside the block, under the lock.

        The preconditioner stays that of the held matrix, with all its reuse
        rules. Only GMRES takes an update: conjugate gradients need a Hermitian
        operator, which a general update breaks.

        Raises:
            ValueError: The handle is not `takes_update`.
        """
        if not self.takes_update:
            raise ValueError(
                "Only a complex GMRES handle takes an update inside its operator."
            )
        with self._lock:
            self._update = update
            try:
                yield
            finally:
                self._update = None

    def _krylov(
        self,
        matrix: ngs.BaseMatrix,
        pre: Preconditioner,
        *,
        maxiter: int | None = None,
        reference: float | None = None,
    ):
        """The Krylov solver of ``matrix`` on the preconditioner ``pre``.

        ``maxiter`` defaults to the handle's; ``reference`` is as for
        `_gmres`.
        """
        maxiter = self.maxiter if maxiter is None else maxiter
        if self.symmetry != "hermitian":
            return self._gmres(matrix, pre, maxiter=maxiter, reference=reference)
        if reference is None:
            stop = {"tol": self.tolerance}
        else:
            stop = {"atol": self.tolerance * reference}
        if self.layout.comm is not None:
            # products agreed across ranks
            return Cg(
                matrix,
                pre.mat,
                maxiter=maxiter,
                conjugate=self._complex,
                layout=self.layout,
                **stop,
            )
        return ngs.solvers.CGSolver(
            matrix, pre.mat, maxiter=maxiter, conjugate=self._complex, **stop
        )

    def _gmres(
        self,
        matrix: ngs.BaseMatrix,
        pre: Preconditioner,
        *,
        maxiter: int,
        reference: float | None = None,
        tolerance: float | None = None,
    ):
        """GMRES of ``matrix`` on ``pre``, to ``tolerance`` times ``reference``.

        ``reference=None`` stops relative to the first residual instead;
        ``tolerance`` defaults to the handle's.
        """
        tolerance = self.tolerance if tolerance is None else tolerance
        stop = self._stop_norm()
        if reference is None:
            return Gmres(
                matrix,
                pre.mat,
                tol=tolerance,
                maxiter=maxiter,
                layout=self.layout,
                stop_norm=stop,
            )
        return Gmres(
            matrix,
            pre.mat,
            atol=tolerance * reference,
            maxiter=maxiter,
            layout=self.layout,
            stop_norm=stop,
        )

    def _stop_norm(self) -> StopNorm | None:
        r"""The norm GMRES stops in: the held form's field norm if it has one.

        A gauged form stands for the field :math:`T (d \circ y)`, and the
        Euclidean norm of the scaled gauge coordinates misjudges it (field
        errors of tens of times the tolerance on a thin conductor), so the stop
        reads the field's norm. Other forms stop on the Euclidean norm of the
        preconditioned residual.
        """
        form = self._form
        stop = getattr(form, "stop_norm", None)
        return None if stop is None else stop()

    def refactorize(
        self,
        operator: Operator,
        *,
        solves: int | None = None,
        frequency: float | None = None,  # noqa: ARG002
        sweep: bool = False,
    ) -> None:
        """Assemble ``operator`` and solve it on the held preconditioner.

        Preconditioner reuse (see `gfem._linalg.Refactorable`): only the
        matrix is assembled, and the Krylov solver is rebuilt on it; the
        preconditioner is reused. ``n_ref`` is the most iterations per column
        of the first solve on a fresh preconditioner (cold or warm, at the
        prepared tolerance), or, after a capped column set the preconditioner
        up inside a solve, of the iterations spent after that setup; a solve
        on a reused preconditioner never changes it. The preconditioner is
        set up again here instead when the handle does not reuse, when
        ``n_ref`` is unset, or when a warm solve on the reused preconditioner,
        at the prepared tolerance, went past ``n_ref + Δ`` iterations per
        column (``n_ref`` scaled to the reused solve's tighter tolerance,
        `_reused_reference`), with ``Δ`` `SETUP_ITERATIONS` shared by the
        solve's columns. A frequency ``sweep`` step also sets it up again here
        before its solve, when its frequency is `OCTAVE` times above or below
        the setup's (reason ``octave``), or when the last reused step's
        iterations reach the mean per step since the setup (`_chain_ended`,
        reason ``chain``). So every warm solve on a reused preconditioner is
        capped (see `_warm`). A GMRES solve without an initial guess on a
        reused preconditioner runs that warm path from zero when this
        refactorization is a frequency ``sweep``'s; otherwise (an eigen
        reshift, far from the operator the preconditioner was set up at) and
        for a CG solve, it sets the preconditioner up again first. The rule
        counts iterations, never times, so runs repeat exactly.

        ``solves`` restates the solve calls the next setups are expected to
        serve (``prepare``'s ``solves``), for the setups only;
        ``None`` keeps the count. A setup may come later than this call,
        inside a solve (a capped column, or a cold solve). ``sweep`` tells
        whether a cold GMRES solve may reuse the preconditioner;
        ``frequency`` is ignored (only the direct solver reads it).
        """
        form = self._form_of(operator)
        with self._lock:
            _, pre, _ = self._held()
            if solves is not None:
                self._expected_columns = self._columns_per_setup(solves)
            self._frequency = operator.frequency
            self._near_null = operator.near_null
            self._close_step()
            reason = None
            if self._rebuild or not self.reuse or self._reference_iterations is None:
                reason = "rebuild rule" if self.reuse and self._rebuild else "first"
            elif sweep and self._octave_away():
                reason = "octave"
            elif sweep and _chain_ended(self._chain):
                reason = "chain"
            if reason is not None:
                # the old preconditioner must be unreferenced when the new one
                # sets up, for a BDDC coarse analysis to pass from one to the other
                pre = None
                self._build(form)
                self.last_action, self.last_reason = "factorized", reason
                return
            with _timing.phase("assemble"):
                form.Assemble()
            self._form = form
            self._matrix = form.mat
            self._solver = self._krylov(form.mat, pre)
            self._reused = True
            self._swept = sweep
            self.last_action, self.last_reason = "reused", None

    def _octave_away(self) -> bool:
        """Whether the held operator's frequency is an octave from the setup's."""
        built, now = self._built_at, self._frequency
        if not built or not now:
            return False
        ratio = now / built
        return ratio >= OCTAVE or ratio <= 1 / OCTAVE

    def _count_step(self, iterations: list[int]) -> None:
        """Add a solve's per-column ``iterations`` to the open step."""
        self._step_iterations += sum(iterations)
        self._step_columns += len(iterations)

    def _close_step(self) -> None:
        """Add the step that ended to the chain: a fresh one opens a chain."""
        spent, self._step_iterations = self._step_iterations, 0
        columns, self._step_columns = self._step_columns, 0
        if not columns:
            return
        if self._reused and self._chain:
            self._chain.append(spent / columns)
        else:
            # a first step from a good initial guess (the previous design's
            # solution) takes fewer iterations than the reference ``n_ref``:
            # the chain counts the reference, or every reused step would end it
            reference = (self._reference_iterations or 0) * columns
            self._chain = [(SETUP_ITERATIONS + max(spent, reference)) / columns]

    def _converged(
        self, solver, reference: float | None, tolerance: float | None = None
    ) -> bool:
        """Whether ``solver``'s last residual estimate is at the tolerance.

        ``reference`` is the residual the tolerance is relative to; ``None``
        is the first residual of the iteration. ``tolerance`` defaults to the
        handle's. A stop at ``maxiter`` or before it (a breakdown) above the
        tolerance is not converged.
        """
        residuals = solver.residuals
        if not residuals:
            return True
        start = residuals[0] if reference is None else reference
        tolerance = self.tolerance if tolerance is None else tolerance
        return residuals[-1] <= tolerance * start

    def _finish(
        self,
        solver,
        b: ngs.BaseVector,
        x: ngs.BaseVector,
        reference: float | None = None,
        iterations: int = 0,
    ) -> int:
        """Finish a column's solve: restart it if needed, count, raise.

        ``solver`` solved ``b`` into ``x``; a restart updates ``x`` in place.
        A Krylov solve that stops before its ``maxiter`` above the tolerance
        (CG's silent exit, or any solver's) restarts once from ``x``, with
        the iterations left, to ``tolerance`` times the same start. (gfem's
        GMRES returns the right iterate on a lucky breakdown, so it meets the
        tolerance there.) ``reference`` is as for `_converged`;
        ``iterations`` were spent on the column before ``solver`` (a capped
        solve on a reused preconditioner). Returns the column's iterations,
        these included.
        """
        spent = iterations + int(solver.iterations)
        residuals = solver.residuals
        if not residuals:
            return spent
        start = residuals[0] if reference is None else reference
        early = int(solver.iterations) < solver.maxiter
        if early and not self._converged(solver, start):
            matrix, pre, _ = self._held()
            left = solver.maxiter - solver.iterations
            solver = self._krylov(matrix, pre, maxiter=left, reference=start)
            solver.Solve(rhs=b, sol=x, initialize=False)
            spent += int(solver.iterations)
            early = int(solver.iterations) < solver.maxiter
        if self._converged(solver, start):
            return spent
        name = "CG" if self.symmetry == "hermitian" else "GMRES"
        reached = f"{solver.residuals[-1] / start:.3e}"
        if early:
            what = (
                f": it stopped short of the tolerance after {spent} iterations, "
                f"restart included (reached {reached})"
            )
        else:
            what = f" in {self.maxiter} iterations (reached {reached})"
        raise LinearSolverConvergenceError(
            f"{self.preconditioner_name} + {name} did not converge to the relative "
            f"tolerance {self.tolerance:g}{what}. {self.convergence_remedy}"
        )

    def _inverse_map(
        self, B: np.ndarray, tolerance: float | None, x0: np.ndarray | None = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """The Krylov solve of each column, its true residual checked (`_corrected`)."""
        with self._lock, self.layout.blas_threads(1):  # reentrant: _map, _warm
            X, counts = self._iterated(B, tolerance, x0)
            # CG's preconditioner is positive definite; where the matrix is expected
            # to be nearly singular, a sound solve has a large residual too
            if self.symmetry == "hermitian" or self._near_null:
                return X, counts
            return self._corrected(B, X, counts, tolerance)

    def _products(self, matrix: ngs.BaseMatrix) -> Callable[[np.ndarray], np.ndarray]:
        """The product of ``matrix`` on blocks of columns."""
        x, y = matrix.CreateRowVector(), matrix.CreateColVector()

        def apply(states: np.ndarray) -> np.ndarray:
            dtype = np.complex128 if self._complex else np.float64
            loads = np.empty(states.shape, dtype=dtype)
            for i in range(states.shape[1]):
                x.FV().NumPy()[:] = states[:, i]
                self.layout.mark_state(x)
                y.data = matrix * x
                if self.layout.comm is not None:
                    y.Distribute()
                loads[:, i] = y.FV().NumPy()
            return loads

        return apply

    def _residuals(
        self, B: np.ndarray, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``B - A X`` on the free DOFs, its columns' norms and those of ``B``.

        ``A`` is the matrix that is solved, an update included (`_held`). The norms
        agree on every rank.
        """
        R = self._products(self._held()[0])(X)
        np.subtract(B, R, out=R)
        R[~self._free] = 0
        columns = range(B.shape[1])
        return (
            R,
            np.array([self.layout.norm(R[:, j]) for j in columns]),
            np.array([self.layout.norm(B[:, j]) for j in columns]),
        )

    def _corrected(
        self,
        B: np.ndarray,
        X: np.ndarray,
        counts: tuple[int, ...],
        tolerance: float | None,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        r"""``X``, its columns corrected where the true residual is far too large.

        GMRES stops on the preconditioned residual $P (b - A x)$. Where $P$ is
        nearly singular itself (its direct level sits next to a resonance of its own),
        that residual is small beside $P b$ for a wrong $x$ too. So each column's
        relative residual $\lVert b - A x \rVert / \lVert b \rVert$ is held against
        `TRUE_RESIDUAL` times the tolerance, at one product with $A$. A column above
        it is corrected: $A d = b - A x$ is solved to the full tolerance and $d$
        added, up to `CORRECTIONS` times.

        Round-off puts a floor under the residual: where $x$ is large for its load, as
        close to a lossless resonance, $b - A x$ cannot be formed to less than about
        $\epsilon \lVert A \rVert \lVert x \rVert$. A column there is accepted if the
        correction hardly moved it (`_at_roundoff`).

        Raises:
            LinearSolverConvergenceError: A correction that did not converge or did not
                halve the residual, or a column still above the bound after the last
                one.
        """
        prepared = self.tolerance
        asked = prepared if tolerance is None else tolerance
        bound = max(TRUE_RESIDUAL * asked, TRUE_RESIDUAL_FLOOR)
        loads, states = self._columns(B)[0], self._columns(X)[0]
        R, residual, size = self._residuals(loads, states)
        # A NaN residual is above the bound; a load that is not finite has no solution
        # to look for. The norms are agreed: every rank picks the same columns.
        above = [
            j
            for j in range(len(size))
            if np.isfinite(size[j]) and not residual[j] <= bound * size[j]
        ]
        if not above:
            return X, counts
        first, before_all = list(above), max(residual[above] / size[above])
        total = list(counts)
        self.tolerance = asked
        try:
            for _ in range(CORRECTIONS):
                for j in above:
                    if not np.isfinite(residual[j]):
                        raise self._not_solved(residual[j] / size[j], total[j])
                D, spent = self._correction(
                    R[:, above],
                    [residual[j] / size[j] for j in above],
                    [total[j] for j in above],
                    prepared=prepared,
                )
                states[:, above] += D
                R[:, above], left, _ = self._residuals(
                    loads[:, above], states[:, above]
                )
                again = []
                for i, j in enumerate(above):
                    total[j] += spent[i]
                    before, residual[j] = residual[j], left[i]
                    if left[i] <= bound * size[j]:
                        continue
                    state = self.layout.state_norm(states[:, j])
                    moved = self.layout.state_norm(D[:, i])
                    if self._at_roundoff(left[i], size[j], state, moved):
                        continue
                    if not left[i] <= before / 2:
                        raise self._not_solved(left[i] / size[j], total[j])
                    again.append(j)
                above = again
                if not above:
                    report.krylov_correction(
                        self.preconditioner_name,
                        columns=len(first),
                        before=before_all,
                        after=max(residual[first] / size[first]),
                        iterations=sum(total) - sum(counts),
                    )
                    return X, tuple(total)
            worst = max(above, key=lambda j: residual[j] / size[j])
            raise self._not_solved(residual[worst] / size[worst], total[worst])
        finally:
            self.tolerance = prepared
            if self._solver is not None:
                self._solver.tol = prepared

    def _correction(
        self,
        R: np.ndarray,
        reached: list[float],
        spent: list[int],
        *,
        prepared: float,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """The solve for the residuals ``R``, from zero, with its iterations.

        The iterations count in the step, so that a preconditioner that needs
        corrections looks as dear as it is. ``reached`` and ``spent`` are the columns'
        relative residuals and iterations so far, for the error.
        """
        zero = np.zeros(R.shape, dtype=R.dtype)
        try:
            D, counts = self._warm(R, zero, measure=False, prepared=prepared)
        except LinearSolverConvergenceError as error:
            worst = int(np.argmax(reached))
            raise self._not_solved(reached[worst], spent[worst]) from error
        if self.tolerance == prepared:
            self._step_iterations += sum(counts)
            # a setup inside the solve left no reference
            self._set_reference(list(counts), measure=True)
        return D, counts

    def _at_roundoff(
        self, residual: float, load: float, state: float, moved: float
    ) -> bool:
        r"""Whether a corrected column is as good as round-off allows.

        Its residual is round-off when
        $\lVert r \rVert \le \omega\,(a \lVert x \rVert + \lVert b \rVert)$ with
        $\omega$ the `BACKWARD_ERROR` of round-off and $a$ the largest
        entry of the matrix, $a \le \lVert A \rVert_2$. The state is then determined by
        the system if the correction ``moved`` it by no more than `ROUNDOFF_CHANGE`.
        The arguments are norms, agreed on every rank.
        """
        if not moved <= ROUNDOFF_CHANGE * state:
            return False
        comm = self.layout.comm
        entries = local_matrix(self._held()[2].mat, comm).AsVector().FV().NumPy()
        largest = float(np.abs(entries).max(initial=0.0))
        if comm is not None:
            largest = max(comm.allgather(largest))
        return residual <= BACKWARD_ERROR * (largest * state + load)

    def _not_solved(self, reached: float, spent: int) -> LinearSolverConvergenceError:
        """The error of a column whose true residual stays too large."""
        return LinearSolverConvergenceError(
            f"{self.preconditioner_name} + GMRES met the tolerance "
            f"{self.tolerance:g} on its preconditioned residual, but the solution does "
            f"not solve the system: its relative residual is {reached:.1e} after "
            f"{spent} iterations, corrections included. {self.residual_remedy}"
        )

    def _iterated(
        self, B: np.ndarray, tolerance: float | None, x0: np.ndarray | None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """The Krylov solve of each column, to its preconditioned residual."""
        _, _, form = self._held()
        if self._reused and (
            self.symmetry == "hermitian" or (x0 is None and not self._swept)
        ):
            # CG has no warm path, and an eigen reshift's shift-invert
            # solves run on a preconditioner set up at the new shift
            self._build(form)
            self.last_action, self.last_reason = "factorized", "cold solve"
        elif self._reused and x0 is None:
            # GMRES on the reused preconditioner from zero
            x0 = np.zeros(B.shape, dtype=np.complex128 if self._complex else float)
        solver = self._solver
        if self._update is not None:
            # the held solver is on the matrix alone
            solver = self._krylov(*self._held()[:2])
        prepared = self.tolerance
        # only a solve at the prepared tolerance measures n_ref
        measure = tolerance is None or tolerance == prepared
        if tolerance is not None:
            # NGSolve's Krylov solvers read .tol on every Solve
            solver.tol = self.tolerance = tolerance
        try:
            if x0 is not None and self.symmetry != "hermitian":
                return self._warm(B, x0, measure=measure, prepared=prepared)
            counts: list[int] = []
            out = self._map(
                lambda _: solver,
                B,
                after=lambda *column: counts.append(self._finish(*column)),
            )
            # a cold solve runs on a fresh preconditioner
            self._set_reference(counts, measure=measure)
            if measure:
                self._count_step(counts)
            return out, tuple(counts)
        finally:
            solver.tol = self.tolerance = prepared

    def _set_reference(self, iterations: list[int], *, measure: bool) -> None:
        """Set ``n_ref`` to the most ``iterations`` of a column, when unset.

        ``iterations`` ran on a fresh preconditioner, one entry per column.
        Only a solve at the prepared tolerance (``measure``) sets ``n_ref``.
        """
        if measure and iterations and self._reference_iterations is None:
            self._reference_iterations = max(iterations)

    def _drop_a_bad_guess(self, matrix, pre, b, x, r) -> float:
        """``|P b|``, after zeroing ``x`` if its residual exceeds that (worse than 0).

        ``r`` is scratch space.
        """
        r.data = pre.mat * b
        reference = self._residual_norm(r)
        r.data = b - matrix * x
        b_res = r.CreateVector()
        b_res.data = pre.mat * r
        if self._residual_norm(b_res) >= reference:
            x[:] = 0
            self.layout.mark_state(x)
        return reference

    def _residual_norm(self, v: ngs.BaseVector) -> float:
        """The norm GMRES stops in (`_stop_norm`) of a preconditioned residual."""
        stop = self._stop_norm()
        if stop is None:
            return self.layout.state_norm(v)
        return stop.norm(v.FV().NumPy())

    def _warm(
        self, B: np.ndarray, x0: np.ndarray, *, measure: bool, prepared: float
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """GMRES from the initial guess ``x0``, to ``tolerance * |P b|``.

        The stopping residual is relative to the preconditioned right-hand
        side, not to the first residual, so a good guess saves iterations.
        A guess whose residual exceeds ``|P b|`` (worse than zero) is
        dropped.

        On a reused preconditioner (see `refactorize`) the tolerance is
        `REUSED_TOLERANCE` times tighter, since a preconditioner set up at
        another matrix measures the error less well, and ``n_ref`` (measured
        at the ``prepared`` tolerance) is scaled to it (`_reused_reference`).
        Each column there stops at
        ``min(maxiter, n_ref + 2Δ)`` iterations; a column that stops there
        unconverged sets the preconditioner up again at this matrix and goes
        on from where it stopped. A breakdown above the tolerance on the reused
        preconditioner (a stop before the cap) sets it up again the same
        way: that is the warm path's recovery, and only a breakdown on the
        fresh preconditioner meets the restart rule of `_finish`. Only a
        solve with ``measure`` true (at the prepared tolerance) counts: the
        iterations spent on a fresh preconditioner set ``n_ref`` when it is
        unset, and those spent on the reused one decide the rebuild rule,
        when every column stayed on it. Returns the solution and each
        column's iterations.
        """
        cols, flat = self._columns(B)
        guesses, _ = self._columns(x0)
        matrix, _, _ = self._held()
        out = np.zeros(cols.shape, dtype=np.complex128 if self._complex else float)
        # a load, a state, and what the first preconditioned residual overwrites
        b, x, r = (
            matrix.CreateColVector(),
            matrix.CreateRowVector(),
            matrix.CreateColVector(),
        )
        layout = self.layout
        slack = _slack(cols.shape[1])
        stale: list[int] = []  # per column, on the reused preconditioner
        fresh: list[int] = []  # per column, after a setup at this matrix
        counts: list[int] = []  # per column, both of these
        with self._lock:
            # refactorize reuses a preconditioner only with n_ref set, and a
            # reused one solves to a tighter tolerance, in more iterations
            tight = REUSED_TOLERANCE * self.tolerance
            n_ref = _reused_reference(
                self._reference_iterations or 0, prepared, self.tolerance
            )
            for j in range(cols.shape[1]):
                matrix, pre, form = self._held()
                on_reused = self._reused
                cap = self.maxiter
                tolerance = self.tolerance
                if on_reused:
                    cap = min(cap, n_ref + 2 * slack)
                    tolerance = tight
                b.FV().NumPy()[:] = cols[:, j]
                layout.mark_load(b)
                x.FV().NumPy()[:] = guesses[:, j]
                layout.mark_state(x)
                reference = self._drop_a_bad_guess(matrix, pre, b, x, r)
                solver = self._gmres(
                    matrix, pre, maxiter=cap, reference=reference, tolerance=tolerance
                )
                solver.Solve(rhs=b, sol=x, initialize=False)
                spent = 0
                if on_reused and not self._converged(solver, reference, tolerance):
                    # set up at this matrix, and go on from the partial iterate
                    spent = int(solver.iterations)
                    self._build(form)
                    self.last_action = "reused, capped, refactorized"
                    self.last_reason = "capped"
                    matrix, pre, _ = self._held()
                    r.data = pre.mat * b
                    reference = self._residual_norm(r)
                    solver = self._gmres(
                        matrix, pre, maxiter=self.maxiter, reference=reference
                    )
                    solver.Solve(rhs=b, sol=x, initialize=False)
                    on_reused = False
                total = self._finish(solver, b, x, reference, spent)
                (stale if on_reused else fresh).append(total - spent)
                counts.append(total)
                out[:, j] = x.FV().NumPy()
            # n_ref only from a fresh preconditioner; the rebuild rule, by
            # iteration count, only when the whole solve stayed reused; both
            # only at the prepared tolerance
            self._set_reference(fresh, measure=measure)
            if measure and self._reused and max(stale) > n_ref + slack:
                self._rebuild = True
            if measure:
                # a column that capped set up at this matrix: the step's
                # iterations are those on the preconditioner it ends on
                self._count_step(stale if self._reused else fresh)
        return (out[:, 0] if flat else out), tuple(counts)

    @property
    def nbytes(self) -> int:
        """Host memory of the matrix and the preconditioner, in bytes."""
        # read once, without the lock: a concurrent free gives 0 or the old count
        held, pre = self._matrix, self._preconditioner
        if self._solver is None or held is None or pre is None:
            return 0
        matrix = local_matrix(held, self.layout.comm)
        return host_bytes(matrix) + host_bytes(pre.mat)

    def _release(self) -> None:
        """Drop the preconditioner and the form; under the lock."""
        self._preconditioner = None
        self._form = None
        self._drop_setup()
