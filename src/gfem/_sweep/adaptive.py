"""Adaptive frequency sweep: a greedy reduced model sampled on the output grid.

The system is affine in frequency,

    A(ω) = Σ_k θ_k(ω) A_k + Σ_c U_c C_c(ω) U_cᵀ,
    B(ω) = Σ_j E_j φ_j(ω),    y(ω) = Σ_j ψ_j(ω) L_jᵀ x,

with every A_k frequency-independent and complex symmetric (A_kᵀ = A_k),
U_c, E_j and L_j blocks of full-length vectors and θ_k, C_c, φ_j, ψ_j
scalars or small matrices of ω. The low-rank terms U_c C_c Uᵀ_c (a wave
port's modal correction) are never assembled: the reduced model keeps
Vᵀ U_c. One column of B per excitation.

The sweep solves the full system at a few grid frequencies (all excitations
in one call) and projects it on a real orthonormal basis V of the real and
imaginary parts of those solutions (Galerkin: Vᵀ A(ω) V is complex
symmetric again). The two grid endpoints come first; each next sample is
the unsampled grid frequency where the minimal rational interpolation
(MRI) of the solutions has the smallest denominator, i.e. its largest
error estimate. The error of a sample, measured before it joins the basis,
is the largest relative l2 difference between the full and reduced
solutions over the excitations. The sweep has converged when ``memory``
consecutive samples fall below ``tolerance`` and the last two models agree
over the grid (below), or the grid is used up; it stops with
`gfem.SweepNotConvergedWarning` at ``max_samples``. Outputs at every grid
frequency come from the reduced model.

Widest gap: with ``memory`` of 2 or more, the sample that would complete the run
goes to the unsampled grid frequency nearest the middle of the widest gap in
frequency between neighbouring samples (a gap with no unsampled frequency does
not count), not to the interpolation's choice. Samples can cluster, on a long
line for one, and a last sample that adds nothing to the basis would make the
check below compare the model with itself. The endpoints are never placed this
way. A seed never completes the run (after one the run is at most one short of
complete), so close seeds cannot stand in for the widest gap's sample.

Agreement: a run of samples the model predicts says nothing about a resonance
no sample has met. A resonance much narrower than the spacing of the samples
leaves almost nothing in a sample far from it, so the model can predict every
sample of a run and still miss it. Once the run is there, the sweep compares
the present model with the one before its last sample (the leading columns of
the same basis): at each unsampled grid frequency the relative l2 change of
the field, largest over the excitations and, with ``measure_loads``, the
outputs' adjoints. All below ``tolerance``: converged, which guarantees that
the last samples matched the model and that the last two models match each
other everywhere on the grid. Otherwise the frequency of the largest change
(a NaN counts as the largest) is the next sample, measured and counted in the
run like any other. At the cap the check runs once if the run is there, and
the sweep warns if it fails. Frozen ``samples`` read the same two conditions
on the samples given. What the rule cannot see: a resonance below the accuracy
of the solves, and one much narrower than the grid spacing that falls between
two grid frequencies, which can stay unfound and barely shows in the output on
the grid.

Adjoint loads (``AffineSystem.adjoint_loads``): output functionals whose
adjoint ``A^-T g`` the solutions do not span (an output not parallel to
any excitation). Each sample solves them with the excitations and adds
their solutions to the basis, so at a sample the Galerkin adjoint is exact
like the solution, and a gradient with the basis held fixed equals the
full solve's there.

Pure NumPy: the engine supplies the full solve and the piece products.
Excitations and outputs are sums of blocks with frequency-dependent
coefficient matrices, so a term that is affine in other coordinates (a
wave port's reduced port-mode coordinates, tabulated on the grid) is one
more block.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse

from gfem import _progress
from gfem.errors import SweepNotConvergedWarning, SweepRankDeficientWarning

__all__ = ["AffineSystem", "AffineTerm", "ReducedModel", "Sweep", "adaptive_sweep"]

#: A basis candidate whose orthogonal part is below this fraction of its
#: norm is dropped (already in the span).
DROP = 1e-10
#: Singular values of the MRI snapshot matrix below this fraction of the
#: largest one are treated as zero.
MRI_RANK = 1e-12


#: A block of full-length vectors: dense, or sparse when it is a few entries per column.
Block = np.ndarray | scipy.sparse.csc_matrix


@dataclasses.dataclass(frozen=True, eq=False)
class AffineTerm:
    """A block of full-length vectors and its coefficient matrix over ω.

    Attributes:
        vectors: ``(N, m)``, dense or a ``scipy.sparse`` matrix.
        coefficients: ``ω -> (m, n_excitations)`` for an excitation term,
            ``ω -> (n_outputs, m)`` for an output term.
        conjugate: The block is ``conj(vectors)``, read on the fly so a
            wave port's couplings are held once.
    """

    vectors: Block
    coefficients: Callable[[float], np.ndarray]
    conjugate: bool = False

    def project(
        self,
        x: np.ndarray,
        pair: Callable[[Block, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """``Lᵀ x`` for the block ``L``; ``pair(a, b)`` is ``a.T @ b`` by default."""
        if pair is None:
            pair = _transpose_product
        if not self.conjugate:
            return pair(self.vectors, x)
        # conj(V)ᵀ x = conj(Vᵀ conj(x)); a real x needs no conjugated copy
        out = np.asarray(pair(self.vectors, np.conj(x) if np.iscomplexobj(x) else x))
        return np.conj(out, out=out) if np.iscomplexobj(out) else out

    def combine(self, c: np.ndarray) -> np.ndarray:
        """``L c`` for the block ``L``."""
        if not self.conjugate:
            return self.vectors @ c
        # conj(V) c = conj(V conj(c)), conjugated in place
        out = self.vectors @ np.conj(c)
        return np.conj(out, out=out)


def _transpose_product(a: Block, b: np.ndarray) -> np.ndarray:
    return a.T @ b


@dataclasses.dataclass(frozen=True, eq=False)
class AffineSystem:
    """The full system, as the sweep sees it.

    Attributes:
        thetas: θ_k(ω) of each operator piece.
        apply: ``(k, X) -> A_k X`` for a real ``(N, m)`` block ``X``.
        excitation: The right-hand side terms (one column per excitation).
        outputs: The output terms.
        solve: ``(ω, B, x0) -> X``: the full solve at ω (low-rank terms
            included) for the right-hand sides ``B`` ``(N, n_excitations)``,
            from the initial guess ``x0`` (``None`` for none).
        corrections: Low-rank operator terms ``U C(ω) Uᵀ``: ``vectors`` is
            ``U`` ``(N, p)``, ``coefficients`` ``ω -> (p, p)``.
        adjoint_loads: ``ω -> (N, q)``: loads solved at each sample with the
            excitations (``q`` may be 0), their solutions added to the basis
            (see the module docstring); ``None`` for none.
        measure_loads: The loads' solutions count as measured columns, like
            the excitations': in the sample error, in the interpolation
            snapshots, and with a reduced guess to start from. Without it the
            sweep only spans them.
        size: ``N``, the full system's size (read when there is no
            excitation term: no port is excited and the sources are read by
            reciprocity).
    """

    thetas: Sequence[Callable[[float], complex]]
    apply: Callable[[int, np.ndarray], np.ndarray]
    excitation: Sequence[AffineTerm]
    outputs: Sequence[AffineTerm]
    solve: Callable[[float, np.ndarray, np.ndarray | None], np.ndarray]
    corrections: Sequence[AffineTerm] = ()
    adjoint_loads: Callable[[float], np.ndarray] | None = None
    measure_loads: bool = False
    size: int = 0

    def rhs(self, omega: float) -> np.ndarray:
        """The right-hand sides at ω, ``(N, n_excitations)``."""
        if not self.excitation:
            return np.zeros((self.size, 0), complex)
        return sum(
            t.vectors @ np.asarray(t.coefficients(omega)) for t in self.excitation
        )


class ReducedModel:
    """The Galerkin projection of an `AffineSystem` on a growing real basis."""

    def __init__(self, system: AffineSystem) -> None:
        """An empty model of ``system``."""
        self.system = system
        n_rows = (
            system.excitation[0].vectors.shape[0] if system.excitation else system.size
        )
        #: The orthonormal basis V, ``(N, n)`` real.
        self.basis = np.zeros((n_rows, 0))
        #: Vᵀ A_k V per piece.
        self.operators = [np.zeros((0, 0), complex) for _ in system.thetas]
        #: Vᵀ E_j per excitation term.
        self.excitation = [np.zeros((0, t.vectors.shape[1])) for t in system.excitation]
        #: L_jᵀ V per output term.
        self.outputs = [np.zeros((t.vectors.shape[1], 0)) for t in system.outputs]
        #: Vᵀ U_c per low-rank operator term.
        self.corrections = [
            np.zeros((0, t.vectors.shape[1])) for t in system.corrections
        ]

    @property
    def size(self) -> int:
        """The basis size n."""
        return self.basis.shape[1]

    def extend(self, snapshot: np.ndarray) -> int:
        """Add the real and imaginary parts of ``snapshot`` ``(N, p)``.

        Two-pass classical Gram-Schmidt; a column already in the span (to
        `DROP`) is dropped. Projects the pieces on the new columns only
        (each piece is symmetric).

        Returns:
            The number of columns added.
        """
        columns = np.stack([snapshot.real, snapshot.imag], axis=2).reshape(
            snapshot.shape[0], -1
        )
        old = self.basis
        n_old = old.shape[1]
        # one buffer for the snapshot's columns, so the basis is rebuilt once
        # instead of once per kept column
        buffer = np.empty((old.shape[0], n_old + columns.shape[1]))
        buffer[:, :n_old] = old
        count = n_old
        for column in columns.T:
            norm = np.linalg.norm(column)
            if norm == 0:
                continue
            w = column.copy()
            for _ in range(2):
                w -= buffer[:, :count] @ (buffer[:, :count].T @ w)
            remaining = np.linalg.norm(w)
            if remaining <= DROP * norm:
                continue
            buffer[:, count] = w / remaining
            count += 1
        if count == n_old:
            return 0
        basis = buffer[:, :count].copy()
        new = basis[:, n_old:]
        for k, reduced in enumerate(self.operators):
            product = np.asarray(self.system.apply(k, new))
            top = old.T @ product
            corner = new.T @ product
            corner = 0.5 * (corner + corner.T)
            self.operators[k] = np.block([[reduced, top], [top.T, corner]])
        self.excitation = [
            np.vstack([r, new.T @ t.vectors])
            for r, t in zip(self.excitation, self.system.excitation, strict=True)
        ]
        self.outputs = [
            np.hstack([r, t.project(new)])
            for r, t in zip(self.outputs, self.system.outputs, strict=True)
        ]
        self.corrections = [
            np.vstack([r, new.T @ t.vectors])
            for r, t in zip(self.corrections, self.system.corrections, strict=True)
        ]
        self.basis = basis
        return new.shape[1]

    def load_coordinates(self, omega: float, loads: np.ndarray) -> np.ndarray:
        """Reduced solutions of the full-length ``loads`` ``(N, q)``, ``(n, q)``."""
        return np.linalg.solve(self.matrix(omega), self.basis.T @ loads)

    def matrix(self, omega: float) -> np.ndarray:
        """The reduced operator ``Vᵀ A(ω) V``, ``(n, n)``, low-rank terms included."""
        system = self.system
        matrix = sum(
            complex(theta(omega)) * a
            for theta, a in zip(system.thetas, self.operators, strict=True)
        )
        for r, t in zip(self.corrections, system.corrections, strict=True):
            matrix = matrix + r @ np.asarray(t.coefficients(omega)) @ r.T
        return np.asarray(matrix)

    def coordinates(self, omega: float) -> np.ndarray:
        """Reduced solution at ω, ``(n, n_excitations)``: V y is the field."""
        system = self.system
        if not system.excitation:
            return np.zeros((self.size, 0), complex)
        matrix = self.matrix(omega)
        return np.linalg.solve(matrix, self.right_hand_side(omega))

    def right_hand_side(self, omega: float) -> np.ndarray:
        """The reduced excitations ``Vᵀ B(ω)``, ``(n, n_excitations)``."""
        return sum(
            r @ np.asarray(t.coefficients(omega))
            for r, t in zip(self.excitation, self.system.excitation, strict=True)
        )

    def adjoint_loads(self, omega: float) -> np.ndarray:
        """The reduced loads of the outputs' adjoints, ``(n, n_followed)``.

        Output ``o`` reads ``ψ_o(ω) L_jᵀ x``, so its adjoint's load is
        ``Σ_j L_j ψ_jᵀ``, projected on the basis from the reduced output
        blocks: no full-length product. An output whose coefficients are not
        finite at ω (an unexcited port without a resistance reads NaN by
        design) has no adjoint to follow and is left out, as the solved loads
        leave it out. The test is on the coefficients, not on the reduced
        load: a NaN of the reduced blocks or of a solve is a fault and stays.
        """
        coefficients = [np.asarray(t.coefficients(omega)) for t in self.system.outputs]
        if not coefficients:
            return np.zeros((self.size, 0), complex)
        followed = np.logical_and.reduce(
            [np.isfinite(c).all(axis=1) for c in coefficients]
        )
        blocks = [r.T @ c.T for r, c in zip(self.outputs, coefficients, strict=True)]
        return np.asarray(sum(blocks))[:, followed]

    def evaluate(self, omega: float, coordinates: np.ndarray) -> np.ndarray:
        """The outputs of the reduced solution, ``(n_outputs, n_excitations)``."""
        return sum(
            np.asarray(t.coefficients(omega)) @ (r @ coordinates)
            for r, t in zip(self.outputs, self.system.outputs, strict=True)
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Sweep:
    """What an adaptive sweep solved and what it gives on the grid.

    Attributes:
        samples: Grid indices solved in full, in solve order.
        errors: The error of each sample when it was added; ``inf`` where
            there was nothing to compare with yet (the greedy's endpoints,
            the first frozen sample).
        converged: Whether the sweep met its stopping rule.
        model: The reduced model.
        coordinates: Reduced solution per grid frequency, ``(n_freq, n,
            n_excitations)``.
        outputs: Outputs per grid frequency, ``(n_freq, n_outputs,
            n_excitations)``.
    """

    samples: tuple[int, ...]
    errors: tuple[float, ...]
    converged: bool
    model: ReducedModel
    coordinates: np.ndarray
    outputs: np.ndarray

    @property
    def basis(self) -> np.ndarray:
        """The reduced basis V, ``(N, n)`` real."""
        return self.model.basis


def adaptive_sweep(  # noqa: PLR0912, PLR0915 - the greedy, its cap check and the frozen branch share their running state
    system: AffineSystem,
    omegas: Sequence[float] | np.ndarray,
    *,
    tolerance: float,
    max_samples: int,
    memory: int,
    samples: Sequence[int] | None = None,
    seeds: Sequence[int] = (),
    z_scale: float = 1.0,
) -> Sweep:
    """Sweep ``system`` over the grid ``omegas`` (see the module docstring).

    Args:
        system: The full system.
        omegas: The output grid, rad/s (any order, distinct).
        tolerance: Sample error under which a sample counts towards
            convergence.
        max_samples: Most frequencies the greedy solves.
        memory: Consecutive samples under ``tolerance`` that converge.
        samples: Grid indices to solve, in order, instead of the greedy.
        seeds: Grid indices the greedy solves right after the endpoints, in
            order, before it picks its own (the grid neighbours of
            an in-band material resonance). Measured and counted like greedy
            samples; ignored with ``samples``.
        z_scale: ω times ``z_scale`` is the MRI's (dimensionless)
            interpolation variable.

    Returns:
        The `Sweep`.
    """
    omegas = np.asarray(omegas, dtype=float)
    z = omegas * z_scale
    model = ReducedModel(system)
    chosen: list[int] = []
    errors: list[float] = []
    snapshots: list[np.ndarray] = []
    #: The basis size after each sample.
    sizes: list[int] = []
    #: The grid solutions ``(n_freq, n, n_excitations)`` of the last check's model.
    held: np.ndarray | None = None

    def add(i: int, row: _progress.ProgressRow, *, measure: bool) -> None:
        omega = float(omegas[i])
        guess = None
        if model.size:
            guess = model.basis @ model.coordinates(omega)
        x, duals, load_guess = _solve_sample(system, omega, guess, model)
        error = math.inf
        measured, solved = x, guess
        if system.measure_loads and duals is not None:
            measured = np.concatenate([x, duals], axis=1)
            solved = None if guess is None else np.concatenate([guess, load_guess], 1)
        if measure and solved is not None:
            error = _error(measured, solved)
        model.extend(x)
        if duals is not None:
            model.extend(duals)
        snapshots.append(model.basis.T @ (measured if system.measure_loads else x))
        chosen.append(i)
        errors.append(error)
        sizes.append(model.size)
        # an unmeasured sample (no model yet to compare with) shows no error
        row.advance(
            frequency=omega / (2 * math.pi),
            error=None if math.isinf(error) else error,
            tolerance=tolerance,
        )

    n_freq = len(omegas)
    # the number of samples is not known before the greedy stops
    with _progress.task(_progress.ADAPTIVE_SWEEP) as row:
        if samples is None:
            for i in dict.fromkeys((0, n_freq - 1)):
                add(i, row, measure=False)
            streak = 0
            pending = [int(i) for i in dict.fromkeys(seeds) if int(i) not in chosen]
            # the seeds are solved whatever the streak: a model that looks
            # converged away from a resonance is wrong next to it
            cap = min(n_freq, max_samples)
            agreed = False
            while len(chosen) < cap:
                seeded = bool(pending)
                if pending:
                    i = pending.pop(0)
                elif streak < memory:
                    # the sample that would complete the streak goes to the
                    # middle of the widest gap: samples can cluster, and a
                    # sample that adds nothing to the basis would make the
                    # check below compare the model with itself
                    gap = None
                    if memory > 1 and streak == memory - 1:
                        gap = _widest_gap(omegas, chosen)
                    i = (
                        gap
                        if gap is not None
                        else _next_sample(z, chosen, snapshots, model.size)
                    )
                else:
                    # a run of samples the model predicts says nothing about a
                    # resonance it has not met: the last two models must agree
                    # everywhere on the grid before the sweep stops
                    worst, i, held = _agreement(model, omegas, sizes, chosen, held)
                    if worst < tolerance:
                        agreed = True
                        break
                add(i, row, measure=True)
                streak = streak + 1 if errors[-1] < tolerance else 0
                if seeded and memory > 1:
                    # a seed never completes the run: close seeds would make a
                    # clustered last sample, which the widest gap exists to avoid
                    streak = min(streak, memory - 1)
            exhausted = len(chosen) == n_freq
            disagreement: tuple[float, int] | None = None
            if not (agreed or exhausted) and streak >= memory:
                # the cap came with the streak: the check, once
                worst, i, held = _agreement(model, omegas, sizes, chosen, held)
                agreed = worst < tolerance
                disagreement = None if agreed else (worst, i)
            converged = agreed or exhausted
            if not converged:
                warnings.warn(
                    _not_converged_text(
                        max_samples, tolerance, errors, disagreement, omegas
                    ),
                    SweepNotConvergedWarning,
                    stacklevel=2,
                )
        else:
            for k, i in enumerate(samples):
                add(int(i), row, measure=k > 0)
            streak = next(
                (k for k, e in enumerate(reversed(errors)) if not e < tolerance),
                len(errors),
            )
            converged = len(set(chosen)) == n_freq
            if not converged and streak >= memory:
                worst, _, held = _agreement(model, omegas, sizes, chosen, held)
                converged = worst < tolerance

    if held is not None and held.shape[1] == model.size:
        # the grid solutions of the last check are the final model's
        coordinates = held
    else:
        # a stale check's array goes before the new one is filled, and the new
        # one is filled in place: no second full copy beside it
        held = None
        first = model.coordinates(float(omegas[0]))
        coordinates = np.empty((len(omegas), *first.shape), first.dtype)
        coordinates[0] = first
        for k in range(1, len(omegas)):
            coordinates[k] = model.coordinates(float(omegas[k]))
    outputs = np.stack(
        [model.evaluate(float(w), y) for w, y in zip(omegas, coordinates, strict=True)]
    )
    return Sweep(
        samples=tuple(chosen),
        errors=tuple(errors),
        converged=bool(converged),
        model=model,
        coordinates=coordinates,
        outputs=outputs,
    )


def _solve_sample(
    system: AffineSystem,
    omega: float,
    guess: np.ndarray | None,
    model: ReducedModel,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """The full solution at ``omega`` from ``guess``, the loads' duals and guess.

    The loads' guess is the reduced model's solution of them when the system
    measures them (``None`` otherwise, and from a zero guess).
    """
    rhs = system.rhs(omega)
    width = rhs.shape[1]
    loads = None
    if system.adjoint_loads is not None:
        loads = np.asarray(system.adjoint_loads(omega))
    if loads is None or not loads.shape[1]:
        return np.asarray(system.solve(omega, rhs, guess)), None, None
    # one solve: the loads are extra columns
    x0 = None
    load_guess = np.zeros(loads.shape, complex)
    if guess is not None:
        if system.measure_loads:
            load_guess = model.basis @ model.load_coordinates(omega, loads)
        x0 = np.concatenate([guess, load_guess], axis=1)
    both = np.asarray(system.solve(omega, np.concatenate([rhs, loads], axis=1), x0))
    return both[:, :width], both[:, width:], load_guess


def _error(x: np.ndarray, guess: np.ndarray) -> float:
    """Largest relative l2 error of ``guess`` over the columns of ``x``."""
    worst = 0.0
    for full, reduced in zip(x.T, guess.T, strict=True):
        norm = np.linalg.norm(full)
        diff = np.linalg.norm(full - reduced)
        worst = max(worst, diff / norm if norm else diff)
    return worst


def _relative_change(difference: np.ndarray, new: np.ndarray) -> float:
    """Largest over the columns of ``‖difference‖ / ‖new‖`` (absolute for ``new = 0``).

    The basis is orthonormal, so a reduced column's norm is the field's. A NaN
    in either gives NaN.
    """
    top = np.linalg.norm(difference, axis=0)
    scale = np.linalg.norm(new, axis=0)
    ratio = np.where(scale > 0, top / np.where(scale > 0, scale, 1.0), top)
    return float(np.max(ratio, initial=0.0))


def _grid_change(
    model: ReducedModel,
    omegas: np.ndarray,
    n_old: int,
    held: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Change of the field between the model and its leading ``n_old`` columns.

    At each grid frequency the largest over the columns of
    :math:`\lVert y_\text{new} - [y_\text{old}; 0]\rVert / \lVert y_\text{new}\rVert`:
    the columns are the excitations and, with ``measure_loads``, the outputs'
    adjoints. Nested bases make the old model the leading block of the new one,
    so its solutions cost a solve of ``n_old`` unknowns each. ``held`` are the
    grid solutions of an earlier model; when its size is ``n_old`` they are the
    old solutions.

    Returns:
        The change per grid frequency, and the model's own grid solutions of
        the excitations, ``(n_freq, n, n_excitations)``, as `ReducedModel.coordinates`
        gives them.
    """
    system = model.system
    n = model.size
    reuse = held is not None and held.shape[1] == n_old
    change = np.zeros(len(omegas))
    coordinates: np.ndarray | None = None
    for k, omega in enumerate(omegas):
        w = float(omega)
        matrix = model.matrix(w)
        leading = matrix[:n_old, :n_old]
        if system.excitation:
            rhs = model.right_hand_side(w)
            new = np.linalg.solve(matrix, rhs)
            old = held[k] if reuse else np.linalg.solve(leading, rhs[:n_old])
            difference = new.copy()
            difference[:n_old] -= old
            change[k] = _relative_change(difference, new)
        else:
            new = np.zeros((n, 0), complex)
        if coordinates is None:
            coordinates = np.empty((len(omegas), *new.shape), new.dtype)
        coordinates[k] = new
        if system.measure_loads:
            # the loads separately: the excitations' solve is the plain one
            load = model.adjoint_loads(w)
            if load.shape[1]:
                adjoint = np.linalg.solve(matrix, load)
                difference = adjoint.copy()
                difference[:n_old] -= np.linalg.solve(leading, load[:n_old])
                # np.maximum keeps a NaN of either part; the builtin would drop it
                change[k] = np.maximum(change[k], _relative_change(difference, adjoint))
    assert coordinates is not None  # noqa: S101 - the grid has a frequency
    return change, coordinates


def _agreement(
    model: ReducedModel,
    omegas: np.ndarray,
    sizes: list[int],
    chosen: list[int],
    held: np.ndarray | None,
) -> tuple[float, int, np.ndarray]:
    """Whether the last two models agree: the largest change, where, the grid solutions.

    The change is read at the unsampled grid frequencies (a sampled one is
    solved in full). A NaN counts as the largest.

    Returns:
        The largest change (``inf`` for a NaN), its grid index, and the
        model's grid solutions (`_grid_change`).
    """
    n_old = sizes[-2] if len(sizes) > 1 else 0
    change, coordinates = _grid_change(model, omegas, n_old, held)
    change = np.where(np.isnan(change), np.inf, change)
    change[chosen] = 0.0
    index = int(np.argmax(change))
    return float(change[index]), index, coordinates


def _not_converged_text(
    max_samples: int,
    tolerance: float,
    errors: list[float],
    disagreement: tuple[float, int] | None,
    omegas: np.ndarray,
) -> str:
    """The warning of a greedy that stopped at its cap, by the condition that failed."""
    advice = (
        "The S-parameters come from the reduced model as it stands. Raise "
        "SolverOptions.adaptive_max_samples, loosen adaptive_tolerance, or "
        "use sweep='uniform'. "
    )
    if disagreement is None:
        return (
            f"The adaptive sweep stopped at adaptive_max_samples={max_samples} "
            f"frequencies before converging: its last sample error is "
            f"{errors[-1]:.3g} against adaptive_tolerance={tolerance:g}. {advice}"
            "A material resonance inside the band (a Lorentz term of a "
            "permittivity law) costs extra samples."
        )
    worst, index = disagreement
    return (
        f"The adaptive sweep stopped at adaptive_max_samples={max_samples} "
        "frequencies before its last two reduced models agreed over the grid: "
        f"they differ by {worst:.3g} (relative) at {omegas[index] / (2 * math.pi):.6g} "
        f"Hz against adaptive_tolerance={tolerance:g}. {advice}"
        "A sharp resonance (a high quality factor, a Lorentz term of a "
        "permittivity law) costs extra samples."
    )


def _widest_gap(omegas: np.ndarray, chosen: list[int]) -> int | None:
    """The unsampled grid index nearest the middle of the widest gap between samples.

    The gaps are those in frequency between neighbouring samples, whatever the
    order of the grid; only a gap that holds an unsampled grid frequency
    counts. The lowest gap wins a tie in width and the lowest index a tie in
    distance to the middle.

    Returns:
        The grid index, or None when no unsampled frequency lies between two
        samples.
    """
    order = np.argsort(omegas, kind="stable")
    ranked = omegas[order]
    # grid positions (in frequency order) of the samples
    positions = np.unique(np.searchsorted(ranked, omegas[chosen]))
    low, high = positions[:-1], positions[1:]
    holds = high - low > 1
    if not holds.any():
        return None
    width = np.where(holds, ranked[high] - ranked[low], -np.inf)
    k = int(np.argmax(width))
    inside = np.arange(low[k] + 1, high[k])
    middle = 0.5 * (ranked[low[k]] + ranked[high[k]])
    nearest = inside[np.argmin(np.abs(ranked[inside] - middle))]
    return int(order[nearest])


def _next_sample(
    z: np.ndarray, chosen: list[int], snapshots: list[np.ndarray], size: int
) -> int:
    """The unsampled grid index with the smallest MRI denominator."""
    columns = []
    for i, c in zip(chosen, snapshots, strict=True):
        padded = np.zeros((size, c.shape[1]), complex)
        padded[: c.shape[0]] = c
        flat = padded.reshape(-1)
        columns.append(np.concatenate([flat, 1j * z[i] * flat]))
    u = np.column_stack(columns)
    # thin factors: the full left factor is a dense square of the stacked height
    # (one column per source), and only the right one is read
    _, sigma, vh = np.linalg.svd(u, full_matrices=False)
    sigma = np.concatenate([sigma, np.zeros(len(chosen) - len(sigma))])
    m = len(chosen) - 1
    while m > 0 and sigma[m] < MRI_RANK * sigma[0]:
        m -= 1
    if m < len(chosen) - 1:
        warnings.warn(
            "The adaptive sweep's rational interpolation is rank-deficient "
            f"(singular value {sigma[-1]:.3g} against {sigma[0]:.3g}): the sweep is "
            "near the accuracy of its full solves. Tighten SolverOptions.tolerance "
            "or loosen adaptive_tolerance if it fails to converge.",
            SweepRankDeficientWarning,
            stacklevel=3,
        )
    q = vh[m].conj()
    zs = z[chosen]
    candidates = np.setdiff1d(np.arange(len(z)), chosen)
    denominator = np.abs((q[None, :] / (z[candidates, None] - zs[None, :])).sum(axis=1))
    return int(candidates[np.argmin(denominator)])
