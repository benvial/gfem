r"""Damped Newton iteration on a nonlinear system, and a load continuation.

Generic and numpy only: the caller supplies the system through callbacks, so
the driver imports no finite-element library and raises no physics error (the
caller turns a failed `NewtonOutcome` into its own message).

The caller's callbacks, for the unknown ``x`` (a vector of the free
degrees of freedom):

- ``residual(x) -> (R, s)``: the residual and, row by row, the scale ``s`` of
  the terms summed into it (``s_i = sum_j |J_ij| |x_j| + |F_i|``), so that
  ``|R_i| / s_i`` measures a row's residual against what rounding can resolve;
- ``factor(x) -> handle``: a factorization of the Jacobian at ``x`` with
  ``handle.solve(b)`` and ``handle.solve(b, transpose=True)``;
- ``admissible(x) -> bool``: whether ``x`` is a state the problem can
  evaluate (finite, positive temperatures, positive law values);
- ``accept(x) -> bool`` (optional): whether a state that criterion (b)
  would stop at is a solution. A ``||x||_\infty`` that mixes units (volts
  and kelvin in one vector) makes (b) fire on a step that is small only
  against the largest entry; ``accept`` is the caller's own check of the
  residual there, and when it says no the iteration goes on.

Convergence, either of:

(a) every row has $|R_i| \le 64\,\epsilon\,s_i$ (`FLOOR_ULPS`): a sum of
    $n \lesssim 4096$ terms, each rounded once, leaves $|R_i| \sim
    \sqrt n\,\epsilon\,s_i$ at worst, so 64 ulp of the scale is out of
    rounding's reach only by a converged state;
(b) a full, undamped step has $\|\delta\|_\infty \le \sqrt\epsilon\,
    \|x\|_\infty$ and ``accept`` (when given) holds at the stepped state:
    quadratic convergence leaves $\|\delta\|^2 / \|x\| \le \epsilon\,
    \|x\|$ after it, so the step is taken and the iteration stops. It
    covers rows whose cancellation keeps (a) out of reach.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gfem._linalg import report

__all__ = [
    "FLOOR_ULPS",
    "ContinuationOutcome",
    "NewtonOutcome",
    "continuation",
    "newton",
]

EPS = float(np.finfo(float).eps)
#: A row converges when its residual is within this many ulp of its scale.
FLOOR_ULPS = 64
#: The step is accepted when the scaled residual falls by this fraction of
#: the step's damping (Armijo).
SUFFICIENT_DECREASE = 1e-4
#: Backtracking halves the step this many times (smallest damping 2**-10).
MAX_HALVINGS = 10


@dataclass(frozen=True)
class NewtonOutcome:
    """What `newton` ended with. It never raises: read ``converged``.

    Attributes:
        x: The last accepted state (the converged one when ``converged``).
        iterations: Newton steps taken (a rejected line search is not one).
        scaled_residual: 2-norm of ``R / s`` at ``x``.
        converged: Whether criterion (a) or (b) held.
        criterion: ``"floor"`` for (a), ``"step"`` for (b), ``None`` when not
            converged.
        smallest_damping: The smallest step fraction accepted (1 when every
            step was a full step, or none was taken).
        history: The scaled residual 2-norm at the start and after each step.
    """

    x: np.ndarray
    iterations: int
    scaled_residual: float
    converged: bool
    criterion: str | None
    smallest_damping: float
    history: tuple[float, ...] = field(default=())


def scaled(R: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``|R| / s`` per row, 0 for a null row with a null scale, inf otherwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.abs(R) / s
    null = s == 0
    out[null] = np.where(R[null] == 0, 0.0, np.inf)
    return out


def newton(
    residual: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    factor: Callable[[np.ndarray], Any],
    x0: np.ndarray,
    *,
    admissible: Callable[[np.ndarray], bool],
    accept: Callable[[np.ndarray], bool] | None = None,
    max_iterations: int = 50,
    problem: str = "newton",
) -> NewtonOutcome:
    r"""Damped Newton on ``R(x) = 0`` from ``x0`` (see the module doc).

    The step $\delta = -J^{-1} R$ is tried at $\lambda \in \{1, 1/2,
    \dots, 2^{-10}\}$ and the first admissible $x + \lambda\delta$ whose
    scaled residual 2-norm is at most $(1 - 10^{-4}\lambda)$ times the
    current one is taken. Both norms divide by the row scale of the current
    state: $D = \mathrm{diag}(1/s)$ held fixed makes $\delta$ a descent
    direction of $\|D R\|$, while a scale that moves with the trial (it
    grows as the state leaves zero) can make every $\lambda$ look worse.
    When no $\lambda$ qualifies, or a step is not finite, the iteration stops
    unconverged.

    ``problem`` names the solve in the debug log (`report.newton_step`).
    The factorizations belong to ``factor``'s caller, which frees them.
    """
    x = np.array(x0, dtype=float)
    if not admissible(x):
        return NewtonOutcome(x, 0, math.inf, False, None, 1.0)
    R, s = residual(x)
    merit = float(np.linalg.norm(scaled(R, s)))
    history = [merit]
    smallest = 1.0
    iterations = 0

    def done(criterion: str | None) -> NewtonOutcome:
        return NewtonOutcome(
            x,
            iterations,
            merit,
            criterion is not None,
            criterion,
            smallest,
            tuple(history),
        )

    while True:
        if bool(np.all(np.abs(R) <= FLOOR_ULPS * EPS * s)):
            return done("floor")
        if iterations >= max_iterations:
            return done(None)
        delta = -np.asarray(factor(x).solve(R), dtype=float)
        if not np.all(np.isfinite(delta)):
            return done(None)
        full = x + delta
        small = float(np.max(np.abs(delta))) <= math.sqrt(EPS) * float(
            np.max(np.abs(x))
        )
        if small and admissible(full) and (accept is None or accept(full)):
            x = full
            R, s = residual(x)
            merit = float(np.linalg.norm(scaled(R, s)))
            iterations += 1
            history.append(merit)
            report.newton_step(
                problem=problem, iteration=iterations, residual=merit, damping=1.0
            )
            return done("step")
        for k in range(MAX_HALVINGS + 1):
            lam = 0.5**k
            trial = x + lam * delta
            if not admissible(trial):
                continue
            Rt, st = residual(trial)
            if (
                float(np.linalg.norm(scaled(Rt, s)))
                <= (1.0 - SUFFICIENT_DECREASE * lam) * merit
            ):
                break
        else:
            return done(None)
        x, R, s = trial, Rt, st
        merit = float(np.linalg.norm(scaled(R, s)))
        iterations += 1
        smallest = min(smallest, lam)
        history.append(merit)
        report.newton_step(
            problem=problem, iteration=iterations, residual=merit, damping=lam
        )


@dataclass(frozen=True)
class ContinuationOutcome:
    """What `continuation` ended with.

    Attributes:
        x: The state at ``reached`` (the solution when ``converged``).
        converged: Whether the full load (``reached == 1``) was solved.
        reached: The largest load factor solved (1 when converged, 0 when
            not even the first ramp step was).
        outcome: The last `NewtonOutcome` (the failed one when not
            converged).
        steps: Ramp steps solved after the full-load attempt failed (0 when
            that attempt succeeded).
        iterations: Newton iterations over every attempt, failed ones too.
        smallest_step: The smallest ramp step tried (``None`` without ramp).
    """

    x: np.ndarray
    converged: bool
    reached: float
    outcome: NewtonOutcome
    steps: int
    iterations: int
    smallest_step: float | None


def continuation(
    solve_at: Callable[[float, np.ndarray], NewtonOutcome],
    x0: np.ndarray,
    *,
    smallest: float = 2**-10,
    problem: str = "newton",
) -> ContinuationOutcome:
    """Solve at load factor 1, ramping the load from 0 when that fails.

    ``solve_at(s, x)`` runs `newton` for the load factor ``s`` from ``x``.
    The full load ``s = 1`` is tried first from ``x0``. On failure the ramp
    restarts at a step of 1/2 from ``x0`` (the state at ``s = 0``), moves
    from the last converged state, halves the step on a failure, doubles it
    after two successes in a row, and ends exactly at ``s = 1`` (the steps
    are powers of two, so their sums are exact). A step below ``smallest``
    ends the ramp unconverged, with the last converged state.

    Logs one INFO line per call (`report.newton_solve`).
    """
    x0 = np.array(x0, dtype=float)
    total = 0
    out = solve_at(1.0, x0)
    total += out.iterations
    if out.converged:
        report.newton_solve(
            problem=problem,
            converged=True,
            iterations=total,
            continuation_steps=0,
            smallest_step=None,
        )
        return ContinuationOutcome(out.x, True, 1.0, out, 0, total, None)
    reached, x_done, last = 0.0, x0, out
    step, successes, solved, tried = 0.5, 0, 0, 0.5
    while step >= smallest:
        tried = min(tried, step)
        target = min(1.0, reached + step)
        out = solve_at(target, x_done)
        total += out.iterations
        if out.converged:
            reached, x_done, last = target, out.x, out
            solved += 1
            successes += 1
            if reached == 1.0:
                break
            if successes == 2:
                step, successes = step * 2, 0
        else:
            step, successes = step / 2, 0
            last = out
    converged = reached == 1.0
    report.newton_solve(
        problem=problem,
        converged=converged,
        iterations=total,
        continuation_steps=solved,
        smallest_step=tried,
    )
    return ContinuationOutcome(x_done, converged, reached, last, solved, total, tried)
