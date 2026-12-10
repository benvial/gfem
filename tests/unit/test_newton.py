"""The generic damped Newton driver and its load continuation, on toy systems.

Every system is small and scipy-only; the Jacobian factors go through
`gfem._linalg.factorize(..., general=True)`, the handle the thermal solves use.

``EPS`` is double precision's machine epsilon. A row's residual is a rounded
sum of a few terms of the row scale, so a converged state has ``|R_i| / s_i``
of a few ``EPS``; the driver stops at ``FLOOR_ULPS`` ``EPS``.
"""

from __future__ import annotations

import ast
import itertools
import logging
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import gfem._engine.newton as newton_module
from gfem._engine.newton import FLOOR_ULPS, continuation, newton
from gfem._linalg import factorize

EPS = float(np.finfo(float).eps)


def diffusion(n=24, beta=0.3, left=0.0, right=1.0, load=1.0):
    r"""``-(k(u) u')' = f`` on (0, 1), ``k = 1 + beta u^2``, finite differences.

    Face ``f`` joins ``u_f`` and ``u_{f+1}`` with flux ``F_f = k(m) (u_f -
    u_{f+1})``, ``m`` their mean. Row ``i`` is ``F_i - F_{i-1} - b``. The row
    scale is the sum of the magnitudes of the terms (``k > 0``).
    """
    h = 1.0 / (n + 1)
    b = load * h * h

    def faces(x):
        u = np.concatenate([[left], x, [right]])
        a, c = u[:-1], u[1:]
        m = 0.5 * (a + c)
        return a, c, 1.0 + beta * m**2, 2.0 * beta * m

    def residual(x):
        a, c, k, _ = faces(x)
        F = k * (a - c)
        S = k * (np.abs(a) + np.abs(c))
        return F[1:] - F[:-1] - b, S[1:] + S[:-1] + abs(b)

    class Handle:
        def __init__(self, x):
            a, c, k, dk = faces(x)
            dFa = k + dk * (a - c) / 2.0
            dFc = -k + dk * (a - c) / 2.0
            J = sp.diags_array(
                [dFa[1:] - dFc[:-1], dFc[1:n], -dFa[1:n]],
                offsets=[0, 1, -1],
                format="csc",
            )
            self.inner = factorize(J, general=True)

        def solve(self, rhs, transpose=False):
            return self.inner.solve(rhs, transpose=transpose)

    return residual, Handle, n


def run(residual, Handle, x0, **kw):
    return newton(
        residual, Handle, x0, admissible=lambda x: bool(np.all(np.isfinite(x))), **kw
    )


def test_quadratic_convergence_on_nonlinear_diffusion():
    residual, Handle, n = diffusion()
    out = run(residual, Handle, np.zeros(n))
    assert out.converged
    assert out.criterion in ("floor", "step")
    assert out.smallest_damping == 1.0
    # A converged state: every row within FLOOR_ULPS ulp of its scale.
    R, s = residual(out.x)
    assert np.all(np.abs(R) <= FLOOR_ULPS * EPS * s)
    h = np.array(out.history)
    assert h[-1] < h[0] * 1e-12
    # Newton: r_{k+1} ~ c r_k^2, so log r_{k+1} / log r_k = 2 + log c / log r_k.
    # Measured c ~ 1 (ratios 1.96, 2.02, 2.01 on this system), and r_k <= 1e-2
    # keeps |log c / log r_k| under 0.5 for c <= 10, so the ratio sits in
    # [1.5, 2.5]. Steps landing in the round-off floor (r_{k+1} < 1e-12) say
    # nothing on the rate and are left out.
    pairs = [(a, b) for a, b in itertools.pairwise(h) if 1e-12 < b < a < 1e-2]
    assert len(pairs) >= 2
    for a, b in pairs:
        assert 1.5 <= np.log(b) / np.log(a) <= 2.5
    # Iteration count is a range, not exact (5 measured from a cold start).
    assert 4 <= out.iterations <= 9


def test_criterion_a_stops_a_linear_system_after_one_step():
    # A linear system is solved by one Newton step to a few ulp of its scale:
    # criterion (a) holds at the start of the next iteration.
    A = sp.diags_array(
        [[3.0] * 6, [-1.0] * 5, [-1.0] * 5], offsets=[0, 1, -1], format="csc"
    )
    b = np.arange(1.0, 7.0)

    def residual(x):
        return A @ x - b, abs(A) @ np.abs(x) + np.abs(b)

    class Handle:
        def __init__(self, _x):
            self.inner = factorize(A, general=True)

        def solve(self, rhs, transpose=False):
            return self.inner.solve(rhs, transpose=transpose)

    out = newton(residual, Handle, np.zeros(6), admissible=lambda _x: True)
    assert out.converged
    assert out.criterion == "floor"
    assert out.iterations == 1


def test_criterion_b_stops_when_the_floor_is_out_of_reach():
    # Same linear system, but the reported row scale is 1e-30 of the true one,
    # as for a row whose terms cancel beyond resolution: (a) can never hold
    # (|R_i| >= 1e-17 would need <= 64 EPS * 1e-30), so only a full step below
    # sqrt(EPS) |x|_inf can stop the iteration. Step 1 lands at the exact
    # solution up to ~EPS|x| rounding, so the step 2 update is ~1e-16|x|, far
    # below sqrt(EPS) = 1.5e-8.
    A = sp.diags_array(
        [[3.0] * 6, [-1.0] * 5, [-1.0] * 5], offsets=[0, 1, -1], format="csc"
    )
    b = np.arange(1.0, 7.0)

    def residual(x):
        return A @ x - b, 1e-30 * (abs(A) @ np.abs(x) + np.abs(b))

    class Handle:
        def __init__(self, _x):
            self.inner = factorize(A, general=True)

        def solve(self, rhs, transpose=False):
            return self.inner.solve(rhs, transpose=transpose)

    out = newton(residual, Handle, np.zeros(6), admissible=lambda _x: True)
    assert out.converged
    assert out.criterion == "step"
    assert out.iterations == 2
    x_ref = np.linalg.solve(A.toarray(), b)
    # The solve's backward error is ~ kappa EPS |x|; kappa(A) < 5 here.
    assert np.max(np.abs(out.x - x_ref)) <= 64 * EPS * np.max(np.abs(x_ref))


def _cancelling_system():
    """The tridiagonal system whose reported row scale is 1e-30 of the true one."""
    A = sp.diags_array(
        [[3.0] * 6, [-1.0] * 5, [-1.0] * 5], offsets=[0, 1, -1], format="csc"
    )
    b = np.arange(1.0, 7.0)

    def residual(x):
        return A @ x - b, 1e-30 * (abs(A) @ np.abs(x) + np.abs(b))

    class Handle:
        def __init__(self, _x):
            self.inner = factorize(A, general=True)

        def solve(self, rhs, transpose=False):
            return self.inner.solve(rhs, transpose=transpose)

    return A, b, residual, Handle


def test_a_rejected_criterion_b_stop_keeps_iterating():
    A, b, residual, Handle = _cancelling_system()
    x_ref = np.linalg.solve(A.toarray(), b)
    # a start 1e-12 |x| off the solution: the first full step is below
    # sqrt(EPS) |x|_inf = 1.5e-8 |x|_inf, so (b) fires at once without accept
    x0 = x_ref * (1.0 + 1e-12)
    plain = newton(residual, Handle, x0, admissible=lambda _x: True)
    assert plain.criterion == "step"
    assert plain.iterations == 1
    asked = []

    def accept(x):
        asked.append(x.copy())
        return len(asked) > 1  # refuse the first stepped state only

    out = newton(residual, Handle, x0, admissible=lambda _x: True, accept=accept)
    assert out.converged
    assert out.criterion == "step"
    # step 1 refused by accept and taken as an ordinary step, step 2 accepted
    assert out.iterations == 2
    assert len(asked) == 2
    # the solve's backward error is ~ kappa EPS |x|; kappa(A) < 5 here
    assert np.max(np.abs(out.x - x_ref)) <= 64 * EPS * np.max(np.abs(x_ref))


def test_a_refused_criterion_b_stop_ends_at_the_iteration_cap():
    _, _, residual, Handle = _cancelling_system()
    x0 = np.linalg.solve(_cancelling_system()[0].toarray(), np.arange(1.0, 7.0))
    out = newton(
        residual,
        Handle,
        x0 * (1.0 + 1e-12),
        admissible=lambda _x: True,
        accept=lambda _x: False,
        max_iterations=4,
    )
    assert not out.converged
    assert out.criterion is None
    assert out.iterations <= 4


class Scalar:
    """Jacobian handle of a scalar system ``R(x)`` with derivative ``dR``."""

    def __init__(self, dR):
        self.dR = dR

    def __call__(self, x):
        inner = factorize(sp.csc_array(np.array([[self.dR(x[0])]])), general=True)

        class H:
            def solve(self, rhs, transpose=False):
                return inner.solve(rhs, transpose=transpose)

        return H()


def test_backtracking_rescues_an_inadmissible_full_step():
    # R = ln x from x = 4: the full step 4 - 4 ln 4 = -1.55 is negative, so
    # inadmissible. The row scale is |J x| = 1.
    calls = []

    def residual(x):
        calls.append(x[0])
        return np.log(x), np.ones(1)

    out = newton(
        residual,
        Scalar(lambda x: 1.0 / x),
        np.array([4.0]),
        admissible=lambda x: bool(x[0] > 0),
    )
    assert out.converged
    assert min(calls) > 0  # the residual is never evaluated outside the domain
    assert out.smallest_damping < 1.0
    assert abs(out.x[0] - 1.0) < 1e-12


def test_backtracking_rescues_an_overshooting_step():
    # R = arctan x from x = 2: Newton's full step lands at -3.5 where
    # |R| = 1.29 > 1.107, above the Armijo bound, so it is cut; the half step
    # -0.77 is accepted. (Plain Newton on arctan diverges beyond |x| = 1.39.)
    out = newton(
        lambda x: (np.arctan(x), np.ones(1)),
        Scalar(lambda x: 1.0 / (1.0 + x * x)),
        np.array([2.0]),
        admissible=lambda _x: True,
    )
    assert out.converged
    assert out.smallest_damping < 1.0
    assert abs(out.x[0]) < 1e-9
    # Pure Newton would diverge: check the damping, not a count.
    assert np.all(np.diff(out.history) < 0)


def test_failures_return_unconverged_without_raising():
    arctan = (
        lambda x: (np.arctan(x), np.ones(1)),
        Scalar(lambda x: 1.0 / (1.0 + x * x)),
    )
    # Iteration cap: arctan from 2 needs more than 1 step.
    out = newton(
        arctan[0],
        arctan[1],
        np.array([2.0]),
        admissible=lambda _x: True,
        max_iterations=1,
    )
    assert not out.converged
    assert out.criterion is None
    assert out.iterations == 1
    # No admissible trial: every step is refused down to 2**-10.
    start = np.array([4.0])
    out = newton(
        lambda x: (np.log(x), np.ones(1)),
        Scalar(lambda x: 1.0 / x),
        start,
        admissible=lambda x: bool(x[0] == 4.0),
    )
    assert not out.converged
    assert out.iterations == 0
    assert np.array_equal(out.x, start)
    # An inadmissible start.
    out = newton(arctan[0], arctan[1], np.array([2.0]), admissible=lambda _x: False)
    assert not out.converged
    assert out.iterations == 0


def cubic_ramp(max_iterations=50):
    r"""``x^3 + x = s b``, ``b = 1e6``: its full-load step from 0 is far too long."""
    b = 1e6

    def solve_at(s, x):
        return newton(
            lambda y, s=s: (y**3 + y - s * b, np.abs(y) ** 3 + np.abs(y) + abs(s * b)),
            Scalar(lambda y: 3 * y * y + 1.0),
            x,
            admissible=lambda _y: True,
            max_iterations=max_iterations,
        )

    return solve_at


def test_continuation_reaches_full_load_where_plain_newton_fails():
    solve_at = cubic_ramp()
    assert not solve_at(1.0, np.zeros(1)).converged
    out = continuation(solve_at, np.zeros(1))
    assert out.converged
    assert out.reached == 1.0
    root = out.x[0]
    assert abs(root**3 + root - 1e6) <= 64 * EPS * (root**3 + root + 1e6)
    assert out.steps >= 2
    assert out.smallest_step < 0.5
    assert out.iterations > out.outcome.iterations


def test_continuation_without_ramp_when_full_load_converges():
    residual, Handle, n = diffusion()
    out = continuation(lambda _s, x: run(residual, Handle, x), np.zeros(n))
    assert out.converged
    assert out.steps == 0
    assert out.smallest_step is None


def test_continuation_fails_cleanly_beyond_a_fold():
    # x = s (1.3 + x^2) has a root only for s <= s* = 1 / (2 sqrt(1.3))
    # (discriminant 1 - 5.2 s^2): no load beyond the fold can be solved, so the
    # ramp halves its step below 2**-10 and returns the last converged state.
    # The last solved load is within a few smallest steps of s*: the steps are
    # powers of two, the last one that fits below s* is under 2**-10 away from
    # it up to the step that fails, so 2 * 2**-10 bounds the gap.
    def solve_at(s, x):
        return newton(
            lambda y: (y - s * (1.3 + y * y), np.abs(y) + s * (1.3 + y * y)),
            Scalar(lambda y: 1.0 - 2.0 * s * y),
            x,
            admissible=lambda _y: True,
            max_iterations=20,
        )

    fold = 1.0 / (2.0 * np.sqrt(1.3))
    out = continuation(solve_at, np.zeros(1), smallest=2**-10)
    assert not out.converged
    assert not out.outcome.converged
    assert fold - 2 * 2**-10 <= out.reached <= fold
    assert out.smallest_step == 2**-10  # the smallest step tried, which failed
    y = out.x[0]
    row = abs(y - out.reached * (1.3 + y * y))
    assert row <= FLOOR_ULPS * EPS * (abs(y) + out.reached * (1.3 + y * y))


def test_log_records(caplog):
    residual, Handle, n = diffusion()
    with caplog.at_level(logging.DEBUG, logger="gfem.solver"):
        out = continuation(
            lambda _s, x: run(residual, Handle, x, problem="toy"),
            np.zeros(n),
            problem="toy",
        )
    steps = [
        r
        for r in caplog.records
        if r.name == "gfem.solver" and r.levelno == logging.DEBUG
    ]
    infos = [
        r
        for r in caplog.records
        if r.name == "gfem.solver" and r.levelno == logging.INFO
    ]
    assert len(steps) == out.iterations
    assert [r.iteration for r in steps] == list(range(1, out.iterations + 1))
    assert all(r.problem == "toy" and 0 < r.damping <= 1 for r in steps)
    assert len(infos) == 1
    assert infos[0].iterations == out.iterations
    assert infos[0].continuation_steps == 0
    assert infos[0].converged is True


def test_driver_imports_no_finite_element_library():
    tree = ast.parse(Path(newton_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    # numpy, the standard library, and gfem's own logging seam only.
    assert not imported & {"ngsolve", "netgen", "jax", "scipy"}
