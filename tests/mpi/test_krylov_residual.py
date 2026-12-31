"""`pmg_gmres` across ranks is right, or refuses, beside its order-1 level's resonance.

On a coarse mesh the order-1 level of `pmg_gmres`, a direct solve, has a resonance of
its own at the frequency where the model has one at order 1, and GMRES, which stops on
the preconditioned residual, then ended on a wrong solution in silence. The solve now
corrects it or refuses. Which of the two depends on the inverse behind the direct level
and on the partition, so the test asserts the property: S within a gate of the
one-process direct solve, or `LinearSolverConvergenceError`; and the same outcome, bit
for bit, on every rank (`on_ranks` compares what each rank returns).
"""

import line_cavity_cases as cavity
import numpy as np
import pytest
from ranks import on_ranks

from gfem import LinearSolverConvergenceError

#: S off the one-process direct solve by at most this: ten times the true residual a
#: solve may keep, 100 tolerances = 1e-4 at the default 1e-6. The error of
#: $S_{ij} \propto b_i^\mathsf{T} x_j$ is $x_i^\mathsf{T} r_j$, at most
#: $\lVert x_i \rVert \lVert b_j \rVert$ times that residual, and the factor of 10 is
#: for that product over readings of order one. Unchecked, S is off by 1.5 to 1.7 on 2
#: and 4 ranks.
S_GATE = 1e-3


def _solve(directory, frequency):
    """``("S", S)`` of `pmg_gmres` on every rank, or ``("refused", message)``."""
    model = cavity.model(directory)
    try:
        return "S", cavity.scattering(model, frequency, "pmg_gmres")
    except LinearSolverConvergenceError as error:
        return "refused", str(error)


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("detuning", [-0.5, 0.0, 1e-2])
def test_pmg_gmres_is_right_or_refuses_next_to_the_resonance_of_its_order_1_level(
    tmp_path, ranks, detuning
):
    model = cavity.model(tmp_path)
    frequency = cavity.resonance(model) * (1 + detuning)
    # on_ranks compares what the ranks return bit by bit: one outcome on every rank
    (outcome, value), *_ = on_ranks(_solve, tmp_path, frequency, ranks=ranks, limit=300)
    if outcome == "refused":
        # half way down to zero frequency nothing resonates: a sound solve
        assert detuning >= 0
        assert "does not solve the system" in value or "did not converge" in value
        return
    reference = cavity.scattering(model, frequency, "direct")
    assert np.abs(value - reference).max() <= S_GATE
