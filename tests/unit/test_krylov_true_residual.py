"""A GMRES solve is held to its true residual, and corrected or refused above it.

GMRES stops on the preconditioned residual $P (b - A x)$. A preconditioner that is
nearly singular along one vector $u$ hides the part of the residual along $u$ from
that stop: the solve ends at its tolerance with a wrong solution. The handle tests
below build such a preconditioner on purpose, $P (I - (1 - \\delta) u u^\\mathsf{T})$,
and the model tests run `pmg_gmres` by name where its order-1 level is nearly singular.
"""

import dataclasses
import logging
import math

import line_cavity_cases as cavity
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem import LinearSolverConvergenceError
from gfem._engine import quadrature
from gfem._engine.mesh import to_ngsolve
from gfem._linalg import Operator, bddc, krylov_handle, prepare
from gfem._linalg.krylov_handle import KrylovHandle
from gfem._linalg.krylov_update import LowRank

#: GMRES' relative tolerance, the handle's default
TOLERANCE = 1e-6
#: what a solve may leave of the true residual, relative to the load
BOUND = krylov_handle.TRUE_RESIDUAL * TOLERANCE
#: how much of $u$ the wrong preconditioner lets through: the stop sees the part of
#: the residual along $u$ scaled by this, so a stop at 1e-6 leaves it of the order of
#: the load
LEAK = 1e-6


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (2, 2, 2)))
    return to_ngsolve(gfem.Mesh.from_gmsh(path))


def _operator(built, shift=1 - 2j, order=4):
    space = ngs.H1(built.mesh, order=order, dirichlet="bottom|top", complex=True)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += (ngs.grad(u) * ngs.grad(v) + shift * u * v) * quadrature.dx(order)
    return Operator(form, space.FreeDofs()), space


class _Blind(ngs.BaseMatrix):
    """The preconditioner times $I - (1 - \\delta) u u^\\mathsf{T}$ on the right."""

    def __init__(self, inner, direction, leak) -> None:
        super().__init__()
        self.inner, self.direction, self.leak = inner, direction, leak

    def IsComplex(self):  # noqa: N802
        return True

    def Height(self):  # noqa: N802
        return self.inner.height

    def Width(self):  # noqa: N802
        return self.inner.width

    def CreateColVector(self):  # noqa: N802
        return self.inner.CreateColVector()

    def CreateRowVector(self):  # noqa: N802
        return self.inner.CreateRowVector()

    def _blind(self, v):
        return v - (1 - self.leak) * self.direction * (self.direction @ v)

    def Mult(self, x, y):  # noqa: N802
        z = self.inner.CreateColVector()
        z.FV().NumPy()[:] = self._blind(x.FV().NumPy())
        y.data = self.inner * z


class _Setup:
    """A setup whose matrix is `_Blind`; the rest is the setup's."""

    def __init__(self, inner, matrix) -> None:
        self._inner, self.mat = inner, matrix

    def __getattr__(self, name):
        return getattr(self._inner, name)


class Rig:
    """A `bddc_gmres` handle on a complex symmetric operator, and what it was asked.

    ``leak`` is the `_Blind` preconditioner's, ``None`` for the sound one. The spies
    count the products with the matrix (``rounds``: one after the solve and one after
    each correction) and keep the iterations of the solve before any correction
    (``first``).
    """

    def __init__(self, built, monkeypatch, leak, *, near_null=False):
        self.operator, self.space = _operator(built)
        if near_null:
            self.operator = dataclasses.replace(self.operator, near_null=True)
        self.free = np.array(list(self.space.FreeDofs()))
        direction = np.random.default_rng(3).standard_normal(self.space.ndof)
        direction *= self.free
        self.direction = direction / np.linalg.norm(direction)
        self.rounds: list[int] = []
        self.first: list[tuple[int, ...]] = []
        set_up = bddc.BddcHandle._set_up

        def blind(handle, form):
            setup = set_up(handle, form)
            return _Setup(setup, _Blind(setup.mat, self.direction, leak))

        if leak is not None:
            monkeypatch.setattr(bddc.BddcHandle, "_set_up", blind)
        self.handle = prepare(
            self.operator, symmetry="complex_symmetric", kind="bddc_gmres"
        )
        residuals, iterated = KrylovHandle._residuals, KrylovHandle._iterated

        def counting(handle, B, X):
            self.rounds.append(1)
            return residuals(handle, B, X)

        def first(handle, *args, **kwargs):
            X, counts = iterated(handle, *args, **kwargs)
            self.first.append(counts)
            return X, counts

        monkeypatch.setattr(KrylovHandle, "_residuals", counting)
        monkeypatch.setattr(KrylovHandle, "_iterated", first)

    def loads(self, columns, seed=1):
        shape = (self.handle.ndof, columns) if columns else (self.handle.ndof,)
        return np.random.default_rng(seed).standard_normal(shape) + 0j

    def clear(self):
        for spied in (self.rounds, self.first):
            spied.clear()

    def dense(self, update=None):
        """The matrix on the free DOFs, the update ($U C V^\\mathsf{T}$) added."""
        matrix = self.handle.apply(np.eye(self.handle.ndof))
        if update is not None:
            matrix = matrix + update
        return matrix[np.ix_(self.free, self.free)]

    def residual(self, B, X, matrix=None):
        """The relative residual of each column of ``X`` against the dense matrix."""
        matrix = self.dense() if matrix is None else matrix
        B, X = B.reshape(len(B), -1)[self.free], X.reshape(len(X), -1)[self.free]
        return np.linalg.norm(B - matrix @ X, axis=0) / np.linalg.norm(B, axis=0)

    def relative_error(self, B, X):
        """$\\lVert x - x_* \\rVert / \\lVert x_* \\rVert$ of each column."""
        B, X = B.reshape(len(B), -1)[self.free], X.reshape(len(X), -1)[self.free]
        exact = np.linalg.solve(self.dense(), B)
        return np.linalg.norm(X - exact, axis=0) / np.linalg.norm(exact, axis=0)


def _records(caplog):
    return [
        r
        for r in caplog.records
        if r.name == "gfem.solver" and hasattr(r, "before") and hasattr(r, "after")
    ]


@pytest.fixture
def info(caplog):
    caplog.set_level(logging.INFO, logger="gfem.solver")
    return caplog


def _unchecked(monkeypatch):
    """The check off: an infinite bound. The loads of these tests are not zero."""
    monkeypatch.setattr(krylov_handle, "TRUE_RESIDUAL", math.inf)


def test_a_sound_solve_costs_one_product_and_says_nothing(built, monkeypatch, info):
    rig = Rig(built, monkeypatch, None)
    B = rig.loads(3)
    X, counts = rig.handle.solve_counted(B)
    # one product with the matrix for the whole solve, no correction, nothing logged
    assert len(rig.rounds) == 1
    assert counts == rig.first[0]
    assert not _records(info)
    assert rig.residual(B, X).max() <= BOUND


@pytest.mark.parametrize("columns", [0, 3], ids=["one-column", "columns"])
def test_a_wrong_preconditioner_is_corrected_in_one_round(
    built, monkeypatch, info, columns
):
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(columns)
    with monkeypatch.context() as m:
        # the check off: GMRES meets its tolerance on a wrong solution. The part of
        # the residual along u reaches its stop scaled by LEAK, so it is left of the
        # order of the load; 100 bounds is the margin
        _unchecked(m)
        wrong, _ = rig.handle.solve_counted(B)
    assert rig.residual(B, wrong).min() > 100 * BOUND
    rig.clear()
    info.clear()
    # the check back on, the same handle
    X, counts = rig.handle.solve_counted(B)
    # one product after the solve and one after the correction
    assert len(rig.rounds) == 2
    assert rig.residual(B, X).max() <= BOUND
    # the answer is right: $\lVert x - x_* \rVert \le \lVert A^{-1} \rVert \lVert r
    # \rVert$ and $\lVert b \rVert \le \lVert A \rVert \lVert x_* \rVert$, so the
    # relative error is at most cond(A) times the relative residual
    assert rig.relative_error(B, X).max() <= np.linalg.cond(rig.dense()) * BOUND
    # the counts include the correction's iterations, which the record sums
    (record,) = _records(info)
    assert record.columns == (columns or 1)
    assert record.before > 100 * BOUND
    assert record.after <= BOUND
    assert record.solver == "BDDC"
    assert record.iterations > 0
    assert sum(counts) - sum(rig.first[0]) == record.iterations
    # the tolerance is the handle's again, in the handle and in its solver
    assert rig.handle.tolerance == TOLERANCE
    assert rig.handle._solver.tol == TOLERANCE


def test_a_correction_is_logged_at_info_level_only(built, monkeypatch, caplog):
    # nothing is said at the default level, a correction is no warning
    rig = Rig(built, monkeypatch, LEAK)
    rig.handle.solve(rig.loads(2))
    assert len(rig.rounds) == 2
    assert not [r for r in caplog.records if r.name == "gfem.solver"]


def test_a_check_that_is_off_leaves_the_wrong_solution(built, monkeypatch, info):
    # the tests above fail without the check: with an infinite bound the same solve
    # returns the wrong solution, with no correction and no record
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(2)
    _unchecked(monkeypatch)
    X, counts = rig.handle.solve_counted(B)
    assert counts == rig.first[0]
    assert not _records(info)
    assert rig.residual(B, X).min() > 100 * BOUND


def test_a_preconditioner_blind_to_a_direction_raises(built, monkeypatch, info):
    # with no leak the residual along u is invisible to every solve: a correction
    # solves $A d = r$ to $P Q r = 0$ and leaves the residual as it is
    rig = Rig(built, monkeypatch, 0.0)
    B = rig.loads(2)
    # GMRES itself may also give up on so singular a system, on some platforms: the
    # error is the same class, and the message of the check is asserted below
    with pytest.raises(LinearSolverConvergenceError):
        rig.handle.solve(B)
    assert not _records(info)
    # the handle is as it was
    assert rig.handle.tolerance == TOLERANCE
    assert rig.handle._solver.tol == TOLERANCE
    # a solve at its own tolerance restores it as well
    with pytest.raises(LinearSolverConvergenceError):
        rig.handle.solve(B, tolerance=1e-9)
    assert rig.handle.tolerance == TOLERANCE
    assert rig.handle._solver.tol == TOLERANCE


def test_the_bound_follows_the_tolerance_of_the_solve(built, monkeypatch, info):
    # a solve asked for 1e-9 is corrected to 100 times that, not to the default
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(2)
    X = rig.handle.solve(B, tolerance=1e-9)
    assert rig.residual(B, X).max() <= 100 * 1e-9
    (record,) = _records(info)
    assert record.after <= 100 * 1e-9
    assert rig.handle.tolerance == TOLERANCE


def test_a_zero_column_is_left_alone(built, monkeypatch, info):
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(3)
    B[:, 1] = 0
    X = rig.handle.solve(B)
    # the zero load has its zero solution, the other loads their solutions
    assert not X[:, 1].any()
    good = [0, 2]
    assert rig.residual(B[:, good], X[:, good]).max() <= BOUND
    (record,) = _records(info)
    assert record.columns == 2


def test_a_load_that_is_not_finite_fails_as_it_did(built, monkeypatch, info):
    # GMRES refuses it before the check looks at the solution
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(2)
    B[np.flatnonzero(rig.free)[3], 1] = np.nan
    with pytest.raises(LinearSolverConvergenceError, match="did not converge"):
        rig.handle.solve(B)
    assert not rig.rounds
    assert not _records(info)


def test_a_near_null_operator_is_not_checked(built, monkeypatch, info):
    # a solve where the matrix is expected to be nearly singular has a large
    # residual when it is sound
    rig = Rig(built, monkeypatch, LEAK, near_null=True)
    B = rig.loads(2)
    X, counts = rig.handle.solve_counted(B)
    assert not rig.rounds
    assert counts == rig.first[0]
    assert rig.residual(B, X).min() > 100 * BOUND
    assert not _records(info)


def test_a_conjugate_gradient_solve_is_not_checked(built, monkeypatch, info):
    # CG's preconditioner is positive definite: its stop is a norm of the error
    rig = Rig(built, monkeypatch, None)
    space = ngs.H1(built.mesh, order=2, dirichlet="bottom|top")
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += (ngs.grad(u) * ngs.grad(v) + u * v) * quadrature.dx(2)
    cg = prepare(
        Operator(form, space.FreeDofs()), symmetry="hermitian", kind="bddc_gmres"
    )
    cg.solve(np.random.default_rng(5).standard_normal(space.ndof))
    assert not rig.rounds
    assert not _records(info)


def test_a_reused_preconditioner_is_corrected(built, monkeypatch, info):
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(3)
    rig.handle.solve(B)
    builds = []
    set_up = bddc.BddcHandle._set_up
    monkeypatch.setattr(
        bddc.BddcHandle,
        "_set_up",
        lambda handle, form: builds.append(1) or set_up(handle, form),
    )
    operator, _ = _operator(built, shift=1.05 - 2j)
    rig.handle.refactorize(operator, frequency=1.0, sweep=True)
    rig.clear()
    info.clear()
    X = rig.handle.solve(B, x0=np.zeros_like(B))
    # the preconditioner of the first matrix solved the second
    assert rig.handle.last_action.startswith("reused")
    assert not builds
    (record,) = _records(info)
    assert record.columns == 3
    assert rig.residual(B, X).max() <= BOUND


def test_a_transposed_solve_is_corrected(built, monkeypatch, info):
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(2)
    X = rig.handle.solve(B, transpose=True)
    # the operator is complex symmetric: its transpose is itself
    assert rig.residual(B, X).max() <= BOUND
    (record,) = _records(info)
    assert record.columns == 2


def test_a_low_rank_update_is_part_of_the_matrix_that_is_held_to_its_residual(
    built, monkeypatch, info
):
    rig = Rig(built, monkeypatch, LEAK)
    rng = np.random.default_rng(46)
    n, p = rig.handle.ndof, 2
    U = (rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))) * rig.free[
        :, None
    ]
    C = rng.standard_normal((p, p)) + 1j * rng.standard_normal((p, p))
    C = C + C.T
    # an update of the size of A, so that it is felt
    C *= np.linalg.norm(rig.dense(), 2) / np.linalg.norm(U @ C @ U.T, 2)
    matrix = rig.dense(U @ C @ U.T)
    B = rig.loads(2)
    with monkeypatch.context() as m:
        _unchecked(m)
        with rig.handle.updated(LowRank(U, C, U, layout=rig.handle.layout)):
            wrong = rig.handle.solve(B)
    assert rig.residual(B, wrong, matrix).min() > 100 * BOUND
    rig.clear()
    info.clear()
    with rig.handle.updated(LowRank(U, C, U, layout=rig.handle.layout)):
        X = rig.handle.solve(B)
    # judged with A + U C Uᵀ, not with A: the residual against A alone is large
    assert rig.residual(B, X, matrix).max() <= BOUND
    assert rig.residual(B, X).min() > 100 * BOUND
    (record,) = _records(info)
    assert record.columns == 2


class _Exact:
    """A solve off by ``error`` and corrections of ``share``, for the iterations.

    ``error`` is a multiple of the right singular vector of $A$ with its largest
    singular value $\\sigma_1$, the state of a solve right but for a part that the
    residual weighs by $\\sigma_1$: a unit state $x_*$ along the smallest singular
    vector has $\\lVert b \\rVert = \\sigma_n$, so the relative residual of the error
    is $\\epsilon \\sigma_1 / \\sigma_n$ for a relative error $\\epsilon$. A correction
    moves the state by ``share`` of the way to the exact one (the stand-in for
    GMRES that solves $A d = r$ less well than its tolerance).
    """

    def __init__(self, rig, monkeypatch, *, error, share) -> None:
        matrix = rig.dense()
        _left, sigma, right = np.linalg.svd(matrix)
        self.condition = sigma[0] / sigma[-1]
        self.right = right
        exact = right[-1].conj()
        self.load = matrix @ exact
        self.full = np.zeros(rig.handle.ndof, complex)
        self.full[rig.free] = exact + error * right[0].conj()
        self.calls: list[int] = []
        free = rig.free

        def iterated(_handle, _B, _tolerance, _x0):
            return self.full.copy(), (7,)

        def warm(_handle, B, _x0, **_):
            self.calls.append(1)
            out = np.zeros(B.shape, complex)
            out[free] = share * np.linalg.solve(matrix, B[free])
            return out, (7,) * B.shape[1]

        monkeypatch.setattr(KrylovHandle, "_iterated", iterated)
        monkeypatch.setattr(KrylovHandle, "_warm", warm)
        self.b = np.zeros(rig.handle.ndof, complex)
        self.b[free] = self.load


def test_corrections_go_on_while_the_residual_is_above_the_bound(
    built, monkeypatch, info
):
    # a state right but for a part of relative size $\epsilon = \text{bound}/2$ that the
    # residual weighs by the condition number. The first correction moves it by less
    # than the bound and leaves a residual above it: a small move alone says nothing of
    # a part of the error that the preconditioner does not see
    rig = Rig(built, monkeypatch, None)
    stand_in = _Exact(rig, monkeypatch, error=BOUND / 2, share=0.99)
    # each correction leaves a hundredth: the first count that brings
    # $\epsilon\,\kappa\,100^{-k}$ under the bound, at least two for $\kappa > 200$
    assert stand_in.condition > 200
    rounds = math.ceil(math.log(stand_in.condition / 2, 100))
    assert 2 <= rounds <= krylov_handle.CORRECTIONS
    X = rig.handle.solve(stand_in.b)
    assert len(stand_in.calls) == rounds
    assert rig.residual(stand_in.b, X)[0] <= BOUND
    (record,) = _records(info)
    assert record.iterations == 7 * rounds


def test_a_correction_that_caps_is_the_checks_error(built, monkeypatch):
    rig = Rig(built, monkeypatch, None)
    stand_in = _Exact(rig, monkeypatch, error=1e-2, share=1.0)

    def caps(*_args, **_kwargs):
        raise LinearSolverConvergenceError("did not converge. Use a looser tolerance.")

    monkeypatch.setattr(KrylovHandle, "_warm", caps)
    with pytest.raises(LinearSolverConvergenceError, match="does not solve") as error:
        rig.handle.solve(stand_in.b)
    assert "looser" not in str(error.value)


def test_a_correction_counts_in_the_step(built, monkeypatch):
    rig = Rig(built, monkeypatch, LEAK)
    B = rig.loads(2)
    _, counts = rig.handle.solve_counted(B, x0=np.zeros_like(B))
    assert len(rig.rounds) == 2
    # the corrections' iterations are the step's too, at the columns of one solve
    assert rig.handle._step_iterations == sum(counts)
    assert rig.handle._step_columns == 2


@pytest.mark.parametrize(
    ("share", "calls"),
    [(0.3, 1), (0.6, krylov_handle.CORRECTIONS)],
    ids=["does-not-halve", "last-round"],
)
def test_a_residual_that_no_correction_brings_down_raises(
    built, monkeypatch, info, share, calls
):
    # share 0.3 leaves 70 % of the residual: not halved, raise at once. Share 0.6
    # leaves 40 %: halved each round, 0.4**5 = 1e-2 of a residual of 1e-2 times the
    # condition number (over 20): far above the bound after the last round
    rig = Rig(built, monkeypatch, None)
    stand_in = _Exact(rig, monkeypatch, error=1e-2, share=share)
    assert stand_in.condition > 20
    with pytest.raises(LinearSolverConvergenceError, match="does not solve") as error:
        rig.handle.solve(stand_in.b)
    # a looser tolerance would only hide the wrong solution
    assert "looser" not in str(error.value)
    assert "BDDC + GMRES" in str(error.value)
    assert len(stand_in.calls) == calls
    assert not _records(info)
    assert rig.handle.tolerance == TOLERANCE
    assert rig.handle._solver.tol == TOLERANCE


# The models: GMRES asked for by name where its order-1 level is nearly singular.

#: S off the direct solve by at most this. The error of an accepted $x_j$ is
#: $A^{-1} r_j$, so that of $S_{ij} \propto b_i^\mathsf{T} x_j$ is $x_i^\mathsf{T} r_j$
#: ($A$ is symmetric), at most $\lVert x_i \rVert \lVert b_j \rVert$ times BOUND. That
#: product exceeds the readings $b_i^\mathsf{T} x_j$ of order one by the ratio in which
#: the field lies off the ports, for which a factor of 10 is allowed. Unchecked,
#: S is off by 1.0 to 1.6 here.
S_GATE = 10 * BOUND


@pytest.fixture(scope="module")
def resonator(tmp_path_factory):
    model = cavity.model(tmp_path_factory.mktemp("cavity"))
    return model, cavity.resonance(model)


@pytest.mark.parametrize("detuning", [-0.5, 0.0, 1e-3, 1e-2, 5e-2])
def test_pmg_gmres_next_to_the_resonance_of_its_order_1_level_is_right_or_refuses(
    resonator, detuning
):
    # On this mesh the order-1 level of the preconditioner has a resonance of its own
    # at the frequency where the model has one at order 1. The solve is right, or it
    # raises: it never returns a wrong S in silence. How wrong the uncorrected solve is
    # depends on the inverse behind the direct level, so no cell is asserted to be
    # corrected. Half way down to zero frequency nothing resonates: that solve may not
    # be refused.
    model, f1 = resonator
    frequency = f1 * (1 + detuning)
    # pmg_gmres first: a solve at a frequency a direct solve has just done starts from
    # that solution, and the iterations then have nothing to get wrong
    refused = None
    try:
        S = cavity.scattering(model, frequency, "pmg_gmres")
    except LinearSolverConvergenceError as error:
        refused = str(error)
    if refused is not None:
        assert detuning >= 0
        assert "p-multigrid" in refused
        return
    reference = cavity.scattering(model, frequency, "direct")
    assert np.abs(S - reference).max() <= S_GATE


@pytest.mark.parametrize("frequency", [1e5, 1e7])
@pytest.mark.parametrize("solver", ["pmg_gmres", "bddc_gmres"])
def test_a_solve_at_low_frequency_is_right_and_not_refused(tmp_path, frequency, solver):
    # The curl-free part of the field weighs little in the preconditioned residual at
    # low frequency, so a solve with the right S has a large true residual (up to 1.5e-2
    # with bddc_gmres at 1e5 Hz). One correction brings it down: no such solve may be
    # refused. The gauge is on by default, which is why a frequency under the mesh's
    # low-frequency floor (48 MHz) is checked at all
    path = tmp_path / "line.msh"
    sm.write_msh22(path, sm.strip_line(10.0, 7.0, 5.0, (4, 3, 2)))
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    # the iterative solve first, as above
    S = cavity.scattering(model, frequency, solver)
    reference = cavity.scattering(model, frequency, "direct")
    assert np.abs(S - reference).max() <= S_GATE


@pytest.mark.parametrize("solver", ["pmg_gmres", "bddc_gmres"])
def test_a_solve_at_the_floor_of_round_off_is_accepted(tmp_path, solver):
    # a lossless cavity driven at $1 + 10^{-9}$ times its resonance: the field is so
    # large for its load that $b - A x$ is round-off at about 1e-7 of the load, above
    # the 1e-8 that a tolerance of 1e-10 asks for. No correction can halve that
    path = tmp_path / "cavity.msh"
    sm.write_msh22(path, sm.plate(10.0, 8.0, (("air", 6.0),), (3, 3, 3)))
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"air": gfem.Material()},
        boundaries=[gfem.PEC(s) for s in ("bottom", "top", "side")],
    )

    def options(kind):
        return gfem.SolverOptions(linear_solver=kind, order=2, tolerance=1e-10)

    modes = gfem.solve(
        model, gfem.Eigenmode(2.3e10, n_modes=3), options=options("direct")
    )
    frequency = float(np.asarray(modes.frequency).real.min()) * (1 + 1e-9)
    dipole = gfem.ElectricDipole(
        "d", position=(3.1e-3, 2.3e-3, 2.7e-3), moment=(1e-20, 2e-20, 3e-20)
    )

    def field(kind):
        analysis = gfem.Driven(frequency, excite=(), sources=dipole, keep_fields=True)
        result = gfem.solve(model, analysis, options=options(kind))
        return np.asarray(result.e_field(frequency, "d").coefficients)

    found, reference = field(solver), field("direct")
    # what the rule promises: round-off moves the state by no more than that
    change = np.linalg.norm(found - reference) / np.linalg.norm(reference)
    assert change <= krylov_handle.ROUNDOFF_CHANGE
