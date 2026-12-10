r"""``linear_solver="petsc"`` on mechanical eigenmodes and piezoelectric admittances.

The PETSc handle (exact MUMPS factorizations) replaces the sparse direct handle
inside the shift-invert, the left-vector inverse iteration, the bordered gradient
solves and the piezoelectric forward, backward and kept factors. Each result is
compared with ``linear_solver="direct"`` through gauge-invariant readings only
(an eigenvector's phase is arbitrary, and a coupled plate's is undefined): the
eigenfrequency, the group velocity, :math:`|u|^2` at a point, :math:`Y`,
:math:`C_0`, a real functional of the kept fields, and the gradients of these.

Gates. Two exact factorizations of one matrix differ by
:math:`\kappa_{eq}(\eta_1 + \eta_2)`, with :math:`\kappa_{eq}` the condition number of
the equilibrated free block and :math:`\eta` each code's backward error: about
:math:`u = 1.1 \cdot 10^{-16}` for the refined direct solve, and at most
:math:`10^2 u` for MUMPS without refinement. The worst operator here is the
piezoelectric one, :math:`\kappa_{eq} \approx 1.5 \cdot 10^4`, so
:math:`1.5 \cdot 10^{-10}` on the fields, :math:`Y`, :math:`C_0` and their
gradients; the mechanical vectors, at :math:`3.5 \cdot 10^3`, give
:math:`3.5 \cdot 10^{-11}` plus ARPACK's :math:`10^{-12}` residual over a relative
gap of at least :math:`10^{-2}`. The gate on all of them is `FIELD` = 1e-8, about
70 times that bound. The frequency is a two-sided Rayleigh quotient, second order
in the vector error, so ARPACK's tolerance bounds it: `OMEGA` = 1e-10.
Every difference is read relative to the largest entry of the direct result.
"""

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import mechanical_cases as mc
import numpy as np
import piezo_cases as pc
import pytest

import gfem

pytestmark = pytest.mark.petsc

FIELD = 1e-8
OMEGA = 1e-10
PETSC = gfem.SolverOptions(linear_solver="petsc")


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale or 1.0))


def _agree(petsc, direct, tolerances):
    for name, gate in tolerances.items():
        assert _rel(petsc[name], direct[name]) <= gate, name


# --- mechanical eigenmodes ------------------------------------------------------------


def _mechanical_readings(model, problem, options, edit, point):
    """Gauge-invariant readings and gradients of a mechanical solve."""
    result = gfem.solve(model, problem, options=options)

    def intensity(res):
        u = res.displacement(0)
        return sum(jnp.abs(u[k].at(point)) ** 2 for k in "xyz")

    def f_omega(p):
        return jnp.real(gfem.solve(edit(model, p), problem, options=options).omega[0])

    def f_field(p):
        return intensity(gfem.solve(edit(model, p), problem, options=options))

    return {
        "omega": np.asarray(result.omega),
        "group_velocity": np.asarray(result.group_velocity),
        "intensity": np.asarray(intensity(result)),
        "grad_omega": np.asarray(jax.grad(f_omega)(0.0)),
        "grad_intensity": np.asarray(jax.grad(f_field)(0.0)),
    }


GATES = {
    "omega": OMEGA,
    "group_velocity": FIELD,
    "intensity": FIELD,
    "grad_omega": FIELD,
    "grad_intensity": FIELD,
}


@pytest.fixture(scope="module")
def rectangle(tmp_path_factory):
    return mc.rectangle(tmp_path_factory.mktemp("rect") / "rect.msh", 1.7, 1.0, 0.3)


@pytest.mark.parametrize(
    ("q", "quality"),
    [(0.0, None), (3e5, None), (3e5, 50.0), (0.0, 50.0)],
    ids=["q0-lossless", "q-lossless", "q-lossy", "q0-lossy"],
)
def test_petsc_matches_direct_mechanics(rectangle, q, quality):
    model = mc.model(rectangle, quality=quality)
    c_base = np.asarray(gfem.isotropic_stiffness(mc.E, mc.NU))
    direction = mc.symmetric_direction(5)

    def edit(m, p):
        return mc.edited(m, ["film"], stiffness=c_base + 1e10 * p * direction)

    problem = gfem.MechanicalEigenmode(1.2e9, n_modes=2, wavenumber=q)
    point = np.array([0.6e-6, 0.4e-6])
    args = (model, problem)
    direct = _mechanical_readings(*args, gfem.SolverOptions(), edit, point)
    petsc = _mechanical_readings(*args, PETSC, edit, point)
    _agree(petsc, direct, GATES)


@pytest.mark.parametrize("q", [3e6])
def test_petsc_matches_direct_on_a_coupled_plate(tmp_path, q):
    # a piezoelectric plate at nonzero wavenumber: general operator, potential rows
    plate_mesh = mc.piezo_plate_mesh(
        tmp_path / "te.msh", pc.PLATE_WIDTH, pc.PLATE_THICKNESS, 0.5
    )
    plate = mc.piezo_plate_model(plate_mesh, "TE", quality=100.0)
    target = float(np.real(pc.plate_form("TE")["v"])) / (2 * pc.PLATE_THICKNESS * mc.UM)
    _, e, _ = pc.hexagonal("TE")
    d_e = np.random.default_rng(7).standard_normal((3, 6))
    d_e /= np.linalg.norm(d_e)

    def edit(m, p):
        return mc.edited(m, ["pz"], piezoelectric_tensor=e + 0.1 * p * d_e)

    problem = gfem.MechanicalEigenmode(
        target, wavenumber=q, clamped={"left": "x", "right": "x"}
    )
    point = np.array([0.74e-6, 0.31e-6])
    direct = _mechanical_readings(
        plate, problem, gfem.SolverOptions(order=3), edit, point
    )
    petsc = _mechanical_readings(
        plate, problem, gfem.SolverOptions(order=3, linear_solver="petsc"), edit, point
    )
    _agree(petsc, direct, GATES)


def test_petsc_matches_direct_on_a_3d_body():
    with tempfile.TemporaryDirectory() as folder:
        mesh = mc.box(Path(folder) / "box.msh", (1.0, 0.8, 0.6), 5)
    model = gfem.Model(mesh, materials={"body": mc.material()})
    problem = gfem.MechanicalEigenmode(3.2e9, n_modes=2, clamped=mc.ROLLERS)

    def omega(options, p):
        scaled = mc.edited(
            model, ["body"], mass_density=mc.material().mass_density * (1 + p)
        )
        return jnp.real(gfem.solve(scaled, problem, options=options).omega[0])

    direct = gfem.solve(model, problem)
    petsc = gfem.solve(model, problem, options=PETSC)
    assert _rel(petsc.omega, direct.omega) <= OMEGA
    g_direct = jax.grad(lambda p: omega(gfem.SolverOptions(), p))(0.0)
    g_petsc = jax.grad(lambda p: omega(PETSC, p))(0.0)
    assert _rel(g_petsc, g_direct) <= FIELD


def test_a_petsc_lu_option_is_read_where_the_operator_is_general(rectangle):
    # MUMPS options pass through; cholesky is refused where A^T != A (q != 0)
    model = mc.model(rectangle, quality=50.0)
    problem = gfem.MechanicalEigenmode(1.2e9, wavenumber=3e5)
    cholesky = gfem.SolverOptions(
        linear_solver="petsc", petsc_options={"pc_type": "cholesky"}
    )
    with pytest.raises(ValueError, match=r"pc_type 'cholesky'.*A\^T = A"):
        gfem.solve(model, problem, options=cholesky)
    lu = gfem.SolverOptions(linear_solver="petsc", petsc_options={"pc_type": "lu"})
    omega = gfem.solve(model, problem, options=lu).omega
    assert _rel(omega, gfem.solve(model, problem).omega) <= OMEGA


# --- piezoelectric admittance ---------------------------------------------------------


def _piezo_readings(model, edit, problem, options):
    result = gfem.solve(model, problem, options=options)
    rng = np.random.default_rng(3)
    weights = rng.standard_normal(result.displacement_fields[1]["z"].coefficients.shape)

    def reading(res):
        return jnp.real(res.displacement_fields[1]["z"].coefficients @ weights)

    def f_y(p):
        r = gfem.solve(edit(p), problem, options=options)
        return jnp.real(r.admittance_per_length[1, 0, 0])

    def f_field(p):
        return reading(gfem.solve(edit(p), problem, options=options))

    return {
        "Y": np.asarray(result.admittance_per_length),
        "C0": np.asarray(result.clamped_capacitance_per_length),
        "field": np.asarray(reading(result)),
        "grad_Y": np.asarray(jax.grad(f_y)(0.0)),
        "grad_field": np.asarray(jax.grad(f_field)(0.0)),
    }


@pytest.mark.parametrize("retain", [None, 1], ids=["kept-factors", "refactored"])
def test_petsc_matches_direct_piezoelectric(device, retain):
    # retain_memory = 1 byte keeps no factorization: the backward factorizes again
    _, mesh, _ = device
    variant = device[0]
    base = pc.model(mesh, variant)
    problem = pc.problem([0.9e9, pc.FREQUENCY], keep_fields=True)

    def edit(p):
        return mc.edited(base, ["ln", "ln_frame"], mass_density=pc.RHO_LN + 100.0 * p)

    direct = _piezo_readings(
        base, edit, problem, gfem.SolverOptions(retain_memory=retain)
    )
    petsc = _piezo_readings(
        base,
        edit,
        problem,
        gfem.SolverOptions(linear_solver="petsc", retain_memory=retain),
    )
    _agree(petsc, direct, dict.fromkeys(direct, FIELD))


def test_a_piezoelectric_petsc_solve_keeps_the_workers_refusal(device):
    _, _, model = device
    options = gfem.SolverOptions(linear_solver="petsc", frequency_workers=2)
    with pytest.raises(NotImplementedError, match="frequency_workers"):
        gfem.solve(model, pc.problem([0.9e9, 1e9]), options=options)
