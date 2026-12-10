r"""Electro-thermal rule: the current and the temperature at their joint steady state.

The unknowns are the potential $\varphi$ on the conductors' H1 space (fixed on
the terminals and the ground), the absolute temperature $T$ on the thermal
space (fixed as `SteadyThermalRule`'s) and, for a current or power drive, the
terminal voltages $V_i$ with $\varphi = \varphi_0 + \sum_i V_i \chi_i$ ($\chi_i$
the unit lift of terminal $i$). In the mesh's file unit (``scale`` metres, as
the thermal module doc) the residual is

.. math::

    R_\varphi = \int \sigma(T) \nabla\varphi \cdot \nabla w, \qquad
    R_T = R_T^\mathrm{thermal}(T) - \int \sigma(T)\,|\nabla\varphi|^2\,v,

and, per terminal, $R_{V_i} = \mathrm{scale}\int \sigma \nabla\varphi \cdot
\nabla\chi_i - I_i$ (a power drive: $V I - P$). The Joule load takes no
factor: a heat density $\sigma |\nabla\varphi|^2 / \mathrm{scale}^2$ (W/m^3,
the gradient in file units) loads the thermal row with $\mathrm{scale}^2$ times
it, which is $\sigma |\nabla\varphi|^2$ in file units.

$\sigma$ and $k$ are evaluated at the points of the pinned rule
(`gfem._engine.points.rule_space`), as `gfem._engine.thermal._Conduction` does
for $k$, whose thermal part this module reuses: the conduction operator and its
slope term, the convection mass and the boundary and source loads. The four
blocks of the Jacobian that couple the fields come from forms whose trial and
test functions live on different spaces; they are assembled by NGSolve, taken
to SciPy and factored as one nonsymmetric matrix.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.sparse

from gfem._checks import is_traced
from gfem._engine import newton, points, quadrature
from gfem._engine.cache import Entry
from gfem._engine.coefficients import element_values
from gfem._engine.dc_conduction import (
    _check_apart,
    _check_surface,
    conductors,
    free_dofs,
)
from gfem._engine.domain import boundary_region
from gfem._engine.fields import dirichlet_h1, fe_space, support_region
from gfem._engine.mesh import EngineMesh
from gfem._engine.runtime import task_manager
from gfem._engine.solve_request import SolveRequest
from gfem._engine.thermal import (
    SteadyThermalRule,
    ThermalRule,
    _check_sinks,
    _Conduction,
    _conductivity_laws,
    _region_of,
    _sparse,
    check_properties,
    source_density,
    source_face_density,
)
from gfem._linalg import factorize
from gfem._linalg.base import free_mask
from gfem._materials import Material, MaterialField
from gfem._temperature_law import TemperatureLaw, temperature_law_regions
from gfem.errors import TemperatureRangeWarning, ThermalConvergenceError
from gfem.model import Model
from gfem.options import SolverOptions
from gfem.problems import ElectroThermal
from gfem.results import ElectroThermalResult, Field
from gfem.thermal import _check_per_length, _tet_volumes, _triangle_areas

__all__ = ["ElectroThermalRule"]

#: The physics key of the conductors' solve domain.
_DC = "dc_conduction"
EPS = float(np.finfo(float).eps)
#: A state that criterion (b) of `newton.newton` calls converged must also
#: leave its scaled residual 2-norm below this. A full step of at most
#: $\sqrt\epsilon\,\|x\|_\infty$ leaves a residual of the order of the
#: rounding of the assembly (the scaled 2-norm ~1e-13 here); a singular
#: Jacobian, as near a runaway fold, gives a tiny finite step whose residual
#: is still of the order of the scale. $\sqrt\epsilon$ sits about five orders
#: above the first and as far below the second.
_STEP_GUARD = math.sqrt(EPS)
#: The drive amplitude of the starting state of a ramp (a power drive has no
#: usable zero state: its voltage row is singular there).
_RAMP_START = 2.0**-10


def _is_tensor(material: Any) -> bool:
    """Whether a material gives its conductivity as principal values or axes."""
    if isinstance(material, Material):
        return isinstance(material.conductivity, tuple)
    return (
        isinstance(material, MaterialField)
        and material.conductivity is not None
        and material.axes is not None
    )


class _Scaled:
    """A factorized matrix equilibrated by powers of two (exact scalings).

    The Jacobian mixes volts, kelvin and amperes: its entries span many
    decades, which LU pivoting by rows alone does not fully absorb.
    ``S = D_r J D_c`` is factored; ``D_r`` and ``D_c`` are powers of two that
    bring the largest entry of each row, then of each column, near one, so
    the scalings add no rounding.
    """

    def __init__(self, matrix: scipy.sparse.csr_matrix) -> None:
        a = abs(matrix)
        rows = np.asarray(a.max(axis=1).todense()).ravel()
        self.rows = 2.0 ** -np.round(np.log2(np.where(rows > 0, rows, 1.0)))
        m = scipy.sparse.diags(self.rows) @ matrix
        cols = np.asarray(abs(m).max(axis=0).todense()).ravel()
        self.cols = 2.0 ** -np.round(np.log2(np.where(cols > 0, cols, 1.0)))
        scaled = scipy.sparse.csr_matrix(m @ scipy.sparse.diags(self.cols))
        self._handle = factorize(scaled, general=True)

    def solve(self, b: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``J^-1 b`` (``transpose``: ``J^-T b``)."""
        b = np.asarray(b, dtype=float)
        if transpose:
            return self.rows * self._handle.solve(self.cols * b, transpose=True)
        return self.cols * self._handle.solve(self.rows * b)

    def free(self) -> None:
        """Free the factors."""
        self._handle.free()


class _Coupled:
    r"""The coupled residual and Jacobian of an `ElectroThermalRule` solve.

    Holds the two spaces, the rule-point coefficients of $\sigma$ and
    $\sigma'$, and the forms of the Joule load and of the four coupling
    blocks. The state vector is ``[phi_free, T_free, V]`` (``V`` only when the
    drive makes the terminal voltages unknown); ``s`` is the drive amplitude of
    a continuation step (1: the full drive).
    """

    def __init__(
        self,
        rule: ElectroThermalRule,
        model: Model,
        built: EngineMesh,
        *,
        space: ngs.FESpace,
        phi_space: ngs.FESpace,
        thermal: _Conduction,
        load: np.ndarray,
        lift: np.ndarray,
    ) -> None:
        self.rule = rule
        self.built = built
        self.space = space
        self.phi_space = phi_space
        self.thermal = thermal
        self.load = load
        self.lift_t = lift
        self.scale = built.scale
        problem = rule.spec
        order = rule.options.order
        self.drive = problem.drive
        self.n_terminals = len(problem.terminals)
        # the unknown voltages (current and power drives)
        self.unknown_v = self.drive != "voltage"
        free_phi = free_mask(rule._phi_free(phi_space), phi_space.ndof)  # noqa: SLF001
        self.free_phi = free_phi
        self.i_phi = np.flatnonzero(free_phi)
        self.i_t = np.flatnonzero(thermal.free)
        self.chi = np.zeros((phi_space.ndof, self.n_terminals))
        for i, (_, surfaces) in enumerate(problem.terminals):
            gf = ngs.GridFunction(phi_space)
            gf.Set(ngs.CF(1.0), definedon=boundary_region(built, surfaces))
            self.chi[:, i] = gf.vec.FV().NumPy()
        # the rule-point coefficients
        rule_space = points.rule_space(model, order, is_complex=False)
        per_cell = rule_space.ndof // len(built.cell_order)
        constant = element_values(
            model, "conductivity", per_axis=0.0, temperature_law=np.nan
        )
        constant = np.where(rule.domain.conducting, constant, 0.0)
        self._constant = np.repeat(constant[built.cell_order], per_cell)
        mesh = model.mesh
        self.laws: list[tuple[str, TemperatureLaw, np.ndarray]] = []
        for region, law in rule._sigma_laws.items():  # noqa: SLF001
            mine = np.zeros(len(mesh.volume_elements), bool)
            mine[mesh.elements(region)] = True
            mine &= rule.domain.conducting
            cells = np.flatnonzero(mine[built.cell_order])
            dofs = (cells[:, None] * per_cell + np.arange(per_cell)).ravel()
            self.laws.append((region, law, dofs))
        self.sigma_q = ngs.GridFunction(rule_space)
        self.dsigma_q = ngs.GridFunction(rule_space)
        self.phi = ngs.GridFunction(phi_space)
        self._forms(model, order)
        self._sigma_state: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._handle: _Scaled | None = None

    def _forms(self, model: Model, order: int) -> None:
        """The Joule load, the potential stiffness and the three coupling blocks."""
        rule, built, space, phi_space = (
            self.rule,
            self.built,
            self.space,
            self.phi_space,
        )
        conduct = support_region(
            built, model.mesh, rule.domain.regions, rule.domain.excluded
        )
        dx = quadrature.dx(order, definedon=conduct)
        u, w = phi_space.TnT()
        t_trial, t_test = space.TnT()
        grad = ngs.grad
        self._stiffness = ngs.BilinearForm(phi_space)
        self._stiffness += self.sigma_q * grad(u) * grad(w) * quadrature.dx(order)
        self._joule = ngs.LinearForm(space)
        self._joule += self.sigma_q * grad(self.phi) * grad(self.phi) * t_test * dx
        # J_phi,T: test functions of phi, trial functions of T
        self._phi_t = ngs.BilinearForm(trialspace=space, testspace=phi_space)
        self._phi_t += self.dsigma_q * t_trial * (grad(self.phi) * grad(w)) * dx
        # J_T,phi: test functions of T, trial functions of phi
        self._t_phi = ngs.BilinearForm(trialspace=phi_space, testspace=space)
        self._t_phi += -2.0 * self.sigma_q * (grad(self.phi) * grad(u)) * t_test * dx
        self._t_t = ngs.BilinearForm(space)
        self._t_t += (
            -self.dsigma_q * t_trial * (grad(self.phi) * grad(self.phi)) * t_test * dx
        )

    # --- the state at a temperature ------------------------------------------

    def sigma(self, t_full: np.ndarray) -> dict[str, Any]:
        """The conductivity at the rule points of ``t_full``; ``ok`` False if none.

        Admissible when the thermal conductivity is (`_Conduction`) and every
        conductivity law value is finite and positive, its slope finite.
        """
        base = self.thermal._at(t_full)  # noqa: SLF001
        if self._sigma_state is not None and self._sigma_state[0] is base:
            return self._sigma_state[1]
        state: dict[str, Any] = {"ok": False}
        self._sigma_state = (base, state)
        if not base["ok"]:
            return state
        sigma = self._constant.copy()
        dsigma = np.zeros_like(sigma)
        for _, law, dofs in self.laws:
            t_q = base["t_q"][dofs]
            with np.errstate(all="ignore"):
                sigma[dofs] = law._evaluate(t_q, xp=np)  # noqa: SLF001
                dsigma[dofs] = law._slope(t_q, xp=np)  # noqa: SLF001
            if not (np.isfinite(sigma[dofs]).all() and (sigma[dofs] > 0).all()):
                return state
            if not np.isfinite(dsigma[dofs]).all():
                return state
        state.update(ok=True, sigma=sigma, dsigma=dsigma, t_q=base["t_q"])
        return state

    def _stiff(self, state: dict[str, Any]) -> scipy.sparse.csr_matrix:
        """``A(T) = int sigma grad u . grad w`` on every potential DOF."""
        if "A" not in state:
            self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
            self._stiffness.Assemble()
            state["A"] = scipy.sparse.csr_matrix(_sparse(self._stiffness.mat))
        return state["A"]

    def _set_phi(self, phi: np.ndarray) -> None:
        self.phi.vec.FV().NumPy()[:] = phi

    # --- vectors ---------------------------------------------------------------

    def t_full(self, free: np.ndarray) -> np.ndarray:
        full = self.lift_t.copy()
        full[self.i_t] = free
        return full

    def volts(self, x: np.ndarray, s: float) -> np.ndarray:
        """The terminal voltages of state ``x`` at drive amplitude ``s``."""
        if self.unknown_v:
            return x[len(self.i_phi) + len(self.i_t) :]
        return s * np.asarray(self.rule._drive_values(), float)  # noqa: SLF001

    def phi_full(self, x: np.ndarray, s: float) -> np.ndarray:
        phi = self.chi @ self.volts(x, s)
        phi[self.i_phi] = x[: len(self.i_phi)]
        return phi

    def target(self, s: float) -> np.ndarray:
        """The drive's target of the voltage rows at amplitude ``s``.

        A current drive: the terminal currents (A) scaled by ``s``; a power
        drive: the power (W) scaled by ``s**2``, an amplitude ``s`` of the
        voltage, and so of the potential, that makes the power go as ``s**2``.
        """
        value = np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        return (
            s * s * value if self.drive in ("power", "power_per_length") else s * value
        )

    def joule_load(self, state: dict[str, Any], phi: np.ndarray) -> np.ndarray:
        r""":math:`\int \sigma |\nabla\varphi|^2 v` on every thermal DOF."""
        self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        self._set_phi(phi)
        self._joule.Assemble()
        return self._joule.vec.FV().NumPy().copy()

    # --- residual and scale ----------------------------------------------------

    def residual(self, x: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
        """The residual of the free rows and their scales (``newton.newton``'s)."""
        n_phi, n_t = len(self.i_phi), len(self.i_t)
        t_full = self.t_full(x[n_phi : n_phi + n_t])
        state = self.sigma(t_full)
        phi = self.phi_full(x, s)
        a = self._stiff(state)
        a_phi = a @ phi
        a_abs = abs(a) @ np.abs(phi)
        k = self.thermal.stiffness(t_full)
        joule = self.joule_load(state, phi)
        thermal = k @ t_full - self.load - joule
        t_scale = abs(k) @ np.abs(t_full) + np.abs(self.load) + np.abs(joule)
        rows = [a_phi[self.i_phi], thermal[self.i_t]]
        scales = [a_abs[self.i_phi], t_scale[self.i_t]]
        if self.unknown_v:
            volts = self.volts(x, s)
            current = self.scale * (self.chi.T @ a_phi)
            reach = self.scale * (np.abs(self.chi).T @ a_abs)
            target = self.target(s)
            if self.drive == "current":
                rows.append(current - target)
                scales.append(reach + np.abs(target))
            else:
                rows.append(volts * current - target)
                scales.append(np.abs(volts) * reach + np.abs(target))
        return np.concatenate(rows), np.concatenate(scales)

    # --- Jacobian ---------------------------------------------------------------

    def jacobian(self, x: np.ndarray, s: float) -> scipy.sparse.csr_matrix:
        """The block Jacobian of the free rows at ``x`` (see the module doc)."""
        n_phi, n_t = len(self.i_phi), len(self.i_t)
        i_phi, i_t = self.i_phi, self.i_t
        t_full = self.t_full(x[n_phi : n_phi + n_t])
        state = self.sigma(t_full)
        phi = self.phi_full(x, s)
        a = self._stiff(state)
        self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        self.dsigma_q.vec.FV().NumPy()[:] = state["dsigma"]
        self._set_phi(phi)
        self._t_phi.Assemble()
        t_phi = scipy.sparse.csr_matrix(_sparse(self._t_phi.mat))
        j_t = self.thermal.jacobian(t_full)
        slope = bool(state["dsigma"].any())
        if slope:
            self._phi_t.Assemble()
            phi_t = scipy.sparse.csr_matrix(_sparse(self._phi_t.mat))
            self._t_t.Assemble()
            j_t = scipy.sparse.csr_matrix(j_t + _sparse(self._t_t.mat))
        else:
            phi_t = scipy.sparse.csr_matrix((self.phi_space.ndof, self.space.ndof))
        blocks = [
            [a[i_phi][:, i_phi], phi_t[i_phi][:, i_t]],
            [t_phi[i_t][:, i_phi], j_t[i_t][:, i_t]],
        ]
        if self.unknown_v:
            a_chi = a @ self.chi
            volts = self.volts(x, s)
            blocks[0].append(scipy.sparse.csr_matrix(a_chi[i_phi]))
            blocks[1].append(scipy.sparse.csr_matrix((t_phi @ self.chi)[i_t]))
            c = self.scale * self.chi.T
            row_phi = c @ a[:, i_phi]
            row_t = c @ phi_t[:, i_t]
            diag = self.scale * (self.chi.T @ a_chi)
            if self.drive != "current":
                # R = V I - P: dR = I dV + V dI
                current = self.scale * (self.chi.T @ (a @ phi))
                row_phi = volts[:, None] * row_phi
                row_t = volts[:, None] * row_t
                diag = np.diag(current) + volts[:, None] * diag
            blocks.append(
                [
                    scipy.sparse.csr_matrix(row_phi),
                    scipy.sparse.csr_matrix(row_t),
                    scipy.sparse.csr_matrix(diag),
                ]
            )
        return scipy.sparse.bmat(blocks, format="csr")

    # --- Newton -----------------------------------------------------------------

    def admissible(self, x: np.ndarray, s: float) -> bool:
        """Whether ``x`` is a state the laws can evaluate."""
        if not np.isfinite(x).all():
            return False
        n_phi = len(self.i_phi)
        t_full = self.t_full(x[n_phi : n_phi + len(self.i_t)])
        if not self.sigma(t_full)["ok"]:
            return False
        if self.drive in ("power", "power_per_length"):
            return bool((self.volts(x, s) > 0).all())
        return True

    def free_handle(self) -> None:
        if self._handle is not None:
            self._handle.free()
            self._handle = None

    def solve_at(self, s: float, x: np.ndarray) -> newton.NewtonOutcome:
        """`newton.newton` at drive amplitude ``s`` from ``x``."""

        def residual(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return self.residual(x, s)

        def factor(x: np.ndarray) -> _Scaled:
            self.free_handle()
            self._handle = _Scaled(self.jacobian(x, s))
            return self._handle

        out = newton.newton(
            residual,
            factor,
            x,
            admissible=lambda x: self.admissible(x, s),
            problem=self.rule.problem_name,
        )
        if (
            out.converged
            and out.criterion == "step"
            and out.scaled_residual > _STEP_GUARD
        ):
            # a singular Jacobian gives a small finite step that is no convergence
            out = type(out)(
                out.x,
                out.iterations,
                out.scaled_residual,
                False,
                None,
                out.smallest_damping,
                out.handle,
                out.handle_x,
                out.history,
            )
        return out

    # --- the initial guess ------------------------------------------------------

    def guess(self, t0: np.ndarray, s: float) -> np.ndarray | None:
        r"""The state after one Picard step from the source-free ``t0``.

        The potentials of the unit terminal voltages with
        :math:`\sigma(T_0)` give the conductance, hence the voltages the
        drive asks for at amplitude ``s``, hence the potential; one thermal
        solve with the conductivity frozen at ``t0`` then takes its Joule
        heat. ``None`` when ``t0`` or the result is no admissible state.
        """
        state = self.sigma(t0)
        if not state["ok"]:
            return None
        a = self._stiff(state)
        i = self.i_phi
        units = np.zeros_like(self.chi)
        if i.size:
            handle = factorize(a[i][:, i], general=True)
            try:
                units[i] = handle.solve(-(a @ self.chi)[i])
            finally:
                handle.free()
        units += self.chi
        if self.unknown_v:
            g = self.scale * (units.T @ (a @ units))
            volts = self._volts_for(g, s)
        else:
            volts = s * np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        phi = units @ volts
        joule = self.joule_load(state, phi)
        start = t0.copy()
        t1 = self.thermal._linear_guess(  # noqa: SLF001
            t0, start, self.load + joule
        )
        if t1 is None:
            t1 = start
        x = np.concatenate([phi[i], t1[self.i_t]])
        if self.unknown_v:
            x = np.concatenate([x, volts])
        return x if self.admissible(x, s) else None

    def _volts_for(self, g: np.ndarray, s: float) -> np.ndarray:
        """The terminal voltages that make the drive at amplitude ``s``."""
        value = np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        if self.drive == "current":
            return np.linalg.solve(g, s * value)
        return np.array([math.sqrt(s * s * float(value[0]) / g[0, 0])])


class ElectroThermalRule(SteadyThermalRule):
    """Host-side forward of an `ElectroThermal` problem on a `Model`.

    It is a `SteadyThermalRule` for what the two share (the boundary data,
    the thermal space and loads, the source-free temperature) but builds the
    system itself: the Newton iteration is on the potential, the temperature
    and the terminal voltages together.
    """

    form = "electro_thermal"
    problem_name = "electro-thermal"
    #: Both conductivities may follow the temperature.
    temperature_laws: ClassVar[frozenset[str]] = frozenset(
        {"thermal_conductivity", "conductivity"}
    )
    #: No cotangent is handled until the gradients exist.
    differentiable_outputs: frozenset[str] = frozenset()
    spec: ElectroThermal

    def __init__(
        self, model: Model, problem: ElectroThermal, options: SolverOptions
    ) -> None:
        """Check that the problem fits the model (see `gfem.ElectroThermal`).

        Raises:
            TypeError: ``problem`` is not an `ElectroThermal`.
            NotImplementedError: An explicit iterative linear solver, a
                periodic pair, a GPU, or a tensor conductivity.
            MissingMaterialPropertyError: A region of the thermal domain has
                no ``thermal_conductivity``.
            ValueError: A drive that does not fit the mesh; no conductor, a
                terminal off the conductors, a conductor outside the thermal
                domain, a conductor of zero conductivity; a piece of the
                thermal domain with no heat sink; a heat source on an
                excluded region.
        """
        if not isinstance(problem, ElectroThermal):
            raise TypeError(f"Expected gfem.ElectroThermal, got {problem!r}.")
        #: The thermal-domain regions whose thermal conductivity follows T.
        self._laws = _conductivity_laws(model)
        #: Whether the model or the problem holds tracers (a transformed solve).
        self._traced = is_traced((model, problem))
        if options.linear_solver not in ("auto", "direct"):
            raise NotImplementedError(
                "ElectroThermal solves by Newton on a nonsymmetric Jacobian, which "
                "only the direct linear solver factors: got "
                f"linear_solver={options.linear_solver!r}. Use "
                "SolverOptions(linear_solver='direct') (or 'auto')."
            )
        # the base class's checks, not SteadyThermalRule's (which reads a
        # SteadyThermal)
        ThermalRule.__init__(self, model, problem, options)
        _check_sinks(model, self.active, self.boundaries.sinks)
        mesh = model.mesh
        _check_per_length(
            problem.drive,
            mesh.section_thickness,
            "ElectroThermal",
            extensive=("voltage", "power"),
            per_length="power_per_length",
            total="power",
            mesh_3d="this model's mesh is 3D",
        )
        for _, surfaces in problem.terminals:
            for s in surfaces:
                _check_surface(model, s, "terminal", "ElectroThermal")
        for s in problem.ground:
            _check_surface(model, s, "ground", "ElectroThermal")
        _check_apart(model, problem.terminals, problem.ground, "ElectroThermal")
        #: Surfaces at a fixed potential: the terminals and the ground.
        self.fixed = tuple(
            sorted({s for _, ss in problem.terminals for s in ss}.union(problem.ground))
        )
        self.domain = conductors(model, problem, owner="ElectroThermal")
        self._check_conductors(model)
        #: The conducting regions whose conductivity follows the temperature.
        self._sigma_laws = self._conductor_laws(model)

    def _check_conductors(self, model: Model) -> None:
        """The conductors lie in the thermal domain and are scalar and positive.

        Raises:
            ValueError: A conductor outside the thermal domain, or an element
                of a conductor with no positive conductivity.
            NotImplementedError: A conductor with a tensor conductivity.
        """
        mesh = model.mesh
        outside = self.domain.conducting & ~self.active
        if outside.any():
            where = _region_of(mesh, np.flatnonzero(outside))
            raise ValueError(
                f"ElectroThermal: the conductor {where!r} is excluded from "
                "thermal problems, so its Joule heat would have nowhere to go. "
                f"Keep {where!r} in the thermal domain (drop it from "
                'excluded={"thermal": ...}), or from DC conduction '
                '(excluded={"dc_conduction": ...}) if it carries no current.'
            )
        for region, material in model.materials.items():
            if (
                region in mesh.volumes
                and self.domain.conducting[mesh.elements(region)].any()
                and _is_tensor(material)
            ):
                raise NotImplementedError(
                    f"ElectroThermal reads a scalar conductivity, but region "
                    f"{region!r} gives principal values or axes (a tensor). Give "
                    "it one value, or solve gfem.DCConduction and "
                    "gfem.joule_heating, which take a tensor."
                )
        if is_traced(tuple(model.materials.values())):
            return
        values = element_values(
            model, "conductivity", per_axis=0.0, temperature_law=np.nan
        )
        # a law element is NaN here: positive by construction
        bad = self.domain.conducting & ~np.isnan(values) & ~(values > 0)
        if bad.any():
            where = _region_of(mesh, np.flatnonzero(bad))
            raise ValueError(
                f"ElectroThermal: {int(bad.sum())} element(s) of the conducting "
                f"volume {where!r} have conductivity <= 0, which leaves their "
                "potential undetermined. Give every element of a conductor a "
                "positive conductivity, or exclude the region from DC conduction "
                f'(excluded={{"dc_conduction": ({where!r},)}}) if it carries no '
                "current."
            )

    def _conductor_laws(self, model: Model) -> dict[str, TemperatureLaw]:
        """The temperature laws of the conductors' conductivity, by region."""
        mesh = model.mesh
        laws: dict[str, TemperatureLaw] = {}
        for region in temperature_law_regions(model, "conductivity"):
            law = model.materials[region].conductivity
            if (
                isinstance(law, TemperatureLaw)
                and region in mesh.volumes
                and self.domain.conducting[mesh.elements(region)].any()
            ):
                laws[region] = law
        return laws

    def _drive_values(self) -> np.ndarray:
        """The drive's amounts as a host array: per terminal, or the one power (W)."""
        spec = self.spec
        value = getattr(spec, spec.drive)
        total = np.atleast_1d(np.asarray(value, dtype=float))
        if spec.drive == "power_per_length":
            total = total * self._mesh.section_thickness
        return total

    def _phi_free(self, space: ngs.FESpace) -> ngs.BitArray:
        return free_dofs(space, self._mesh, self.domain.pinned)

    def _phi_space(self, model: Model) -> ngs.FESpace:
        space, _ = dirichlet_h1(
            model.mesh,
            _DC,
            self.domain.regions,
            self.domain.excluded,
            order=self.options.order,
            fixed=self.fixed,
        )
        return space

    # --- the solve --------------------------------------------------------------

    def vjp_problem(self, problem: Any) -> Any:
        """The problem's differentiable leaves (`ThermalRule.vjp_problem`).

        Raises:
            NotImplementedError: A traced model or problem: the gradients of
                an electro-thermal solve are a follow-up.
        """
        if self._traced:
            raise NotImplementedError(
                "ElectroThermal does not support jax.grad, jax.jit or jax.vmap "
                "over the model or the problem in this version of gfem: its "
                "gradients are a follow-up. Solve it outside a transformed "
                "function, or take the gradient of the sequence gfem.DCConduction, "
                "gfem.joule_heating and gfem.SteadyThermal with constant "
                "conductivities."
            )
        return super(SteadyThermalRule, self).vjp_problem(problem)

    def forward(
        self, model: Model, *, keep: bool, request: SolveRequest | None = None
    ) -> tuple[dict[str, np.ndarray], Entry | None]:
        """Solve the coupled system.

        Returns:
            The outputs ``temperature`` and ``rise`` (K, thermal DOFs),
            ``potential`` (V, conductor DOFs), ``voltage`` (V) and
            ``current`` (A) per terminal and ``joule`` (W/m^3, per
            tetrahedron), and the cache entry (``fields``: temperature and
            rise) or ``None``.

        Raises:
            ThermalConvergenceError: Newton, with drive continuation, did not
                converge.
        """
        del request
        self._bind(model)
        mesh = model.mesh
        check_properties(model, self.active, self.reads)
        density, face = self._checked_loads(mesh)
        self._check_conductors(model)
        with task_manager(self.options.threads):
            space, built = self._space(model)
            phi_space = self._phi_space(model)
            free = free_mask(space.FreeDofs(), space.ndof)
            source = self._source_load(built, space, density, face)
            lift, boundary = self._boundary_data(built, space)
            thermal = _Conduction(self, model, built, space, free)
            system = _Coupled(
                self,
                model,
                built,
                space=space,
                phi_space=phi_space,
                thermal=thermal,
                load=source + boundary,
                lift=lift,
            )
            try:
                t0 = self._source_free_state(thermal, built, space, lift, boundary)
                x = self._newton(system, t0)
                outputs = self._outputs(model, system, t0, x)
                self._warn_ranges(system, outputs["temperature"])
            finally:
                system.free_handle()
                thermal.release()
        entry = None
        if keep:
            entry = Entry(
                physics=self.physics,
                handle=None,
                fields={"temperature": outputs["temperature"], "rise": outputs["rise"]},
            )
        return outputs, entry

    def _source_free_state(
        self,
        thermal: _Conduction,
        built: EngineMesh,
        space: ngs.FESpace,
        lift: np.ndarray,
        load: np.ndarray,
    ) -> np.ndarray:
        """The temperature of the boundary data alone (drive off, ``heat`` off).

        The uniform constant when the boundary data share one value (exactly,
        as `SteadyThermal`'s), else a Newton solve with the sources off, from
        the linear solve at the mean of the fixed temperatures and ambients.
        """
        uniform = self.boundaries.uniform
        if uniform is not None:
            return self._constant(space, uniform)
        flat = self._constant(space, self._mean_temperature(built))
        boundary_mass = thermal.boundary_mass @ flat

        def lift_at(s: float) -> np.ndarray:
            return flat + s * (lift - flat)

        def force_at(s: float) -> np.ndarray:
            return s * load + (1.0 - s) * boundary_mass

        return thermal.solve(
            lift_at, force_at, base=flat, reference=flat, what="source-free"
        )

    def _newton(self, system: _Coupled, t0: np.ndarray) -> np.ndarray:
        """The solved state ``[phi_free, T_free, V]``.

        Starts from the Picard guess of the full drive; a failure ramps the
        drive amplitude from the zero state (`newton.continuation`).
        """
        zero = self._zero_state(system, t0)
        guess = system.guess(t0, 1.0)
        first = [True]

        def solve_at(s: float, x: np.ndarray) -> newton.NewtonOutcome:
            if first[0] and s == 1.0 and guess is not None:
                x = guess
            first[0] = False
            return system.solve_at(s, x)

        out = newton.continuation(solve_at, zero, problem=self.problem_name)
        if not out.converged:
            raise ThermalConvergenceError(self._failure(system, out))
        return out.x

    def _zero_state(self, system: _Coupled, t0: np.ndarray) -> np.ndarray:
        """The state a ramp starts from: the drive off, ``t0`` and no potential.

        A current or power drive starts from the Picard state of a small
        amplitude instead: at no potential the potential rows have a null
        scale, which would make every step of the ramp look infinitely bad
        to `newton.newton`, and a power drive's voltage row is singular there.
        """
        if system.unknown_v:
            small = system.guess(t0, _RAMP_START)
            if small is not None:
                return small
        n_phi = len(system.i_phi)
        x = np.zeros(
            n_phi + len(system.i_t) + (system.n_terminals if system.unknown_v else 0)
        )
        x[n_phi : n_phi + len(system.i_t)] = t0[system.i_t]
        return x

    def _failure(self, system: _Coupled, out: newton.ContinuationOutcome) -> str:
        n_phi = len(system.i_phi)
        t_full = system.t_full(out.x[n_phi : n_phi + len(system.i_t)])
        peak = float(np.max(t_full[system.thermal._vertices]))  # noqa: SLF001
        drive = self.spec.drive
        steps = out.smallest_step
        message = (
            f"ElectroThermal: Newton did not converge after {out.iterations} "
            f"iterations; last scaled residual {out.outcome.scaled_residual:.3e}, "
            f"highest temperature reached {peak:.6g} K. Drive continuation was "
            f"tried (smallest step {steps:g}, solved up to {out.reached:g} of the "
            f"{drive}). "
        )
        rising = [
            region
            for region, law, _ in system.laws
            if float(np.min(law._slope(np.array([max(peak, 1.0)]), xp=np))) < 0  # noqa: SLF001
        ]
        if drive in ("current", "power", "power_per_length") and rising:
            message += (
                "Thermal runaway: the resistance of "
                f"{', '.join(repr(r) for r in rising)} grows with the "
                "temperature, so beyond a critical drive the heat it makes "
                "outgrows what the device can remove and no steady state exists. "
                "Lower the current or the power, drive by voltage (which limits "
                "itself), or cool the device (a larger heat transfer coefficient "
                "or a nearer fixed temperature). "
            )
        message += (
            "Otherwise refine the mesh, lower the drive, or check the range of "
            "the temperature laws."
        )
        return message

    def _outputs(
        self, model: Model, system: _Coupled, t0: np.ndarray, x: np.ndarray
    ) -> dict[str, np.ndarray]:
        n_phi, n_t = len(system.i_phi), len(system.i_t)
        t_full = system.t_full(x[n_phi : n_phi + n_t])
        phi = system.phi_full(x, 1.0)
        state = system.sigma(t_full)
        a = system._stiff(state)  # noqa: SLF001
        current = system.scale * (system.chi.T @ (a @ phi))
        return {
            "temperature": t_full,
            "rise": t_full - t0,
            "potential": phi,
            "voltage": np.asarray(system.volts(x, 1.0), float).copy(),
            "current": np.asarray(current, float),
            "joule": self._joule_density(model, system, state, phi),
        }

    def _joule_density(
        self, model: Model, system: _Coupled, state: dict[str, Any], phi: np.ndarray
    ) -> np.ndarray:
        """The Joule power density per tetrahedron (W/m^3), the exact element mean.

        One P0 linear form on the pinned rule over the element volume, as
        `DCConductionRule` does for its dissipation; zero off the conductors.
        """
        built = system.built
        order = self.options.order
        l2 = ngs.L2(built.mesh, order=0)
        q = l2.TestFunction()
        system.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        system._set_phi(phi)  # noqa: SLF001
        form = ngs.LinearForm(l2)
        form += (
            system.sigma_q
            * ngs.grad(system.phi)
            * ngs.grad(system.phi)
            * q
            * quadrature.dx(order)
        )
        form.Assemble()
        volume = ngs.LinearForm(l2)
        volume += q * quadrature.dx(order)
        volume.Assemble()
        # file units: int_e sigma grad . grad / |e| is in S/m per file unit^2
        per_volume = 1.0 / (volume.vec.FV().NumPy() * built.scale**2)
        out = np.zeros(len(model.mesh.tetrahedra))
        out[built.cell_order] = form.vec.FV().NumPy() * per_volume
        out[~self.domain.conducting] = 0.0
        return out

    def _warn_ranges(self, system: _Coupled, temperature: np.ndarray) -> None:
        """Warn once when a table law is read outside its temperatures."""
        lines = []
        state = system.sigma(temperature)
        if state["ok"]:
            rows = [
                (region, "thermal_conductivity", law, dofs)
                for region, law, dofs in system.thermal.laws
            ] + [
                (region, "conductivity", law, dofs) for region, law, dofs in system.laws
            ]
            for region, name, law, dofs in rows:
                span = law._range  # noqa: SLF001
                if span is None:
                    continue
                t_q = state["t_q"][dofs]
                low, high = float(t_q.min()), float(t_q.max())
                if low < span[0] or high > span[1]:
                    lines.append(
                        f"region {region!r} {name}: table {span[0]:g} to "
                        f"{span[1]:g} K, solved {low:.6g} to {high:.6g} K"
                    )
        if lines:
            warnings.warn(
                "ElectroThermal read a temperature-dependent property outside its "
                "table, where the table holds its end value: "
                + "; ".join(lines)
                + ". Extend the table over the temperatures reached, or filter "
                "gfem.TemperatureRangeWarning.",
                TemperatureRangeWarning,
                stacklevel=5,
            )

    # --- the result ------------------------------------------------------------

    def output_specs(self, model: Model) -> dict[str, jax.ShapeDtypeStruct]:
        """Shape and dtype of each forward output (from the mesh topology)."""
        n = self._ndof()
        mesh = model.mesh
        still = self.still_mesh()
        with task_manager(self.options.threads):
            _, phi_space, _ = fe_space(
                still,
                self.domain.regions,
                self.domain.excluded,
                "h1",
                self.options.order,
            )
        count = len(self.spec.terminals)
        return {
            "temperature": jax.ShapeDtypeStruct((n,), jnp.float64),
            "rise": jax.ShapeDtypeStruct((n,), jnp.float64),
            "potential": jax.ShapeDtypeStruct((phi_space.ndof,), jnp.float64),
            "voltage": jax.ShapeDtypeStruct((count,), jnp.float64),
            "current": jax.ShapeDtypeStruct((count,), jnp.float64),
            "joule": jax.ShapeDtypeStruct((len(mesh.tetrahedra),), jnp.float64),
        }

    def result(self, outputs: dict) -> ElectroThermalResult:
        """The public result from the forward outputs."""
        mesh = self._mesh
        problem = self.spec
        joule = jnp.asarray(outputs["joule"])
        density = joule + source_density(problem, mesh)
        face = source_face_density(problem, mesh)
        heat = Field(
            coefficients=density[self.heat_order()],
            mesh=mesh,
            quantity="q",
            unit="W/m^3",
            space="l2",
            order=0,
            support=self.regions,
            _excluded=self._excluded,
        )
        power = jnp.sum(density * _tet_volumes(mesh)) + jnp.sum(
            face * _triangle_areas(mesh)
        )
        sheets = any(s._face_density is not None for s in problem.heat)  # noqa: SLF001
        potential = Field(
            coefficients=jnp.asarray(outputs["potential"]),
            mesh=mesh,
            quantity="V",
            unit="V",
            space="h1",
            order=self.options.order,
            support=self.domain.regions,
            _excluded=self.domain.excluded,
        )
        return ElectroThermalResult(
            temperature=self._field(outputs["temperature"], "T"),
            rise=self._field(outputs["rise"], "dT"),
            heat=heat,
            power=power,
            _thickness=mesh.section_thickness,
            _face_heat=face if sheets else None,
            potential=potential,
            terminals=problem.terminal_names,
            voltage=jnp.asarray(outputs["voltage"]),
            current=jnp.asarray(outputs["current"]),
        )
