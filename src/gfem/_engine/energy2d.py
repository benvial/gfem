r"""The electric energy of a 2D model's field per area region, per metre along z.

The host half of `gfem.electric_energy` on a 2D mesh (`gfem._energy`). The
field is the scalar :math:`E_z` or :math:`H_z` of a driven solve, in H1 on the
mesh file's unit of length :math:`s` (metres per unit). Per area region
:math:`r` of the solve domain the kernel gives, as a quadratic form
:math:`\bar e^T Q_r e` of the coefficients on the pinned rule of the field's
order (exact for the discrete field and element-wise constant weights):

- :math:`E_z`: :math:`\frac{1}{4}\varepsilon_0 s^2 \int_r w\,|E_z|^2\,dA` with
  :math:`dA` in file units, :math:`w = \mathrm{Re}(\varepsilon_r)` and 1 in a
  permittivity law's region, whose Brillouin weight JAX multiplies in as in
  3D;
- :math:`H_z`: :math:`\int_r w\,|\nabla H_z|^2\,dA`, with
  :math:`w = \mathrm{Re}(1/\varepsilon_c)`,
  :math:`\varepsilon_c = \varepsilon_r(1 - i\tan\delta)
  - i\sigma/(\omega\varepsilon_0)` off a permittivity law and :math:`w = 1` on
  one; :math:`|\nabla H_z|^2\,dA` does not change with the unit of length, and
  JAX multiplies in :math:`1/(4\omega^2\varepsilon_0)` (and, on a law's
  region, :math:`b/|\varepsilon_c|^2` with the Brillouin weight :math:`b`).

The inputs are the field's coefficients, node coordinates and ``omega`` and
the model's leaves:

- the coefficients: differentiable (the field term);
- the node coordinates of the field and of the model (one position, checked
  equal): the explicit term of the energy, through the node pass of
  `gfem._engine.sensitivity` (:math:`E_z` the ``"value"`` term, :math:`H_z` the
  ``"gradient"`` term, each with the kernel's weight per triangle);
- the permittivity ``eps_r`` of a region off a law in :math:`E_z`, and in
  :math:`H_z` also its ``tan_delta`` and ``conductivity``: the explicit term of
  the weight;
- ``omega``: read only by an :math:`H_z` region with a conductivity, whose
  weight depends on it through a host number (no derivative), else JAX's;
- the parameters of a permittivity law: refused; every other leaf: unread, an
  exact zero here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp

from gfem._engine import quadrature
from gfem._engine.coefficients import coefficient, element_values
from gfem._engine.fields import fe_space
from gfem._engine.terms import _bits
from gfem._field_kernels import Role, RoleKernel, design_key, engine, rebuild

if TYPE_CHECKING:
    from collections.abc import Collection

    from gfem.model import Model

__all__ = ["EnergyKernel2D", "weights"]


def weights(
    model: Model, polarization: str, omega: float, laws: Collection[str] = ()
) -> np.ndarray:
    r"""The integrand's weight per triangle.

    :math:`\mathrm{Re}(\varepsilon_r)` for ``"Ez"``,
    :math:`\mathrm{Re}(1/\varepsilon_c)` for ``"Hz"`` with the complex
    :math:`\varepsilon_c = \varepsilon_r(1 - i\tan\delta) -
    i\sigma/(\omega\varepsilon_0)` (the imaginary part of a complex
    :math:`\varepsilon_r` included). The regions ``laws`` (a permittivity law:
    JAX weighs them) have weight 1 in both.
    """
    eps_c = np.asarray(element_values(model, "eps_r", law=1.0))
    if polarization == "Ez":
        return np.real(eps_c).astype(float)
    tan = np.real(element_values(model, "tan_delta", per_axis=0.0))
    sigma = np.real(
        element_values(
            model,
            "conductivity",
            per_axis=0.0,
            active=model._domain.active,  # noqa: SLF001
        )
    )
    eps_c = eps_c * (1 - 1j * tan) - 1j * sigma / (omega * const.epsilon_0)
    out = np.real(1 / eps_c).astype(float)
    for region in laws:
        out[model.mesh.elements(region)] = 1.0
    return out


class EnergyKernel2D(RoleKernel):
    r"""The regions' energy integrals :math:`\bar e^T Q_r e` and their pullback.

    The forward gives, per region, the integral at unit weight outside the
    laws' regions (J for :math:`E_z`, A^2 for :math:`H_z` before JAX's factor);
    the backward the coefficient cotangent (field term) and the read inputs'
    (explicit term: the nodes, the permittivities).
    """

    name = "gfem.electric_energy"
    pieces = frozenset({"coefficients"})

    def __init__(
        self,
        *,
        model: Model,
        field: Any,
        regions: tuple[str, ...],
        support: np.ndarray,
        laws: frozenset[str],
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        reads_omega: bool,
    ) -> None:
        self.layout = (
            tuple(field.support),
            tuple(field._excluded),  # noqa: SLF001
            field.space,
            field.order,
        )
        self.polarization = field.quantity
        self.regions = regions
        self.laws = laws
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.masks = []
        for region in regions:
            inside = np.zeros(len(model.mesh.volume_elements), bool)
            rows = model.mesh.elements(region)
            inside[rows[support[rows]]] = True
            self.masks.append(inside)
        self.comm = None
        self.output_specs = {
            "energy": jax.ShapeDtypeStruct((len(regions),), jnp.float64)
        }
        # the design state a cached build is of: the weights read the model's
        # leaves, and the frequency of a conductive Hz region
        self._key_names = (*model_def[1], *(("omega",) if reads_omega else ()))
        self._cached: tuple[bytes, tuple[Any, ...]] | None = None

    def _build(self, values: dict[str, np.ndarray]) -> tuple[Any, ...]:
        """``(model, weight, omega, matrices, unit)`` at the design ``values``."""
        key = design_key(values, self._key_names)
        if self._cached is not None and self._cached[0] == key:
            return self._cached[1]
        model = rebuild(self.model_def, values)
        field = rebuild(self.field_def, values)
        engine("power_flow").check_nodes(field, model)
        omega = float(np.real(np.asarray(values["omega"])))
        weight = weights(model, self.polarization, omega, self.laws)
        matrices, unit = self._forms(model, weight)
        built = (model, weight, omega, matrices, unit)
        self._cached = (key, built)
        return built

    def _forms(
        self, model: Model, weight: np.ndarray
    ) -> tuple[list[sp.csr_matrix], float]:
        """The regions' matrices :math:`Q_r` on the model's mesh and the unit factor."""
        support, excluded, space, order = self.layout
        built, fes, _ = fe_space(model.mesh, support, excluded, space, order)
        cf = coefficient(built, weight)
        u, v = fes.TrialFunction(), fes.TestFunction()
        ez = self.polarization == "Ez"
        integrand = cf * u * v if ez else cf * ngs.grad(u) * ngs.grad(v)
        matrices = []
        for mask in self.masks:
            dx = quadrature.dx(
                order, definedonelements=_bits(mask, built.cell_order, "triangle")
            )
            form = ngs.BilinearForm(fes)
            form += integrand * dx
            form.Assemble()
            rows, cols, values = form.mat.COO()
            matrices.append(
                sp.csr_matrix(
                    (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
                    shape=(fes.ndof, fes.ndof),
                )
            )
        # mesh areas are in file units squared: only E_z carries the unit
        unit = 0.25 * const.epsilon_0 * built.scale**2 if ez else 1.0
        return matrices, unit

    def check_size(self, e: np.ndarray, matrices: list[sp.csr_matrix]) -> None:
        if matrices and e.shape[0] != matrices[0].shape[0]:
            raise ValueError(
                f"The field has {e.shape[0]} coefficients but its layout has "
                f"{matrices[0].shape[0]} DOFs: it was not solved on this model."
            )

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        _, _, _, matrices, unit = self._build(values)
        e = values["coefficients"]
        self.check_size(e, matrices)
        return {
            "energy": np.array([unit * np.real(np.vdot(e, q @ e)) for q in matrices])
        }

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        model, weight, omega, matrices, unit = self._build(values)
        e = values["coefficients"]
        # an output without a cotangent (a symbolic zero) is not passed
        ct = np.real(
            np.asarray(
                cotangents.get("energy", np.zeros(len(self.regions))), dtype=float
            )
        )
        out: dict[str, np.ndarray] = {}
        if "coefficients" in wanted:
            g = np.zeros(e.shape, complex)
            for c, q in zip(ct, matrices, strict=True):
                if c:
                    g += 2 * c * unit * (q @ np.conj(e))
            out["coefficients"] = g if np.iscomplexobj(e) else g.real
        # the field's and the model's nodes are one position (the host
        # refuses others): the gradient goes to the first wanted
        nodes = [n for n in wanted if n == "nodes" or self.roles[n].kind == ("nodes",)]
        kinds: dict[tuple, str] = {}
        for n in wanted:
            kind = self.roles[n].kind
            if n.startswith("model") and kind and n not in nodes:
                kinds[kind] = n
        if nodes:
            kinds[("nodes",)] = nodes[0]
        if kinds:
            out |= self._explicit(
                model,
                weight=weight,
                omega=omega,
                unit=unit,
                e=e,
                ct=ct,
                kinds=kinds,
                values=values,
            )
        for name in wanted:
            out.setdefault(name, np.zeros(np.shape(values[name])))
        return out

    def _explicit(
        self,
        model: Model,
        *,
        weight: np.ndarray,
        omega: float,
        unit: float,
        e: np.ndarray,
        ct: np.ndarray,
        kinds: dict[tuple, str],
        values: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """The cotangents of the read model leaves and nodes, by input name."""
        sens, driven2d = engine("sensitivity"), engine("driven2d")
        support, excluded, space, order = self.layout
        built, fes, region = fe_space(model.mesh, support, excluded, space, order)
        ez = self.polarization == "Ez"
        names, terms = [], []
        for name, mask in zip(self.regions, self.masks, strict=True):
            term = f"energy {name}"
            names.append(term)
            cf = coefficient(built, np.where(mask, weight, 0.0))
            if ez:
                # a law's region (weight 1) has no permittivity derivative
                terms.append(
                    sens.Term(term, "value", coefficient=cf)
                    if name in self.laws
                    else sens.energy_term(term, cf, mask)
                )
            else:
                derivatives = (
                    {}
                    if name in self.laws
                    else driven2d.hz_eps_derivatives(model, omega, where=mask)
                )
                terms.append(
                    sens.Term(term, "gradient", coefficient=cf, derivatives=derivatives)
                )
        pair = sens.FieldPair(
            space=fes,
            left=np.conj(e)[:, None],
            right=e[:, None],
            weights={n: unit * c for n, c in zip(names, ct, strict=True)},
            order=order,
            domain=region,
        )
        got = sens.sensitivity(
            model, [pair], set(kinds), form="driven", terms=lambda _: terms
        )
        out = {}
        for kind, name in kinds.items():
            g = np.asarray(got[kind])
            leaf = np.asarray(values[name])
            if not leaf.ndim:
                g = g.sum()
            elif g.ndim > leaf.ndim:  # a uniform leaf of principal values
                g = g.sum(axis=0)
            out[name] = g.reshape(leaf.shape)
        return out
