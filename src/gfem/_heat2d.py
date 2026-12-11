r"""The power a 2D driven field dissipates in each area region, and its gradient.

On a 2D model a region's absorbed power is
:math:`P_r = \operatorname{Im}(e^\mathsf{H} M_r e) / c_0`, with :math:`M_r`
the 2D driven operator's non-port pieces restricted to the region's triangles
(no segment pieces) at the field's frequency, and the test field the whole of
:math:`e`: the same residual identity as `gfem.power_flow`
(`gfem._engine.power_flow`), without a surface. Its gradient in the field is
the flux's pullback (`gfem._engine.power_flow.Flux.pullback`) with every DOF
masked in, which `gfem._adjoint.measure` gives the solve's JAX semantics.

The inputs are the field's coefficients, node coordinates and ``omega``, and the
model's leaves:

- the coefficients: differentiable (through the cotangent carrier for a field
  of an adaptive sweep);
- the node coordinates: differentiable (the flux's node pullback, as
  `gfem.power_flow`'s) where the model's own node refusals allow;
- the permittivity, loss tangent, conductivity and blend of a lossy region:
  differentiable, the direct share being the quadratic form's derivative in
  each piece's element coefficients at the frozen field (per-triangle
  integrals of :math:`|u|^2` and :math:`|\nabla u|^2`, contracted by the
  generic material pass);
- ``omega`` and the permittivity-law parameters of a lossy region: read, not
  differentiable;
- every other leaf: unread, an exact zero.

A lossless region has no loss tangent, no conductivity, a real permittivity
and permeability, no permittivity law or blend. It is read from the model's
values, and where a leaf is traced (staged by ``jax.jit`` or batched by
``jax.vmap``, no value to read) from its structure: a real dtype permittivity
or permeability is real, a traced loss tangent or conductivity and any
complex dtype are lossy. Its value is exactly zero and it enters no kernel.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem._adjoint.measure import measure
from gfem._checks import is_traced
from gfem._field_kernels import (
    FREQUENCY_REASON,
    Role,
    RoleKernel,
    design_key,
    engine,
    field_inputs,
    field_role,
    model_inputs,
    rebuild,
)
from gfem._materials import Blend, PermittivityLaw

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem.model import Model

__all__ = ["absorbed", "lossless"]


def _value(x: Any) -> np.ndarray | None:
    """``x`` as numbers at its value, or ``None`` where staged (no value)."""
    try:
        return np.asarray(jax.lax.stop_gradient(x))
    except (jax.errors.TracerArrayConversionError, TypeError):
        return None


def _real(value: Any) -> bool:
    """Whether a permittivity or permeability is real.

    A traced leaf (differentiated, staged or batched) is judged by its dtype: a
    real one is real, a complex one has a derivative through its imaginary part
    even where that part's value is zero, so it counts as lossy. A concrete
    leaf is judged by its values.
    """
    if isinstance(value, Blend | PermittivityLaw):
        return False
    if is_traced(value):
        return not np.issubdtype(jnp.result_type(value), np.complexfloating)
    # a concrete leaf, a jax array inside a trace included, has its value
    read = np.asarray(value)
    return not (np.iscomplexobj(read) and np.any(read.imag != 0))


def lossless(material: Any) -> bool:
    """Whether a region's ``material`` dissipates nothing.

    No loss tangent or conductivity (a traced one counts as lossy: its
    derivative is not zero where its value is), a real permittivity and
    permeability, and no permittivity law or blend. A region without a
    material is vacuum. Concrete leaves are read at their values, traced ones
    by their dtype (see `_real`), so the answer is the same under
    ``jax.jit`` as eagerly for a real traced leaf.
    """
    if material is None:
        return True
    if getattr(material, "blend_ends", None) is not None:
        return False
    for name in ("tan_delta", "conductivity"):
        value = getattr(material, name, None)
        if value is not None and (is_traced(value) or np.any(np.asarray(value) != 0)):
            return False
    return all(
        _real(getattr(material, name))
        for name in ("eps_r", "mu_r")
        if getattr(material, name, None) is not None
    )


def check_magnetic_loss(model: Model, regions: Mapping[str, Any]) -> None:
    """Raise if a region has a complex ``mu_r``: magnetic loss is not heat here.

    Raises:
        NotImplementedError: Naming the region (also for a permeability law).
    """
    from gfem._engine.coefficients import refuse_mu_law

    for region in regions:
        # a law has a value at a frequency only, and a heat source has none
        refuse_mu_law(model.materials.get(region), "The heat source", region)
        mu = getattr(model.materials.get(region), "mu_r", None)
        read = None if mu is None else _value(mu)
        if read is not None and np.iscomplexobj(read) and np.any(read.imag != 0):
            raise NotImplementedError(
                f"Region {region!r} has a complex mu_r: magnetic loss is not "
                "turned into heat in this version, so its dissipated power would "
                "be missing. Model the loss as an electric one (a loss tangent "
                "or a conductivity), or give the region a real mu_r."
            )


def absorbed(
    field: Field, model: Model, regions: dict[str, np.ndarray]
) -> dict[str, jax.Array]:
    """The power each region of ``regions`` (name to its triangles) dissipates, W/m.

    Lossless regions are exactly 0.0.

    Raises:
        NotImplementedError: An Hz `MaterialField` with a conductivity or a
            permittivity-law end, as the solve of it does.
    """
    lossy = {
        name: elements
        for name, elements in regions.items()
        if not lossless(model.materials.get(name))
    }
    out = {name: jnp.asarray(0.0, dtype=float) for name in regions}
    if not lossy:
        return out
    pf = engine("power_flow")
    pf.check_nodes_at_values(field, model)
    engine("driven2d")._check_materials(model, field.quantity)  # noqa: SLF001
    n = len(model.mesh.volume_elements)
    masks = {}
    for name, elements in lossy.items():
        mask = np.zeros(n, bool)
        mask[elements] = True
        masks[name] = mask
    why_not = engine("driven2d").nodes_unsupported_2d(model)
    inputs: dict[str, Any] = {}
    roles: dict[str, Role] = {}
    field_def = field_inputs(
        field,
        inputs,
        roles,
        lambda name: (
            Role("read", why_not, "the mesh node coordinates (field.mesh.nodes)")
            if name == "nodes"
            else field_role(
                name,
                field,
                omega=FREQUENCY_REASON,
            )
        ),
    )
    model_def, _ = model_inputs(
        model,
        inputs,
        roles,
        lambda kind: _model_role(kind, tuple(masks), why_not),
    )
    kernel = _Absorbed2DKernel(
        roles=roles,
        field_def=field_def,
        model_def=model_def,
        names=tuple(masks),
        masks=tuple(masks.values()),
        polarization=field.quantity,
        order=field.order,
    )
    values = measure(kernel, inputs)["power"]
    for i, name in enumerate(masks):
        out[name] = values[i]
    return out


def _model_role(
    kind: tuple[Any, ...], lossy: tuple[str, ...], why_not: str | None
) -> Role:
    """The role of a model leaf, by its `input_kind`."""
    if kind[0] == "nodes":
        return Role("read", why_not, "the mesh node coordinates (model.mesh.nodes)")
    if kind[0] in ("material", "law"):
        rest = "".join(f".{k}" for k in kind[2:])
        described = f"model.materials[{kind[1]!r}]{rest}"
        if kind[1] not in lossy:
            return Role("unread", None, described)
        if kind[0] == "law":
            return Role("read", engine("driven2d").LAW_2D_REASON, described)
        if kind[2] in engine("heat").LOSSY_PROPERTIES:
            return Role("read", None, described, kind)
        return Role("unread", None, described)
    return Role("unread", None, "model." + ".".join(str(k) for k in kind))


class _Absorbed2DKernel(RoleKernel):
    """The power of each lossy region, ``(n,)``, and its pullback on the field."""

    name = "gfem.dissipated_power"

    def __init__(
        self,
        *,
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        names: tuple[str, ...],
        masks: tuple[np.ndarray, ...],
        polarization: str,
        order: int,
    ) -> None:
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.names = names
        self.masks = masks
        self.polarization = polarization
        self.order = order
        self.output_specs = {"power": jax.ShapeDtypeStruct((len(masks),), jnp.float64)}
        # the fluxes of the last design state and frequency, and the operator
        # of every lossy region at once for the material pass (built on demand)
        self._cached: tuple[bytes, list[Any]] | None = None
        self._union: tuple[bytes, Any] | None = None

    def _host(
        self, values: dict[str, np.ndarray]
    ) -> tuple[list[Any], np.ndarray, float, Any, bytes]:
        """The regions' fluxes, the coefficients, the frequency, the model, the key."""
        pf = engine("power_flow")
        field = rebuild(self.field_def, values)
        model = rebuild(self.model_def, values)
        pf.check_nodes(field, model)
        omega = float(np.asarray(values["omega"]).real)
        key = design_key(values, self.model_def[1]) + np.float64(omega).tobytes()
        if self._cached is None or self._cached[0] != key:
            # the values are concrete here, where a staged leaf has none at
            # trace time: a complex permeability is a loss this does not count
            check_magnetic_loss(model, dict.fromkeys(self.names))
            engine("driven2d")._check_materials(model, self.polarization)  # noqa: SLF001
            fluxes = [self._flux(model, mask) for mask in self.masks]
            self._cached = (key, fluxes)
        fluxes = self._cached[1]
        e = np.asarray(values["coefficients"])
        pf.check_size(e, fluxes[0].op, self.order)
        return fluxes, e, omega, model, key

    def _unread_faces(self, model: Model) -> np.ndarray:
        """No segment pieces: a region's loss is its triangles'."""
        return np.zeros(len(model.mesh.surface_elements), bool)

    def _flux(self, model: Model, elements: np.ndarray) -> Any:
        """The flux of the region's pieces, every DOF in the test field."""
        pf = engine("power_flow")
        op = engine("driven2d").driven2d_operator(
            model,
            self.order,
            self.polarization,
            elements=elements,
            faces=self._unread_faces(model),
        )
        return dataclasses.replace(
            pf.Flux(op=op, mask=np.ones(op.space.ndof, bool)),
            polarization=self.polarization,
        )

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        fluxes, e, omega, _, _ = self._host(values)
        return {"power": np.array([f.power(e, omega) for f in fluxes])}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        nodes = [n for n in wanted if n == "nodes" or n.startswith("model.mesh")]
        leaves = [n for n in wanted if n.startswith("model") and n not in nodes]
        if [n for n in wanted if n != "coefficients" and n not in nodes + leaves]:
            # the measure wrapper raised for the others
            raise NotImplementedError(f"no dissipated power gradient for {wanted}")
        fluxes, e, omega, model, key = self._host(values)
        ct = np.asarray(cotangents["power"], dtype=float)
        out: dict[str, np.ndarray] = {}
        if "coefficients" in wanted:
            grad = np.zeros(e.shape, complex)
            for c, flux in zip(ct, fluxes, strict=True):
                if c:
                    grad += c * flux.pullback(e, omega)
            out["coefficients"] = grad
        if nodes:
            pf = engine("power_flow")
            grad = np.zeros(np.shape(values[nodes[0]]))
            for c, flux, mask in zip(ct, fluxes, self.masks, strict=True):
                if c:
                    grad += c * pf.node_pullback(
                        flux,
                        model,
                        e,
                        omega,
                        elements=mask,
                        faces=self._unread_faces(model),
                    ).reshape(grad.shape)
            # the field's and the model's node coordinates are one position
            # (the host refuses others): the gradient is given once
            out |= {n: np.zeros(np.shape(values[n])) for n in nodes}
            out[nodes[0]] = grad
        if leaves:
            out |= self._materials(
                values, model, key, e=e, omega=omega, ct=ct, leaves=leaves
            )
        return out

    def _materials(
        self,
        values: dict[str, np.ndarray],
        model: Model,
        key: bytes,
        *,
        e: np.ndarray,
        omega: float,
        ct: np.ndarray,
        leaves: list[str],
    ) -> dict[str, np.ndarray]:
        r"""The material leaves' cotangents at the frozen field.

        With :math:`a_{k,e}` the coefficient of piece :math:`k` on triangle
        :math:`e` the power is :math:`\operatorname{Im}\sum_k \theta_k
        \sum_e a_{k,e}(\bar u, u) / c_0` (:math:`\bar u` the conjugate field), so a
        value piece weighs :math:`\int_e |u|^2` and a gradient piece
        :math:`\int_e |\nabla u|^2`, each times the cotangent of the region
        :math:`e` is in and :math:`-i\theta_k / c_0`. The generic material pass
        then applies each piece's coefficient derivatives. A layer grid's
        pieces are read at quadrature points: they pair the field there.
        """
        sens = engine("sensitivity")
        union = self._union_operator(model, key)
        space = union.space
        region = np.zeros(len(model.mesh.volume_elements))
        for c, mask in zip(ct, self.masks, strict=True):
            region += c * mask
        scale = (
            2 * omega * (const.mu_0 if self.polarization == "Ez" else const.epsilon_0)
        )
        domain = engine("domain").em_region(model, union.built)
        probe = sens.FieldPair(
            space=space,
            left=np.conj(e)[:, None],
            right=e[:, None],
            weights={"value": 1.0, "gradient": 1.0},
            order=self.order,
            domain=domain,
        )
        integrals = sens.element_integrals(
            model,
            [probe],
            [sens.Term("value", "value"), sens.Term("gradient", "gradient")],
        )
        tau = {
            kind: region * np.real(integrals[kind]) / scale
            for kind in ("value", "gradient")
        }
        explicit: dict[str, np.ndarray] = {}
        grids: dict[str, complex] = {}
        owner = dict(zip(self.names, ct, strict=True))
        for piece in (*union.pieces, *union.latent):
            theta = -1j * complex(piece.theta(omega))
            if piece.points is not None:
                grids[piece.name] = theta * owner.get(piece.points, 0.0) / scale
            elif piece.kind in tau:
                explicit[piece.name] = theta * tau[piece.kind]
        pairs: list[Any] = [sens.Integrated(explicit)]
        if any(grids.values()):
            pairs.append(dataclasses.replace(probe, weights=grids))
        kinds = {self.roles[n].kind: n for n in leaves}
        driven = engine("driven")
        got = sens.sensitivity(
            model,
            pairs,
            set(kinds),
            form="driven",
            terms=lambda _: driven.operator_terms(model, union, nodes=False),
        )
        out = {}
        for kind, name in kinds.items():
            g = np.asarray(got[kind])
            leaf = np.asarray(values[name])
            if not np.iscomplexobj(leaf):
                g = np.real(g)
            out[name] = g.sum() if not leaf.ndim else g.reshape(leaf.shape)
        return out

    def _union_operator(self, model: Model, key: bytes) -> Any:
        """The driven operator of every lossy region's triangles at once."""
        if self._union is None or self._union[0] != key:
            elements = np.any(self.masks, axis=0)
            self._union = (
                key,
                engine("driven2d").driven2d_operator(
                    model,
                    self.order,
                    self.polarization,
                    elements=elements,
                    faces=self._unread_faces(model),
                ),
            )
        return self._union[1]
