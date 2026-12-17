"""`RecoveredField`: a solved field smoothed region by region, read at points."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _symmetry
from gfem._checks import is_traced
from gfem._field import Field, SplitField
from gfem._probe import COMPONENTS
from gfem.mesh import Mesh, _at_imported_nodes

if TYPE_CHECKING:
    import meshio

__all__ = ["RecoveredField"]

_AXES = ("x", "y", "z")


@dataclasses.dataclass(frozen=True, eq=False)
class RecoveredField:
    r"""A solved field smoothed inside each volume region, from `Field.recovered`.

    Read it with `at`, as the field it comes from. Inside a region the values
    are continuous across element faces; between regions the jumps stay. See
    `Field.recovered` for what that keeps and what it averages out.

    Attributes:
        field: The solved field this one smooths: a `gfem.Field`, or a
            `gfem.SplitField`, whose recovered field is the sum of its parts'
            recovered fields.
        error_indicator: The relative :math:`L^2` distance
            :math:`\|F^\ast - F_h\|/\|F_h\|` between the recovered field
            :math:`F^\ast` and the solved one :math:`F_h`, over the field's
            support (all components, real and imaginary parts); 0 for a zero
            field. A Zienkiewicz-Zhu style indicator, not a bound on the error. NaN
            under `jax.jit`, `jax.grad` and `jax.vmap`: it is a diagnostic of
            concrete fields.
        quantity: The quantity of the field, e.g. ``"E"``.
        unit: Its SI unit.
        order: The polynomial order :math:`q = \max(p, 1)` of the recovered
            field, :math:`p` the order of the solved one.
    """

    field: Field | SplitField
    error_indicator: float
    quantity: str
    unit: str
    order: int
    #: The scalar $L^2$ fields of the Cartesian components, in x, y, z order.
    _components: tuple[Field, ...] = dataclasses.field(default=(), repr=False)
    #: The recovered fields of the parts of a split field, whose sum this is.
    _parts: tuple[RecoveredField, ...] = dataclasses.field(default=(), repr=False)
    #: The sums $(\|F^\ast - F_h\|^2, \|F_h\|^2)$ the indicator is the root of the
    #: ratio of, ``None`` for a field built by hand.
    _squares: tuple[float, float] | None = dataclasses.field(default=None, repr=False)

    @property
    def _vector(self) -> bool:
        return COMPONENTS[self.field.space] == 3

    def _sampled(self, unfold: bool, subdivisions: int | None = None) -> Any:
        """The engine's sample of the recovered field (see `Field._sampled`)."""
        return _sampled(self, unfold, subdivisions)

    def to_meshio(self, *, unfold: bool = True) -> meshio.Mesh:
        r"""The recovered field sampled for visualization, as a `meshio.Mesh`.

        The sampling, the point and cell data and the unfolding are those of
        `Field.to_meshio`, with the recovered field's values: continuous across
        the element faces of a region, jumping between regions. The parts of a
        `gfem.SplitField` are summed.

        Args:
            unfold: As for `Field.to_meshio`: append the images across the
                model's symmetry planes, each with its own signs; ``False``
                keeps the solved part alone.

        Raises:
            TypeError: The field holds JAX tracers: export concrete values,
                outside `jax.jit` / `jax.grad`.
            gfem.DistributedUnsupportedError: The field is a piece across ranks.
        """
        from gfem._field import _meshio_mesh

        self.field._refuse_export()  # noqa: SLF001
        self.field._check_concrete("to_meshio")  # noqa: SLF001
        return _meshio_mesh(self._sampled(unfold))

    def to_vtu(self, path: str | Path, *, unfold: bool = True) -> None:
        """Write the recovered field to a VTU file for ParaView (see `to_meshio`).

        Args:
            path: The file to write.
            unfold: As for `to_meshio`.

        Raises:
            TypeError: The field holds JAX tracers: export concrete values,
                outside `jax.jit` / `jax.grad`.
            gfem.DistributedUnsupportedError: The field is a piece across ranks.
            OSError: The file cannot be written.
        """
        self.to_meshio(unfold=unfold).write(Path(path), file_format="vtu")

    def at(self, points: Any) -> jax.Array:
        r"""The recovered field's values at points, in SI units.

        The rules of `Field.at` hold: the same points and shapes, and a point
        outside the field's support raises ``ValueError``. A point on a face
        between two elements of one region gets the one continuous value. A point
        on an interface between two regions sits where the recovered field
        jumps: offset it into the side to read. On a model with symmetry planes
        a point on the far side is read as the signed mirror image of the
        meshed side, as the solved field's.

        Args:
            points: One point ``(3,)`` or ``(n, 3)`` points, in metres; on a
                2D mesh ``(2,)`` or ``(n, 2)``.

        Returns:
            ``(n, 3)`` for a vector field, ``(n,)`` for a scalar one; without
            the leading axis for one point. Complex for a phasor. On a 2D
            mesh a vector field's third component is zero.

        Raises:
            ValueError: A point is outside the mesh, or inside a volume where
                the field is not defined.
        """
        if self._parts:
            total = self._parts[0].at(points)
            for part in self._parts[1:]:
                total = total + part.at(points)
            return total
        source = cast("Field", self.field)  # a split field returned above
        mesh = source.mesh
        dim = mesh.dim
        single = np.ndim(points) == 1
        p = points if is_traced(points) else np.asarray(points, float)
        if p.shape[-1:] != (dim,) or p.ndim not in (1, 2):
            raise ValueError(
                f"points must be one {dim}-vector or an (n, {dim}) array in m, got "
                f"shape {np.shape(points)}."
            )
        p = p.reshape(-1, dim)
        signs = None
        carried = source._symmetry_planes  # noqa: SLF001
        if carried:
            planes = tuple(plane for plane, _ in carried)
            p, image = _symmetry.fold(planes, tuple(side for _, side in carried), p)
            signs = _symmetry.image_signs(
                planes, image, source.quantity, vector=self._vector
            )
        columns = [component.at(p) for component in self._components]
        if not self._vector:
            values = columns[0]
        else:
            columns += [jnp.zeros_like(columns[0])] * (3 - len(columns))
            values = jnp.stack(columns, axis=-1)
        if signs is not None:
            values = values * signs
        return values[0] if single else values


def _sampled(recovered: RecoveredField, unfold: bool, subdivisions: int | None) -> Any:
    """What `Field._sampled` gives for the solved field, for a recovered one.

    Each component field is sampled with the same cuts (same support, so the same
    points); their values are stacked into the quantity's components, a vector
    zero-padded to three columns, and unfolded with the source quantity.
    """
    from gfem._engine import fields as engine

    if recovered._parts:  # noqa: SLF001
        samples = [_sampled(part, unfold, subdivisions) for part in recovered._parts]  # noqa: SLF001
        points, cells, data, cell_data = samples[0]
        data = dict(data)
        for other in samples[1:]:
            for key, values in other[2].items():
                data[key] = data[key] + values
        return points, cells, data, cell_data
    source = cast("Field", recovered.field)  # a split field returned above
    parts = [engine.sample(c, subdivisions) for c in recovered._components]  # noqa: SLF001
    # None only on a rank that holds nothing; recovery refuses under ranks
    parts = [part for part in parts if part is not None]
    points, cells, _, cell_data = parts[0]
    for other in parts[1:]:
        if other[0].shape != points.shape or not np.array_equal(other[0], points):
            msg = (
                "the components of a recovered field were sampled at different "
                "points; this is a bug in gfem, please report it"
            )
            raise RuntimeError(msg)
    suffixes = ("_real", "_imag") if source.is_complex else ("",)
    point_data = {}
    for suffix in suffixes:
        columns = [
            data[f"{c.quantity}{suffix}"]
            for c, (_, _, data, _) in zip(recovered._components, parts, strict=True)  # noqa: SLF001
        ]
        if recovered._vector:  # noqa: SLF001
            columns += [np.zeros_like(columns[0])] * (3 - len(columns))
            point_data[f"{source.quantity}{suffix}"] = np.stack(columns, axis=-1)
        else:
            point_data[f"{source.quantity}{suffix}"] = columns[0]
    sampled = (points, cells, point_data, cell_data)
    if not unfold:
        return sampled
    planes = _symmetry.sorted_planes(tuple(p for p, _ in source._symmetry_planes))  # noqa: SLF001
    return _symmetry.unfold_sample(sampled, planes, source.quantity)


class _RecoveryKernel:
    r"""The recovered coefficients $L c$ and the transpose $L^\mathsf{T}$.

    $L$ is real and linear, applied to the real and the imaginary part of a
    complex field alike. A real linear map has the cotangent $L^\mathsf{T}\bar y$
    in JAX's convention, without conjugation. Only the coefficients are read:
    the mesh nodes are not differentiated.
    """

    name = "a field recovery"
    pieces = frozenset[str]()
    comm = None

    def __init__(self, field: Field, shape: tuple[int, ...], dtype: Any) -> None:
        # the nodes of a traced field are tracers: the kernel holds the field at
        # its imported nodes and rebuilds the mesh from the nodes it is given
        self.field = dataclasses.replace(field, mesh=_at_imported_nodes(field.mesh))
        self.output_specs = {"values": jax.ShapeDtypeStruct(shape, dtype)}
        self._transpose: Any = None
        self._transpose_nodes: np.ndarray | None = None

    def _held(self, values: dict[str, np.ndarray]) -> Field:
        """The field with the coefficients and the nodes it is given."""
        mesh = Mesh(values["nodes"], self.field.mesh._topology)  # noqa: SLF001
        return dataclasses.replace(
            self.field, coefficients=values["coefficients"], mesh=mesh
        )

    def role(self, name: str) -> str:
        del name
        return "read"

    def unsupported(self, name: str) -> str | None:
        if name == "nodes":
            return (
                "the recovered coefficients are a projection on the mesh "
                "elements and this version has no gradient with respect to the "
                "node coordinates through recovery"
            )
        return None

    def describe(self, name: str) -> str:
        if name == "nodes":
            return "the mesh node coordinates (field.mesh.nodes)"
        return f"the field {name}"

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        from gfem._engine import recovery

        held = self._held(values)
        return {"values": recovery.recover(held, diagnostics=False)[0]}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        if wanted != ("coefficients",):
            raise NotImplementedError(f"no field recovery gradient for {wanted}")
        from gfem._engine import recovery

        nodes = np.asarray(values["nodes"])
        cached = self._transpose_nodes
        if (
            self._transpose is None
            or cached is None
            or not np.array_equal(nodes, cached)
        ):
            self._transpose = recovery.Transpose(self._held(values))
            self._transpose_nodes = nodes.copy()
        ct = np.asarray(cotangents["values"])
        grad = self._transpose(ct.real)
        if np.iscomplexobj(values["coefficients"]):
            grad = grad + 1j * self._transpose(ct.imag)
        return {"coefficients": grad}


def recovered(field: Field) -> RecoveredField:
    """The `RecoveredField` of a field on one process, concrete or traced."""
    from gfem._engine import recovery

    if is_traced((field.coefficients, field.mesh.nodes)):
        from gfem._adjoint.measure import measure

        c = jnp.asarray(field.coefficients)
        count = field.mesh.dim if field.space in ("hcurl", "hdiv") else 1
        order = max(field.order, 1)
        ndof = recovery.target_ndof(field)
        kernel = _RecoveryKernel(field, (count, ndof), c.dtype)
        inputs = {"coefficients": c, "nodes": field.mesh.nodes}
        coefficients = measure(kernel, inputs)["values"]
        indicator, squares = float("nan"), None
    else:
        coefficients, order, indicator, squares = recovery.recover(field)
    vector = COMPONENTS[field.space] == 3
    names = (
        [f"{field.quantity}{_AXES[k]}" for k in range(len(coefficients))]
        if vector
        else [field.quantity]
    )
    parts = tuple(
        Field(
            coefficients=jnp.asarray(c),
            mesh=field.mesh,
            quantity=name,
            unit=field.unit,
            space="l2",
            order=order,
            support=field.support,
            omega=field.omega,
            _excluded=field._excluded,  # noqa: SLF001
        )
        for c, name in zip(coefficients, names, strict=True)
    )
    return RecoveredField(
        field=field,
        error_indicator=indicator,
        quantity=field.quantity,
        unit=field.unit,
        order=order,
        _components=parts,
        _squares=squares,
    )
