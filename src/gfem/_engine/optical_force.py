r"""The force and torque a solved field exerts on a body: the host kernel.

The host kernel of `gfem.optical_force`. The time-averaged Lagrangian
:math:`L = \frac{1}{4}\int (\varepsilon |E|^2 - |B|^2/\mu)\,dV` of the
discrete field, at fixed coefficients, moves with the nodes of the mesh. Its
derivative under a rigid motion of the body's nodes is the force and torque,
in the volume form of the Maxwell stress tensor: the body's own elements
drop out (the gradient of the motion vanishes there), so only the stress
shell contributes, the solve-domain elements outside the body that share a
vertex with it. The shell holds one lossless, homogeneous, isotropic medium;
the sensitivity kernel's node pass on it gives the nodal derivative
:math:`g_n` of :math:`\mathrm{Re}\, \bar e^\mathsf{T} A_\omega e`, and

.. math::

    G_n = -\frac{g_n}{4 \mu_0 \omega^2 s},\quad
    F = \sum_{n \in B} G_n,\quad
    \tau_c = \sum_{n \in B} (x_n - c) \times G_n,

with :math:`B` the body's nodes, :math:`c` its volume centroid and :math:`s`
the file's length unit in m (the field's coefficients are in volts per file
unit, and the factor is :math:`\varepsilon_0 s / 4` over :math:`k_0^2`).

The result is the exact derivative of the discrete Lagrangian, not a
residual: it converges with the mesh to the physical force.

On a 2D mesh the scalar :math:`E_z` or :math:`H_z` of a driven solve gives a
force per metre along :math:`z` and the scalar torque :math:`\tau_z` about
:math:`z`. The Lagrangian is :math:`\frac{1}{4}\int (\varepsilon |E_z|^2 -
|B|^2/\mu)\,dA` (:math:`E_z`) or its dual
:math:`\frac{1}{4}\int (\mu |H_z|^2 - \varepsilon |E|^2)\,dA`
(:math:`H_z`), and the operator is the scalar one, so

.. math::

    G_n = -\frac{g_n}{4 \mu_0 \omega^2}\ (E_z),\quad
    G_n = -\frac{g_n}{4 \varepsilon_0 \omega^2}\ (H_z),

with no length-unit factor: the 2D coefficients are in SI units per file
unit already, and the node pass returns the derivative per metre.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING, Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const

from gfem import _mpi, _pml
from gfem._boundaries import PEC, PMC, Absorbing, Periodic, surfaces_of
from gfem._checks import is_traced
from gfem._engine import probe
from gfem._engine.coefficients import refuse_mu_law
from gfem._engine.domain import em_region
from gfem._engine.driven import DrivenOperator, driven_operator, operator_terms
from gfem._engine.driven2d import driven2d_operator
from gfem._engine.power_flow import check_nodes, check_support
from gfem._engine.sensitivity import Term, _field_shape, _node_pass
from gfem._engine.sides import SideSpec, selection
from gfem._engine.terms import _bits
from gfem._materials import Material, _is_law
from gfem._periodic import tie_classes
from gfem._symmetry import hull_faces_on_planes, is_split

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem.model import Model

__all__ = [
    "Shell",
    "Stress",
    "build",
    "evaluate",
    "pullback",
    "shell",
]

#: A body node sits on a wall as the mesh writes it, to round-off: a rigid
#: motion is tangent to the wall when the normal component of a unit
#: motion is below this.
WALL_TOLERANCE = 1e-12

#: The vertex tuples of the faces of a tetrahedron and of the edges of a triangle.
_FACES = {
    3: np.array(list(itertools.combinations(range(4), 3))),
    2: np.array(list(itertools.combinations(range(3), 2))),
}


@dataclasses.dataclass(frozen=True)
class Shell:
    """The topology of a body and its stress shell.

    Attributes:
        body: The selected volume elements (tetrahedra, or triangles on a 2D
            mesh), one boolean each (excluded ones too).
        nodes: The body's nodes, sorted.
        shell: The solve-domain elements outside the body that share a
            vertex with it.
        centroid: The body's centroid, m, ``(d,)``.
        valid: Which of the rigid motions (the translations along x, y, z,
            then the rotations about the axes through the centroid, one
            rotation about z on a 2D mesh) keep every body node on the walls
            it touches without owning; the others slide along a wall, and
            their force is NaN by definition.
    """

    body: np.ndarray
    nodes: np.ndarray
    shell: np.ndarray
    centroid: np.ndarray
    valid: np.ndarray


@dataclasses.dataclass(frozen=True)
class Stress:
    """The restricted operator and terms of a shell, ready for the node pass.

    Attributes:
        op: The driven operator on the shell's elements, without faces.
        terms: Its volume terms, restricted to the shell.
        scale: The length unit of the file in m.
        quantity: ``"Ez"`` or ``"Hz"`` on a 2D mesh, ``"E"`` in 3D.
    """

    op: DrivenOperator
    terms: list[Term]
    scale: float
    quantity: str = "E"


def shell(field: Field, body: SideSpec, model: Model) -> Shell:
    """The body, its stress shell and its walls, from the mesh topology.

    A predicate body reads the node coordinates too.

    Raises:
        RegionNotFoundError: A named region does not exist.
        ValueError: The body or the field does not fit, or the shell is not
            one homogeneous lossless isotropic medium away from ports,
            absorbing surfaces, layers and periodic pairs (see
            `gfem.optical_force`).
    """
    mesh = model.mesh
    check_nodes(field, model)
    support = check_support(field, model)
    selected = selection(
        mesh,
        body,
        subject="The body",
        measurement="optical_force",
        refuse_surfaces="optical_force",
    )
    if not selected.any():
        raise ValueError("The body selects no element: name a volume region.")
    tets = np.asarray(mesh.volume_elements)
    nodes = np.unique(tets[selected])
    touching = np.isin(tets, nodes).any(axis=1)
    around = support & ~selected & touching
    if not around.any():
        raise ValueError(
            "The body has no stress shell: no element of the solve domain "
            "outside it shares a vertex with it. Select a body that sits "
            "inside the solve domain."
        )
    _check_incident(field)
    _check_medium(model, around)
    _check_periodic(model, nodes)
    _check_surfaces(model, nodes, around, tets)
    if mesh.dim == 3:
        _check_point_sources(field, around)
    x = np.asarray(mesh.nodes)
    centroid = _on_planes(model, _centroid(x, tets[selected]))
    valid = _valid_motions(
        model,
        support=support,
        selected=selected,
        nodes=nodes,
        tets=tets,
        touching=touching,
        x=x,
        centroid=centroid,
    )
    return Shell(selected, nodes, around, centroid, valid)


def _on_planes(model: Model, point: np.ndarray) -> np.ndarray:
    """``point`` projected on the declared symmetry planes.

    The full body's centroid lies on every plane (its images balance across
    it), and so does the centre the meshed part's torque is taken about.
    """
    point = np.array(point, float)
    for plane in model.symmetry_planes:
        point["xyz".index(plane.axis)] = plane.position
    return point


def parity_scales(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """The factors that turn the meshed part's force and torque into the body's.

    A force component along no plane normal is added by each of the
    :math:`2^n` images; a component along a normal cancels. Only the planes
    with a fixed wall count: a model of a split sector has its split planes
    left to the sum over images. The torque, a
    pseudovector, keeps its component along the normal of a single plane and
    loses the others; with two planes or more every component cancels.

    Returns:
        The force and torque factors, each ``(3,)``; 0 for a component that
        is exactly zero by symmetry, all ones without planes.
    """
    # a split plane is no fixed one: its images are summed one by one by the
    # reader, each with the parity of the planes it reflects through
    declared = getattr(model, "_split", ()) or model.symmetry_planes
    fixed = [p for p in declared if not is_split(p)]
    normals = {"xyz".index(p.axis) for p in fixed}
    n = len(fixed)
    force = np.array([0.0 if i in normals else 2.0**n for i in range(3)])
    if n == 0:
        return force, np.ones(3)
    torque = np.array([2.0 if n == 1 and i in normals else 0.0 for i in range(3)])
    return force, torque


def _check_incident(field: Field) -> None:
    """Raise for the incident or scattered part of an incident-field column."""
    part = field._incident  # noqa: SLF001
    if (part is not None and part.is_incident) or field._scattered:  # noqa: SLF001
        which = "incident" if part is not None else "scattered"
        raise ValueError(
            f"optical_force reads the total field, got the {which} part of an "
            "incident-field column: the force is the stress of the total "
            "field. Pass the field of result.e_field(f, source), which is the "
            "total field."
        )


def _centroid(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The centroid of tetrahedra or triangles, m, weighted by their measure."""
    corners = x[cells]
    # (d! x measure): only the weights matter
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1]))
    return (volume[:, None] * corners.mean(axis=1)).sum(axis=0) / volume.sum()


def _check_medium(model: Model, around: np.ndarray) -> None:
    """Raise unless the shell is one lossless isotropic homogeneous medium."""
    mesh = model.mesh
    seen: dict[tuple[float, float], str] = {}
    for name in mesh.volumes:
        if name not in model.materials or not around[mesh.elements(name)].any():
            continue
        material = model.materials[name]
        if isinstance(material, Material) and is_traced(material):
            # a design leaf: the gradient refuses it by name, a value runs this
            # check again on the host. A gfem.MaterialField is refused here
            # whatever transformation traces it (the host kernel would fail)
            continue
        refuse_mu_law(material, "The optical force", name)
        why = _not_plain(material)
        if why is not None:
            raise ValueError(
                f"The stress shell around the body holds region {name!r}, "
                f"{why}: the force is read in a homogeneous, isotropic, lossless "
                "medium (a plain gfem.Material with real eps_r and mu_r, no "
                "conductivity or loss tangent). Surround the body with one."
            )
        assert isinstance(material, Material)  # noqa: S101 - _not_plain
        seen.setdefault((float(material.eps_r), float(material.mu_r)), name)  # ty: ignore[invalid-argument-type]
    if len(seen) > 1:
        (a, first), (b, second) = list(seen.items())[:2]
        raise ValueError(
            "The stress shell around the body holds two media: region "
            f"{first!r} (eps_r, mu_r = {a}) and region {second!r} ({b}). The "
            "force is read in one homogeneous medium: keep the body's "
            "neighbourhood in one region."
        )


def _not_plain(material: object) -> str | None:
    """Why ``material`` is not a plain lossless isotropic one, ``None`` if it is."""
    if not isinstance(material, Material):
        return "a gfem.MaterialField (a design)"
    if _is_law(material.eps_r):
        return "a dispersive material"
    if material.axes is not None or not material.isotropic:
        return "an anisotropic material"
    if material.conductivity != 0 or material.tan_delta != 0:
        return "a lossy material"
    return None


def _surface_triangles(model: Model, name: str) -> np.ndarray:
    """The triangles of a surface region, the segments of a line on a 2D mesh."""
    return np.asarray(model.mesh.surface_elements)[model.mesh.elements(name)]


def _check_surfaces(
    model: Model, nodes: np.ndarray, around: np.ndarray, tets: np.ndarray
) -> None:
    """Raise for a sheet, port, absorbing wall or layer the force would misread."""
    n_nodes = len(model.mesh.nodes)
    on_body = np.zeros(n_nodes, bool)
    on_body[nodes] = True
    on_shell = on_body.copy()
    on_shell[tets[around]] = True
    for boundary in model.boundaries:
        if getattr(boundary, "_physics", "em") != "em" or isinstance(
            boundary, PEC | PMC | Periodic
        ):
            continue
        for name in surfaces_of(boundary):
            faces = _surface_triangles(model, name)
            if isinstance(boundary, Absorbing) and on_shell[faces].any():
                raise ValueError(
                    f"The body's stress shell reaches the absorbing surface "
                    f"{name!r}: its radiation condition is not a medium. Move "
                    "the body at least one element away from it."
                )
            partial = on_body[faces].any(axis=1) & ~on_body[faces].all(axis=1)
            if partial.any():
                raise ValueError(
                    f"Surface {name!r} ({type(boundary).__name__}) touches the "
                    "body without lying on it: its terms would move with some "
                    "nodes and not others. Keep the sheet off the body, or "
                    "wholly on it."
                )
    for port in model.ports:
        for name in surfaces_of(port):
            if on_shell[_surface_triangles(model, name)].any():
                raise ValueError(
                    f"The body's stress shell reaches port {port.name!r}'s "
                    f"surface {name!r}: the port's load would sit in the "
                    "shell. Move the body at least one element away from it."
                )
    if model.pml is not None and model.mesh.dim == 3:
        layer = np.zeros(len(tets), bool)
        for name in model.pml.regions:
            layer[model.mesh.elements(name)] = True
        on_layer = np.zeros(n_nodes, bool)
        on_layer[tets[layer]] = True
        if (on_layer & on_shell).any():
            raise ValueError(
                "The body's stress shell reaches the perfectly matched layer: "
                "the stretch there is not a medium. Move the body at least one "
                "element away from the layer."
            )


def _check_periodic(model: Model, nodes: np.ndarray) -> None:
    """Raise for a body node on a periodic pair, where its images move too."""
    tie = tie_classes(len(model.mesh.nodes), model._periodic)  # noqa: SLF001
    if (np.bincount(tie)[tie[nodes]] > 1).any():
        raise ValueError(
            "The body has a node on a gfem.Periodic pair's surface, where its "
            "images across the pair would have to move with it: keep the body "
            "off the periodic walls."
        )


def _check_point_sources(field: Field, around: np.ndarray) -> None:
    """Raise if a point dipole whose load solved the field sits in the shell."""
    sources = getattr(field, "_point_sources", ())
    if not sources:
        return
    from gfem._probe import layout as probe_layout

    points = np.array([position for _, position in sources], float)
    located = probe.locate(field.mesh, probe_layout(field), points)
    for (name, _), tet in zip(sources, located.tetrahedra, strict=True):
        if around[tet]:
            raise ValueError(
                f"The body's stress shell holds the dipole {name!r} whose load "
                "solved the field: the force would read its source. Move the "
                "dipole at least one element away from the body."
            )


def _valid_motions(
    model: Model,
    *,
    support: np.ndarray,
    selected: np.ndarray,
    nodes: np.ndarray,
    tets: np.ndarray,
    touching: np.ndarray,
    x: np.ndarray,
    centroid: np.ndarray,
) -> np.ndarray:
    """Which rigid motions keep the body on the walls it touches, ``(m,)`` bool.

    ``m`` is 6 in 3D (three translations, three rotations) and 3 on a 2D
    mesh (two translations, the rotation about z). A wall is a face (an
    edge on a 2D mesh) on the boundary of the solve domain (its natural
    perfect magnetic conductor, or a `gfem.PEC` surface of an excluded
    region) or on a named `gfem.PEC` or `gfem.PMC` surface, with a vertex on
    the body, that does not move with it. A face moves with the body when
    every vertex is on it and either solve-domain elements lie on both sides
    (a sheet on the body) or an excluded element of the body lies behind it.
    """
    d = x.shape[1]
    near = np.flatnonzero(touching)
    keys = np.sort(tets[near][:, _FACES[d]].reshape(-1, d), axis=1)
    owner = np.repeat(near, d + 1)
    faces, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = len(faces)
    in_domain = np.bincount(inverse, weights=support[owner], minlength=count)
    behind = np.bincount(
        inverse, weights=selected[owner] & ~support[owner], minlength=count
    )
    wall = in_domain == 1
    for boundary in model.boundaries:
        if isinstance(boundary, PEC | PMC):
            named = np.sort(_surface_triangles(model, boundary.surface), axis=1)
            wall |= _isin_rows(faces, named)
    # a symmetry plane is no wall of the body: its images lie across it, so
    # the body slides along it freely (the parity rule sets what cancels)
    wall &= ~hull_faces_on_planes(model, faces)
    on_body = np.zeros(len(x), bool)
    on_body[nodes] = True
    held = on_body[faces]
    wall &= held.any(axis=1)
    wall &= ~(held.all(axis=1) & ((in_domain == 2) | (behind > 0)))
    valid = np.ones(d + (1 if d == 2 else 3), bool)
    touched = faces[wall]
    if not len(touched):
        return valid
    if d == 3:
        normal = np.cross(
            x[touched[:, 1]] - x[touched[:, 0]], x[touched[:, 2]] - x[touched[:, 0]]
        )
    else:
        # the edge vector turned by 90 degrees
        along = x[touched[:, 1]] - x[touched[:, 0]]
        normal = np.stack([along[:, 1], -along[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    length = max(float(np.linalg.norm(x[nodes] - centroid, axis=1).max()), 1e-300)
    for face, n in zip(touched, normal, strict=True):
        arm = (x[face] - centroid)[on_body[face]]
        for axis in range(d):
            if abs(n[axis]) > WALL_TOLERANCE:
                valid[axis] = False
        if d == 2:
            # the rotation about z moves a point by z x arm
            spin = np.stack([-arm[:, 1], arm[:, 0]], axis=1) @ n
            if np.abs(spin).max() > WALL_TOLERANCE * length:
                valid[2] = False
            continue
        for axis in range(3):
            spin = np.cross(np.eye(3)[axis], arm) @ n
            if np.abs(spin).max() > WALL_TOLERANCE * length:
                valid[3 + axis] = False
    return valid


def _isin_rows(rows: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Which rows of ``rows`` are rows of ``wanted`` (both sorted per row)."""
    if not len(wanted):
        return np.zeros(len(rows), bool)
    _, label = np.unique(np.concatenate([rows, wanted]), axis=0, return_inverse=True)
    label = label.ravel()
    return np.isin(label[: len(rows)], label[len(rows) :])


def build(
    field: Field,
    model: Model,
    where: Shell,
    *,
    stretch: _pml.Stretch | None = None,
    comm: Any = None,
) -> Stress:
    """The operator and terms of ``where``'s shell, at ``model``'s node positions.

    ``stretch`` is the field's perfectly matched layer stretch
    (`gfem._pml.field_stretch`); ``comm`` the communicator of a field across
    ranks (collective): the operator then holds a rank's elements only.
    """
    mesh = model.mesh
    no_faces = np.zeros(len(mesh.surface_elements), bool)
    if mesh.dim == 2:
        polarization = "Hz" if field.quantity == "Hz" else "Ez"
        op = driven2d_operator(
            model, field.order, polarization, elements=where.shell, faces=no_faces
        )
        cell, kinds = "triangle", ("value", "gradient")
    else:
        op = driven_operator(
            model,
            field.order,
            elements=where.shell,
            faces=no_faces,
            paired=False,
            stretch=stretch,
            comm=comm,
        )
        cell, kinds = "tetrahedron", ("value", "curl")
    bits = _bits(where.shell, op.built.cell_order, cell, part=comm is not None)
    terms = [
        dataclasses.replace(t, elements=bits)
        for t in operator_terms(model, op, nodes=False)
        if t.kind in kinds
    ]
    return Stress(
        op=op,
        terms=terms,
        scale=float(op.built.scale),
        quantity=field.quantity if mesh.dim == 2 else "E",
    )


def evaluate(
    stress: Stress,
    model: Model,
    where: Shell,
    e: np.ndarray,
    omega: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The force and the torque about the centroid at the coefficients ``e``.

    Args:
        stress: The shell's operator (`build`).
        model: The model, at the node positions ``stress`` was built on.
        where: The body and its shell.
        e: The field's coefficients on the operator's space.
        omega: The angular frequency, rad/s (the real part of the field's).

    Returns:
        The force ``(d,)``, N (N/m on a 2D mesh), and the torque about
        ``where.centroid``, N m: ``(3,)``, or ``(1,)`` (the z component, N)
        on a 2D mesh, before the wall rule (`Shell.valid`).
    """
    weights = _weights(stress, omega)
    return _moments(stress, model, where, e, omega=omega, weights=weights)


def _weights(stress: Stress, omega: float) -> dict[str, complex]:
    """The weight of each non-port piece of the shell's operator at ``omega``."""
    return {
        p.name: complex(p.theta(omega)) for p in stress.op.pieces if p.kind != "port"
    }


def _prefactor(stress: Stress, omega: float) -> float:
    """``-1 / (4 mu_0 omega^2 s)``: the node pass to newtons.

    On a 2D mesh the coefficients are in SI units per file unit and the node
    pass is per metre, so there is no ``s``: ``-1 / (4 mu_0 omega^2)`` for
    ``Ez`` and ``-1 / (4 epsilon_0 omega^2)`` for ``Hz``.
    """
    if stress.quantity == "Ez":
        return -1 / (4 * const.mu_0 * omega**2)
    if stress.quantity == "Hz":
        return -1 / (4 * const.epsilon_0 * omega**2)
    return -1 / (4 * const.mu_0 * omega**2 * stress.scale)


def _moments(
    stress: Stress,
    model: Model,
    where: Shell,
    e: np.ndarray,
    *,
    omega: float,
    weights: dict[str, complex],
) -> tuple[np.ndarray, np.ndarray]:
    """The force and torque of the node pass of the terms weighted by ``weights``."""
    op = stress.op
    pair = op.pair(np.conj(e), e, weights=weights, domain=em_region(model, op.built))
    comm = op.built.comm
    nodal = _prefactor(stress, omega) * _node_pass(model, [pair], stress.terms, comm)
    nodal = nodal[where.nodes]
    arm = np.asarray(model.mesh.nodes)[where.nodes] - where.centroid
    d = nodal.shape[1]
    if d == 2:
        # tau_z = x F_y - y F_x about the centroid
        turning = np.array([(arm[:, 0] * nodal[:, 1] - arm[:, 1] * nodal[:, 0]).sum()])
    else:
        turning = np.cross(arm, nodal).sum(axis=0)
    moments = np.concatenate([nodal.sum(axis=0), turning])
    if comm is not None:
        # a rank's part of the node pass: six numbers, never the whole array
        moments = np.asarray(_mpi.reduce_bcast(comm, moments))
    return moments[:d], moments[d:]


def pullback(
    stress: Stress,
    model: Model,
    where: Shell,
    e: np.ndarray,
    *,
    omega: float,
    force: np.ndarray,
    torque: np.ndarray,
) -> tuple[np.ndarray, float]:
    r"""The cotangents of the coefficients and of the frequency of `evaluate`.

    With :math:`\bar F, \bar\tau` the cotangents of the force and the torque
    (a NaN component of the force, which slides on a wall, makes the
    gradients NaN when its cotangent is not zero), the weight field
    :math:`W_n = \bar F + \bar\tau \times (x_n - c)` on the body's nodes
    turns them into one scalar, :math:`\bar F \cdot F + \bar\tau \cdot \tau_c
    = \kappa\, \mathrm{Re}(\bar e^\mathsf{T} Q_W e)` with :math:`\kappa` the
    prefactor of the module and :math:`Q_W` the real symmetric form of the shell
    (`_field_shape`). JAX's cotangent of the coefficients is
    :math:`2 \kappa \overline{Q_W e}`.

    The frequency enters through :math:`\theta_\mathrm{mass} = -(\omega s / c)^2`
    only, so that :math:`\kappa \theta_\mathrm{mass}` does not depend on
    :math:`\omega` and :math:`\partial F / \partial \omega_r = -2 F_\mathrm{curl} /
    \omega_r`, with :math:`F_\mathrm{curl}` the node pass of the curl terms alone
    (the gradient terms on a 2D mesh).
    The cotangent is real, on the real part of :math:`\omega`.

    Args:
        stress: The shell's operator (`build`).
        model: The model, at the node positions ``stress`` was built on.
        where: The body and its shell.
        e: The field's coefficients on the operator's space.
        omega: The real part of the angular frequency, rad/s.
        force: The cotangent of the force ``(d,)``, with the wall rule applied.
        torque: The cotangent of the torque, ``(3,)`` or ``(1,)`` on a 2D mesh.

    Returns:
        The cotangent of ``e`` (complex, JAX's convention) and of ``omega``.
    """
    d = len(force)
    stuck = np.concatenate([force[~where.valid[:d]], torque[~where.valid[d:]]])
    if np.any(stuck != 0):
        return np.full(e.shape, np.nan, complex), float("nan")
    op = stress.op
    built = op.built
    weights = _weights(stress, omega)
    x = np.asarray(model.mesh.nodes)
    w = np.zeros_like(x)
    arm = x[where.nodes] - where.centroid
    if d == 2:
        # tau z x arm
        w[where.nodes] = force + torque[0] * np.stack([-arm[:, 1], arm[:, 0]], axis=1)
    else:
        w[where.nodes] = force + np.cross(torque, arm)
    space = ngs.VectorH1(built.mesh, order=1)
    wgf = ngs.GridFunction(space)
    values = np.zeros((space.ndof // d, d))
    values[: len(built.node_order)] = w[built.node_order]
    wgf.vec.FV().NumPy()[:] = values.T.reshape(-1)
    pair = op.pair(e, e, weights=weights, domain=em_region(model, built))
    terms = [
        (t, weights[t.name] * built.scale**t.length_power)
        for t in stress.terms
        # a conducting body's mass piece has an imaginary weight, but lives
        # on the body's elements, away from the lossless shell where the
        # form is read: only the real weights have a part there
        if weights.get(t.name) and weights[t.name].imag == 0
    ]
    q = _field_shape(terms, pair, wgf, stress.terms[0].elements) / built.scale
    grad_e = 2 * _prefactor(stress, omega) * np.conj(q)
    # a latent piece (a conductivity stiffness of Hz, zero in the lossless shell)
    # has a term and no weight
    curl = {
        t.name: weights[t.name]
        for t in stress.terms
        if t.kind in ("curl", "gradient") and t.name in weights
    }
    f_curl, t_curl = _moments(stress, model, where, e, omega=omega, weights=curl)
    grad_omega = -2 / omega * (force @ f_curl + torque @ t_curl)
    return grad_e, float(grad_omega)
