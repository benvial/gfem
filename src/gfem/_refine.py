"""Bisection refinement of a gfem mesh.

Longest-edge (Rivara) bisection with conforming closure, on gfem's arrays in
NumPy:

- every marked tetrahedron puts its longest edge in the set of split edges;
- each pass, every tetrahedron holding a split edge bisects on its own longest
  edge (which joins the set), until no tetrahedron holds one;
- triangles then bisect the same way: a face's first bisected edge is always
  its longest, so faces follow their tetrahedra.

Edges are ordered globally by length, then by their sorted node ids, so the
result does not depend on anything but the mesh and the mark.

On a periodic mesh the split set is closed under the pairs' translations, so
the two surfaces of a pair stay twins: a split edge's twin edges (only those
present in the current cells) split with it, and their midpoints become twin
nodes. Edges are then ordered by their image on the pairs' first surfaces
(length, then key of the image, then own key): twin edges tie exactly, so twin
faces bisect alike. A child keeps
its parent's node order with one vertex replaced by the midpoint, so it keeps
the parent's orientation; unrefined elements keep their relative order, old
nodes keep their indices and midpoints are appended.

A curved mesh (quadratic elements) keeps its geometry: a split edge's midpoint
is the edge's existing mid-edge node, and the mid-edge nodes of the new edges
are placed on the parent's quadratic map, so every child's map is the parent's
restricted to it.

`refine_model` refines a whole `Model`: it refuses traced leaves,
checks the quality of a moved mesh, bisects it at its current coordinates and
copies each parent's per-element design values to its children with
`transfer`, the region-local gather.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from gfem._boundaries import Conductor, Impedance
from gfem._checks import is_traced
from gfem._materials import (
    PROPERTY_NAMES,
    Material,
    MaterialField,
    PermeabilityLaw,
    PermittivityLaw,
    _is_law_tuple,
)
from gfem._pytree import readonly
from gfem.errors import NonDifferentiableError
from gfem.mesh import _TET_EDGES, _TRI_EDGES, Mesh, _Topology, _triangle_neighbours
from gfem.model import Model
from gfem.shape import _check_quality

_TET_EDGE_PAIRS = np.array(_TET_EDGES)
_TRI_EDGE_PAIRS = np.array([(0, 1), (0, 2), (1, 2)])
# The same edges as `_TRI_EDGES` (edge k opposite vertex k), for mid-edge nodes.
_TRI_EDGE_OPPOSITE = np.array(_TRI_EDGES)
# Edge key: the smaller node id times this, plus the larger.
_KEY_BASE = np.int64(1) << 31


@dataclasses.dataclass(frozen=True)
class Refinement:
    """Where each element of a bisected mesh comes from, one level up.

    Attributes:
        tetrahedron_parents: For each tetrahedron of the refined mesh, the row
            of the input mesh's `tetrahedra` it lies in.
        triangle_parents: For each triangle of the refined mesh, the row of the
            input mesh's `triangles` it lies in.
    """

    tetrahedron_parents: np.ndarray
    triangle_parents: np.ndarray


def bisect(mesh: Mesh, marked, pairings=()) -> tuple[Mesh, Refinement]:
    """Bisect the marked tetrahedra, and their neighbours until the mesh conforms.

    The mesh is bisected at its current node coordinates, which become the
    refined mesh's imported coordinates. Every marked tetrahedron is bisected
    at least once; children keep their parent's tags, entities and
    orientation, and surface triangles split with the faces they lie on.

    Args:
        mesh: The mesh to refine (concrete node coordinates).
        marked: Boolean mask over the mesh's tetrahedra, shape ``(n_tet,)``.
        pairings: The mesh's periodic pairs (a model's ``_periodic``). The
            refined mesh keeps every pair: twin surfaces bisect alike.

    Returns:
        The refined mesh (a new topology with no source file) and the one-level
        parent indices of its tetrahedra and triangles.

    Raises:
        ValueError: ``marked`` is not a boolean mask over the tetrahedra, or
            the mesh is curved and has periodic pairs.
    """
    tets = np.asarray(mesh.tetrahedra, np.int64)
    marked = np.asarray(marked)
    if marked.dtype != bool or marked.shape != (len(tets),):
        raise ValueError(
            f"marked must be a boolean array of shape ({len(tets)},), one entry "
            f"per tetrahedron; got {marked.dtype} of shape {marked.shape}."
        )
    old = mesh._topology  # noqa: SLF001
    if pairings and old.volume_midnodes is not None:
        raise ValueError(
            "Cannot bisect a curved mesh with periodic pairs: a mid-edge node "
            "off a seam has no twin to keep it on the pair's translation."
        )
    nodes = np.asarray(mesh.nodes, dtype=float)
    splits = _Splits(nodes, _Twins(len(nodes), pairings) if pairings else None)
    if old.volume_midnodes is not None:
        splits.use_mid_nodes(
            tets, old.volume_midnodes, old.surface_elements, old.surface_midnodes
        )
    first = tets[marked]
    splits.close(
        np.unique(_longest_edge_keys(splits.x, first, _TET_EDGE_PAIRS, splits.twins)),
        tets,
        _TET_EDGE_PAIRS,
    )
    tets, tet_parents = _bisect_cells(
        splits, tets, np.arange(len(tets)), _TET_EDGE_PAIRS, grow=True
    )
    tris = np.asarray(mesh.triangles, np.int64)
    tris, tri_parents = _bisect_cells(
        splits, tris, np.arange(len(tris)), _TRI_EDGE_PAIRS, grow=False
    )
    x = splits.x
    tet_mid = tri_mid = None
    if splits.curved:
        tet_mid = readonly(splits.edge_mids(tets, _TET_EDGE_PAIRS))
        tri_mid = readonly(splits.edge_mids(tris, _TRI_EDGE_OPPOSITE))
    topology = _Topology(
        length_unit=old.length_unit,
        imported_nodes=readonly(x),
        regions=old.regions,
        volume_elements=readonly(tets),
        volume_tags=readonly(old.volume_tags[tet_parents]),
        volume_entities=readonly(old.volume_entities[tet_parents]),
        surface_elements=readonly(tris),
        surface_tags=readonly(old.surface_tags[tri_parents]),
        surface_entities=readonly(old.surface_entities[tri_parents]),
        surface_neighbours=readonly(
            _triangle_neighbours(x, tets, tris, Path("refined mesh"))
        ),
        source=None,
        # bisection keeps the extrusion length of a cross-section
        section_thickness=old.section_thickness,
        volume_midnodes=tet_mid,
        surface_midnodes=tri_mid,
    )
    refinement = Refinement(
        tetrahedron_parents=readonly(tet_parents),
        triangle_parents=readonly(tri_parents),
    )
    return Mesh(jnp.asarray(x), topology), refinement


def refine_model(model: Model, marked) -> tuple[Model, Refinement]:
    """Bisect a model's mesh and carry its design to the children.

    A mesh whose nodes have moved is quality-checked first, then bisected
    (`bisect`) at its current coordinates (they become the refined mesh's
    imported nodes); `transfer_design` then builds the refined model. Each
    per-element `MaterialField` property and each `SheetField` fill is copied
    from parent to children (`transfer`); everything else refers to the mesh
    by name and is kept. The refined model is built by `Model`, so it is
    validated like any other.

    Args:
        model: The model to refine (concrete values only).
        marked: Boolean mask over the mesh's tetrahedra, shape ``(n_tet,)``.

    Returns:
        The refined model and the one-level parents of its mesh's elements.

    Raises:
        NonDifferentiableError: The mesh nodes, a `MaterialField` value, a
            permittivity law or a sheet fill is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`.
        MeshQualityError: The moved mesh has an inverted element.
        ValueError: ``marked`` is not a boolean mask over the tetrahedra.
    """
    _check_concrete(model)
    _check_quality(model.mesh, model._domain.active, stacklevel=2)  # noqa: SLF001
    fine, refinement = bisect(model.mesh, marked, model._periodic)  # noqa: SLF001
    return transfer_design(model, fine, refinement), refinement


def transfer_design(model: Model, fine: Mesh, refinement: Refinement) -> Model:
    """``model`` on ``fine``, its mesh bisected by `bisect`; see `refine_model`.

    `refine_mesh` bisects first and calls this only for a mesh under its
    ``max_tetrahedra`` cap.
    """
    coarse = model.mesh

    def gather(values: Any, region: str) -> Any:
        return transfer(values, region, coarse=coarse, fine=fine, refinement=refinement)

    materials = {
        region: _gather_field(value, region, gather)
        if isinstance(value, MaterialField)
        else value
        for region, value in model.materials.items()
    }
    boundaries = tuple(
        dataclasses.replace(
            b, fill=dataclasses.replace(b.fill, fill=gather(b.fill.fill, b.surface))
        )
        if isinstance(b, (Conductor, Impedance)) and b.fill is not None
        else b
        for b in model._user_boundaries  # noqa: SLF001
    )
    return Model(
        fine,
        materials=materials,
        boundaries=boundaries,
        ports=model.ports,
        excluded=model.excluded,
        pml=model.pml,
        background=model.background,
        symmetry_planes=model.symmetry_planes,
    )


def transfer(
    values: Any, region: str, *, coarse: Mesh, fine: Mesh, refinement: Refinement
) -> Any:
    """Copy a region's per-element values from parents to children.

    ``values`` holds one value (or one row) per element of ``region`` on the
    coarse mesh, in ``coarse.elements(region)`` order; the result holds one per
    element of the region on the fine mesh, in ``fine.elements(region)``
    order. Children never leave their parent's region, so the gather is
    defined. It is plain indexing: a NumPy array gives a NumPy array, a JAX
    array a JAX array, and `jax.grad` passes through it.

    Args:
        values: Shape ``(n,)`` or ``(n, k)``, ``n`` the region's coarse elements.
        region: A volume (tetrahedra) or surface (triangles) region name.
        coarse: The mesh the values live on.
        fine: The refined mesh.
        refinement: The parents of ``fine``'s elements in ``coarse``.

    Raises:
        RegionNotFoundError: ``region`` is not a region of the mesh.
        ValueError: ``values`` does not hold one value per coarse element.
    """
    r = coarse.region(region)
    if r.dim == coarse.dim:
        parents, n_all = refinement.tetrahedron_parents, len(coarse.tetrahedra)
    else:
        parents, n_all = refinement.triangle_parents, len(coarse.triangles)
    old = coarse.elements(region)
    shape = np.shape(values)
    if len(shape) not in (1, 2) or shape[0] != len(old):
        raise ValueError(
            f"Cannot transfer values of shape {shape} on {region!r}: give one "
            f"value per element, shape ({len(old)},) or ({len(old)}, k), in the "
            f"order of mesh.elements({region!r})."
        )
    position = np.full(n_all, -1, dtype=np.int64)
    position[old] = np.arange(len(old))
    index = position[parents[fine.elements(region)]]
    if (index < 0).any():
        raise RuntimeError(f"A child of region {region!r} has a parent outside it.")
    return values[index]


def _gather_field(field: MaterialField, region: str, gather) -> MaterialField:
    """The field with every per-element property gathered to the children."""
    changes = {}
    for name in PROPERTY_NAMES:
        value = getattr(field, name)
        if value is not None and value.ndim == 1 + field.has_principal_values(name):
            changes[name] = gather(value, region)
    # a crystal tensor per element, (n, 6, 3), (n, 6, 6) or (n, 3, 6),
    # gathered as (n, k)
    for name in (
        "electro_optic_tensor",
        "photoelastic_tensor",
        "second_order_nonlinear_tensor",
        "stiffness",
        "piezoelectric_tensor",
    ):
        tensor = getattr(field, name)
        if tensor is not None and tensor.ndim == 3:
            flat = gather(tensor.reshape(tensor.shape[0], -1), region)
            changes[name] = flat.reshape(-1, *tensor.shape[1:])
    # a law blend's density
    if field.blend is not None and field.blend.ndim == 1:
        changes["blend"] = gather(field.blend, region)
    return dataclasses.replace(field, **changes)


def _check_concrete(model: Model) -> None:
    """Raise if a leaf refinement reads or copies is traced."""
    leaves = [("the mesh nodes", model.mesh.nodes)]
    leaves += [
        (f"materials[{region!r}]", value)
        for region, value in model.materials.items()
        if isinstance(value, MaterialField)
    ]
    leaves += [
        (f"materials[{region!r}] permittivity law", value.eps_r)
        for region, value in model.materials.items()
        if isinstance(value, Material)
        and (isinstance(value.eps_r, PermittivityLaw) or _is_law_tuple(value.eps_r))
    ]
    leaves += [
        (f"materials[{region!r}] permeability law", value.mu_r)
        for region, value in model.materials.items()
        if isinstance(value, Material) and isinstance(value.mu_r, PermeabilityLaw)
    ]
    leaves += [
        (f"the fill of the {type(b).__name__} on {b.surface!r}", b.fill)
        for b in model.boundaries
        if isinstance(b, (Conductor, Impedance)) and b.fill is not None
    ]
    for what, leaf in leaves:
        if is_traced(leaf):
            raise NonDifferentiableError(
                f"Cannot refine a model whose {what} is computed inside "
                "jax.grad, jax.jit or jax.vmap: a refined mesh is a new mesh, "
                "which gfem cannot build inside a trace, and refinement has no "
                "derivative. Refine concrete values, outside the transformed "
                "function; the transfer of values to the refined mesh is "
                "differentiable."
            )


class _Splits:
    """The split edges, by key, with their midpoint node ids; and all nodes."""

    def __init__(self, nodes: np.ndarray, twins: _Twins | None = None) -> None:
        self.x = nodes
        self.twins = twins
        self.keys = np.empty(0, np.int64)
        self.mids = np.empty(0, np.int64)
        # a curved mesh's mid-edge node of every edge, by sorted edge key
        self.curved = False
        self.edge_keys = np.empty(0, np.int64)
        self.edge_nodes = np.empty(0, np.int64)

    def use_mid_nodes(self, tets, tet_mid, tris, tri_mid) -> None:
        """Start from a curved mesh: record the mid-edge node of each edge."""
        self.curved = True
        keys = np.concatenate(
            [
                _keys(
                    tets[:, _TET_EDGE_PAIRS[:, 0]], tets[:, _TET_EDGE_PAIRS[:, 1]]
                ).ravel(),
                _keys(
                    tris[:, _TRI_EDGE_OPPOSITE[:, 0]], tris[:, _TRI_EDGE_OPPOSITE[:, 1]]
                ).ravel(),
            ]
        )
        self.edge_keys, first = np.unique(keys, return_index=True)
        self.edge_nodes = np.concatenate([tet_mid.ravel(), tri_mid.ravel()])[first]

    def edge_mids(self, cells: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        """Per cell, the mid-edge node of each local edge in ``pairs``."""
        keys = _keys(cells[:, pairs[:, 0]], cells[:, pairs[:, 1]])
        return self._edge_node(keys)

    def _edge_node(self, keys: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.edge_keys, keys)
        if not (self.edge_keys[np.minimum(i, len(self.edge_keys) - 1)] == keys).all():
            raise RuntimeError("A curved mesh edge has no mid-edge node.")
        return self.edge_nodes[i]

    def _place(self, keys: np.ndarray, points: np.ndarray) -> None:
        """Give each edge key without a mid-edge node one, at ``points``.

        The first point wins for a key given twice: the tetrahedra sharing a
        face compute the same node, to round-off, from the same parent map.
        """
        i = np.minimum(np.searchsorted(self.edge_keys, keys), len(self.edge_keys) - 1)
        new = self.edge_keys[i] != keys
        keys, points = keys[new], points[new]
        keys, first = np.unique(keys, return_index=True)
        ids = len(self.x) + np.arange(len(keys))
        self.x = np.concatenate([self.x, points[first]])
        all_keys = np.concatenate([self.edge_keys, keys])
        order = np.argsort(all_keys, kind="stable")
        self.edge_keys = all_keys[order]
        self.edge_nodes = np.concatenate([self.edge_nodes, ids])[order]

    def add_face_nodes(self, i, j, k) -> None:
        r"""Mid-edge nodes of the edges joining the split edge's midpoint to ``k``.

        In the face with corners ``i``, ``j``, ``k`` whose edge ``ij`` is
        split at ``m``, the new edge ``mk`` lies on the face's quadratic map
        at the node
        :math:`-\tfrac18(x_i + x_j) + \tfrac14 x_m + \tfrac12(x_{ik} + x_{jk})`,
        with :math:`x_{ik}`, :math:`x_{jk}` the mid-edge nodes of the other two edges.
        """
        m = self.midpoint(_keys(i, j))
        x_ik = self.x[self._edge_node(_keys(i, k))]
        x_jk = self.x[self._edge_node(_keys(j, k))]
        point = (
            -(self.x[i] + self.x[j]) / 8
            + self.x[self._edge_node(_keys(i, j))] / 4
            + (x_ik + x_jk) / 2
        )
        self._place(_keys(m, k), point)

    def has(self, keys: np.ndarray) -> np.ndarray:
        if not len(self.keys):
            return np.zeros(keys.shape, bool)
        i = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return self.keys[i] == keys

    def midpoint(self, keys: np.ndarray) -> np.ndarray:
        return self.mids[np.searchsorted(self.keys, keys)]

    def close(self, keys: np.ndarray, cells: np.ndarray, pairs: np.ndarray) -> None:
        """Split these new edges (unique, sorted keys) and their twins.

        Without pairings this is `add`. With them, the split set is closed
        under the twin maps, keeping only twin edges that are an edge of
        ``cells`` (two seam nodes off the seam have no twin edge), and the
        midpoints of twin split edges are registered as twins.
        """
        twins = self.twins
        if twins is None:
            self.add(keys)
            return
        present = np.unique(_keys(cells[:, pairs[:, 0]], cells[:, pairs[:, 1]]))
        todo = keys
        while len(todo):
            self.add(todo)
            twins.grow(len(self.x))
            nxt = [np.empty(0, np.int64)]
            for ta, tb in twins.images(todo // _KEY_BASE, todo % _KEY_BASE):
                k = _keys(ta, tb)
                nxt.append(k[np.isin(k, present) & ~self.has(k)])
            todo = np.unique(np.concatenate(nxt))
        twins.pair_midpoints(self.keys, self.mids, self.has, self.midpoint)

    def add(self, keys: np.ndarray) -> None:
        """Split these new edges (unique, sorted keys): append their midpoints.

        On a curved mesh the midpoint is the edge's mid-edge node, and the
        mid-edge nodes of its two halves are appended.
        """
        a, b = keys // _KEY_BASE, keys % _KEY_BASE
        if self.curved:
            mids = self._edge_node(keys)
            xa, xb, xm = self.x[a], self.x[b], self.x[mids]
            self._place(_keys(a, mids), 3 / 8 * xa - xb / 8 + 3 / 4 * xm)
            self._place(_keys(mids, b), 3 / 8 * xb - xa / 8 + 3 / 4 * xm)
        else:
            mids = len(self.x) + np.arange(len(keys))
            self.x = np.concatenate([self.x, 0.5 * (self.x[a] + self.x[b])])
        all_keys = np.concatenate([self.keys, keys])
        order = np.argsort(all_keys, kind="stable")
        self.keys = all_keys[order]
        self.mids = np.concatenate([self.mids, mids])[order]


def _keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.minimum(a, b) * _KEY_BASE + np.maximum(a, b)


class _Twins:
    """Per pair, each node's twin across it (-1: none), grown with the nodes.

    ``forward`` maps a node of the pair's first surface to its twin on the
    second, ``backward`` the other way.
    """

    def __init__(self, n: int, pairings) -> None:
        self.forward, self.backward = [], []
        for p in pairings:
            f = np.full(n, -1, np.int64)
            b = np.full(n, -1, np.int64)
            f[p.first_nodes] = p.second_nodes
            b[p.second_nodes] = p.first_nodes
            self.forward.append(f)
            self.backward.append(b)

    def grow(self, n: int) -> None:
        """Extend every map to ``n`` nodes, the new ones without a twin."""
        for maps in (self.forward, self.backward):
            for i, m in enumerate(maps):
                if len(m) < n:
                    maps[i] = np.concatenate([m, np.full(n - len(m), -1, np.int64)])

    def canonical(self, a: np.ndarray, b: np.ndarray):
        """Each edge's image on the first surfaces: maps applied until none moves.

        An edge moves under a pair only when both its nodes have a twin
        across it. A translation toward the first surface strictly shrinks the
        coordinate along its axis, so the loop ends.
        """
        a, b = a.copy(), b.copy()
        moved = True
        while moved:
            moved = False
            for m in self.backward:
                ok = (m[a] >= 0) & (m[b] >= 0)
                if ok.any():
                    a[ok], b[ok] = m[a[ok]], m[b[ok]]
                    moved = True
        return a, b

    def images(self, a: np.ndarray, b: np.ndarray):
        """The twin edges of edges ``(a, b)``, one step across every pair."""
        for maps in (self.forward, self.backward):
            for m in maps:
                ok = (m[a] >= 0) & (m[b] >= 0)
                yield m[a[ok]], m[b[ok]]

    def pair_midpoints(self, keys, mids, has, midpoint) -> None:
        """Register the midpoints of twin split edges as twins (idempotent)."""
        a, b = keys // _KEY_BASE, keys % _KEY_BASE
        for f, bw in zip(self.forward, self.backward, strict=True):
            ok = (f[a] >= 0) & (f[b] >= 0)
            twin = _keys(f[a[ok]], f[b[ok]])
            found = has(twin)
            m1, m2 = mids[ok][found], midpoint(twin[found])
            f[m1], bw[m2] = m2, m1


def _longest_local_edge(
    x: np.ndarray, cells: np.ndarray, pairs: np.ndarray, twins: _Twins | None = None
):
    """Per cell, its longest local edge: by length, then the larger edge key.

    With twins the length and the key are those of the edge's image on the
    first surfaces, then the edge's own key: equal on twin edges, and a total
    order, so twin cells pick twin edges.
    """
    a, b = cells[:, pairs[:, 0]], cells[:, pairs[:, 1]]
    if twins is None:
        length = np.linalg.norm(x[a] - x[b], axis=-1)
        tied = length == length.max(axis=1, keepdims=True)
        return np.argmax(np.where(tied, _keys(a, b), -1), axis=1)
    ca, cb = twins.canonical(a.ravel(), b.ravel())
    ca, cb = ca.reshape(a.shape), cb.reshape(b.shape)
    length = np.linalg.norm(x[ca] - x[cb], axis=-1)
    tied = length == length.max(axis=1, keepdims=True)
    image = _keys(ca, cb)
    tied &= image == np.where(tied, image, -1).max(axis=1, keepdims=True)
    return np.argmax(np.where(tied, _keys(a, b), -1), axis=1)


def _longest_edge_keys(x, cells, pairs, twins=None) -> np.ndarray:
    k = _longest_local_edge(x, cells, pairs, twins)
    rows = np.arange(len(cells))
    return _keys(cells[rows, pairs[k, 0]], cells[rows, pairs[k, 1]])


def _bisect_cells(splits: _Splits, cells, parents, pairs, *, grow: bool):
    """Bisect every cell holding a split edge, on its longest edge, until none does.

    With ``grow``, a longest edge not yet split joins the split set (the
    tetrahedra's closure); without it, it must already be split (triangles
    follow their tetrahedra).
    """
    while True:
        edge_keys = _keys(cells[:, pairs[:, 0]], cells[:, pairs[:, 1]])
        active = splits.has(edge_keys).any(axis=1)
        if not active.any():
            return cells, parents
        hit = cells[active]
        k = _longest_local_edge(splits.x, hit, pairs, splits.twins)
        rows = np.arange(len(hit))
        i, j = pairs[k, 0], pairs[k, 1]
        keys = _keys(hit[rows, i], hit[rows, j])
        new = ~splits.has(keys)
        if new.any():
            if not grow:
                raise RuntimeError(
                    "Bisection left a surface triangle split off its longest edge."
                )
            splits.close(np.unique(keys[new]), cells, pairs)
        mid = splits.midpoint(keys)
        if grow and splits.curved:
            _face_nodes(splits, hit, rows, i, j)
        first, second = hit.copy(), hit.copy()
        first[rows, j] = mid
        second[rows, i] = mid
        cells = np.concatenate([cells[~active], first, second])
        parents = np.concatenate([parents[~active], parents[active], parents[active]])


def _face_nodes(splits: _Splits, hit, rows, i, j) -> None:
    """Mid-edge nodes of the new edges the bisection of ``hit`` on (i, j) makes."""
    for c in range(hit.shape[1]):
        other = (c != i) & (c != j)
        splits.add_face_nodes(
            hit[rows[other], i[other]], hit[rows[other], j[other]], hit[rows[other], c]
        )
