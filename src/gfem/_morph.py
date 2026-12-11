"""NumPy assembly of the boundary morph's mesh extension.

The extension maps prescribed displacements of the moving nodes to every
node, by solving a stiffened elasticity (or component-wise Laplace) problem
on the imported P1 mesh. Unknowns are restricted to the directions each node
may move in: free nodes move in 3D, nodes on a sliding surface move within
its plane (or along the line where two planes meet), held nodes not at all.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

#: Poisson ratio of the elastic extension (Lamé mu = 1, lambda = 1.5).
POISSON = 0.3
_MU = 1.0
_LAMBDA = 2 * _MU * POISSON / (1 - 2 * POISSON)

#: Relative singular-value threshold for distinct sliding-surface normals.
_RANK_TOL = 1e-8


def p1_gradients(nodes: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Gradients of the ``d + 1`` P1 hat functions per element, and the measures.

    The dimension ``d`` is that of ``nodes``: tetrahedra in 3D, triangles in 2D.

    Returns:
        ``(g, vol)``: ``g[e, i]`` is the gradient of local hat function ``i``
        on element ``e`` (shape ``(n_el, d + 1, d)``), ``vol`` the unsigned
        volume (3D) or area (2D), :math:`|\det|/d!`.
    """
    d = nodes.shape[1]
    edges = nodes[tets[:, 1:]] - nodes[tets[:, :1]]  # (n_el, d, d), rows = edges
    inv = np.linalg.inv(edges)  # columns are the gradients of hats 1..d
    g = np.empty((len(tets), d + 1, d))
    g[:, 1:, :] = np.transpose(inv, (0, 2, 1))
    g[:, 0, :] = -g[:, 1:, :].sum(axis=1)
    return g, np.abs(np.linalg.det(edges)) / math.factorial(d)


def stiffness(nodes: np.ndarray, tets: np.ndarray, kind: str) -> sp.csr_array:
    """The stiffened extension operator on all ``d * n_nodes`` coordinates.

    Each element's modulus scales as ``V_min / V_e`` (Jacobian-based
    stiffening, exponent 1), so small elements, which sit next to the
    geometry's features, resist deformation most. In 2D the elasticity is
    plane strain with the same Lamé pair.

    Args:
        nodes: Imported node coordinates, ``(n, d)``.
        tets: Tetrahedra, or triangles in 2D.
        kind: ``"elastic"`` (linear elasticity) or ``"laplace"``
            (component-wise harmonic extension).
    """
    g, vol = p1_gradients(nodes, tets)
    weight = vol.min()  # = (V_min / V_e) * V_e
    gg = np.einsum("eid,ejd->eij", g, g)
    d = nodes.shape[1]
    k = d + 1
    eye = np.eye(d)
    if kind == "laplace":
        ke = np.einsum("eij,ab->eiajb", gg, eye)
    else:
        ke = (
            _MU * np.einsum("eij,ab->eiajb", gg, eye)
            + _MU * np.einsum("eib,eja->eiajb", g, g)
            + _LAMBDA * np.einsum("eia,ejb->eiajb", g, g)
        )
    ke = (weight * ke).reshape(len(tets), k * d, k * d)
    dofs = (d * tets[:, :, None] + np.arange(d)).reshape(len(tets), k * d)
    rows = np.repeat(dofs, k * d, axis=1).ravel()
    cols = np.tile(dofs, (1, k * d)).ravel()
    n = d * len(nodes)
    return sp.csr_array((ke.ravel(), (rows, cols)), shape=(n, n))


def unit_normals(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Unit normal of each triangle (right-hand rule on its node order).

    On a 2D mesh ``tris`` are line segments ``a -> b`` and the normal is
    :math:`(t_y, -t_x)/|t|` with :math:`t = x_b - x_a`, the direction from a
    segment's column-0 side to its column-1 side.
    """
    if nodes.shape[1] == 2:
        t = nodes[tris[:, 1]] - nodes[tris[:, 0]]
        n = np.stack([t[:, 1], -t[:, 0]], axis=1)
        return n / np.linalg.norm(n, axis=1, keepdims=True)
    a, b, c = (nodes[tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def free_directions(
    n_nodes: int,
    slide_tris: np.ndarray,
    slide_normals: np.ndarray,
    constrained: np.ndarray,
    ties: np.ndarray | None = None,
    *,
    curves: np.ndarray | None = None,
) -> sp.csr_array:
    """The map from free coordinates to node displacements, ``(d n_nodes, k)``.

    Nodes flagged in ``constrained`` (held or prescribed) get no free
    coordinate. A node on sliding triangles keeps the orthogonal complement of
    their normals: a plane, a line, or nothing (in 2D a line or nothing, the
    sliding elements being segments). Every other node moves freely.

    ``ties`` (`gfem._periodic.tie_classes`, the representative of each
    node) makes each tie class move as one: it is constrained if any member
    is, its sliding constraint stacks the normals of every member's sliding
    triangles, and its columns are written into every member's rows.

    ``curves`` flags nodes that lie on a curve of a CAD model: when the
    triangles around one span less than a line's worth of normals (rank below
    2, a patch edge on a flat face), the surface does not determine the
    direction along it, so the node gets no free coordinate rather than a
    plane to drift in.
    """
    d = slide_normals.shape[1]
    ties = np.arange(n_nodes) if ties is None else np.asarray(ties)
    class_constrained = np.zeros(n_nodes, dtype=bool)
    np.logical_or.at(class_constrained, ties, constrained)
    class_curve = np.zeros(n_nodes, dtype=bool)
    if curves is not None:
        np.logical_or.at(class_curve, ties, curves)
    # the representatives of the free classes
    free = np.flatnonzero(~class_constrained & (ties == np.arange(n_nodes)))
    on_slide = np.zeros(n_nodes, dtype=bool)
    on_slide[ties[slide_tris.ravel()]] = True
    # Interior classes: d unit columns each.
    interior = free[~on_slide[free]]
    # Sliding classes: group the incident triangle normals per class.
    corner_node = ties[slide_tris.ravel()]
    corner_normal = np.repeat(slide_normals, slide_tris.shape[1], axis=0)
    order = np.argsort(corner_node, kind="stable")
    corner_node, corner_normal = corner_node[order], corner_normal[order]
    starts = np.searchsorted(corner_node, np.arange(n_nodes + 1))
    basis: dict[int, np.ndarray] = {}
    for v in free[on_slide[free]]:
        normals = corner_normal[starts[v] : starts[v + 1]]
        _, s, vt = np.linalg.svd(normals)
        rank = int((s > _RANK_TOL * s[0]).sum())
        if class_curve[v] and rank < 2:
            continue  # a curve node of flat surroundings: no free direction
        if rank < d:
            basis[int(v)] = vt[rank:].T  # (d, d - rank), orthonormal
    # the members of each class, by representative
    by_class = np.argsort(ties, kind="stable")
    first = np.searchsorted(ties[by_class], np.arange(n_nodes + 1))
    base = np.full(n_nodes, -1)
    base[interior] = d * np.arange(len(interior))
    members = np.flatnonzero(base[ties] >= 0)
    rows = [(d * members[:, None] + np.arange(d)).ravel()]
    cols = [(base[ties[members]][:, None] + np.arange(d)).ravel()]
    vals = [np.ones(d * len(members))]
    k = d * len(interior)
    for v, b in basis.items():
        for m in by_class[first[v] : first[v + 1]]:
            rows.append(np.repeat(d * m + np.arange(d), b.shape[1]))
            cols.append(np.tile(k + np.arange(b.shape[1]), d))
            vals.append(b.ravel())
        k += b.shape[1]
    return sp.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(d * n_nodes, k),
    )


def prescribed(
    n_nodes: int,
    nodes: np.ndarray,
    normals: np.ndarray,
    ties: np.ndarray | None = None,
) -> sp.csr_array:
    """The map from normal displacements to node displacements, ``(d n, p)``.

    With ``ties`` (the representative of each node, ``nodes`` being
    representatives) parameter p moves every member of its node's tie class
    by ``normals[p]``.
    """
    p = len(nodes)
    d = normals.shape[1]
    if ties is None:
        members, column = np.asarray(nodes), np.arange(p)
    else:
        param = np.full(n_nodes, -1)
        param[nodes] = np.arange(p)
        members = np.flatnonzero(param[ties] >= 0)
        column = param[ties[members]]
    rows = (d * members[:, None] + np.arange(d)).ravel()
    cols = np.repeat(column, d)
    values = normals[column].ravel()
    return sp.csr_array((values, (rows, cols)), shape=(d * n_nodes, p))


def vector_extension(
    stiffness: sp.csr_array, free: sp.csr_array, velocity: np.ndarray
) -> np.ndarray:
    r"""The displacement field :math:`W = V + B z` of prescribed node velocities.

    :math:`V` prescribes the components a design determines and :math:`B`
    (``free``, from `free_directions`) spans the directions each node may
    still move in, so :math:`z` minimizes the extension energy of :math:`W`
    over them: :math:`(B^\top K B) z = -B^\top K V`. Every column of ``velocity``
    shares one factorization, dropped before returning.

    Args:
        stiffness: :math:`K`, ``(3 n, 3 n)`` (`stiffness`).
        free: :math:`B`, ``(3 n, k)``.
        velocity: :math:`V`, ``(3 n, n_p)``, one column per parameter.

    Returns:
        :math:`W`, ``(3 n, n_p)``.
    """
    # Imported here so that `import gfem` does not load NGSolve.
    from gfem._linalg import factorize

    velocity = np.asarray(velocity, dtype=float)
    reduced = (free.T @ stiffness @ free).tocoo()
    rhs = -(free.T @ (stiffness @ velocity))
    handle = factorize(reduced)
    try:
        z = handle.solve(np.asarray(rhs, dtype=float))
    finally:
        handle.free()
    return velocity + free @ z
