r"""The seed operator: what a shift-invert eigen solver iterates on.

Undamped (``D = 0``): the problem is linear in ``mu = k^2``,
``K x = mu (-M) x``, and the seed solve runs on ``(K + sigma^2 M)^-1 (-M) =
T(sigma)^-1 (-M)``, whose largest eigenvalues ``1 / (mu - sigma^2)`` are
nearest the shift.

Damped: the quadratic problem ``(K + k D + k^2 M) x = 0`` in its first
companion linearization, ``v = k x``,

    [[0, I], [-K, -D]] [x; v] = k [[I, 0], [0, M]] [x; v],

whose shift-invert step needs one solve with ``T(sigma)``: for
``(A - sigma B)^-1 B [y1; y2]``, ``a = -T(sigma)^-1 (M y2 + (D + sigma M)
y1)`` and ``b = y1 + sigma a``. The 2n system is never factorized.

``K``, ``D`` and ``M`` are the seed's: a nonlinear problem's nonpolynomial
terms frozen at the shift (`EigenOperator.seed_damping`, `seed_mass`).

A dispersive material's term is not frozen. With :math:`\theta(k) = c_0 + c_1 k +
\sum_j q_j / (k - p_j)` (`gfem._eigen.rational`), the vectors :math:`w_j = A x /
(k - p_j)` are unknowns beside ``x`` and ``v``, and :math:`k w_j = p_j w_j + A x` keeps
the problem linear in ``k`` and exact. Its shift-invert step is still one solve with
``T(sigma)``:

.. math::

    a = -T(\sigma)^{-1} \Bigl( M (y_2 + \sigma y_1) + (D + c_1 A) y_1
        - \sum_j \frac{q_j}{\sigma - p_j} w_j \Bigr), \quad
    b = y_1 + \sigma a, \quad
    c_j = \frac{A a - w_j}{\sigma - p_j}.

A :math:`w_j` lies in the range of ``A``: the null space of a curl form, which would
be an eigenvalue :math:`p_j` of a huge multiplicity, never enters. It is stored on the
rows of ``A`` that are not zero, the material's own, and scaled to the size of ``x``.

``P`` is the divergence-free projection. The undamped output is projected.
A companion output is ``[P a; y1 + sigma P a]``, one projection per apply:
it equals the projected step ``[P a; P b]`` wherever ``P y1 = y1``, which
every output satisfies. The start vector is a fixed, projected
vector, so a seed solve is deterministic. The eigen solvers
(`gfem._eigen.arpack`, `gfem._eigen.slepc`) only find the largest
eigenvalues ``theta`` of `SeedOperator.apply`; `SeedOperator.pairs` maps them
back to wavenumbers.

The projection leaves the static fields of a dispersive material's surface in place:
many copies of the double root :math:`k = 0`, which no Arnoldi iteration tells apart.
From a target nearer zero than the modes they come first and the solve does not end.
`SeedOperator.without_static` iterates on :math:`S (1 + \sigma S)` instead of the seed
operator :math:`S`, at twice the shift solves. Its eigenvalue :math:`k / (k - \sigma)^2`
is zero at :math:`k = 0` and still largest next to :math:`\sigma`.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np

from gfem._eigen.operator import EigenOperator
from gfem._linalg.layout import ONE_PROCESS, DofLayout

__all__ = [
    "MIN_SUBSPACE",
    "STATIC_RESTARTS",
    "SeedBoundReached",
    "SeedOperator",
    "seed_operator",
]

#: The smallest subspace (ncv) a seed solve builds: it applies the seed
#: operator, one ``T(sigma)`` solve, at least this many times per shift.
MIN_SUBSPACE = 20

#: The most restarts a seed solve makes (ARPACK's ``maxiter``, SLEPc's
#: ``max_it``, which ``eps_max_it`` overrides). Good cases need 0 to 2, the
#: slowest converging case measured about 31; a seed solve among modes
#: closer than their linewidth would otherwise run for days.
#: Read at each solve: tests patch it.
_SEED_RESTARTS = 100

#: The restarts of a seed solve that is made again without static fields where it does
#: not end (`SeedOperator.without_static`): those fields are then the likely reason,
#: and no number of restarts tells them apart.
STATIC_RESTARTS = 20

#: A vector whose field is below this share of it holds a material's unknowns alone. A
#: mode :math:`k` near a pole :math:`p` holds a share of about :math:`|k - p| / |k|`.
_NO_FIELD = 1e-9


class SeedBoundReached(Exception):  # noqa: N818 - a signal, not a user error
    """A seed solve stopped at its restart bound, with the pairs it converged.

    Raised by the eigen solvers' ``shift_invert`` instead of returning;
    the rule selects among ``k`` and ``vectors`` as for a solve that
    returned, and does not retry.

    Attributes:
        k: The converged wavenumbers, ``(m,)``.
        vectors: Their eigenvectors, ``(n, m)``.
        restarts: The restart bound it reached.
        applies: The seed operator applies (``T(sigma)`` solves) it made.
    """

    def __init__(
        self, k: np.ndarray, vectors: np.ndarray, *, restarts: int, applies: int
    ) -> None:
        super().__init__(
            f"the seed solve did not converge in {restarts} restarts "
            f"({applies} shift solves)"
        )
        self.k = k
        self.vectors = vectors
        self.restarts = restarts
        self.applies = applies


@dataclasses.dataclass(frozen=True)
class SeedOperator:
    """The shift-inverted seed operator of an `EigenOperator`.

    Attributes:
        size: Its dimension: ``n``, ``2 n`` for the companion form, more with a
            dispersive material's unknowns.
        n: The eigen operator's free DOFs.
        apply: ``y -> A y`` on complex ``(size,)`` vectors.
        start: The projected start vector, ``(size,)``.
        shift: The wavenumber ``sigma`` it is shift-inverted at.
        damped: Whether it is the companion form.
        total: Its dimension over all ranks: the free DOFs (twice for the
            companion form) under ranks, where ``size`` is the rank's columns;
            ``size`` on one process.
        blocks: How many states a vector stacks, for the products over ranks. On one
            process the unknowns of a dispersive material are shorter than a state,
            and the vector counts as one block.
        extend: ``(k, x) -> y``: the full vectors of the pairs ``(k, x)``, where there
            are such unknowns; ``None`` without.
    """

    size: int
    n: int
    apply: Callable[[np.ndarray], np.ndarray]
    start: np.ndarray
    shift: complex
    damped: bool
    total: int
    blocks: int = 0
    extend: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    #: The layout of its states, read where there is an ``extend``.
    layout: DofLayout = ONE_PROCESS
    #: The seed operator itself, where ``apply`` is the one without static fields.
    plain: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not self.blocks:
            object.__setattr__(self, "blocks", 2 if self.damped else 1)

    def dimensions(self, nev: int) -> tuple[int, int]:
        """``(nev, ncv)``: ``nev`` clamped to the operator, and the subspace size."""
        nev = max(1, min(nev, self.total - 2))
        return nev, min(self.total, max(2 * nev + 1, MIN_SUBSPACE))

    def without_static(self) -> SeedOperator:
        """This operator with its static fields, ``k = 0``, mapped to zero."""
        once, s = self.apply, self.shift

        def apply(y: np.ndarray) -> np.ndarray:
            z = once(y)
            return z + s * once(z)

        return dataclasses.replace(self, apply=apply, plain=once)

    def pairs(
        self, theta: np.ndarray, vectors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Wavenumbers ``(m,)`` and eigenvectors ``(n, m)`` of eigenpairs of `apply`.

        Args:
            theta: Eigenvalues of `apply`, ``(m',)``; zeros are dropped.
            vectors: Their eigenvectors, ``(size, m')``.
        """
        keep = np.abs(theta) > 0
        if self.extend is not None:
            keep &= self._held_in_field(vectors)
        theta, vectors = theta[keep], vectors[:, keep]
        if self.plain is not None:
            theta = np.array(
                [
                    _root(self, self.plain(y), t, y)
                    for t, y in zip(theta, vectors.T, strict=True)
                ],
                dtype=complex,
            )
        return self.wavenumbers(theta), vectors[: self.n]

    def _norm(self, y: np.ndarray) -> float:
        """The norm of a seed vector, over every rank."""
        n, norm = len(y) // self.blocks, self.layout.state_norm
        return math.hypot(*(norm(y[i * n : (i + 1) * n]) for i in range(self.blocks)))

    def _held_in_field(self, vectors: np.ndarray) -> np.ndarray:
        """Which ``vectors`` have a field, and not a material's unknowns alone.

        Two terms of one pole can hold opposite loads: an eigenvector at the pole
        that is no mode.
        """
        norm = self.layout.state_norm
        keep = [norm(y[: self.n]) > _NO_FIELD * self._norm(y) for y in vectors.T]
        return np.array(keep, dtype=bool)

    def wavenumbers(self, theta: np.ndarray) -> np.ndarray:
        """The wavenumbers at nonzero eigenvalues ``theta`` of `apply`."""
        s = self.shift
        return s + 1 / theta if self.damped else np.sqrt(s * s + 1 / theta)


def _root(
    seed: SeedOperator, image: np.ndarray, value: complex, y: np.ndarray
) -> complex:
    r"""The eigenvalue of ``seed.plain`` at the eigenpair ``(value, y)`` of its `apply`.

    One of the two roots of :math:`\theta (1 + \sigma \theta) = v`, those of the
    wavenumbers :math:`k` and :math:`\sigma^2 / k`: the one that fits ``y`` and its
    ``image`` by ``seed.plain``.
    """
    s = seed.shift
    root = np.sqrt(1 + 4 * s * value + 0j)
    # the larger of the two without cancellation, the other from their product
    far = -(1 + (root if root.real >= 0 else -root)) / (2 * s)
    roots = far, -value / (s * far)
    return min(roots, key=lambda t: seed._norm(image - t * y))  # noqa: SLF001


def seed_operator(op: EigenOperator, project) -> SeedOperator:
    """The seed operator of ``op`` (``T(sigma)`` prepared) and the projection."""
    free = op.free
    n = len(free)
    s = op.shift

    mass = op.seed_mass
    damped = op.seed_damped
    if op.rational_terms:
        return _rational_operator(op, project)
    if not damped:
        size = n

        def apply(y):
            return project(op.solve(-mass(y)))

        start = project(free.astype(complex))
    else:
        size = 2 * n

        def apply(y):
            # [P a; y1 + s P a]: equal to [P a; P(y1 + s a)] where P y1 = y1,
            # which holds for every Krylov vector from the projected start,
            # and both map into that set
            y1, y2 = y[:n], y[n:]
            a = -op.solve(mass(y2 + s * y1) + op.seed_damping(y1))
            pa = project(a)
            return np.concatenate([pa, y1 + s * pa])

        x0 = project(free.astype(complex))
        start = np.concatenate([x0, s * x0])
    total = size
    if op.numbering is not None:
        total = op.numbering.total * (2 if damped else 1)
    return SeedOperator(size, n, apply, start, s, damped, total)


@dataclasses.dataclass(frozen=True)
class _Fraction:
    """One unknown ``w = scale A x / (k - pole)`` of a dispersive material.

    ``term`` is the index of its ``A`` among the rational terms, ``part`` where it lies
    in a seed vector, ``weight`` what it adds to the load of the shift solve.
    """

    term: int
    pole: complex
    weight: complex
    part: slice


def _rational_operator(op: EigenOperator, project) -> SeedOperator:
    """`seed_operator` with a dispersive material's terms kept whole."""
    free, layout = op.free, op.layout
    n, s = len(free), op.shift
    norms = op.norms[3:]
    terms = [
        (t, r, abs(s) / (norms[i] or 1.0))
        for i, t in enumerate(op.nonpolynomial)
        if (r := t.rational) is not None
    ]
    noise = np.random.default_rng(1).standard_normal(n)
    probe = np.where(free, noise, 0).astype(complex)
    rows: list = []  # a material's own rows; every rank keeps whole states
    for t, _, _ in terms:
        whole = op.numbering is not None or layout.comm is not None
        rows.append(slice(None) if whole else np.flatnonzero(op.product(t, probe)))
    fractions: list[_Fraction] = []
    size = 2 * n
    for i, (_, r, scale) in enumerate(terms):
        length = n if isinstance(rows[i], slice) else len(rows[i])
        for p, q in zip(r.poles, r.residues, strict=True):
            part = slice(size, size + length)
            fractions.append(_Fraction(i, p, q / (scale * (s - p)), part))
            size += length

    def images(x: np.ndarray) -> list[np.ndarray]:
        """``scale A x`` of each term, a state on its rows."""
        return [
            scale * layout.exchange(op.product(t, x))[rows[i]]
            for i, (t, _, scale) in enumerate(terms)
        ]

    def apply(y: np.ndarray) -> np.ndarray:
        y1, y2 = y[:n], y[n : 2 * n]
        load = op.seed_mass(y2 + s * y1) + op.seed_damping(y1)
        for t, r, _ in terms:
            if r.slope:
                load = load + r.slope * op.product(t, y1)
        held = np.zeros(n, dtype=complex)
        for f in fractions:
            held[rows[f.term]] += f.weight * y[f.part]
        a = project(-op.solve(load - layout.state_load(held)))
        out = np.empty(size, dtype=complex)
        out[:n], out[n : 2 * n] = a, y1 + s * a
        image = images(a)
        for f in fractions:
            out[f.part] = (image[f.term] - y[f.part]) / (s - f.pole)
        return out

    def extend(k: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.empty((size, len(k)), dtype=complex)
        for j, kj in enumerate(k):
            out[:n, j], out[n : 2 * n, j] = x[:, j], kj * x[:, j]
            image = images(x[:, j])
            for f in fractions:
                out[f.part, j] = image[f.term] / (kj - f.pole)
        return out

    start = extend(np.array([s]), project(free.astype(complex))[:, None])[:, 0]
    blocks, total = 1, size
    if op.numbering is not None:
        blocks = 2 + len(fractions)
        total = op.numbering.total * blocks
    return SeedOperator(size, n, apply, start, s, True, total, blocks, extend, layout)
