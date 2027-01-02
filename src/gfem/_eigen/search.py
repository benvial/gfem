"""The eigen mode search: seeds near the target, refined into found modes.

`ModeSearch.find` runs the seed solves at the target on an injected eigen
solver (`EigenSolver`: ARPACK or SLEPc, chosen by the eigenmode rule), each
attempt asking for twice as many pairs as the last; refines the seeds
nearest the target (`gfem._eigen.refine`), drops static, mirror,
longitudinal and below-cutoff port pairs (`ModeSearch.below_cutoff`),
refines far seeds again at their own Ritz value and twins of a degenerate
pair the seed solve missed; checks that no nearly converged pair is
skipped; polishes the isolated modes (`gfem._eigen.adjoint.polish`); and
snaps a lossless problem's ``k`` real.
It raises `EigenmodeConvergenceError` with the reasons, and returns the
modes, the guard mode and the gap set as `FoundModes`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Protocol

import numpy as np
import scipy.constants as const

from gfem import _mpi, _progress
from gfem._eigen.adjoint import polish
from gfem._eigen.operator import EigenOperator
from gfem._eigen.reach import GapSet, ModeReach, _close
from gfem._eigen.refine import TRUSTED, Refined, refine
from gfem._eigen.seed import MIN_SUBSPACE, STATIC_RESTARTS, SeedBoundReached
from gfem._engine.port_term import PortTermRefusalError
from gfem._linalg import report
from gfem._linalg.layout import ONE_PROCESS, DofLayout
from gfem._text import complex_hertz, hertz
from gfem.errors import EigenmodeConvergenceError, LinearSolverConvergenceError

__all__ = ["EigenSolver", "FoundModes", "ModeSearch", "cover_top"]

#: Seeds with Re k at or below this fraction of the shift are the curl-curl
#: null space, a lossy medium's relaxation modes (Re k = 0), mirror roots or
#: a conductor's linearization cluster (Re k near -sigma), not resonances. A
#: second-order absorbing wall's cluster lies near Re k = 2 sigma: this test
#: keeps it, and only the distance to the target ranks the modes ahead of it.
_STATIC = 1e-6
#: A pair with more than this share of its background-weighted electric
#: energy in a perfectly matched layer is a mode of the layer, not of the
#: device: dropped like a static pair (on a leaky guide the physical modes
#: measured shares up to 0.24, the layer's modes 0.70 and up).
_PML_SHARE = 0.5
#: A converged pair of a law model whose curl energy is at most this fraction
#: of its electric energy (`EigenOperator.curl_ratio`) is a gradient field at
#: a zero of eps(omega), a longitudinal mode: dropped like a static pair
#: (round-off reaches it only below k h_max ~ 3e-6,
#: transverse modes measured 0.55 and up).
_LONGITUDINAL = 1e-4
#: The phase of a field from one unknown to the next along an element's longest edge
#: (`ModeSearch.phase`) above which the mesh cannot hold it: fewer than four unknowns
#: per wavelength. Measured on a sphere at order 2, modes within 0.1 % of the exact ones
#: have 0.8 to 2.0, the members of a crowd 2.4 to 17.
_UNRESOLVED = math.pi / 2
#: A refined mode closer than this many eigen tolerances (relative, and at
#: least ``SolverOptions.cluster_rtol``) to accepted modes, with this much of
#: its norm in their span, is one of them again.
_DUPLICATE = 10.0
_OVERLAP = 0.9
#: A duplicate with more than this fraction of its norm outside the span
#: landed on a degenerate eigenspace: that part is refined as the twin the
#: seed solve may not have returned (a frozen seed solve gives one Ritz
#: value for a pair). Refinement on a factorization at the pair's own value
#: leaves round-off to pick the direction in the pair's plane, whatever the
#: seed was: of real vectors, a share of ``2 / pi`` times this value lands
#: nearer the accepted member and would be dropped with its mode. Duplicates of
#: a simple mode reach 2e-6 (flat cells at order 3); one above 1e-5
#: would cost a refinement step, not a mode. What is left at 1e-5 is
#: still a vector good to about 1e-4.
_TWIN = 1e-5
#: A part outside below this before and after a refinement step is the share of a
#: close neighbour that every refinement leaves in a duplicate (3e-4 measured from
#: a mode 2e-6 away). The step turns a twin in a random direction, so that it comes
#: out below this in 0.6% of cases, and twice in a row in 4e-5 of them.
_NEIGHBOUR = 1e-2
#: How often the part outside is taken and refined at most. Each refinement step
#: turns it in a new random direction, in the span (`_OVERLAP`) in about 3 of 10
#: cases (``2 / pi * asin(sqrt(1 - _OVERLAP**2))`` of real vectors): 12 in a row
#: have a chance of 3e-7.
_TURNS = 12
#: Ritz values this close (relative) are one multiple eigenvalue. The seed
#: solver returns an arbitrary basis of its eigenspace, as nearly parallel as
#: round-off makes it: the seeds are orthonormalized, or two members would
#: overlap like one mode refined twice. Round-off also splits the multiple
#: Ritz value: by up to 3e-8 for a frozen nonlinear seed at its 1e-3 seed
#: tolerance.
_MULTIPLE = 1e-6
#: A seed that needs correction steps is refined on a new factorization at
#: its own Ritz value when the current shift would contract its error by
#: less than this per step (the shift is nearer another Ritz value: residual
#: inverse iteration would drift to that mode).
_CONTRACTION = 0.5
#: Arnoldi runs, each asking for twice as many pairs as the last, before
#: too few modes near the target is an error.
_ATTEMPTS = 3
#: The most times the seed solve of a law kept whole is asked for twice as many
#: pairs, so that no mode nearer the target lies behind them (`ModeSearch._wider`).
_WIDER_ATTEMPTS = 3
#: The points taken on the edge of the region those pairs must fill (`_searched`).
_EDGE_POINTS = 101
#: The shift lies on a mode when it is this close to it (relative, in ``k^2``, or
#: ``k`` for a damped operator). The seed operator's eigenvalue there is about 1e6
#: times the others or more, and the error of each shift solve, relative to that
#: one, is this much larger relative to them: up to order 1 at round-off's distance.
#: The solver can then return two close modes as two mixtures of them, which refine
#: to one of the two, or leave one out.
_ON_MODE = 1e-6
#: How far (relative) the seed solve's shift is then moved off the mode: its
#: eigenvalue is at most some thousand times the others. What is selected is still
#: measured from the target. The first that lies on no mode is used: they are on
#: both sides and of unlike sizes, so that modes at even distances do not meet them
#: all.
_ASIDES = (1e-3, -1.6e-3, 2.7e-3)
#: A wave port model's coverage search: the Q floor, the lowest Q whose
#: resonances it certifies it found (ports damp a mode by its own radiation,
#: so a root of Q down to about 2 is a resonance of the device).
_Q_FLOOR = 2.0
#: The coverage certificate's radius margin: a frozen seed lies off its
#: mode's root, and measured up to 0.29 of the strip's half height beyond the
#: certificate radius in the strip's far corners.
_COVER_MARGIN = 1.3
#: The coverage search's first seed solve asks for at least this many pairs
#: (the subspace is at least 20 anyway).
_COVER_NEV = 9
#: Arnoldi runs of the coverage search, each asking for twice as many pairs as
#: the last, before an uncovered strip is an error (the densest trapped-mode
#: disc measured needs three).
_COVER_ATTEMPTS = 4

#: Arnoldi tolerance of a nonlinear problem's frozen seeds. Their roots are
#: off the true ones by the freeze error anyway (small for a conductor,
#: whose seeds reach backward error 1e-8 to 1e-4 now that the projection
#: fixes its potential on the wall; up to 18 % for a second-order
#: absorbing wall) and every seed is refined, so converging them further
#: only spends shift solves. The linearization
#: cluster's solves are avoided by asking for few pairs (see the nev comment
#: in the forward pass), not by this tolerance.
_SEED_TOLERANCE = 1e-3
#: ``|v^H A u - conj(u^H A v)|`` below this times ``|A| |u| |v|`` for ``K``
#: and ``M``: a Hermitian (lossless) Bloch problem, whose eigenvalues are real.
_HERMITIAN = 1e-12


class EigenSolver(Protocol):
    """A seed solve: up to ``nev`` eigenpairs ``(k, x)`` nearest ``op.shift``.

    `gfem._eigen.arpack.shift_invert` or `gfem._eigen.slepc.shift_invert`
    with its options bound. ``project`` is the divergence-free projection
    and ``tol`` the Arnoldi tolerance; it may raise `SeedBoundReached`
    instead of returning. Beside a law kept whole it is also given the restart bound
    ``restarts`` and ``static``, whether static fields count as pairs.
    """

    def __call__(
        self,
        op: EigenOperator,
        project,
        nev: int,
        *,
        tol: float,
        restarts: int | None = None,
        static: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclasses.dataclass(frozen=True)
class FoundModes:
    """What a mode search found.

    Attributes:
        modes: The ``n_modes`` modes, nearest the target first, snapped real
            on a lossless problem.
        guard: The guard mode, or ``None`` when none was asked for or no
            seed gave one.
        gaps: The gap set of the modes: the pool, the guard mode's ``k`` and
            the Ritz values.
        reach: The modes' mode-field reach (`ModeReach`): their cluster
            labels at ``SolverOptions.cluster_rtol``, the failed polishes
            and which modes are isolated, on the snapped ``k``.
        anti_bound: The ``k`` of the converged roots dropped below a wave
            port mode's cutoff (`ModeSearch.below_cutoff`), each once.
        crowd: The indices of the ``modes`` whose field the mesh cannot follow
            (`ModeSearch.phase`).
        covered: Whether the seed solves of a law kept whole have looked everywhere
            a mode would be nearer the target (`_searched`).
    """

    modes: list[Refined]
    guard: Refined | None
    gaps: GapSet
    reach: ModeReach
    anti_bound: tuple[complex, ...] = ()
    crowd: tuple[int, ...] = ()
    covered: bool = True

    @property
    def ks(self) -> list[complex]:
        """The modes' ``k``."""
        return [m.k for m in self.modes]

    @property
    def labels(self) -> np.ndarray:
        """The modes' cluster labels (`ModeReach.labels`)."""
        return self.reach.labels

    @property
    def polish_failed(self) -> np.ndarray:
        """Whether each mode's polish failed (`ModeReach.polish_failed`)."""
        return self.reach.polish_failed


def cover_top(sigma: float) -> float:
    r"""The wavenumber up to which a Floquet face's order table is built.

    The coverage search's disc has radius at least :math:`m h/2`
    (`_COVER_MARGIN`, :math:`h = \sigma/(2 Q_\text{floor})` the strip's
    height) around :math:`\sigma + i h/2` and grows with the modes' own spread.
    The table is built at :math:`\sigma + h`, beyond that least reach: a mode
    farther above the target meets, past the table's last order, the face's
    Robin term alone.
    """
    return sigma * (1 + 1 / (2 * _Q_FLOOR))


@dataclasses.dataclass(frozen=True)
class ModeSearch:
    """The search for the ``n_modes`` modes nearest a target.

    Attributes:
        n_modes: ``Eigenmode.n_modes``.
        target: ``Eigenmode.target``, Hz (for messages).
        eigen_tolerance: ``SolverOptions.eigen_tolerance``.
        max_refine_iterations: ``SolverOptions.max_refine_iterations``.
        cluster_rtol: ``SolverOptions.cluster_rtol``.
        laws: Whether a region holds a permittivity law: only then can a
            converged pair be a longitudinal mode (`_longitudinal`).
        eigen_solver: The seed solve.
        crowding: The seed-bound error's diagnosis line, or ``None``; called
            only when that error is raised.
        refine: Mode refinement (`gfem._eigen.refine.refine`).
        polish: Mode polishing (`gfem._eigen.adjoint.polish`).
        layer_energy: The layer and total energies of a solve-space vector,
            over every rank (`gfem._engine.eigen.layer_energy`): the
            selection drops a mode of a perfectly matched layer
            (`_in_layer`). ``None`` without a layer.
        below_cutoff: Whether a requested wave port mode is below its
            cutoff at a real wavenumber per file unit: the selection drops
            a converged root there that is real (an anti-bound root, its
            field growing into the port's guide) or grows in time (its
            mirror), `_anti_bound`. ``None`` without wave ports.
        phase: The two integrals of a solve-space vector's phase per unknown, over
            every rank (`gfem._engine.eigen.element_phase`): in a dispersive model a
            vector above `_UNRESOLVED` is a wave the mesh cannot hold (`_crowded`).
            ``None`` without a dispersive material.
        eps_vanishes: Whether a law's permittivity is zero at a wavenumber per file
            unit: a longitudinal mode lies there. ``None``: the curl ratio alone
            tells one.
    """

    n_modes: int
    target: float
    eigen_tolerance: float
    max_refine_iterations: int
    cluster_rtol: float
    laws: bool
    eigen_solver: EigenSolver
    crowding: Callable[[], str | None]
    refine: Callable[..., Refined] = refine
    polish: Callable[..., Refined] = polish
    layer_energy: Callable[[np.ndarray], np.ndarray] | None = None
    below_cutoff: Callable[[float], bool] | None = None
    phase: Callable[[np.ndarray], np.ndarray] | None = None
    eps_vanishes: Callable[[complex], bool] | None = None

    def find(
        self,
        eop: EigenOperator,
        project,
        sigma: float,
        *,
        guard: bool,
        polish_isolated: bool,
    ) -> FoundModes:
        """The ``n_modes`` modes, the guard mode, the gap set, and failed polishes.

        Seed solves at the target (each attempt asking for twice as many
        pairs as the last) and the selection of their refined pairs
        (`_select`). A seed solve that stops at its restart bound ends the
        attempts: its converged pairs are selected, and a wider retry would
        converge none. ``guard``: refine one mode beyond
        ``n_modes`` (``None`` when no seed gave one). With
        ``polish_isolated``, each isolated mode is polished (`_polish`)
        on the factors the search leaves, before a lossless problem's ``k``
        are snapped real; ``polish_failed`` flags the modes whose polish
        failed (kept unpolished). ``project`` is the divergence-free
        projection the eigen solver applies.

        Raises:
            EigenmodeConvergenceError: Fewer than ``n_modes`` modes
                converged, or the modes found would skip a pair that nearly
                converged (`_skipped`).
            LinearSolverConvergenceError: A shift solve of an iterative
                linear solver did not converge.
        """
        # stage notes only: how many seed solves and refinements a search
        # takes is not known in advance
        with _progress.task(_progress.MODE_SEARCH) as row:
            return self._find(
                eop,
                project,
                sigma,
                guard=guard,
                polish_isolated=polish_isolated,
                row=row,
            )

    def _find(
        self,
        eop: EigenOperator,
        project,
        sigma: float,
        *,
        guard: bool,
        polish_isolated: bool,
        row: _progress.ProgressRow,
    ) -> FoundModes:
        """`find`, its stages noted on the mode search's ``row``."""
        n_modes = self.n_modes
        dropped: list[complex] = []
        # the roots dropped below a port mode's cutoff, over every attempt
        anti_bound: list[complex] = []
        looked: list[_Looked] = []
        if self.covers:
            modes, failed, found, pool, ritz, bound = self._cover(
                eop,
                project,
                sigma,
                guard=guard,
                dropped=dropped,
                anti_bound=anti_bound,
                row=row,
            )
        else:
            nev, seed_tolerance = self._seed_request(eop)
            modes, failed, found, pool, ritz, bound = self._attempts(
                eop,
                project,
                sigma,
                nev,
                seed_tolerance,
                guard=guard,
                dropped=dropped,
                row=row,
                looked=looked,
            )
        if bound is not None and len(modes) < n_modes:
            raise EigenmodeConvergenceError(self._seed_message(bound))
        skipped = self._skipped(modes, failed, sigma, layout=eop.layout)
        if len(modes) < n_modes or skipped:
            raise EigenmodeConvergenceError(
                self._convergence_message(eop, modes, failed, skipped, dropped)
            )
        guard_k = None if found is None else found.k
        unpolished = np.zeros(len(modes), dtype=bool)
        if polish_isolated:
            # isolation before the snap, on the unsnapped k: the stored reach
            # below is taken again after it
            gap_set = GapSet(pool, guard_k, ritz)
            pre = ModeReach.of(
                [m.k for m in modes], guard_k, gap_set, unpolished, self.cluster_rtol
            )
            modes, unpolished = self._polish(eop, modes, pre)
        lossless = _is_hermitian if eop.general else _is_real
        if not eop.seed_damped and not eop.nonpolynomial and lossless(eop):
            modes = [dataclasses.replace(m, k=m.k.real) for m in modes]
            if found is not None:
                found = dataclasses.replace(found, k=found.k.real)
            pool = pool.real.astype(complex)
        guard_k = None if found is None else found.k
        gaps = GapSet(pool, guard_k, ritz)
        reach = ModeReach.of(
            [m.k for m in modes], guard_k, gaps, unpolished, self.cluster_rtol
        )
        crowd = tuple(j for j, m in enumerate(modes) if self._crowded(m.x))
        covered = self._covered(eop, modes, sigma, looked)
        return FoundModes(modes, found, gaps, reach, tuple(anti_bound), crowd, covered)

    @property
    def covers(self) -> bool:
        """Whether the search is the coverage search (a wave port model)."""
        return self.below_cutoff is not None

    def _seed_request(self, eop: EigenOperator) -> tuple[int, float]:
        """The first seed solve's pair count and Arnoldi tolerance."""
        seed_tolerance = self.eigen_tolerance
        n_modes = self.n_modes
        # the companion problem also holds each mode's mirror root
        # -conj(k), |k + sigma| from the shift (behind its mode, about
        # 2 sigma away for a mode near the target), and pairs near
        # k = 0 about sigma away; they take slots in front of wanted
        # modes farther than that, so a damped linear seed asks for
        # twice as many pairs. A nonpolynomial problem asks for one pair
        # beyond n_modes, the guard's slot: behind the modes lies the
        # cluster of a frozen term, or the crowd at a law's pole. Either
        # costs shift solves to converge and holds no mode asked for.
        if eop.nonpolynomial:
            nev = n_modes + 1
            # a law kept whole (`EigenOperator.frozen` false) makes the seed's pairs
            # the modes themselves: converged here, they need no refinement, which
            # from a rough pair may end at a neighbour
            if eop.frozen:
                seed_tolerance = max(seed_tolerance, _SEED_TOLERANCE)
        else:
            nev = max(2 * n_modes, n_modes + 2)
            nev *= 2 if eop.seed_damped else 1
        return nev, seed_tolerance

    def _attempts(
        self,
        eop: EigenOperator,
        project,
        sigma: float,
        nev: int,
        seed_tolerance: float,
        *,
        guard: bool,
        dropped: list[complex],
        row: _progress.ProgressRow,
        looked: list[_Looked],
    ) -> tuple[
        list[Refined],
        list[Refined],
        Refined | None,
        np.ndarray,
        np.ndarray,
        SeedBoundReached | None,
    ]:
        """The seed solves at the target, each asking for twice as many pairs.

        On a target that lies on a mode (`_on_shift`) the other pairs cannot be
        relied on: they are taken from a seed solve on a shift moved off it, by the
        first of `_ASIDES` that lies on none.

        Where a law is kept whole and its static fields fill the pairs of one, the
        next is also made from a shift twice as high, and the pairs had stay. What is
        selected is measured from the target all the same. ``looked`` collects where
        these solves have looked (`_wider`).

        Ends when ``n_modes`` modes are accepted, a seed failed or a solve
        stopped at its restart bound. Returns what `_select` does, and the
        bound error when a solve reached it.
        """
        n_modes = self.n_modes
        found = None
        base = sigma  # what a shift is moved aside from
        shift = base
        had: tuple[np.ndarray, np.ndarray] | None = None
        asides = iter(_ASIDES)
        for attempt in range(1, _ATTEMPTS + 1):
            dropped.clear()
            row.note(seed_solve=f"{attempt}/{_ATTEMPTS}")
            k, vectors, seen, bound = self._seeds(
                eop, project, shift, nev, seed_tolerance
            )
            while _on_shift(eop, k):
                aside = next(asides, None)
                if aside is None:
                    break
                shift = base * (1 + aside)
                k, vectors, seen, bound = self._seeds(
                    eop, project, shift, nev, seed_tolerance
                )
            if eop.nonpolynomial and not eop.frozen and bound is None:
                k, vectors, nev = self._wider(
                    eop,
                    project,
                    sigma,
                    nev,
                    tol=seed_tolerance,
                    found=(k, vectors, seen),
                    looked=looked,
                )
            if had is not None:
                new = [j for j, z in enumerate(had[0]) if not _among(z, k)]
                k = np.append(k, had[0][new])
                vectors = np.concatenate([vectors, had[1][:, new]], axis=1)
            modes, failed, found, pool, ritz = self._select(
                eop,
                k,
                vectors,
                sigma,
                guard=guard,
                dropped=dropped,
                row=row,
            )
            report.seed_solve(
                attempt=attempt,
                pairs=nev,
                returned=len(k),
                modes=len(modes),
                wanted=n_modes,
                bound=bound is not None,
            )
            # A law's static and relaxation fields crowd at Re k = 0, as near the
            # target as it is high: below the lowest mode they fill any request, or
            # never all converge.
            static = (
                eop.nonpolynomial
                and not eop.frozen
                and bool(np.any(k.real <= _SEED_TOLERANCE * sigma))
            )
            if len(modes) == n_modes or failed or (bound is not None and not static):
                break
            nev *= 2  # too few candidates near the target: look wider
            if static:
                # from twice as high the modes come first
                base *= 2
                shift *= 2
                kept = self._candidates(eop, k, vectors, sigma, [])
                had = k[kept], vectors[:, kept]
        return modes, failed, found, pool, ritz, bound

    def _seeds(
        self,
        eop: EigenOperator,
        project,
        shift: complex,
        nev: int,
        tol: float,
        *,
        static: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, _Looked, SeedBoundReached | None]:
        r"""A seed solve at ``shift``: its pairs, and the bound error if it hit it.

        Also where it has looked. Beside a law kept whole, a solve that does not end in
        `STATIC_RESTARTS` restarts is made again without the static fields, and with
        ``static`` false it is made so at once.
        """
        if eop.shift != shift:
            # on a factorization counted for the seed (refinement reshifted it)
            eop.reshift(shift, solves=MIN_SUBSPACE)
        solve = functools.partial(self.eigen_solver, eop, project, nev, tol=tol)
        whole = bool(eop.nonpolynomial) and not eop.frozen
        if static:
            first = {"restarts": STATIC_RESTARTS} if whole else {}
            try:
                k, vectors = solve(**first)
            except SeedBoundReached as err:
                if not whole:
                    return err.k, err.vectors, _Looked(shift), err
            else:
                return k, vectors, _Looked.of(k, shift), None
        try:
            k, vectors = solve(static=False)
        except SeedBoundReached as err:
            return err.k, err.vectors, _Looked(shift, static=False), err
        return k, vectors, _Looked.of(k, shift, static=False), None

    def _wider(
        self,
        eop: EigenOperator,
        project,
        sigma: float,
        nev: int,
        *,
        tol: float,
        found: tuple[np.ndarray, np.ndarray, _Looked],
        looked: list[_Looked],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        r"""The pairs ``found`` of a law kept whole, or more of them, and how many.

        ``found`` is what `_seeds` gave: the pairs, and where it has looked. A seed
        solve returns the pairs nearest its shift in the complex plane, and a mode is
        chosen by :math:`|\mathrm{Re}\,k - \sigma|`: one that decays fast can be the
        nearest and lie behind the others. So the places where the seed solves have
        ``looked`` must hold every one where a mode would come before the last one
        asked for (`_searched`). Until they do, twice as many pairs are asked for, at
        most `_WIDER_ATTEMPTS` times: where modes crowd, no list may reach that far.
        """
        k, vectors, seen = found
        fastest = self._fastest_decay(eop)
        looked.append(seen)
        for _ in range(_WIDER_ATTEMPTS):
            seeds = self._candidates(eop, k, vectors, sigma, [])
            if len(seeds) < self.n_modes:
                break
            r = abs(k[seeds[self.n_modes - 1]].real - sigma)
            if _searched(looked, sigma, r, fastest):
                break
            nev *= 2
            more, wider, seen, bound = self._seeds(
                eop, project, eop.shift, nev, tol, static=seen.static
            )
            kept = [j for j, z in enumerate(k) if not _among(z, more)]
            k = np.append(more, k[kept])
            vectors = np.concatenate([wider, vectors[:, kept]], axis=1)
            if bound is not None:
                break
            looked[-1] = seen
        return k, vectors, nev

    def _covered(
        self,
        eop: EigenOperator,
        modes: list[Refined],
        sigma: float,
        looked: list[_Looked],
    ) -> bool:
        """Whether no mode nearer ``sigma`` than the last of ``modes`` can be missing.

        Told for a law kept whole alone, outside the coverage search.
        """
        if self.covers or not eop.nonpolynomial or eop.frozen or not modes:
            return True
        r = max(abs(m.k.real - sigma) for m in modes)
        return _searched(looked, sigma, r, self._fastest_decay(eop))

    def _fastest_decay(self, op: EigenOperator) -> float:
        r"""A bound on ``Im k`` over the modes, infinite where none is known.

        Where the only loss is the damping :math:`\gamma` of Drude and Lorentz terms,
        the energy :math:`W` of the fields and of the oscillators falls by the
        oscillators' friction alone, :math:`-\dot W \le 2 \gamma W` with the largest
        :math:`\gamma`, so that no mode decays faster than that. The poles of a law of
        such terms, which has no slope at infinity (a Debye term has one), add up to
        :math:`i \sum_j \gamma_j`, and so do the zeros, the poles of its reciprocal:
        at least the largest.
        """
        terms = op.nonpolynomial
        lossy = op.damping is not None or self.layer_energy is not None
        if lossy or op.low_rank or not all(t.material for t in terms):
            return math.inf
        laws = [t.rational for t in terms if t.rational is not None]
        if len(laws) < len(terms) or any(law.slope for law in laws):
            return math.inf
        if not _is_hermitian(op):
            return math.inf
        return max((sum(max(p.imag, 0) for p in law.poles) for law in laws), default=0)

    def _polish(
        self,
        eop: EigenOperator,
        modes: list[Refined],
        reach: ModeReach,
    ) -> tuple[list[Refined], np.ndarray]:
        """``modes`` with each isolated one polished (`polish`), and which failed.

        A mode is isolated (``reach.isolated``) when it is alone in its
        cluster, the guard mode is not in its cluster, and its relative gap
        is at least `gfem._eigen.reach.ISOLATED` (``cluster_rtol`` if
        larger). The guard mode is never
        polished. A polish that does not converge (or whose solve is not
        accepted, or whose port term is refused at an iterate) is evidence of
        a neighbour the gap set missed, such as the
        twin of a degenerate pair the seed solve never returned: the mode
        is kept as mode refinement left it and flagged, and its entry
        records it as not isolated. A
        solve never raises because of polishing.
        """
        isolated = reach.isolated
        failed = np.zeros(len(modes), dtype=bool)
        out = []
        for i, m in enumerate(modes):
            if isolated[i]:
                try:
                    m = self.polish(eop, m, float(reach.gap[i]), index=i)  # noqa: PLW2901
                except (
                    EigenmodeConvergenceError,
                    LinearSolverConvergenceError,
                    PortTermRefusalError,
                ):
                    failed[i] = True
            out.append(m)
        return out, failed

    def _select(
        self,
        op: EigenOperator,
        k: np.ndarray,
        vectors: np.ndarray,
        sigma: float,
        *,
        guard: bool = False,
        dropped: list[complex],
        row: _progress.ProgressRow,
    ) -> tuple[list[Refined], list[Refined], Refined | None, np.ndarray, np.ndarray]:
        """Refine the seeds nearest ``sigma`` until ``n_modes`` distinct ones.

        Seeds (and refined pairs) with ``Re k`` near zero or negative are the
        curl-curl null space, a lossy medium's relaxation modes, mirror
        roots or a conductor's linearization cluster, not resonances: they
        are dropped, and so is a converged longitudinal mode of a law model
        (`_longitudinal`).
        A second-order absorbing wall's cluster has ``Re k`` near ``2
        sigma``, so it is not dropped; the modes nearer the target come
        first. A seed far from the current shift whose refinement gives
        nothing to accept as its mode (see `_lost`) is refined again on a
        factorization at its own Ritz value. A converged pair that is not
        static and not in the span of the accepted modes (`_in_span`) is
        never discarded: the first refinement of such a seed is accepted
        too when it is one, so the accepted modes can outnumber
        ``n_modes``; they are sorted by distance to the target and cut. A
        pair in that span with more than `_TWIN` of its norm outside it
        landed on a degenerate eigenspace: its outside part is refined and,
        converged, is the twin the seed solve did not give.
        With ``guard``, the remaining seeds are refined (without
        refactorizing) until one more distinct mode converges: the guard
        mode, or the nearest mode cut off when there is one. It is
        best-effort: none is found when no remaining seed converges to a
        mode. A seed or converged pair of a perfectly matched layer
        (`_in_layer`) is dropped, its ``k`` recorded in ``dropped``. Each seed's
        refinement is noted on the mode search's progress ``row``.

        Returns:
            The accepted modes, nearest ``sigma`` first (at most
            ``n_modes``), the seeds that did not converge, the guard
            mode (``None`` without ``guard`` or when no seed gave one), the
            pool of the gap set (`GapSet`): the ``k`` of every converged,
            distinct pair accepted, those cut beyond ``n_modes`` included,
            and of a mode found after the count was met, nearest ``sigma``
            first; and the seeds' unrefined Ritz values (none where
            the seed solve froze a term: they are too rough).
        """
        n_modes = self.n_modes
        tolerance = self.eigen_tolerance
        seeds = self._candidates(op, k, vectors, sigma, dropped)
        layout = op.layout
        vectors = _orthonormal_multiples(k, vectors, layout=layout)
        accepted: list[Refined] = []
        failed: list[Refined] = []
        extra = None
        window = self._window()
        steps = self.max_refine_iterations

        for n, j in enumerate(seeds, 1):
            full = len(accepted) >= n_modes
            if full and not guard:
                break
            row.note(mode_refinement=f"{n}/{len(seeds)}")
            seed = complex(k[j])
            far = _contraction(seed, op.shift, k) > _CONTRACTION
            mode = self.refine(
                op,
                seed,
                vectors[:, j],
                tolerance=tolerance,
                max_iterations=steps,
                reshift=not full,
                reshift_first=far,
            )
            if (
                far
                and not full
                and (
                    _lost(
                        mode,
                        seed,
                        k,
                        sigma,
                        accepted=accepted,
                        window=window,
                        layout=layout,
                    )
                    or self._spurious(op, mode, dropped)
                )
            ):
                # a frozen seed rougher than TRUSTED, refined on a shift nearer
                # another mode, wanders where round-off takes it (onto an
                # accepted mode, a mirror root, or another seed's mode): refine
                # it again on a factorization at its own Ritz value. Where it
                # wandered may be a mode no other seed gives: it is kept
                if (
                    mode.converged
                    and mode.k.real > _STATIC * sigma
                    and not self._spurious(op, mode, dropped)
                ):
                    kept = self._distinct(op, mode, accepted, sigma, dropped=dropped)
                    if kept is not None:
                        accepted.append(kept)
                op.reshift(seed)
                mode = self.refine(
                    op,
                    seed,
                    vectors[:, j],
                    tolerance=tolerance,
                    max_iterations=steps,
                )
            if mode.k.real <= _STATIC * sigma or self._spurious(op, mode, dropped):
                continue
            if not mode.converged:
                if not full:
                    failed.append(mode)
                continue
            mode = self._distinct(op, mode, accepted, sigma, dropped=dropped)
            if mode is None:
                continue
            if full:
                extra = mode
                break
            accepted.append(mode)
        accepted.sort(key=lambda m: abs(m.k.real - sigma))
        pool = [m.k for m in accepted] + ([] if extra is None else [extra.k])
        pool.sort(key=lambda z: abs(z.real - sigma))
        ritz = [complex(k[j]) for j in seeds] if not op.rough_seed else []
        if guard and len(accepted) > n_modes:
            # nearer the target than a guard found after the count was met
            extra = accepted[n_modes]
        return (
            accepted[:n_modes],
            failed,
            extra,
            np.array(pool, dtype=complex),
            np.array(ritz, dtype=complex),
        )

    def _candidates(
        self,
        op: EigenOperator,
        k: np.ndarray,
        vectors: np.ndarray,
        sigma: float,
        dropped: list[complex],
    ) -> list[int]:
        """The seeds that can lead to a resonance, nearest ``sigma`` first.

        Neither static (`_STATIC`) nor of a perfectly matched layer (`_in_layer`, the
        ``k`` recorded in ``dropped``). Beside a law kept whole (`EigenOperator.frozen`
        false), one with ``Re k`` within `_SEED_TOLERANCE` of zero and a Q below
        `_Q_FLOOR` is a static field or a relaxation mode too, whose refinement would
        end there after several refactorizations.
        """
        whole = bool(op.nonpolynomial) and not op.frozen

        def relaxes(z: complex) -> bool:
            return (
                whole
                and z.real <= _SEED_TOLERANCE * sigma
                and 2 * _Q_FLOOR * abs(z.imag) >= z.real
            )

        seeds = [
            j
            for j in range(len(k))
            if k[j].real > _STATIC * sigma
            and not relaxes(k[j])
            and not self._in_layer(k[j], vectors[:, j], dropped)
        ]
        return sorted(seeds, key=lambda j: abs(k[j].real - sigma))

    def _cover(
        self,
        eop: EigenOperator,
        project,
        sigma: float,
        *,
        guard: bool,
        dropped: list[complex],
        anti_bound: list[complex],
        row: _progress.ProgressRow,
    ) -> tuple[
        list[Refined],
        list[Refined],
        Refined | None,
        np.ndarray,
        np.ndarray,
        SeedBoundReached | None,
    ]:
        r"""The coverage search of a wave port model.

        A resonance behind a wave port can have a Q of a few, while modes of
        port families the model does not request (trapped against the port,
        Q of hundreds) crowd the seed solve at the real target and push its
        seed out of the returned pairs. The seed solve is therefore shifted
        into the middle of the strip :math:`0 \le \mathrm{Im}\,k \le h`, :math:`h =
        \sigma / (2 Q_\text{floor})`, to :math:`\sigma_s = \sigma (1 + i / (4
        Q_\text{floor}))` (the nonpolynomial port term is frozen there), and
        asks for ``max(n_modes + 1, 9)`` pairs, twice as many each attempt, at
        most `_COVER_ATTEMPTS` times, until the farthest returned Ritz value is
        at least :math:`m \sqrt{r^2 + (h/2)^2}` from :math:`\sigma_s` (:math:`m` =
        `_COVER_MARGIN`, :math:`r` the real distance from ``sigma`` of the
        ``n_modes``-th accepted mode): every seed of a root in the
        rectangle :math:`[\sigma - r, \sigma + r] \times [0, h]` is then returned.
        Failed seeds do not end the doubling (`_skipped` judges them at the
        end). Modes above the strip are dropped, the others ranked by
        :math:`|\mathrm{Re}\,k - \sigma|` (`_select_cover`). Among the modes that crowd
        in a dispersive material (`_crowded`) nothing is certified, and the search
        ends with the ``n_modes`` modes.

        Raises:
            EigenmodeConvergenceError: The strip is not certified covered
                after the attempts, or a seed solve stopped at its restart
                bound with ``n_modes`` modes accepted.
        """
        n_modes = self.n_modes
        h = sigma / (2 * _Q_FLOOR)
        shift = complex(sigma, h / 2)
        nev = max(n_modes + 1, _COVER_NEV)
        seed_tolerance = max(self.eigen_tolerance, _SEED_TOLERANCE)
        bound = None
        memo: list[_Outcome] = []
        for attempt in range(1, _COVER_ATTEMPTS + 1):
            if eop.shift != shift:
                try:
                    eop.reshift(shift, solves=MIN_SUBSPACE)
                except PortTermRefusalError as refusal:
                    raise EigenmodeConvergenceError(
                        self._seed_shift_message(eop, refusal)
                    ) from refusal
            dropped.clear()
            row.note(seed_solve=f"{attempt}/{_COVER_ATTEMPTS}")
            try:
                k, vectors = self.eigen_solver(eop, project, nev, tol=seed_tolerance)
            except SeedBoundReached as err:
                bound = err
                k, vectors = err.k, err.vectors
            modes, failed, found, pool, ritz = self._select_cover(
                eop,
                k,
                vectors,
                sigma,
                shift=shift,
                h=h,
                guard=guard,
                dropped=dropped,
                anti_bound=anti_bound,
                memo=memo,
                row=row,
            )
            report.seed_solve(
                attempt=attempt,
                pairs=nev,
                returned=len(k),
                modes=len(modes),
                wanted=n_modes,
                bound=bound is not None,
            )
            if bound is not None:
                if len(modes) >= n_modes:
                    raise EigenmodeConvergenceError(
                        f"{self._seed_message(bound)}\nThe modes found are not "
                        "certified to be the nearest ones: the strip of decay "
                        "rates they lie in is not covered."
                    )
                break  # nothing wider to ask for: the count raises
            if len(modes) < n_modes and len(k) < nev:
                break  # the operator has no more pairs: the count raises
            if len(modes) == n_modes:
                reach = max(abs(m.k.real - sigma) for m in modes)
                need = _COVER_MARGIN * math.hypot(reach, h / 2)
                if (
                    len(k) < nev
                    or float(np.max(np.abs(k - shift), initial=0)) >= need
                    # no number of pairs covers a crowd
                    or any(self._crowded(m.x) for m in modes)
                ):
                    break
            if attempt == _COVER_ATTEMPTS:
                if failed and len(modes) < n_modes:
                    break  # the count's message names the seeds that failed
                raise EigenmodeConvergenceError(
                    self._uncovered_message(eop, h, attempt)
                )
            nev *= 2
        return modes, failed, found, pool, ritz, bound

    def _seed_shift_message(
        self, op: EigenOperator, refusal: PortTermRefusalError
    ) -> str:
        """Why the solve raises when the port term cannot be set at the seed shift."""
        c = const.c / op.scale / (2 * math.pi)
        return (
            f"Eigenmode's seed search near {hertz(self.target)} starts at the "
            f"complex frequency {complex_hertz(refusal.k * c)}, "
            f"where {refusal.label} cannot follow its port mode: move "
            "Eigenmode.target away from the port mode's cutoff."
        )

    def _uncovered_message(self, op: EigenOperator, h: float, attempts: int) -> str:
        """Why the solve raises when the strip is not covered after ``attempts``."""
        c = const.c / op.scale / (2 * math.pi)
        return (
            f"Eigenmode's seed search near {hertz(self.target)} could not cover "
            f"the modes of decay rate up to {hertz(h * c)} (Im f) nearest the "
            f"target after {attempts} attempts: more modes of other families "
            "lie there than the seed solves can list; lower n_modes or move "
            "target."
        )

    def _select_cover(
        self,
        op: EigenOperator,
        k: np.ndarray,
        vectors: np.ndarray,
        sigma: float,
        *,
        shift: complex,
        h: float,
        guard: bool,
        dropped: list[complex],
        anti_bound: list[complex],
        memo: list[_Outcome],
        row: _progress.ProgressRow,
    ) -> tuple[list[Refined], list[Refined], Refined | None, np.ndarray, np.ndarray]:
        """`_select` of the coverage search: the seeds within the certificate radius.

        Seeds are refined nearest the seed ``shift`` first; once ``n_modes``
        are accepted, a seed beyond the certificate radius (`_COVER_MARGIN`
        times the hypotenuse of the ``n_modes``-th mode's distance from
        ``sigma`` and half the strip height ``h``) is not refined. A seed met
        in an earlier attempt (the same frozen Ritz value and vector, in
        ``memo``) replays its outcome through the acceptance checks. A far
        seed is refined on a factorization at its own Ritz value at once, a
        near one on the current one; a port term refusal at either loses the
        seed. Modes above the strip, ``Im k > h``, are dropped.
        """
        n_modes = self.n_modes
        tolerance = self.eigen_tolerance
        seeds = [
            j
            for j in range(len(k))
            if k[j].real > _STATIC * sigma
            and not self._in_layer(k[j], vectors[:, j], dropped)
        ]
        seeds.sort(key=lambda j: abs(k[j] - shift))
        layout = op.layout
        vectors = _orthonormal_multiples(k, vectors, layout=layout)
        accepted: list[Refined] = []
        failed: list[Refined] = []
        steps = self.max_refine_iterations
        replayed: set[int] = set()

        def refined(j: int) -> Refined:
            seed = complex(k[j])
            if _contraction(seed, op.shift, k) > _CONTRACTION:
                try:
                    op.reshift(seed)
                except PortTermRefusalError as refusal:
                    return Refined(
                        seed, vectors[:, j], math.inf, 0, False, None, refusal
                    )
            return self.refine(
                op,
                seed,
                vectors[:, j],
                tolerance=tolerance,
                max_iterations=steps,
            )

        for n, j in enumerate(seeds, 1):
            seed = complex(k[j])
            if len(accepted) >= n_modes:
                # r only shrinks as modes are accepted: a seed beyond the radius
                # now stays beyond it
                reach = sorted(abs(m.k.real - sigma) for m in accepted)[n_modes - 1]
                if abs(seed - shift) > _COVER_MARGIN * math.hypot(reach, h / 2):
                    continue
            row.note(mode_refinement=f"{n}/{len(seeds)}")
            earlier = next(
                (
                    o
                    for o in memo
                    if id(o) not in replayed and o.matches(seed, vectors[:, j], shift)
                ),
                None,
            )
            if earlier is None:
                earlier = _Outcome(seed, vectors[:, j].copy(), refined(j))
                memo.append(earlier)
            replayed.add(id(earlier))
            mode = earlier.mode
            if mode.k.real <= _STATIC * sigma or self._spurious(
                op, mode, dropped, anti_bound
            ):
                continue
            if not mode.converged:
                failed.append(mode)
                continue
            if mode.k.imag > h:
                continue
            kept = self._distinct(
                op,
                mode,
                accepted,
                sigma,
                dropped=dropped,
                anti_bound=anti_bound,
                ceiling=h,
            )
            if kept is not None:
                accepted.append(kept)
        accepted.sort(key=lambda m: abs(m.k.real - sigma))
        pool = [m.k for m in accepted]
        ritz = [complex(k[j]) for j in seeds] if not op.rough_seed else []
        extra = accepted[n_modes] if guard and len(accepted) > n_modes else None
        return (
            accepted[:n_modes],
            failed,
            extra,
            np.array(pool, dtype=complex),
            np.array(ritz, dtype=complex),
        )

    def _spurious(
        self,
        op: EigenOperator,
        mode: Refined,
        dropped: list[complex],
        anti_bound: list[complex] | None = None,
    ) -> bool:
        """Whether ``mode`` is no resonance: longitudinal, in the layer or below cutoff.

        The rejection of a refined pair that is no resonance: a longitudinal
        mode of a law model (`_longitudinal`), a converged pair of a perfectly
        matched layer (`_in_layer`, its ``k`` recorded in ``dropped``) and,
        given the list ``anti_bound``, a converged root below a wave port mode's
        cutoff (`_anti_bound`, its ``k`` recorded there).
        """
        return (
            self._longitudinal(op, mode)
            or self._crossed(op, mode)
            or (mode.converged and self._in_layer(mode.k, mode.x, dropped))
            or (anti_bound is not None and self._anti_bound(mode, anti_bound))
        )

    def _distinct(
        self,
        op: EigenOperator,
        mode: Refined,
        accepted: list[Refined],
        sigma: float,
        *,
        dropped: list[complex],
        anti_bound: list[complex] | None = None,
        ceiling: float | None = None,
    ) -> Refined | None:
        """``mode`` if it is not a duplicate of the ``accepted`` modes, or its twin.

        A converged pair in the span of the accepted modes is a duplicate
        unless its part outside the span is more than round-off: then it landed
        on a degenerate eigenspace whose twin the seed solve missed, and that
        part, refined, is the twin (``None`` if it does not converge to a mode
        no accepted one spans, or has ``Im k`` above ``ceiling``). A small part
        is rough and needs a refinement step, which can turn it back towards the
        accepted member: the part outside is then taken again, up to `_TURNS`
        times, unless it stays as small as a neighbour's share (`_NEIGHBOUR`).
        """
        layout = op.layout
        window = self._window()
        if not _in_span(mode, accepted, window, layout=layout):
            return mode
        twin, before = mode, 1.0
        for _ in range(_TURNS):
            rest, share = _outside(twin, accepted, window, layout=layout)
            if share <= _TWIN or max(share, before) <= _NEIGHBOUR:
                return None
            before = share
            twin = self.refine(
                op,
                twin.k,
                rest,
                tolerance=self.eigen_tolerance,
                max_iterations=self.max_refine_iterations,
                reshift=False,
            )
            if (
                not twin.converged
                or twin.k.real <= _STATIC * sigma
                or self._spurious(op, twin, dropped, anti_bound)
            ):
                return None
            if not _in_span(twin, accepted, window, layout=layout):
                beyond = ceiling is not None and twin.k.imag > ceiling
                return None if beyond else twin
        return None

    def _crossed(self, op: EigenOperator, mode: Refined) -> bool:
        """Whether ``mode`` is a converged root whose refinement crossed a cut.

        A Floquet order's term continues its band analytically only between
        two openings: the root of a refinement that started on one side of an
        opening and converged on the other belongs to neither band. Its
        ``k`` and the cut join ``op.crossed``, once per root.
        """
        if mode.cut is None or not mode.converged:
            return False
        if not any(_close(mode.k, k, 1e-3) for k, _, _ in op.crossed):
            op.crossed.append((complex(mode.k), *mode.cut))
        return True

    def _longitudinal(self, op: EigenOperator, mode: Refined) -> bool:
        """Whether ``mode`` is a converged longitudinal mode of a law model.

        A gradient field at a zero of a law's eps(omega): its curl energy
        is at most `_LONGITUDINAL` of its electric energy
        (`EigenOperator.curl_ratio`). One ``K`` apply; never on a
        model without a law, where eps has no zero.
        """
        if not self.laws or not mode.converged:
            return False
        if self.eps_vanishes is not None and not self.eps_vanishes(mode.k):
            return False  # a small particle's plasmon has little curl too
        return op.curl_ratio(mode.k, mode.x) <= _LONGITUDINAL

    def _crowded(self, x: np.ndarray) -> bool:
        """Whether the field ``x`` oscillates faster than the mesh can follow.

        Such vectors belong to the crowd of modes at an accumulation point of a
        dispersive model. Never without a dispersive material.
        """
        if self.phase is None:
            return False
        slope, size = self.phase(x)
        return slope > _UNRESOLVED**2 * size

    def _anti_bound(self, mode: Refined, anti_bound: list[complex]) -> bool:
        """Whether ``mode`` is a converged root below a wave port mode's cutoff.

        On the outgoing branch, below a requested port mode's cutoff at ``Re
        k`` (`below_cutoff`), a real root (to the duplicate window) is an
        anti-bound root and one with ``Im k < 0`` its mirror, growing in
        time; neither is a resonance. A root there that decays in time is
        one, and is kept. Its ``k`` joins ``anti_bound`` unless one there is
        within 1e-3. Never without wave ports.
        """
        if self.below_cutoff is None or not mode.converged:
            return False
        k = mode.k
        if abs(k.imag) > self._window() * abs(k) and k.imag > 0:
            return False
        if not self.below_cutoff(k.real):
            return False
        if not any(_close(k, other, 1e-3) for other in anti_bound):
            anti_bound.append(complex(k))
        return True

    def _in_layer(self, k: complex, x: np.ndarray, dropped: list[complex]) -> bool:
        """Whether the pair ``(k, x)`` is a mode of the layer.

        It holds more than `_PML_SHARE` of its energy in the layer. Its ``k``
        joins ``dropped`` unless one there is within 1e-3 (one mode met
        as a seed and again refined). Never without a layer.
        """
        if self.layer_energy is None:
            return False
        parts = self.layer_energy(x)
        if not parts[0] > _PML_SHARE * parts[1]:
            return False
        if not any(_close(k, other, 1e-3) for other in dropped):
            dropped.append(complex(k))
        return True

    def _window(self) -> float:
        """Relative distance in ``k`` within which two refined pairs can be one mode."""
        return max(_DUPLICATE * self.eigen_tolerance, self.cluster_rtol)

    def _skipped(
        self,
        accepted: list[Refined],
        failed: list[Refined],
        sigma: float,
        *,
        layout: DofLayout = ONE_PROCESS,
    ) -> list[Refined]:
        """The unconverged pairs that the accepted modes may have skipped.

        A pair that stopped within `TRUSTED` of an eigenpair, nearer the
        target than the farthest accepted mode and outside the span of the
        accepted modes, is a mode the set would silently leave out. Rougher
        pairs (members of a linearization cluster) are not modes.
        """
        if len(accepted) < self.n_modes:
            return []  # the count already raises
        reach = max(abs(m.k.real - sigma) for m in accepted)
        window = self._window()
        return [
            m
            for m in failed
            if m.error <= TRUSTED
            and abs(m.k.real - sigma) < reach
            and not _in_span(m, accepted, window, layout=layout)
        ]

    def _convergence_message(
        self,
        op: EigenOperator,
        accepted: list[Refined],
        failed: list[Refined],
        skipped: list[Refined] | None = None,
        dropped: list[complex] | None = None,
    ) -> str:
        """Why the solve raises: too few modes, or ``skipped`` (see `_skipped`).

        ``dropped`` holds the ``k`` of the pairs the selection dropped as
        modes of a perfectly matched layer.
        """
        c = const.c / op.scale / (2 * math.pi)
        target = hertz(self.target)
        tolerance = (
            f"backward error {self.eigen_tolerance:g} (SolverOptions.eigen_tolerance)"
        )
        if skipped:
            farthest = hertz(accepted[-1].k.real * c)  # sorted by distance
            head = (
                f"Eigenmode found {len(accepted)} mode(s) near {target} to "
                f"{tolerance}, the farthest at {farthest}, but a pair "
                "nearer the target did not converge: the modes found would "
                "skip it."
            )
        else:
            head = (
                f"Eigenmode found {len(accepted)} of the {self.n_modes} "
                f"requested mode(s) near {target} to {tolerance}."
            )
        lines = [head, *(_unconverged_line(m, c) for m in (skipped or failed))]
        if dropped:
            lines.append(
                f"  dropped: {len(dropped)} pair(s) with more than half "
                "their electric energy in the perfectly matched layer (modes of "
                "the layer, not of the device)."
            )
        lines.append(
            "Remedies: move Eigenmode.target closer to the wanted modes; loosen "
            "SolverOptions.eigen_tolerance or raise max_refine_iterations; for a "
            "mode with Q below about 2, find the resonance from a gfem.Driven "
            "sweep instead."
        )
        return "\n".join(lines)

    def _seed_message(self, bound: SeedBoundReached) -> str:
        """Why the solve raises after a seed solve stopped at its restart bound.

        Between the head and the remedies, the line of ``crowding`` (a
        region crowded with modes at the target), when it gives one: a
        diagnosis only.
        """
        target = self.target
        head = (
            f"Eigenmode's seed solve near {hertz(target)} did not converge in "
            f"{bound.restarts} restarts ({bound.applies} shift solves): the modes "
            "there are closer together than their linewidth, so the nearest ones "
            "cannot be told apart."
        )
        lines = [head]
        crowding = self.crowding()
        if crowding is not None:
            lines.append(crowding)
        lines.append(
            "Remedies: move Eigenmode.target where the modes are separated (away "
            "from a lossy resonance); find overlapping resonances from a "
            "gfem.Driven sweep; raise eps_max_it in SolverOptions.petsc_options "
            "(SLEPc) only if the modes are known to be separated."
        )
        return "\n".join(lines)


@dataclasses.dataclass
class _Outcome:
    """A seed of the coverage search and what its refinement gave.

    A later attempt's seed with the same frozen Ritz value and vector replays
    the ``mode`` instead of refining again.
    """

    seed: complex
    vector: np.ndarray
    mode: Refined

    def matches(self, seed: complex, vector: np.ndarray, shift: complex) -> bool:
        """Whether ``(seed, vector)`` is this seed again."""
        if abs(seed - self.seed) > 1e-2 * abs(seed - shift) + 1e-9 * abs(seed):
            return False
        overlap = abs(np.vdot(self.vector, vector))
        return bool(
            overlap >= 0.95 * np.linalg.norm(self.vector) * np.linalg.norm(vector)
        )


@dataclasses.dataclass(frozen=True)
class _Looked:
    r"""Where a seed solve has looked: up to its last pair.

    It ranks a pair :math:`k` by the distance :math:`|k - s|` from its shift, or,
    without ``static`` fields, by :math:`|k - s|^2 / |k|`
    (`gfem._eigen.seed.SeedOperator.without_static`). ``reach`` is the largest value
    among its pairs.
    """

    shift: complex
    reach: float = 0.0
    static: bool = True

    @classmethod
    def of(cls, k: np.ndarray, shift: complex, *, static: bool = True) -> _Looked:
        """Where the solve that gave the pairs ``k`` has looked."""
        rank = cls(shift, static=static).rank(k)
        return cls(shift, float(np.max(rank, initial=0)), static)

    def rank(self, k: np.ndarray) -> np.ndarray:
        """What the solve ranks ``k`` by, the least first."""
        away = np.abs(k - self.shift)
        return away if self.static else away**2 / np.abs(k)

    def holds(self, k: np.ndarray) -> np.ndarray:
        """Which of ``k`` the solve would have given."""
        return self.rank(k) <= self.reach * (1 + _SEED_TOLERANCE)


def _searched(looked: list[_Looked], sigma: float, r: float, fastest: float) -> bool:
    r"""Whether the seed solves have ``looked`` everywhere nearer ``sigma`` than ``r``.

    Such a mode has :math:`|\mathrm{Re}\,k - \sigma| \le r`, a quality factor of
    `_Q_FLOOR` at least and :math:`\mathrm{Im}\,k` of ``fastest`` at most.
    The top and bottom edges of this region are enough: for a real shift and at a
    fixed :math:`\mathrm{Re}\,k`, whether a solve holds a place (`_Looked`) is the
    sign of a convex function of :math:`(\mathrm{Im}\,k)^2`, so what lies between two
    places held is held. Next to :math:`\mathrm{Re}\,k = 0` lie static fields alone.
    """
    low = max(sigma - r, _SEED_TOLERANCE * sigma)
    real = np.linspace(low, sigma + r, _EDGE_POINTS)
    edge = real + 1j * np.minimum(real / (2 * _Q_FLOOR), fastest)
    held = [s.holds(edge) & s.holds(real) for s in looked]
    return bool(np.all(np.any(held, axis=0)))


def _among(z: complex, k: np.ndarray) -> bool:
    """Whether ``z`` is one of the wavenumbers ``k``, to `_MULTIPLE`."""
    return bool(np.any(abs(k - z) <= _MULTIPLE * abs(z)))


def _on_shift(op: EigenOperator, k: np.ndarray) -> bool:
    """Whether one of the pairs ``k`` lies on the operator's shift (`_ON_MODE`).

    The same answer on every rank.
    """
    s = op.shift
    apart, scale = (k - s, s) if op.seed_damped else (k * k - s * s, s * s)
    on = bool(np.any(np.abs(apart) <= _ON_MODE * abs(scale)))
    return _mpi.agree_any(op.layout.comm, flag=on)


def _contraction(seed: complex, shift: complex, ritz: np.ndarray) -> float:
    """Residual inverse iteration's error ratio per step for ``seed``.

    ``|seed - shift|`` over the distance from ``shift`` to the nearest other
    Ritz value: the component of that mode grows unless the ratio is below 1.
    The static fields at :math:`k = 0` count as a Ritz value.
    """
    others = ritz[np.abs(ritz - seed) > _MULTIPLE * abs(seed)]
    # the projection keeps the static fields out of the seed solve, not out
    # of the seed: one that is not exactly divergence-free (a lossy cell
    # whose loss varies in space) carries a part of them, which a shift
    # nearer 0 than the seed amplifies at each refinement step
    others = np.append(others, 0.0)
    nearest = float(np.min(np.abs(others - shift)))
    return abs(seed - shift) / nearest if nearest > 0 else math.inf


def _orthonormal_multiples(
    k: np.ndarray, vectors: np.ndarray, *, layout: DofLayout = ONE_PROCESS
) -> np.ndarray:
    """``vectors`` with each multiple Ritz value's vectors orthonormalized.

    Any basis of a multiple eigenvalue's eigenspace is as good a set of
    seeds; an orthonormal one keeps its members apart under `_in_span`.
    The vectors are states, orthonormal over ``layout``'s owned DOFs.
    """
    out = vectors
    done = np.zeros(len(k), dtype=bool)
    for j in range(len(k)):
        if done[j]:
            continue
        members = np.flatnonzero(np.abs(k - k[j]) <= _MULTIPLE * abs(k[j]))
        done[members] = True
        if len(members) > 1:
            if out is vectors:
                out = vectors.copy()
            out[:, members] = layout.state_qr(vectors[:, members])
    return out


def _same(
    a: Refined, b: Refined, window: float, *, layout: DofLayout = ONE_PROCESS
) -> bool:
    """Whether ``a`` and ``b`` are one mode: near in ``k``, parallel in ``x``."""
    if abs(a.k - b.k) > window * abs(b.k):
        return False
    norm = layout.state_norm
    overlap = abs(layout.state_inner(a.x, b.x)) / (norm(a.x) * norm(b.x))
    return overlap > _OVERLAP


def _in_span(
    mode: Refined,
    accepted: list[Refined],
    window: float,
    *,
    layout: DofLayout = ONE_PROCESS,
) -> bool:
    """Whether ``mode`` is a combination of accepted modes: a duplicate.

    The norm of its projection on the span of the accepted modes within
    ``window`` (relative) of its ``k`` exceeds `_OVERLAP` of its own. Against
    the span, not each mode: any vector of a degenerate cluster's eigenspace
    is a duplicate, also one at 45 degrees from two accepted members.
    The modes are states, their products ``layout``'s.
    """
    near = [a.x for a in accepted if abs(mode.k - a.k) <= window * abs(a.k)]
    if not near:
        return False
    basis = layout.state_qr(np.stack(near, axis=1))
    inside = np.linalg.norm(layout.state_gram(basis, mode.x))
    return bool(inside > _OVERLAP * layout.state_norm(mode.x))


def _outside(
    mode: Refined,
    accepted: list[Refined],
    window: float,
    *,
    layout: DofLayout = ONE_PROCESS,
) -> tuple[np.ndarray, float]:
    """``mode``'s part outside the span of the accepted modes near its ``k``.

    Normalized, with its share of ``mode``'s norm. A share up to `_TWIN` is
    round-off of a duplicate of a simple mode (up to 2e-6 measured), not a
    twin (0.36 to 0.94 on the lossy-wall mirrored cavity). The modes are
    states, their products ``layout``'s.
    """
    near = [a.x for a in accepted if abs(mode.k - a.k) <= window * abs(a.k)]
    if not near:
        return mode.x, 0.0
    basis = layout.state_qr(np.stack(near, axis=1))
    rest = mode.x - basis @ layout.state_gram(basis, mode.x)
    norm = layout.state_norm(rest)
    share = norm / layout.state_norm(mode.x)
    return (rest / norm if norm else rest), float(share)


def _unconverged_line(mode: Refined, c: float) -> str:
    """The line of a seed that did not converge, or was lost to a port refusal.

    ``c``: file-unit wavenumber to hertz.
    """
    refusal = mode.refusal
    if refusal is None:
        return (
            f"  not converged: {hertz(mode.k.real * c)}, best backward "
            f"error {mode.error:.3g} after {mode.iterations} refinement steps"
        )
    return (
        f"  lost: {hertz(mode.k.real * c)}, an iterate at complex frequency "
        f"{complex_hertz(refusal.k * c)} left the range where "
        f"{refusal.label} can follow its port mode"
    )


def _lost(
    mode: Refined,
    seed: complex,
    ritz: np.ndarray,
    sigma: float,
    *,
    accepted: list[Refined],
    window: float,
    layout: DofLayout = ONE_PROCESS,
) -> bool:
    """Whether ``seed``'s refinement gave nothing to accept as its mode.

    It did not converge, converged to a static or mirror root, converged
    nearer another of the ``ritz`` values than ``seed`` (that seed's mode,
    which would take this one's place), or converged to an accepted mode
    the seed is not near.
    """
    if not mode.converged or mode.k.real <= _STATIC * sigma:
        return True
    others = ritz[np.abs(ritz - seed) > _MULTIPLE * abs(seed)]
    if len(others) and np.min(np.abs(others - mode.k)) < abs(mode.k - seed):
        return True
    return any(
        _same(mode, other, window, layout=layout) and not _close(seed, other.k, window)
        for other in accepted
    )


def _is_real(op: EigenOperator) -> bool:
    """Whether ``K`` and ``M`` are real: a lossless, undamped problem."""
    probe = np.where(op.free, np.random.default_rng(1).standard_normal(len(op.free)), 0)
    kx, _, mx = op.parts(probe.astype(complex))
    # a real matrix gives a real load on any rank's DOFs: every rank must agree
    real = not kx.imag.any() and not mx.imag.any()
    return _mpi.agree_all(op.layout.comm, flag=real)


def _is_hermitian(op: EigenOperator) -> bool:
    """Whether ``K`` and ``M`` are Hermitian: a lossless Bloch problem.

    A Bloch-phased ``K`` is complex even when lossless (`_is_real` never
    holds): two random complex probes ``u``, ``v`` test ``|v^H A u -
    conj(u^H A v)| <= _HERMITIAN |A| |u| |v|`` for ``K`` and ``M``, each rank its
    own part of them.
    """
    rng = np.random.default_rng(1)
    n = len(op.free)
    u, v = (
        np.where(op.free, rng.standard_normal(n) + 1j * rng.standard_normal(n), 0)
        for _ in range(2)
    )
    ku, _, mu = op.parts(u)
    kv, _, mv = op.parts(v)
    nk, _, nm, *_ = op.norms
    size = np.linalg.norm(u) * np.linalg.norm(v)
    hermitian = all(
        abs(np.vdot(v, au) - np.conj(np.vdot(u, av))) <= _HERMITIAN * norm * size
        for au, av, norm in ((ku, kv, nk), (mu, mv, nm))
    )
    # a loss may lie on one rank alone
    return _mpi.agree_all(op.layout.comm, flag=hermitian)
