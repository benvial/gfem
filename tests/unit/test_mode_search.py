"""The mode search on stub operators: selection, twins and the gap set.

`ModeSearch.find` runs on an operator with no mesh: its eigen solver returns
fixed Ritz pairs and its refinement maps a seed to a chosen mode, so the
selection's twin, guard and gap-set decisions show directly.
"""

import dataclasses
import logging
import math

import numpy as np
import pytest

import gfem
from gfem._eigen.reach import GapSet
from gfem._eigen.refine import Refined
from gfem._eigen.search import (
    _ASIDES,
    _Q_FLOOR,
    ModeSearch,
    _in_span,
    _Looked,
    _on_shift,
    _searched,
)
from gfem._eigen.seed import SeedBoundReached
from gfem._linalg.layout import ONE_PROCESS


@dataclasses.dataclass
class _Stub:
    """An operator that only holds its shift; damped, so no real snap."""

    shift: complex
    nonpolynomial: tuple = ()
    rational_terms: tuple = ()
    rough_seed = frozen = False
    layout = ONE_PROCESS
    seed_damped = True
    general = False
    scale = 1e-3

    def reshift(self, k, **_):
        self.shift = k


def _search(n_modes, refine, ritz, vectors) -> ModeSearch:
    """A search with default options whose seed solve returns ``(ritz, vectors)``."""
    options = gfem.SolverOptions()
    return ModeSearch(
        n_modes=n_modes,
        target=8e9,
        eigen_tolerance=options.eigen_tolerance,
        max_refine_iterations=options.max_refine_iterations,
        cluster_rtol=options.cluster_rtol,
        laws=False,
        eigen_solver=lambda *_, **__: (ritz, vectors),
        crowding=lambda: None,
        refine=refine,
    )


def test_a_vector_in_the_span_of_a_degenerate_cluster_is_a_duplicate():
    # any combination of a cluster's accepted members is that cluster again,
    # also at 45 degrees from each (overlap 0.71 with either)
    a, b, c = np.eye(3, dtype=complex)

    def mode(x, k=1.0):
        return Refined(k, x, 1e-12, 0, True)

    accepted = [mode(a), mode(b)]
    assert _in_span(mode((a + 1j * b) / math.sqrt(2)), accepted, 1e-6)
    assert _in_span(mode(3 * a), accepted, 1e-6)
    assert not _in_span(mode(c), accepted, 1e-6)
    assert not _in_span(mode((a + c) / math.sqrt(2)), accepted, 1e-6)
    # the same field at another frequency is another mode
    assert not _in_span(mode(a, k=1.1), accepted, 1e-6)


def _twin_find(n_modes, outside=0.36):
    """`ModeSearch.find` with seeds at 12.2 (e0) and 13.8 (e2), the shift at 12.5.

    The operator has a degenerate mode at 12 (span of e0, e1) and one at 14
    (e2). The frozen seed solve gave one Ritz value for the degenerate pair.
    The seed at 13.8 refined away from its own shift lands on the pair's
    eigenspace with ``outside`` (36 %) of its norm outside the accepted
    member's span: in the span by the 0.9 test, yet that part is the twin
    (lossy-wall mirrored cavity).
    """
    e0, e1, e2, _ = np.eye(4, dtype=complex)
    landed = math.sqrt(1 - outside**2) * e0 + outside * e1

    def refine(op, seed, x, **_):
        if seed == 13.8 and op.shift != 13.8:
            k, v = 12.0, landed
        else:
            pair = x[:2].copy()
            if np.linalg.norm(pair) > 0.5 * np.linalg.norm(x):
                k, v = 12.0, np.concatenate([pair / np.linalg.norm(pair), [0, 0]])
            else:
                k, v = 14.0, e2
        return Refined(complex(k), v, 0.0, 1, converged=True)

    ritz = np.array([12.2, 13.8], dtype=complex)
    search = _search(n_modes, refine, ritz, np.stack([e0, e2], axis=1))
    return search.find(_Stub(12.5), None, 12.5, guard=True, polish_isolated=False)


def test_a_wandered_pair_reaching_out_of_the_span_gives_the_twin():
    # before, the pair was dropped and the set skipped the twin for 14
    found = _twin_find(n_modes=2)
    assert found.ks == [12.0, 12.0]
    assert abs(np.vdot(found.modes[0].x, found.modes[1].x)) < 1e-12
    assert found.guard.k == 14.0


def test_a_twin_refined_almost_onto_its_partner_is_kept():
    # round-off picks the direction a twin is refined to. At 1e-3 off its partner
    # it was dropped as a duplicate, and the set skipped a mode without a word:
    # 1.5 % of the searches 1e-9 beside a mode, in a cell with two exact pairs
    found = _twin_find(n_modes=2, outside=1e-3)
    assert found.ks == [12.0, 12.0]
    # the part outside is formed to round-off over 1e-3, about 1e-13
    assert abs(np.vdot(found.modes[0].x, found.modes[1].x)) < 1e-11


def test_a_twin_that_refinement_turns_back_onto_its_partner_is_taken_again():
    # refining the small part outside takes a step, and the step turned it back
    # into the span (overlap 0.95) in about 3 of 10 cases
    e0, e1 = np.eye(2, dtype=complex)
    back = 0.95 * e0 + math.sqrt(1 - 0.95**2) * e1
    answers = [
        Refined(12.0 + 0j, v, 0.0, 1, converged=True)
        for v in (e0, e0 + 1e-3 * e1, back)
    ]

    def refine(_op, seed, x, **_):
        if answers:
            return answers.pop(0)
        return Refined(complex(seed), x, 0.0, 0, converged=True)

    ritz = np.array([12.0, 12.0], dtype=complex)
    search = _search(2, refine, ritz, np.stack([e0, e1], axis=1))
    found = search.find(_Stub(12.0), None, 12.5, guard=False, polish_isolated=False)
    assert found.ks == [12.0, 12.0]
    # the part outside is formed to round-off over 0.3
    assert abs(np.vdot(found.modes[0].x, found.modes[1].x)) < 1e-14


def test_a_neighbours_share_in_a_duplicate_is_no_twin():
    # a neighbour 2e-6 away leaves the same share (3e-4) in every refinement: one
    # step shows that it stays, and no more are spent
    e0, e1 = np.eye(2, dtype=complex)
    steps = []

    def refine(_op, seed, _x, **_):
        steps.append(seed)
        return Refined(12.0 + 0j, e0 + 3e-4 * e1, 0.0, 1, converged=True)

    ritz = np.array([12.0, 12.0], dtype=complex)
    search = _search(1, refine, ritz, np.stack([e0, e1], axis=1))
    accepted = [Refined(12.0 + 0j, e0, 0.0, 1, converged=True)]
    duplicate = Refined(12.0 + 0j, e0 + 3e-4 * e1, 0.0, 1, converged=True)
    assert search._distinct(_Stub(12.0), duplicate, accepted, 12.5, dropped=[]) is None
    assert len(steps) == 1


def test_round_off_beside_an_accepted_mode_is_no_twin():
    # the largest share measured on duplicates of a simple mode is 2e-6
    assert _twin_find(n_modes=2, outside=2e-6).ks == [12.0, 14.0]


def test_a_guard_pair_reaching_out_of_the_span_gives_the_twin():
    # after the count is met the same landing gives the guard mode: the twin
    found = _twin_find(n_modes=1)
    assert found.ks == [12.0]
    assert found.guard.k == 12.0
    assert abs(np.vdot(found.modes[0].x, found.guard.x)) < 1e-12


def _find_on_a_mode(target, spectrum):
    """The modes found, and the shifts of the seed solves.

    A seed solve whose shift lies on a mode gives the second of the two close modes
    (the one 3e-3 after the other) as its neighbour again: round-off of the mode on
    the shift covers the difference between the two. Elsewhere it gives them all.
    """
    spectrum = np.asarray(spectrum, dtype=complex)
    vectors = np.eye(len(spectrum), dtype=complex)
    shifts = []

    def seeds(op, *_, **__):
        shifts.append(op.shift)
        taken = np.arange(len(spectrum))
        if np.any(np.abs(spectrum - op.shift) <= 1e-9 * abs(op.shift)):
            second = 1 + int(np.argmin(np.abs(np.diff(spectrum) - 3e-3)))
            taken[second] -= 1
        return spectrum[taken], vectors[:, taken]

    def refine(_op, seed, x, **_):
        return Refined(complex(seed), x, 0.0, 1, converged=True)

    search = _search(3, refine, None, None)
    search = dataclasses.replace(search, eigen_solver=seeds)
    found = search.find(_Stub(target), None, target, guard=False, polish_isolated=False)
    return [k.real for k in found.ks], shifts


@pytest.mark.parametrize("off", [0.0, 1e-10, -1e-8])
def test_two_close_modes_are_kept_with_the_target_on_a_mode(off):
    # an air box 10 x 10.005 x 9 mm with the target on its 21.2023 GHz mode: one of
    # the two modes at 22.4056 and 22.4189 GHz was left out for one farther away
    target = 10.0 * (1 + off)
    ks, shifts = _find_on_a_mode(target, [10.0, 20.0, 20.003, 21.0])
    assert ks == [10.0, 20.0, 20.003]
    assert shifts == [target, target * (1 + _ASIDES[0])]


def test_the_shift_moved_off_a_mode_does_not_land_on_another():
    beside = 10.0 * (1 + _ASIDES[0])
    ks, shifts = _find_on_a_mode(10.0, [10.0, beside, beside + 3e-3, 21.0])
    assert ks == [10.0, beside, beside + 3e-3]
    assert shifts == [10.0, beside, 10.0 * (1 + _ASIDES[1])]


def test_a_target_off_the_modes_takes_one_seed_solve():
    ks, shifts = _find_on_a_mode(10.1, [10.0, 20.0, 20.003, 21.0])
    assert ks == [10.0, 20.0, 20.003]
    assert shifts == [10.1]


@pytest.mark.parametrize("damped", [True, False])
def test_a_pair_lies_on_the_shift_within_round_off_of_a_solve(damped):
    op = _Stub(10.0)
    op.seed_damped = damped
    assert _on_shift(op, np.array([12.0, 10.0 * (1 + 1e-7)], dtype=complex))
    assert not _on_shift(op, np.array([12.0, 10.0 * (1 + 1e-5)], dtype=complex))
    assert not _on_shift(op, np.array([], dtype=complex))


def _stub_find():
    """`ModeSearch.find` on a stub operator: seeds at 10 and 13, the target at 11.4.

    The seed at 10 is far from the shift; its first refinement wanders to
    12.6 (nearer the seed at 13: lost) and is kept, and its retry at its own
    Ritz value gives 10. The count of one is then met by 12.6 and 10 is cut;
    the seed at 13 gives 13 after the count.
    """
    basis = np.eye(4, dtype=complex)

    def refine(op, seed, x, **_):
        if seed == 10 and op.shift != 10:
            k, v = 12.6, basis[:, 2]
        else:
            k, v = seed, x
        return Refined(complex(k), v, 0.0, 1, converged=True)

    ritz = np.array([10.0, 13.0], dtype=complex)
    search = _search(1, refine, ritz, basis[:, :2])
    return search.find(_Stub(11.4), None, 11.4, guard=True, polish_isolated=False)


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("fastest", [math.inf, 0.02])
def test_a_region_counts_as_searched_only_where_the_solves_have_looked(fastest, static):
    # random solves at the target and at shifts above it, against points all over
    # the region where a mode would be nearer the target than `r`
    rng = np.random.default_rng(1)
    verdicts = []
    for _ in range(200):
        r = rng.uniform(0.05, 1.2)
        looked = []
        for shift in (1.0, *rng.uniform(1, 2, rng.integers(0, 2))):
            # the last pair lies this far from the shift, on either side
            far = (rng.uniform(0.3, 1.5) * r + shift - 1) * rng.choice([-1, 1])
            looked.append(_Looked.of(shift + np.array([far]), shift, static=static))
        re = rng.uniform(max(1 - r, 1e-2), 1 + r, 2000)
        im = rng.uniform(0, 1, 2000) * np.minimum(re / (2 * _Q_FLOOR), fastest)
        z = re + 1j * im
        rank = [abs(z - s.shift) ** (1 if static else 2) for s in looked]
        if not static:
            rank = [value / abs(z) for value in rank]
        held = [v <= s.reach for v, s in zip(rank, looked, strict=True)]
        # 1e-3: the function takes a reach as that much larger, at the most
        near = [v <= s.reach * (1 + 1e-3) for v, s in zip(rank, looked, strict=True)]
        verdict = _searched(looked, 1.0, r, fastest)
        verdicts.append(verdict)
        if verdict:
            assert np.any(near, axis=0).all()
        elif np.any(held, axis=0).all():
            # the points may all miss a sliver that the edge has: more reach holds it
            more = [dataclasses.replace(s, reach=1.1 * s.reach) for s in looked]
            assert _searched(more, 1.0, r, fastest)
    assert 20 < sum(verdicts) < 180  # both answers are tried


def test_gap_set_holds_cut_modes_and_the_guard():
    found = _stub_find()
    assert found.ks == [12.6]
    assert found.guard.k == 10  # the nearest mode cut off
    # every converged distinct pair: the mode, the cut one, the one found after
    np.testing.assert_array_equal(found.gaps.pool, [12.6, 10, 13])
    np.testing.assert_array_equal(found.gaps.ritz, [10, 13])
    assert found.gaps.guard == found.guard.k
    assert found.gaps.gap(12.6) == pytest.approx(0.4 / 13)
    # the guard alone is a neighbour
    alone = GapSet(np.array([12.6 + 0j]), found.guard.k, found.gaps.ritz)
    assert alone.gap(12.6) == pytest.approx(2.6 / 12.6)


# --- the seed solve records ------------------------------------------------------


def _seed_records(caplog):
    return [
        r
        for r in caplog.records
        if r.name == "gfem.solver" and getattr(r, "attempt", None) is not None
    ]


def _identity(_op, seed, x, **_):
    return Refined(complex(seed), x, 0.0, 1, converged=True)


def test_each_seed_solve_logs_one_record_so_a_retry_shows(caplog):
    # the first attempt returns one pair for two modes: the search retries
    # with twice the pairs and gets both
    basis = np.eye(4, dtype=complex)
    asked = []

    def solver(_op, _project, nev, **_):
        asked.append(nev)
        if len(asked) == 1:
            return np.array([10.0 + 0j]), basis[:, :1]
        return np.array([10.0, 13.0], dtype=complex), basis[:, :2]

    search = dataclasses.replace(_search(2, _identity, None, None), eigen_solver=solver)
    caplog.set_level(logging.INFO, logger="gfem.solver")
    found = search.find(_Stub(11.4), None, 11.4, guard=False, polish_isolated=False)
    assert found.ks == [10.0, 13.0]
    records = _seed_records(caplog)
    assert [
        (r.problem, r.attempt, r.pairs, r.returned, r.modes, r.wanted, r.bound)
        for r in records
    ] == [
        ("eigenmode", 1, asked[0], 1, 1, 2, False),
        ("eigenmode", 2, asked[1], 2, 2, 2, False),
    ]
    assert asked[1] == 2 * asked[0]
    assert records[0].levelno == logging.INFO
    assert records[1].getMessage() == (
        f"eigenmode seed solve 2: {asked[1]} pairs asked, 2 returned, "
        "2 of 2 modes selected"
    )


def test_a_seed_solve_at_its_restart_bound_logs_the_bound(caplog):
    basis = np.eye(4, dtype=complex)

    def solver(*_, **__):
        raise SeedBoundReached(
            np.array([10.0 + 0j]), basis[:, :1], restarts=5, applies=9
        )

    search = dataclasses.replace(_search(1, _identity, None, None), eigen_solver=solver)
    caplog.set_level(logging.INFO, logger="gfem.solver")
    search.find(_Stub(11.4), None, 11.4, guard=False, polish_isolated=False)
    (record,) = _seed_records(caplog)
    assert record.bound is True
    assert record.getMessage().endswith(
        "1 returned, 1 of 1 modes selected, restart bound reached"
    )


def test_no_seed_solve_record_is_built_when_the_logger_is_off(monkeypatch):
    from gfem._linalg import report

    monkeypatch.setattr(report.LOGGER, "isEnabledFor", lambda _level: False)
    monkeypatch.setattr(
        report.LOGGER,
        "info",
        lambda *_, **__: pytest.fail("a record was built while off"),
    )
    _stub_find()
