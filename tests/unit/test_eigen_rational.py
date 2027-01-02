r"""The rational form of a dispersive material's factor (`gfem._eigen.rational`)."""

import numpy as np
import pytest

from gfem._eigen import operator
from gfem._eigen.operator import NonPolynomial, with_rational
from gfem._eigen.rational import fit
from gfem._eigen.seed import SeedOperator

SIGMA = 0.7
#: Points of the region between the fit's samples, as wavenumbers.
INSIDE = SIGMA * np.array([0.13, 0.91 + 0.04j, 1.37 + 0.21j, 2.83 + 0.6j])
#: Ten times the error `fit` accepts at its samples, relative to the factor's median.
CLOSE = 1e-6


def lorentz(k):
    """k^2 chi(k), with a resonance inside the region."""
    return k**2 * 1.3 / (0.9**2 - k**2 + 0.05j * k)


def drude(k):
    return -(k**2) * 2.1 / (k**2 - 0.03j * k)


@pytest.mark.parametrize("value", [lorentz, drude])
def test_a_rational_factor_is_reproduced(value):
    out = fit(value, SIGMA)
    assert out is not None
    exact = value(INSIDE)
    np.testing.assert_allclose(out(INSIDE), exact, atol=CLOSE * np.median(abs(exact)))


def test_the_poles_are_the_law_s_own():
    """k0^2 - k^2 + i g k = 0 at k = i g / 2 +- sqrt(k0^2 - g^2 / 4)."""
    out = fit(lorentz, SIGMA)
    root = np.sqrt(0.9**2 - 0.05**2 / 4)
    exact = np.array([0.025j - root, 0.025j + root])
    for p in exact:
        assert np.min(np.abs(np.array(out.poles) - p)) < 1e-6


def test_a_logarithm_is_close_enough_to_rational():
    """The wideband Debye law's, whose branch points lie off the region."""

    def value(k):
        return k**2 * np.log((50 + 1j * k) / (1e-3 + 1j * k))

    out = fit(value, SIGMA)
    assert out is not None
    exact = value(INSIDE)
    np.testing.assert_allclose(out(INSIDE), exact, atol=CLOSE * np.median(abs(exact)))


def test_a_branch_cut_through_the_region_is_refused():
    """No few poles stand for it."""
    assert fit(lambda k: np.sqrt(k - (1.1 + 0.3j) * SIGMA + 0j), SIGMA) is None


def test_a_zero_factor_has_no_poles():
    out = fit(lambda _: 0.0, SIGMA)
    assert out.poles == ()
    assert out(1.0) == 0


def _term(name):
    """A dispersive material's factor, with a pole."""
    return NonPolynomial(
        name, None, lambda k: 1 / (k - 2j), lambda k: -1 / (k - 2j) ** 2, 1, False, True
    )


class _Comm:
    """One rank of two: ``bcast`` hands over what rank 0 sent."""

    def __init__(self, rank, sent):
        self.rank, self.sent = rank, sent

    def bcast(self, value, root):
        assert root == 0
        if self.rank == 0:
            self.sent.append(value)
        return self.sent[0]


def test_every_rank_takes_the_fits_of_rank_zero(monkeypatch):
    """Two fits of one factor differ by round-off, and the operator must not."""
    made, sent = [], []
    terms = [_term("law"), _term("port")]
    monkeypatch.setattr(
        operator, "fit", lambda value, k: made.append(k) or fit(value, k)
    )
    first, second = (
        with_rational(terms, 1.0, frozen=frozenset({"port"}), comm=_Comm(rank, sent))
        for rank in (0, 1)
    )
    assert len(made) == 1
    assert first[0].rational is second[0].rational is not None
    assert first[1].rational is second[1].rational is None


def _seed(k, s, rng):
    """A seed operator on random vectors with eigenvalues ``1 / (k - s)``."""
    n = len(k)
    basis = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    inverse = np.linalg.inv(basis)
    block = np.diag(1 / (k - s))
    block[0, 1] = 1.0  # the first two, static, are one double root

    def apply(y):
        return basis @ (block @ (inverse @ y))

    return SeedOperator(n, n, apply, np.ones(n, complex), s, True, n), basis


def test_the_operator_without_static_fields_has_the_same_modes():
    """On either side of ``s^2 / k``, the wavenumber its eigenvalue also stands for."""
    s, rng = 0.7, np.random.default_rng(3)
    k = np.array([0, 0, 0.2 + 0.05j, 0.6, 0.9 + 0.1j, 2.5, 1.9j, -0.65, s**2 / 0.9])
    plain, basis = _seed(k, s, rng)
    modes = slice(2, None)
    out = plain.without_static()
    value = k / (k - s) ** 2
    for j in range(2, len(k)):
        # round-off times the condition number of the random basis, below 1e3
        np.testing.assert_allclose(
            out.apply(basis[:, j]), value[j] * basis[:, j], atol=1e-10
        )
    found, vectors = out.pairs(value[modes], basis[:, modes])
    np.testing.assert_allclose(found, k[modes], rtol=1e-9)
    np.testing.assert_array_equal(vectors, basis[:, modes])
    # twice: the two static fields are a double root
    static = basis[:, :2] @ np.ones(2)
    np.testing.assert_allclose(out.apply(out.apply(static)), 0, atol=1e-10)
