r"""A nonpolynomial factor as a rational function of the wavenumber.

A dispersive material's factor :math:`\theta(k)` is rational (Drude, Lorentz and
Debye terms, their inverses) or close to it away from a branch cut (the logarithm
of a wideband Debye law). `fit` writes it as

.. math:: \theta(k) \approx c_0 + c_1 k + \sum_j \frac{q_j}{k - p_j}

around a wavenumber. With each pole's partial fraction as an unknown of its own,
the eigenvalue problem is linear in :math:`k` with no freeze (`gfem._eigen.seed`):
its eigenpairs are those of the true operator, wherever they lie in the region of
the fit.

The poles come from the AAA algorithm (Nakatsukasa, Sète and Trefethen, SIAM J.
Sci. Comput. 40, A1494, 2018), the coefficients from a least-squares fit on them.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable

import numpy as np
from scipy.interpolate import AAA

__all__ = ["Rational", "fit"]

#: The region of the fit, in units of the wavenumber it is made at: real parts, and
#: imaginary parts. A passive law's poles lie at a positive imaginary part, inside it
#: or not. No search looks past a Q of 2, whose imaginary part is a quarter of the
#: real one.
_REAL = (0.05, 3.0)
_IMAG = (-0.05, 1.0)
#: Samples along each of the region's two directions.
_SAMPLES = (40, 9)
#: The error a fit may have at any sample, relative to the factor there or to its
#: median size, whichever is larger. A seed is converged to 1e-3 and then refined on
#: the true factor, so this only has to lie far below that.
_ACCEPTED = 1e-7
#: AAA stops at this error, relative to the largest sample.
_AAA_RTOL = 1e-13
#: The most poles: each costs the seed solve one more block of unknowns.
_MOST_POLES = 20
#: A pole farther than this many wavenumbers is a polynomial's, which the fit has.
_FAR = 1e3
#: A pole whose fraction stays below this share of the factor's median size over the
#: region is round-off.
_NEGLIGIBLE = 1e-11


@dataclasses.dataclass(frozen=True)
class Rational:
    r""":math:`c_0 + c_1 k + \sum_j q_j / (k - p_j)`.

    Attributes:
        constant: :math:`c_0`.
        slope: :math:`c_1`.
        poles: :math:`p_j`, per file unit.
        residues: :math:`q_j`.
    """

    constant: complex
    slope: complex
    poles: tuple[complex, ...]
    residues: tuple[complex, ...]

    def __call__(self, k: np.ndarray) -> np.ndarray:
        """The value at the wavenumbers ``k``."""
        k = np.asarray(k, dtype=complex)
        out = self.constant + self.slope * k
        for p, q in zip(self.poles, self.residues, strict=True):
            out = out + q / (k - p)
        return out


def fit(value: Callable[[complex], complex], sigma: float) -> Rational | None:
    """The rational form of ``value`` around the wavenumber ``sigma``.

    ``None`` where no fit of at most `_MOST_POLES` poles is within `_ACCEPTED`: the
    factor is not close to rational there.
    """
    x = np.linspace(*_REAL, _SAMPLES[0])
    y = np.linspace(*_IMAG, _SAMPLES[1])
    z = (x[:, None] + 1j * y).ravel()  # k / sigma
    with np.errstate(all="ignore"):
        f = np.array([complex(value(complex(p))) for p in sigma * z])
    finite = np.isfinite(f)
    z, f = z[finite], f[finite]
    if len(z) < len(finite) // 2:
        return None
    size = float(np.median(np.abs(f)))
    if size == 0:
        size = float(np.max(np.abs(f)))
    if size == 0:
        return Rational(0j, 0j, (), ())
    with warnings.catch_warnings():
        # its error is checked below, whether or not it says that it converged
        warnings.simplefilter("ignore", RuntimeWarning)
        poles = AAA(z, f, rtol=_AAA_RTOL, max_terms=_MOST_POLES + 1).poles()
    poles = np.asarray(poles, dtype=complex)
    poles = poles[np.isfinite(poles) & (np.abs(poles) < _FAR)]
    # no sample lies on a pole: the factor is finite at each
    poles = poles[np.min(np.abs(z[:, None] - poles), axis=0, initial=np.inf) > 0]
    allowed = np.maximum(np.abs(f), size)
    c = _coefficients(z, f, poles, allowed)
    share = np.max(np.abs(c[2:] / (z[:, None] - poles)), axis=0, initial=0)
    if not np.all(kept := share > _NEGLIGIBLE * size):
        poles = poles[kept]
        c = _coefficients(z, f, poles, allowed)
    if abs(c[1]) * _REAL[1] <= _NEGLIGIBLE * size:
        c[1] = 0
    out = Rational(
        complex(c[0]),
        complex(c[1]) / sigma,
        tuple(complex(p) * sigma for p in poles),
        tuple(complex(q) * sigma for q in c[2:]),
    )
    error = np.max(np.abs(out(sigma * z) - f) / allowed)
    return out if error <= _ACCEPTED else None


def _coefficients(
    z: np.ndarray, f: np.ndarray, poles: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """``(c0, c1, *q)`` of the least-squares fit, each sample weighed by its error."""
    basis = np.column_stack([np.ones_like(z), z, 1 / (z[:, None] - poles)])
    basis = basis / allowed[:, None]
    scale = np.linalg.norm(basis, axis=0)
    return np.linalg.lstsq(basis / scale, f / allowed, rcond=None)[0] / scale
