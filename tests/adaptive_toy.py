"""A matched line with sharp resonators: the case a run of small errors misleads.

The operators of ``A(ω) = K - ω² I + iω C``: the first modes of a matched line of
a given length (broad, damped through its two ends) and a few weakly coupled,
high-quality resonators along it. A resonator that falls between two samples
leaves almost nothing in a sample far from it, so a model can predict every
sample of a run and still miss it.
"""

import numpy as np

RESONATORS = (0.985, 0.993, 1.0, 1.006, 1.017)
POSITIONS = (0.13, 0.31, 0.47, 0.68, 0.83)
QUALITY = 1e4


def operators(length, n_line):
    """``(K, I, C, ends)``: stiffness, mass, end damping and the end couplings.

    ``ends`` is ``(n, 2)`` with ``n = n_line + 5``; the damping is matched to
    the ends, so the line alone reflects nothing.
    """
    k = np.arange(n_line)

    def mode(s):
        return np.where(k == 0, 1, np.sqrt(2)) * np.cos(np.pi * k * s) / np.sqrt(length)

    n_res = len(RESONATORS)
    n = n_line + n_res
    r = n_line + np.arange(n_res)
    stiffness = np.zeros((n, n), complex)
    stiffness[k, k] = (k / (2 * length)) ** 2
    stiffness[r, r] = np.square(RESONATORS) * (1 + 0.3j / QUALITY)
    for j in range(n_res):
        coupling = 0.5 * np.sqrt(0.7 / QUALITY) * mode(POSITIONS[j])
        stiffness[r[j], :n_line] = stiffness[:n_line, r[j]] = coupling
    ends = np.zeros((n, 2))
    ends[:n_line, 0], ends[:n_line, 1] = mode(0.0), mode(1.0)
    return stiffness, np.eye(n), ends @ ends.T / np.pi, ends
