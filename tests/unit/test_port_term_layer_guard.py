"""The port term's layer-share guard, on fabricated section candidates.

A port section cut by a perfectly matched layer has the layer's own modes
beside the guided one. Enrichment must take the continuation of the guided
pair among the candidates that hold at most half their energy in the layer,
and refuse (a lost seed of the eigen search) when only layer candidates
remain. The shift-invert solve and the layer shares are fabricated; the
overlap and masking logic is the code under test.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from gfem._engine import port_term as pt

K = 2.0 + 0.1j
N = 6


class _Reduced:
    """The reduced basis: lifts the identity and records what is added."""

    size = 1

    def __init__(self):
        self.added = None

    def lift(self, y):
        return np.asarray(y, dtype=complex)

    def add(self, vectors):
        self.added = vectors


def _term(monkeypatch, shares):
    """A bare `PortTerm` whose six candidates are the unit vectors.

    The reference pair is candidate 0 (the best overlap); ``shares`` are the
    candidates' layer shares.
    """
    eye = np.eye(N, dtype=complex)
    monkeypatch.setattr(pt, "shift_invert_eigs", lambda *_: (np.arange(N) + 1.0, eye))
    term = pt.PortTerm.__new__(pt.PortTerm)
    monkeypatch.setattr(pt.PortTerm, "label", "port 'w'")
    term._reduced = _Reduced()
    term.modes = SimpleNamespace(
        pencil=SimpleNamespace(at=lambda *_: (np.eye(N), np.eye(N))),
        mass=np.eye(N),
        layer_share=lambda *_: np.asarray(shares, dtype=float),
    )
    term._k = np.array([K.real])
    term._nearest = lambda *_: 0
    term._weights = lambda *_: np.ones(N)
    term._columns = lambda: None
    term._cache = {}
    term.version = 0
    term.enrichments = []
    return term


def _pairs(ref):
    return [(1.0 + 0j, np.asarray(ref, dtype=complex), 1.0)]


def test_enrichment_skips_a_layer_candidate_with_the_best_overlap(monkeypatch):
    # candidate 0 overlaps the reference most but sits in the layer
    shares = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0]
    term = _term(monkeypatch, shares)
    ref = np.array([1.0, 0.5, 0, 0, 0, 0])
    term._enrich(K, _pairs(ref), [0])
    picked = term._reduced.added[:, 0]
    assert abs(picked[1]) == 1.0  # the best overlap among the kept ones


def test_enrichment_keeps_the_best_overlap_when_it_is_guided(monkeypatch):
    term = _term(monkeypatch, [0.01, 0.9, 0.9, 0.9, 0.9, 0.9])
    term._enrich(K, _pairs([1.0, 0.5, 0, 0, 0, 0]), [0])
    assert abs(term._reduced.added[0, 0]) == 1.0


def test_enrichment_refuses_when_only_layer_candidates_remain(monkeypatch):
    term = _term(monkeypatch, [0.6] * N)
    with pytest.raises(pt.PortTermRefusalError, match="perfectly matched layer"):
        term._enrich(K, _pairs([1.0, 0.5, 0, 0, 0, 0]), [0])
    assert term._reduced.added is None
