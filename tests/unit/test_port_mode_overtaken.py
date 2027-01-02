r"""A port's mode that other modes overtake across the band.

On a port surface that cuts an absorbing layer, a search lists the modes up to the
highest rank asked for, and seldom more. Here a silicon rib on a slab is solved at two
frequencies a sixth apart, and two slab modes pass the rib's second mode between them:
at the second frequency the list ends before it. The sweep must read the mode beside
itself, and not take the one that has its rank. The reference is a list of the modes
about the place where it is, one of which resembles the first frequency's.
"""

import dataclasses
import itertools

import numpy as np
import pytest
import scipy.constants as const
import scipy.sparse.linalg
import structured_meshes as sm

import gfem
from gfem import _pml
from gfem._engine.port_mode import PortModeSpace
from gfem._port_section import port_section
from gfem._sweep.port_mode import _Greedy, _overlaps

pytestmark = pytest.mark.filterwarnings("ignore::gfem.LayerClearanceWarning")

#: The frequency of a 1.55 um wavelength, and the two of the band.
BASE = const.c / 1.55e-6
BAND = np.array([1 + 0.1 / 3, 1 + 0.58 / 3]) * BASE
OXIDE, SILICON = 1.444**2, 3.476**2
#: Inside the layer (um): |x| below the first, y between the other two.
WINDOW = 0.9, -0.7, 0.9
#: Near the mode's eigenvalue (1/um^2) at the second frequency: an index of 2.16.
NEAR = -110.0
#: The eigenvalue of an exact solve: it stops at 1e-10 of the distance to its shift, a
#: few times the eigenvalue at the most, and the reference stops at round-off.
SAME = 1e-8


def _between(*cuts):
    """Grid lines on the ``cuts``, one more halfway where a span is over 0.2 um."""
    out = [cuts[0]]
    for a, b in itertools.pairwise(cuts):
        out += [(a + b) / 2, b] if b - a > 0.2 else [b]
    return np.array(out)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """The rib one cell long, its port at z = 0, in a layer 0.6 um thick."""
    x, low, high = WINDOW
    edges = (
        _between(-1.5, -x, -0.25, 0.25, x, 1.5),
        _between(-1.3, low, 0.0, 0.09, 0.22, high, 1.5),
        np.array([0.0, 0.15]),
    )

    def volume(c):
        solid = 0 < c[1] < 0.09 or (abs(c[0]) < 0.25 and 0 < c[1] < 0.22)
        inside = abs(c[0]) < x and low < c[1] < high
        return ("" if inside else "pml_") + ("silicon" if solid else "oxide")

    def surface(c):
        if c[2] < 1e-9:
            return "p1"
        sides = (abs(c[i] - e) < 1e-9 for i in (0, 1) for e in edges[i][[0, -1]])
        return "wall" if any(sides) else ""

    path = tmp_path_factory.mktemp("rib") / "rib.msh"
    sm.write_msh22(path, sm.structured(edges, volume, surface))
    eps = {"oxide": OXIDE, "silicon": SILICON}
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={
            layer + name: gfem.Material(eps_r=value)
            for name, value in eps.items()
            for layer in ("", "pml_")
        },
        boundaries=[gfem.PEC("wall")],
        ports=[gfem.WavePort("p1", "p1")],
        pml=gfem.PML(("pml_oxide", "pml_silicon")),
    )


def _space(model, **options):
    """The port's mode space; ``options`` are further ones of its `gfem.WavePort`."""
    port = gfem.WavePort("p1", "p1", **options)
    return PortModeSpace(port_section(model, port, _pml.stretch(model, BAND)), 2)


@pytest.fixture(scope="module")
def space(model):
    return _space(model)


def _greedy(space, band, mode=2):
    return _Greedy(space, np.asarray(band), [mode], 1e-6, [space.section.port])


def _pairs(space, frequency):
    """The 20 eigenpairs nearest `NEAR`, layer modes and all."""
    a, b = space.pencil.at(_greedy(space, [frequency]).k0[0])
    # of (A - s B)^-1 B: ARPACK's own generalized mode needs a Hermitian B, and a
    # layer makes this one complex symmetric
    shifted = scipy.sparse.linalg.splu((a - NEAR * b).tocsc())
    inverse = scipy.sparse.linalg.LinearOperator(
        a.shape, lambda x: shifted.solve(b @ x), dtype=complex
    )
    start = np.random.default_rng(1).standard_normal(a.shape[0]) + 0j
    nu, vecs = scipy.sparse.linalg.eigs(inverse, k=20, v0=start)
    return NEAR + 1 / nu, vecs


@pytest.fixture(scope="module")
def followed(space):
    """The eigenvalues at both frequencies of the mode that has rank 2 at the first."""
    first = _greedy(space, BAND)._solve(0)
    start = first.vecs[:, 1]
    lam, vecs = _pairs(space, BAND[1])
    overlap = _overlaps(space.mass, start, vecs)
    best, second = np.argsort(-overlap)[:2]
    # the squares of the overlaps add up to 1, about: no other mode resembles it
    assert overlap[best] > 0.8
    assert overlap[second] < 0.5
    return first.lam[1], lam[best]


@pytest.mark.filterwarnings("ignore::gfem.PortModeTrackingWarning")
def test_a_port_drives_its_mode_where_others_have_overtaken_it(model, followed):
    result = gfem.solve(model, gfem.PortMode("p1", BAND, mode=2))
    gamma = np.asarray(result.gamma).ravel() * 1e-6  # 1/um
    np.testing.assert_allclose(-(gamma**2), np.negative(followed), rtol=SAME)


@pytest.mark.filterwarnings("ignore::gfem.PortModeTrackingWarning")
def test_a_port_that_keeps_its_mode_below_cutoff_follows_it_too(model, followed):
    g = _greedy(_space(model, allow_evanescent=True), BAND)
    g.run()
    np.testing.assert_allclose(g.lam[0], followed, rtol=SAME)


def _cut(cand, kept):
    """``cand`` with the modes ``kept`` alone, as a search that lists no other."""
    fields = ("lam", "vecs", "residual", "share")
    return dataclasses.replace(
        cand, **{name: getattr(cand, name)[..., kept] for name in fields}
    )


def test_a_mode_that_no_search_finds_any_more_is_an_error(space, monkeypatch):
    # with nothing read beside it, the mode is not among those listed: the port must
    # not take one of them
    monkeypatch.setattr(_Greedy, "_added", lambda _self, _j, cand, _refs: cand)
    with pytest.raises(gfem.PortModeError, match="tracked mode 2 stops propagating"):
        _greedy(space, BAND).run()


def test_modes_read_beside_a_lost_one_do_not_stand_in_for_it(space):
    # the search found mode 1 alone, and the pair read beside the lost mode is another:
    # the list is as long as the rank asked for, and still lacks the mode
    g = _greedy(space, BAND)
    found = g._solve(0)
    g._keep(0, found, [1])
    vec = np.random.default_rng(3).standard_normal(len(found.vecs)) + 0j
    stray = dataclasses.replace(
        _cut(found, [0]),
        lam=found.lam[:1] * 0.9,
        vecs=vec[:, None] / np.sqrt(abs(vec @ (space.mass @ vec))),
    )
    both = dataclasses.replace(
        stray,
        lam=np.append(found.lam[0], stray.lam),
        vecs=np.column_stack([found.vecs[:, 0], stray.vecs]),
        residual=np.zeros(2),
        share=np.zeros(2),
        added=1,
    )
    with pytest.raises(gfem.PortModeError, match="tracked mode 2 stops propagating"):
        g._check_gone(1, both, 0, certain=False)
    g._check_gone(1, found, 0, certain=True)  # the full list has it


@pytest.mark.filterwarnings("ignore::gfem.PortModeTrackingWarning")
def test_the_pairs_beside_a_mode_are_read_once_a_frequency(space, monkeypatch):
    # a sweep goes over its frequencies again after each exact solve: a list that
    # lacked nothing the first time is not completed again
    added, reads = _Greedy._added, []

    def counted(self, j, cand, refs):
        reads.append(j)
        return added(self, j, cand, refs)

    monkeypatch.setattr(_Greedy, "_added", counted)
    g = _greedy(space, np.linspace(*BAND, 5))
    g.run()
    # once when the frequency is solved, once from its neighbour below
    assert max(map(reads.count, set(reads))) <= 2


@pytest.mark.filterwarnings("ignore::gfem.PortModeTrackingWarning")
def test_an_overtaken_mode_keeps_its_group_index(space):
    # a frequency that the sweep did not solve for its mode is solved again for the
    # group index, where the list ends before the mode too
    g = _greedy(space, BAND)
    g.run()
    derivative = g._fallback(1, 0)
    np.testing.assert_allclose(derivative.lam, g.lam[0, 1], rtol=SAME)
