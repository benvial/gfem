"""`gfem._refine.bisect` on periodic meshes: twin surfaces bisect alike.

Random marks over several cycles on a two-pair Floquet cell (F2), a three-pair
cube (C4) and a gmsh-unstructured cell (C2): the refined `Model` must rebuild,
which re-pairs and checks every pair, and the triangulations of the two
surfaces of a pair must be each other's translation.
"""

import dataclasses
import math

import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem._refine import bisect, refine_model
from gfem.mesh import Mesh

CYCLES = 3
SEEDS = range(10)


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("periodic_refine")
    return {
        "f2": (pc.f2(pc.f2_mesh(tmp)), 0.10),
        "c4": (pc.c4(pc.c4_mesh(tmp)), 0.15),
        "c2": (pc.c2(pc.c2_gmsh_mesh()), 0.15),
    }


def _faces(model, region, twin_of=None):
    mesh = model.mesh
    tri = np.asarray(mesh.triangles)[mesh.elements(region)]
    if twin_of is not None:
        tri = twin_of[tri]
    return {tuple(sorted(t)) for t in tri.tolist()}


def _assert_twin_faces(model):
    """Each pair's second-surface triangles are its first-surface ones, translated."""
    n = len(model.mesh.nodes)
    for p in model._periodic:
        to_second = np.arange(n)
        to_second[p.first_nodes] = p.second_nodes
        assert _faces(model, p.first, to_second) == _faces(model, p.second)


@pytest.mark.parametrize("name", ["f2", "c4", "c2"])
def test_refined_periodic_model_rebuilds_with_twin_faces(cells, name):
    model, fraction = cells[name]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        m = model
        for _ in range(CYCLES):
            marked = rng.random(len(m.mesh.tetrahedra)) < fraction
            n_pairs = len(m._periodic)
            m, _ = refine_model(m, marked)
            assert len(m._periodic) == n_pairs
            assert len(m.mesh.tetrahedra) > marked.sum()
            _assert_twin_faces(m)
        assert len(m.mesh.tetrahedra) > len(model.mesh.tetrahedra)


def test_no_pairs_is_the_plain_bisection(cells):
    """Without pairs, `bisect` takes the unchanged path: same arrays."""
    model, _ = cells["f2"]
    marked = np.random.default_rng(0).random(len(model.mesh.tetrahedra)) < 0.2
    a, ra = bisect(model.mesh, marked)
    b, rb = bisect(model.mesh, marked, ())
    for x, y in (
        (a.nodes, b.nodes),
        (a.tetrahedra, b.tetrahedra),
        (a.triangles, b.triangles),
    ):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert np.array_equal(ra.tetrahedron_parents, rb.tetrahedron_parents)


def test_curved_mesh_with_pairs_is_refused(cells):
    model, _ = cells["f2"]
    marked = np.ones(len(model.mesh.tetrahedra), bool)
    top = dataclasses.replace(
        model.mesh._topology, volume_midnodes=np.zeros((1, 6), np.int64)
    )
    curved = Mesh(model.mesh.nodes, top)
    with pytest.raises(ValueError, match="curved mesh with periodic pairs"):
        bisect(curved, marked, model._periodic)


@pytest.mark.filterwarnings("ignore:Floquet surface", "ignore:Propagating order")
def test_bloch_floquet_solve_on_a_refined_cell(cells):
    """A refined F2 solves with a Bloch phase; its power balance is the coarse one's."""
    model, _ = cells["f2"]
    rng = np.random.default_rng(1)
    fine = model
    for _ in range(2):
        marked = rng.random(len(fine.mesh.tetrahedra)) < 0.15
        fine, _ = refine_model(fine, marked)
    deficit = []
    for m in (model, fine):
        k = m.bloch_wave_vector(
            "z_max", pc.F1_FREQUENCY, theta=math.radians(25.0), phi=0.0
        )
        r = gfem.solve(
            m,
            gfem.Driven([pc.F1_FREQUENCY], excite=["R0,0_TE"], wave_vector=k),
            options=gfem.SolverOptions(order=1, linear_solver="direct", threads=1),
        )
        col = np.asarray(r.s.values)[0, :, list(r.s.ports).index("R0,0_TE")]
        deficit.append(1 - np.sum(np.abs(col) ** 2))
    assert all(np.isfinite(deficit))
    # the lossless cell's deficit is the finite-order truncation of the port
    # set and the mesh error, a few percent; refinement moves it by less
    assert abs(deficit[1] - deficit[0]) < 5e-2
