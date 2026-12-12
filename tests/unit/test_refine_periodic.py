"""`gfem._refine.bisect` on periodic meshes: twin surfaces bisect alike.

Random marks over several cycles on a two-pair Floquet cell (F2), a three-pair
cube (C4) and a gmsh-unstructured cell (C2): the refined `Model` must rebuild,
which re-pairs and checks every pair, and the triangulations of the two
surfaces of a pair must be each other's translation.
"""

import dataclasses
import hashlib
import math

import numpy as np
import periodic_cases as pc
import pytest
import structured_meshes as sm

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


# sha256 (first 16 hex digits) of little-endian int64 / float64 bytes of three
# bisection cycles of the plate below, taken from the bisection before pairs
# existed: (nodes, tetrahedra, triangles), tetrahedra, triangles, tetrahedron
# parents, triangle parents, node coordinates. The topology is integer. A
# midpoint is 0.5 * (a + b), one correctly rounded IEEE operation, so the
# coordinates are bitwise the same on every platform; every ordering is a
# sort of unique integer keys (`np.unique`, `argsort`), which has no ties.
PLATE_PIN = [
    ((91, 324, 144), "7204c4f50994c8ab", "a3baa7a25c170d3a", "623ab358824f241d",
     "85630e627ad5380c", "61c117f68a88d439"),
    ((146, 496, 214), "1886b3198ad7d2fe", "c7ac39734dc79613", "011afd0b6d72e1b0",
     "0eaecdcaeccabfda", "9d75191072b3ed7f"),
    ((275, 1060, 413), "4d905afcdf3fe92b", "00976f42561d754b", "96b50427152dc831",
     "21bdeee30d3cabf1", "fa806d90719296b8"),
]  # fmt: skip


def _digest(x, dtype):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=dtype).tobytes()).hexdigest()[
        :16
    ]


def test_non_periodic_bisection_is_bitwise_what_it_was(tmp_path):
    """Without pairs, `bisect` gives the arrays the pre-pairs code gave."""
    path = tmp_path / "plate.msh"
    sm.write_msh22(
        path, sm.plate(3.0, 3.0, (("a", 0.5), ("b", 0.5), ("c", 0.5)), (3, 3, 1))
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    for cycle, pinned in enumerate(PLATE_PIN):
        marked = np.arange(len(mesh.tetrahedra)) % 5 == cycle
        mesh, ref = bisect(mesh, marked)
        sizes = (len(mesh.nodes), len(mesh.tetrahedra), len(mesh.triangles))
        got = (
            sizes,
            _digest(mesh.tetrahedra, "<i8"),
            _digest(mesh.triangles, "<i8"),
            _digest(ref.tetrahedron_parents, "<i8"),
            _digest(ref.triangle_parents, "<i8"),
            _digest(mesh.nodes, "<f8"),
        )
        assert got == pinned, cycle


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
def test_bloch_floquet_solve_on_a_refined_cell(tmp_path):
    """A refined F2 solves with a Bloch phase and keeps the coarse S and power balance.

    Ports cover every order that propagates at 25 degrees, so a lossless cell
    returns all its power: 1 - sum |S|^2 is then the discretization error of
    the power, not round-off (a finite-element S is unitary only in the
    limit). Measured at order 2 (coarse 576 tets, refined 1466): deficit 2.2e-3
    coarse, 1.5e-3 refined; |S00 refined - S00 coarse| = 5.5e-4. Both gates
    are 3x the measured coarse values, so a solve on a broken pairing, which
    gives O(1) errors, fails and mesh-order noise does not.
    """
    orders = tuple((m, n) for m in range(-3, 4) for n in (-1, 0, 1))
    model = pc.f2(pc.f2_mesh(tmp_path), ports=pc.f2_ports(orders))
    rng = np.random.default_rng(1)
    fine = model
    for _ in range(2):
        fine, _ = refine_model(fine, rng.random(len(fine.mesh.tetrahedra)) < 0.15)
    out = []
    for m in (model, fine):
        k = m.bloch_wave_vector(
            "z_max", pc.F1_FREQUENCY, theta=math.radians(25.0), phi=0.0
        )
        r = gfem.solve(
            m,
            gfem.Driven([pc.F1_FREQUENCY], excite=["R0,0_TE"], wave_vector=k),
            options=gfem.SolverOptions(order=2, linear_solver="direct", threads=1),
        )
        col = np.asarray(r.s.values)[0, :, 0]
        out.append(
            (1 - np.sum(np.abs(col) ** 2), complex(r.s["R0,0_TE", "R0,0_TE"][0]))
        )
    (d0, s0), (d1, s1) = out
    assert abs(d0) < 3 * 2.2e-3
    assert abs(d1) < 3 * 2.2e-3
    assert abs(s1 - s0) < 3 * 5.5e-4
