"""The node pass on triangles: the node cotangent of the 2D driven operator's pieces.

The kernel ``shape_cotangent`` differentiates the bilinear forms of the scalar
operator (mass and conductivity values, stiffness gradients, the Absorbing line
traces and tangential gradients) with respect to the node coordinates at frozen
DOF vectors. Each case compares it with a fourth-order central difference of the
reassembled forms on the moved mesh, then checks the invariances a node
cotangent of an intrinsic form must have.

Every mesh built for a difference evicts the forward's discretization from the
cache, so each case computes all its cotangents before it moves any node.
"""

import dataclasses
from pathlib import Path

import ngsolve as ngs
import numpy as np
import pytest
from finite_differences import RTOL, derivative

import gfem
from gfem._engine import driven as drv
from gfem._engine import driven2d as d2
from gfem._engine.domain import em_region, h1_space
from gfem._engine.sensitivity import Term, shape_cotangent
from gfem._engine.terms import _bits

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
OMEGA = 2 * np.pi * 5e9
ORDER = 2
#: The mesh's segment length on ``side``, m.
H = 5e-4
#: Fourth-order central difference at delta = 1e-2 h (gate RTOL = 1e-6).
#: Truncation: the second-order error measured at this step is below 6e-5
#: relative; the fourth-order one gains a further (delta/h)^2 = 1e-4, ~1e-8 at
#: most. Round-off: eps ||F|| / delta relative to dF, measured 2.4e-7 at 1e-4 h
#: for the worst (cancelling) sum and scaling as 1/delta: <= 2.4e-9. Both sit
#: two orders under the gate (the measured errors are 1e-11 to 1e-10).
STEP = 1e-2 * H
POLARIZATIONS = ("Ez", "Hz")
ABSORBING_ORDERS = (1, 2)
CASES = [(p, o) for p in POLARIZATIONS for o in ABSORBING_ORDERS]


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def build(mesh, nodes, absorbing_order):
    # lossy, magnetic design: complex and real coefficients both occur
    lossy = gfem.Material(eps_r=4.0, tan_delta=0.05, mu_r=1.3)
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"feed": gfem.Material(eps_r=2.0), "design": lossy},
        boundaries=(gfem.Absorbing("side", order=absorbing_order),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def pieces_of(op):
    return [p for p in (*op.pieces, *op.latent) if p.kind != "port"]


def values(mesh, nodes, polarization, absorbing_order, *, u, v, masks=None):
    """``{piece name: theta a(u, v)}`` on the mesh at ``nodes``."""
    model = build(mesh, nodes, absorbing_order)
    elements, faces = (None, None) if masks is None else masks
    op = d2.driven2d_operator(
        model, ORDER, polarization, elements=elements, faces=faces
    )
    out = {}
    for piece in pieces_of(op):
        form = ngs.BilinearForm(op.space, check_unused=False)
        form += piece.integrand(op.space.TrialFunction(), op.space.TestFunction())
        form.Assemble()
        rows, cols, vals = form.mat.COO()
        value = np.sum(v[np.asarray(rows)] * np.asarray(vals) * u[np.asarray(cols)])
        out[piece.name] = piece.theta(OMEGA) * value
    return out


class Frozen:
    """One polarization and absorbing order: DOF vectors, pieces, cotangents."""

    def __init__(self, mesh, polarization, absorbing_order, *, masks=None):
        self.mesh = mesh
        self.polarization = polarization
        self.absorbing_order = absorbing_order
        self.masks = masks
        self.x0 = np.asarray(mesh.imported_nodes, float)
        model = build(mesh, self.x0, absorbing_order)
        elements, faces = (None, None) if masks is None else masks
        op = d2.driven2d_operator(
            model, ORDER, polarization, elements=elements, faces=faces
        )
        rng = np.random.default_rng(7)
        n = op.space.ndof
        self.u = rng.normal(size=n) + 1j * rng.normal(size=n)
        self.v = rng.normal(size=n) + 1j * rng.normal(size=n)
        base = values(
            mesh,
            self.x0,
            polarization,
            absorbing_order,
            u=self.u,
            v=self.v,
            masks=masks,
        )
        # a piece whose coefficient is zero (the conductivity of a lossless
        # model) assembles to exactly nothing: it has nothing to differentiate
        self.names = [p.name for p in pieces_of(op) if base[p.name] != 0]
        self.thetas = {
            n: p.theta(OMEGA) for p in pieces_of(op) if (n := p.name) in self.names
        }
        self.model, self.op = model, op
        self.terms = drv.operator_terms(model, op, nodes=False)
        if masks is not None:
            volume = _bits(elements, op.built.cell_order, "triangle")
            lines = _bits(faces, op.built.facet_order, "line segment")
            self.terms = [
                dataclasses.replace(
                    t,
                    elements=lines
                    if t.kind in ("trace", "tangential gradient")
                    else volume,
                )
                for t in self.terms
            ]
        # every cotangent first: the difference meshes evict this discretization
        self.cotangent = {n: self.of([n]) for n in self.names}
        self.cotangent["sum"] = self.of(self.names)

    def of(self, names):
        pair = self.op.pair(
            self.u,
            self.v,
            weights={n: self.thetas[n] for n in names},
            domain=em_region(self.model, self.op.built),
        )
        return shape_cotangent(
            self.mesh, (), [pair], [t for t in self.terms if t.name in names]
        )

    def difference(self, name, direction):
        def objective(x):
            got = values(
                self.mesh,
                self.x0 + x * direction,
                self.polarization,
                self.absorbing_order,
                u=self.u,
                v=self.v,
                masks=self.masks,
            )
            keep = self.names if name == "sum" else [name]
            return sum(got[k] for k in keep).real

        return derivative(objective, 0.0, 1.0, STEP)


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-order{c[1]}")
def frozen(request, mesh):
    return Frozen(mesh, *request.param)


def unit_direction(shape, seed):
    d = np.random.default_rng(seed).normal(size=shape)
    return d / np.linalg.norm(d)


def test_the_cotangent_is_a_float_array_per_node_and_axis(frozen):
    for g in frozen.cotangent.values():
        assert g.shape == (len(frozen.x0), 2)
        assert g.dtype == np.float64


def test_each_piece_and_their_sum_match_central_differences(frozen):
    d = unit_direction(frozen.x0.shape, 11)
    for name, g in frozen.cotangent.items():
        exact = float(np.sum(g * d))
        fd = frozen.difference(name, d)
        assert abs(exact - fd) <= RTOL * abs(exact), (name, exact, fd)


def test_a_translation_moves_no_piece(frozen):
    # sum over nodes of an intrinsic form's cotangent vanishes per axis; the
    # floor is the assembly round-off sqrt(N) eps ~ 1e-14 of the entries' scale
    for name, g in frozen.cotangent.items():
        assert np.abs(g.sum(axis=0)).max() <= 1e-12 * np.abs(g).max(), name


def test_a_rotation_moves_no_piece(frozen):
    # sum x cross g = 0: the forms depend on lengths and angles only
    x = frozen.x0
    for name, g in frozen.cotangent.items():
        torque = np.sum(x[:, 0] * g[:, 1] - x[:, 1] * g[:, 0])
        assert abs(torque) <= 1e-12 * np.abs(g).max() * np.abs(x).max(), name


def real_coefficient_pieces(polarization):
    """Pieces whose coefficient is real, where DiffShape runs (complex raises)."""
    return {"Ez": ("stiffness", "absorbing"), "Hz": ("mass", "absorbing")}[polarization]


@pytest.mark.parametrize("polarization", POLARIZATIONS)
def test_the_transport_matches_diffshape_on_real_coefficients(mesh, polarization):
    frozen = Frozen(mesh, polarization, 1)
    dirichlet, _ = d2._fixed(frozen.model, polarization)
    real = h1_space(
        frozen.model, frozen.op.built, ORDER, dirichlet, complex_valued=False
    )
    by_name = {p.name: p for p in pieces_of(frozen.op)}
    for name in real_coefficient_pieces(polarization):
        surface = Term(name, "surface", integrand=by_name[name].integrand, space=real)
        pair = frozen.op.pair(
            frozen.u,
            frozen.v,
            weights={name: frozen.thetas[name]},
            domain=em_region(frozen.model, frozen.op.built),
        )
        reference = shape_cotangent(mesh, (), [pair], [surface])
        mine = frozen.cotangent[name]
        # both assemble the same real form: round-off of the assembly only,
        # measured 4e-15
        assert np.linalg.norm(mine - reference) <= 1e-12 * np.linalg.norm(mine), name


@pytest.mark.parametrize("polarization", POLARIZATIONS)
def test_a_layer_restricts_the_cotangent_and_matches_the_restricted_forms(
    mesh, polarization
):
    centres = mesh.nodes[mesh.volume_elements].mean(axis=1)
    middles = mesh.nodes[mesh.surface_elements].mean(axis=1)
    cut = float(np.median(centres[:, 0]))
    elements, faces = centres[:, 0] < cut, middles[:, 0] < cut
    frozen = Frozen(mesh, polarization, 2, masks=(elements, faces))
    assert elements.any()
    assert not elements.all()
    assert faces.any()
    touched = np.zeros(len(frozen.x0), bool)
    touched[np.unique(mesh.volume_elements[elements])] = True
    touched[np.unique(mesh.surface_elements[faces])] = True
    assert (~touched).any()
    d = unit_direction(frozen.x0.shape, 12)
    for name, g in frozen.cotangent.items():
        # structurally zero: no restricted element reads these nodes
        assert np.all(g[~touched] == 0.0), name
        exact = float(np.sum(g * d))
        fd = frozen.difference(name, d)
        assert abs(exact - fd) <= RTOL * abs(exact), (name, exact, fd)
