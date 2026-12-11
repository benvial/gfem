r"""The Robin term of a wave port on a permeability-law face, as pieces.

A face behind a permeability law holds :math:`1/\mu_\infty` in the first piece
and one further piece per law, :math:`\theta_g = \gamma_0\,(1/\mu_g(\omega) -
1/\mu_{\infty,g})` times the form at unit permeability on the law's
tetrahedra. Summed with the pieces' thetas at a frequency they are the Robin
term of the same model with a frozen constant permeability. The modal columns
(`PortModeSpace.port_columns`) hold the same split: one block per piece, the
law's blocks weighted by :math:`\theta_g(\omega)` in `phi` and `scalar`.

The reference of every check is the frozen constant model at the same
frequency: a lossless law gives ``Material(mu_r=mu(f0).real)``, a lossy one
``MaterialField(mu_r=mu(f0))`` (complex), with the same ``eps_r``.

Tolerance. A matrix entry of the law's pieces is
:math:`\gamma_0 (1/\mu_\infty + \theta_g\,\cdot)` against :math:`\gamma_0/\mu`
for the frozen one: a few-term sum whose round-off is about
:math:`3\varepsilon(2|\mu|/\mu_\infty + 1) \approx 1.4\times10^{-14}` for
:math:`|\mu|/\mu_\infty \le 10` (`nu_shift` itself is accurate to a few ulp),
and the bound ``RTOL = 1e-13`` leaves 7x. The measured value stands beside
each bound.
"""

import math

import anisotropy
import bend_cases as bc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import scipy.sparse as sp
import wave_port_cases as wp

import gfem
from gfem._engine import coefficients, dispersion, driven, terms
from gfem._engine.dispersion import mu_at, nu_shift
from gfem._engine.port_mode import PortModeSpace
from gfem._port_section import port_section
from gfem.errors import NonDifferentiableError

RTOL = 1e-13
EPS = 3.0
FREQUENCIES = (14e9, 16e9, 18e9)
OMEGAS = 2 * math.pi * np.array(FREQUENCIES)
# any gamma_0 serves: both sides carry it as a factor (1/m per file unit)
GAMMA0 = np.array([300.0 + 20.0j, 410.0 - 5.0j, 520.0 + 80.0j])

LORENTZ = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=30e9, damping=1e9)],
)
LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30e9, damping=0.0)],
)
DEBYE = gfem.PermeabilityLaw(
    mu_inf=1.0, terms=[gfem.Debye(delta_eps=1e-3, relaxation_frequency=16e9)]
)
LAWS = {"lorentz": LORENTZ, "lossless": LOSSLESS, "debye": DEBYE}


def frozen(law, f, eps=EPS):
    """The constant material of the law's permeability at ``f``."""
    mu = mu_at(law, 2 * math.pi * f)
    if law is LOSSLESS:
        return gfem.Material(eps_r=eps, mu_r=mu.real)
    return gfem.MaterialField(eps_r=eps, mu_r=complex(mu))


def rel(a, b):
    """Max-entry relative difference of two sparse matrices."""
    a, b = a.toarray(), b.toarray()
    return float(np.abs(a - b).max() / np.abs(b).max())


def matrix(space, piece):
    """The assembled matrix of a piece's integrand over ``space``."""
    import ngsolve as ngs

    u, v = space.TnT()
    form = ngs.BilinearForm(space)
    form += piece.integrand(u, v)
    form.Assemble()
    rows, cols, vals = form.mat.COO()
    n = space.ndof
    return sp.csr_matrix((np.array(vals), (np.array(rows), np.array(cols))), (n, n))


def robin(model, op, surface, port="p1", **kwargs):
    return terms.wave_port_pieces(
        model,
        op.built,
        2,
        port=port,
        surface=surface,
        gamma0=GAMMA0,
        omegas=OMEGAS,
        **kwargs,
    )


def at(pieces, space, k):
    """:math:`\\sum_g \\theta_g(\\omega_k) A_g` of the pieces."""
    return sum(p.theta(OMEGAS[k]) * matrix(space, p) for p in pieces)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    path = tmp_path_factory.mktemp("slab") / "slab_Ey.msh"
    return gfem.Mesh.from_gmsh(bc.slab_mesh(path, "Ey", hcell=0.3))


def guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def slab_model(mesh, core):
    clad = gfem.Material(eps_r=bc.SLAB["ncl"] ** 2)
    return gfem.Model(
        mesh,
        materials={"core": core, "clad": clad, "pml": clad},
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "p1")],
        pml=gfem.PML("pml"),
    )


# --- the pieces' sum against the frozen Robin term -------------------------------


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_pieces_sum_to_the_frozen_robin_term_on_a_guide(mesh, name):
    law = LAWS[name]
    model = guide(mesh, gfem.Material(eps_r=EPS, mu_r=law))
    op = driven.driven_operator(model, 2)
    pieces = robin(model, op, "port1")
    assert [p.name for p in pieces] == ["waveport p1", "waveport p1 mu fill"]
    worst = 0.0
    for k, f in enumerate(FREQUENCIES):
        ref_model = guide(mesh, frozen(law, f))
        (ref,) = robin(ref_model, op, "port1")
        assert ref.name == "waveport p1"
        want = ref.theta(OMEGAS[k]) * matrix(op.space, ref)
        worst = max(worst, rel(at(pieces, op.space, k), want))
    # measured (lorentz, lossless, debye): 5.3e-16, 6.4e-16, 4.2e-16
    assert worst <= RTOL, worst


@pytest.mark.parametrize("name", ["lorentz", "lossless"])
def test_the_pieces_sum_to_the_frozen_robin_term_on_the_slab(slab, name):
    law = LAWS[name]
    model = slab_model(slab, gfem.Material(eps_r=bc.SLAB["nco"] ** 2, mu_r=law))
    op = driven.driven_operator(model, 2)
    # the port face touches the core (law) and the cladding (constant)
    pieces = robin(model, op, "p1")
    assert [p.name for p in pieces] == ["waveport p1", "waveport p1 mu core"]
    worst = 0.0
    for k, f in enumerate(FREQUENCIES):
        ref_model = slab_model(slab, frozen(law, f, eps=bc.SLAB["nco"] ** 2))
        (ref,) = robin(ref_model, op, "p1")
        want = ref.theta(OMEGAS[k]) * matrix(op.space, ref)
        worst = max(worst, rel(at(pieces, op.space, k), want))
    # measured (lorentz, lossless): 1.4e-16, 1.8e-16
    assert worst <= RTOL, worst


def test_a_law_with_a_tensor_eps_gives_the_tangential_projector(mesh):
    # the tensor branch: per-axis eps_r beside a scalar mu law. Lossless law,
    # so the frozen reference is a real Material
    eps = (3.0, 2.5, 3.5)
    model = guide(mesh, gfem.Material(eps_r=eps, mu_r=LOSSLESS))
    op = driven.driven_operator(model, 2)
    pieces = robin(model, op, "port1")
    assert len(pieces) == 2
    worst = 0.0
    for k, f in enumerate(FREQUENCIES):
        ref_model = guide(
            mesh, gfem.Material(eps_r=eps, mu_r=mu_at(LOSSLESS, 2 * math.pi * f).real)
        )
        (ref,) = robin(ref_model, op, "port1")
        want = ref.theta(OMEGAS[k]) * matrix(op.space, ref)
        worst = max(worst, rel(at(pieces, op.space, k), want))
    # measured: 6.4e-16 relative
    assert worst <= RTOL, worst


def test_each_piece_carries_the_laws_theta_at_the_row_frequency(mesh):
    model = guide(mesh, gfem.Material(eps_r=EPS, mu_r=LORENTZ))
    op = driven.driven_operator(model, 2)
    base, law = robin(model, op, "port1")
    assert isinstance(base.theta, terms.Tabulated)
    assert isinstance(law.theta, terms.Tabulated)
    for k, w in enumerate(OMEGAS):
        assert base.theta(w) == GAMMA0[k]
        # gamma0 times the helper's value; the array product and the scalar
        # one may round differently (complex product: sqrt(5) eps = 2.5e-16
        # worst case relative to |z|), so 1e-15 leaves 4x
        np.testing.assert_allclose(
            law.theta(w), GAMMA0[k] * nu_shift(LORENTZ, w), rtol=1e-15, atol=0
        )
    # affine in the sweep: no slope, kind "port" (the port pass owns the rest)
    assert base.kind == law.kind == "port"


def test_a_law_away_from_the_face_adds_no_piece(tmp_path):
    layers = [
        ("g", gfem.Material(), 6.0),
        ("h", gfem.Material(eps_r=2.0, mu_r=LORENTZ), 3.0),
    ]
    mesh = wp.ported_guide(tmp_path / "two.msh", layers, left_port=True)
    model = wp.ported_model(
        mesh, layers, [gfem.WavePort("l", "portl"), gfem.WavePort("r", "port")]
    )
    op = driven.driven_operator(model, 2)
    left = robin(model, op, "portl", port="l")
    right = robin(model, op, "port", port="r")
    assert [p.name for p in left] == ["waveport l"]
    assert [p.name for p in right] == ["waveport r", "waveport r mu h"]


def test_without_a_law_there_is_one_piece_with_main_s_coefficient(tmp_path):
    layers = [("g", gfem.Material(eps_r=2.5), 6.0)]
    mesh = wp.ported_guide(tmp_path / "plain.msh", layers, left_port=False)
    model = wp.ported_model(mesh, layers, [gfem.WavePort("p", "port")])
    op = driven.driven_operator(model, 2)
    pieces = robin(model, op, "port", port="p")
    assert [p.name for p in pieces] == ["waveport p"]
    # main's coefficient: 1 / mu_r of the element behind each face, from the
    # same element_tensors; identical operations, so ==
    owner = terms.face_owner(model)
    on = model.mesh.triangle_tags == model.mesh.region("port").tag
    mu = coefficients.element_tensors(model, "mu_r", mu_law=1.0)
    want = np.zeros(len(owner))
    want[on] = 1.0 / mu[owner[on]]
    np.testing.assert_array_equal(terms.wave_port_coefficients(model, "port"), want)
    assert np.array_equal(
        dispersion.high_frequency_mu(model),
        coefficients.element_tensors(model, "mu_r", mu_law=1.0),
    )
    assert pieces[0].theta(OMEGAS[1]) == GAMMA0[1]


# --- the modal columns' blocks ----------------------------------------------------


class Pair:
    """A law section's space and the frozen ones, one per frequency."""

    def __init__(self, mesh, law, order=3):
        self.law, self.mesh, self.order = law, mesh, order
        self.space = PortModeSpace(
            port_section(
                guide(mesh, gfem.Material(eps_r=EPS, mu_r=law)),
                gfem.WavePort("p1", "port1"),
            ),
            order,
        )

    def reference(self, f):
        model = guide(self.mesh, frozen(self.law, f))
        return PortModeSpace(port_section(model, model.ports[0]), self.order)


def basis_of(space, m=3, seed=5):
    """A random ``(ndof, 2 m)`` basis vanishing off the free DOFs."""
    rng = np.random.default_rng(seed)
    out = np.zeros((space.space.ndof, 2 * m), complex)
    free = space.free
    out[free] = rng.standard_normal((len(free), 2 * m)) + 1j * rng.standard_normal(
        (len(free), 2 * m)
    )
    return out


@pytest.fixture(scope="module", params=sorted(LAWS))
def pair(request, mesh):
    return Pair(mesh, LAWS[request.param])


def test_the_columns_hold_one_block_per_piece_and_sum_to_the_frozen_ones(pair):
    space, m = pair.space, 3
    basis = basis_of(space, m)
    columns = space.port_columns(basis)
    assert columns["r"].shape[1] == 2 * m * 2
    r = columns["r"]
    blocks = [r[:, : 2 * m], r[:, 2 * m :]]
    worst = 0.0
    for f in FREQUENCIES:
        omega = 2 * math.pi * f
        theta = space.mu_thetas(omega)
        ref = pair.reference(f).port_columns(basis)["r"]
        combined = blocks[0] + theta[0] * blocks[1]
        worst = max(worst, float(np.abs(combined - ref).max() / np.abs(ref).max()))
    # measured (lorentz, lossless, debye): 4.6e-16, 5.6e-16, 4.8e-16
    assert worst <= RTOL, worst


def test_phi_and_scalar_weight_the_law_blocks_and_equal_the_frozen_block(pair):
    space, m = pair.space, 3
    basis = basis_of(space, m)
    reaction = space.port_columns(basis)["reaction"]
    rng = np.random.default_rng(8)
    coords = rng.standard_normal((3, 2 * m)) + 1j * rng.standard_normal((3, 2 * m))
    gamma = GAMMA0 / 1e3
    trace = rng.standard_normal((m, 2)) + 1j * rng.standard_normal((m, 2))
    worst = 0.0
    for k, f in enumerate(FREQUENCIES):
        ref = pair.reference(f)
        ref_basis = ref.port_columns(basis)
        phi = space.phi(coords[k : k + 1], gamma[k : k + 1], OMEGAS[k : k + 1])
        phi_ref = ref.phi(coords[k : k + 1], gamma[k : k + 1], OMEGAS[k : k + 1])
        scal = space.scalar(trace, gamma[k], OMEGAS[k])
        scal_ref = ref.scalar(trace, gamma[k], OMEGAS[k])
        assert phi.shape == (1, 4 * m)
        assert scal.shape == (4 * m, 2)
        # h^T e on the port face: the contraction of each with its own reaction
        a = phi @ reaction
        b = phi_ref @ ref_basis["reaction"]
        c = scal.T @ reaction
        d = scal_ref.T @ ref_basis["reaction"]
        for x, y in ((a, b), (c, d)):
            worst = max(worst, float(np.abs(x - y).max() / np.abs(y).max()))
    # measured (lorentz, lossless, debye): 1.6e-15, 1.9e-15, 1.6e-15 (the
    # contractions with random vectors add the sqrt(n) of a sum of random terms)
    assert worst <= RTOL, worst


def test_without_laws_the_columns_phi_and_scalar_are_the_one_block(mesh):
    model = guide(mesh, gfem.Material(eps_r=EPS))
    space = PortModeSpace(port_section(model, model.ports[0]), 3)
    m = 3
    basis = basis_of(space, m)
    columns = space.port_columns(basis)
    # main's formulas, the same operations
    g_form, t_form = space.coupling_forms
    w = basis[space.free]
    r = np.concatenate([t_form @ w[:, :m], g_form @ w[:, m:]], axis=1)
    np.testing.assert_array_equal(columns["r"], r)
    np.testing.assert_array_equal(columns["reaction"], r.T @ basis[: space.n_t, :m])
    rng = np.random.default_rng(2)
    coords = rng.standard_normal((3, 2 * m)) + 0j
    gamma = GAMMA0 / 1e3
    want = np.concatenate([gamma[:, None] * coords[:, :m], coords[:, m:]], 1)
    np.testing.assert_array_equal(space.phi(coords, gamma, OMEGAS), want)
    trace = rng.standard_normal((m, 2)) + 0j
    want = np.concatenate([GAMMA0[0] * trace, np.zeros_like(trace)])
    np.testing.assert_array_equal(space.scalar(trace, GAMMA0[0], OMEGAS[0]), want)


# --- the interim gradient guard ---------------------------------------------------

GUARD_LAW = dict(
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=30e9, damping=1e9)]
)
GUARD_OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")


def _guard_objective(mesh, region, what):
    """``|S21|^2`` of a two-port guide with the law in ``region``, ``what`` traced."""

    def objective(x):
        law = gfem.PermeabilityLaw(mu_inf=x if what == "mu_inf" else 1.5, **GUARD_LAW)
        materials = {n: gfem.Material(eps_r=2.0) for n in ("g", "h", "k")}
        materials[region] = gfem.Material(eps_r=2.0, mu_r=law)
        moved = mesh
        if what == "nodes":
            moved = mesh.with_nodes(jnp.asarray(mesh.nodes) * (1 + 0.0 * x))
        model = gfem.Model(
            moved,
            materials={k: v for k, v in materials.items() if k in mesh.volumes},
            boundaries=[gfem.PEC("walls")],
            ports=[gfem.WavePort("l", "portl"), gfem.WavePort("r", "port")],
        )
        f = 16e9 * (x if what == "frequency" else 1.0)
        s = gfem.solve(model, gfem.Driven(frequency=[f]), options=GUARD_OPTIONS).s
        return jnp.abs(s.values[0, 1, 0]) ** 2

    return objective


@pytest.fixture(scope="module", params=["port", "away"])
def guard_case(request, tmp_path_factory):
    """``(mesh, region of the law, whether a port face holds it)``."""
    path = tmp_path_factory.mktemp("guard") / "guide.msh"
    if request.param == "port":
        layers = [("g", gfem.Material(), 6.0), ("h", gfem.Material(), 3.0)]
        region = "g"
    else:
        layers = [
            ("g", gfem.Material(), 3.0),
            ("h", gfem.Material(), 3.0),
            ("k", gfem.Material(), 3.0),
        ]
        region = "h"
    mesh = wp.ported_guide(path, layers, left_port=True)
    return mesh, region, request.param == "port"


@pytest.mark.parametrize("what", ["mu_inf", "nodes", "frequency"])
def test_a_traced_input_at_a_mu_law_port_face_refuses_naming_the_region(
    guard_case, what
):
    mesh, region, on_face = guard_case
    objective = _guard_objective(mesh, region, what)
    x0 = 1.5 if what == "mu_inf" else 1.0
    if on_face:
        with pytest.raises(
            NonDifferentiableError, match=rf"model\.materials\['{region}'\]"
        ):
            jax.grad(objective)(x0)
    else:
        # the port faces hold no law: the guard leaves these inputs alone
        # (the law's own parameters are served by the volume piece)
        assert np.isfinite(float(jax.grad(objective)(x0)))


# --- the eigenmode pieces of a wave port surface -------------------------------
#
# `PortTerm.robin_pieces` read the port mode at a complex frequency:
# theta_0 = gamma_0(k), theta_g = gamma_0(k) nu_shift_g(omega), with
# k = omega s / c. At a band frequency they are the driven Tabulated values
# (the term is the sweep's tabulated mode there up to the reduced pair's
# round-trip of k); between, the slopes are checked by fourth-order differences
# of the pieces themselves.


def eigen_term(mesh, material, target=16e9):
    from gfem._engine.port_term import port_terms

    model = guide(mesh, material)
    op = driven.driven_operator(model, 2)
    term, _ = port_terms(
        model, op.built, op.space, order=2, target=target, tolerance=1e-10
    )
    return model, op, term


def five_point(fn, x, h):
    """The fourth-order central difference of ``fn`` at ``x``, step ``h``."""
    f = [fn(x + s * h) for s in (-2, -1, 1, 2)]
    return (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_eigen_pieces_have_the_driven_theta_at_each_band_frequency(mesh, name):
    model, op, term = eigen_term(mesh, gfem.Material(eps_r=EPS, mu_r=LAWS[name]))
    pieces = term.robin_pieces(model, op.built, 2)
    omegas = 2 * np.pi * term.band
    driven_pieces = terms.wave_port_pieces(
        model,
        op.built,
        2,
        port="p1",
        surface="port1",
        gamma0=term.sweeps[0].gamma * term.modes.section.scale,
        omegas=omegas,
    )
    assert [p.name for p in pieces] == [p.name for p in driven_pieces]
    assert [p.name for p in pieces] == ["waveport p1", "waveport p1 mu fill"]
    worst = 0.0
    for piece, ref in zip(pieces, driven_pieces, strict=True):
        assert piece.frequency_class == "nonpolynomial"
        assert piece.kind == "port"
        for w in omegas:
            want = ref.theta(w)
            worst = max(worst, abs(piece.theta(w) - want) / abs(want))
    # measured (lorentz, lossless, debye): 3.0e-16, 3.5e-16, 1.0e-15; the
    # band frequency's k = omega s / c may differ from the sweep's by an ulp,
    # and a ulp-moved pair is the same tabulated mode to a few ulp
    assert worst <= 1e-14, worst


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_eigen_pieces_d_theta_matches_a_fourth_order_difference(mesh, name):
    model, op, term = eigen_term(mesh, gfem.Material(eps_r=EPS, mu_r=LAWS[name]))
    pieces = term.robin_pieces(model, op.built, 2)
    omega = 2 * np.pi * 16.3e9 * (1 + 0.02j)
    # a fourth-order difference: truncation about (h/omega)^4 times the ratio
    # of the fifth derivative to the first on the scale omega, round-off
    # delta |f| / h with delta the reduced model's few-1e-14 error. Measured
    # (piece 0 / the law's) at h = 1e-3 omega: 6.0e-12 / 6.6e-12 (lorentz),
    # 2.5e-12 / 3.8e-12 (lossless), 4.1e-11 / 5.7e-11 (debye); at 2e-3: 9.6e-11
    # / 1.1e-10, 4.0e-11 / 6.3e-11, 6.5e-10 / 9.1e-10 (16x: truncation-dominated);
    # bound 1e-6
    errors = []
    for h_rel in (1e-3, 2e-3):
        h = h_rel * abs(omega)
        for piece in pieces:
            version = term.version
            slope = five_point(piece.theta, omega, h)
            assert term.version == version
            errors.append(abs(piece.d_theta(omega) - slope) / abs(slope))
    assert max(errors) <= 1e-6, errors


@pytest.mark.parametrize("name", sorted(LAWS))
def test_the_correction_slope_matches_a_fourth_order_difference(mesh, name):
    _, _, term = eigen_term(mesh, gfem.Material(eps_r=EPS, mu_r=LAWS[name]))
    scale = term.modes.section.scale
    k = 2 * math.pi * 16.3e9 * (1 + 0.02j) * scale / scipy.constants.c
    value = term.at(k)
    errors = []
    for h_rel in (1e-3, 2e-3):
        h = h_rel * abs(k)
        steps = {s: term.at(k + s * h) for s in (-2, -1, 1, 2)}
        assert all(v.version == value.version for v in steps.values())
        d_c = (steps[-2].c - 8 * steps[-1].c + 8 * steps[1].c - steps[2].c) / (12 * h)
        errors.append(
            np.linalg.norm(value.d_c - d_c)
            / max(np.linalg.norm(d_c), np.linalg.norm(value.c))
        )
    # measured at steps 1e-3 and 2e-3 of |k|: 1e-11 and 2e-10 (lorentz), 9e-12
    # and 1.5e-10 (lossless), 4e-11 and 6e-10 (debye); truncation-dominated
    assert max(errors) <= 1e-6, errors
    # C is complex symmetric: W = U C U^T
    assert np.linalg.norm(value.c - value.c.T) <= 1e-12 * np.linalg.norm(value.c)


def test_without_laws_the_eigen_piece_is_main_s_one_piece(mesh):
    model, op, term = eigen_term(mesh, gfem.Material(eps_r=EPS, mu_r=1.7))
    (piece,) = term.robin_pieces(model, op.built, 2)
    assert piece.name == "waveport p1"
    assert piece.frequency_class == "nonpolynomial"
    omega = 2 * np.pi * 16.3e9 * (1 + 0.02j)
    per_omega = term.modes.section.scale / scipy.constants.c
    value = term.at(omega * per_omega)
    # the same operations as the one piece of main: gamma_0 and its slope
    assert piece.theta(omega) == value.gamma0
    assert piece.d_theta(omega) == value.d_gamma0 * per_omega
    assert term.piece_thetas(omega * per_omega, [piece]) == [value.gamma0]


def test_an_absorbing_edge_beside_a_mu_law_refuses_at_a_complex_wavenumber(tmp_path):
    from gfem._engine.port_term import port_terms

    a, b = anisotropy.WR28
    length = 2.0
    tol = 1e-9 * a

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if abs(c[0]) < tol or abs(c[0] - a) < tol:
            return "sides"
        return "walls"

    import structured_meshes as sm

    edges = (np.linspace(0, a, 9), np.linspace(0, b, 5), np.linspace(0, length, 3))
    mesh = sm.structured(edges, lambda _: "fill", surface)
    path = sm.write_msh22(tmp_path / "open.msh", mesh)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"fill": gfem.Material(eps_r=EPS, mu_r=LOSSLESS)},
        boundaries=[gfem.PEC("walls"), gfem.Absorbing("sides", order=1)],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    op = driven.driven_operator(model, 2)
    (term1, _) = port_terms(
        model, op.built, op.space, order=2, target=16e9, tolerance=1e-6
    )
    k = 2 * math.pi * 16e9 / scipy.constants.c * 1e-3 * (1 + 0.05j)
    with pytest.raises(NotImplementedError, match=r"'p1'.*absorbing edge beside a dis"):
        term1.at(k)
