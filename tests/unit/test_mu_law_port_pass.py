r"""The port pass of a driven backward at a face that holds a permeability law.

The coupling forms $M_T$ and $M_G$ of a face with a law are
$F_0 + \sum_g\theta_g(\omega)F_g$ with $\theta_g = 1/\mu_g(\omega) - 1/\mu_\infty$
(`FaceForms.at`). Each row reads them at its own frequency, and the frequency's
cotangent adds the forms' slope $\sum_g\theta_g'F_g$ over the coupling pairs
(the Robin term with the weight $-\gamma_0$ among them).

* the pullback of the port terms against central differences, on forms with
  two law pieces (twin of the constant-permeability check in `test_port_pass`);
* the forms' slope against a fourth-order stencil of `FaceForms.at`;
* the frequency term of one row against a fourth-order difference of $\Psi$
  on a line whose lower layer holds the law, and its failure without the
  $\theta'$ term;
* the driven solve: a wave port on a face that holds a law, its gradients by
  the law's parameters and the face's nodes against fourth-order differences.
"""

import dataclasses
import math
import tempfile
from pathlib import Path

import anisotropy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import scipy.sparse as sp
import structured_meshes as sm
from gradient_cases import face_line

import gfem
from gfem._engine import port_pass
from gfem._engine.port_pass import FaceForms, ModeValues, RowInputs, pullback_row
from gfem._engine.port_rows import Row
from gfem._engine.sensitivity import FREQUENCY_KIND

MU0 = scipy.constants.mu_0
N_T, N_FREE, WIDTH, SCALE, OMEGA = 11, 9, 3, 1e-3, 2 * math.pi * 12e9


def _random(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _rule(model, problem):
    from gfem._engine.driven import DrivenRule

    return DrivenRule(model, problem, gfem.SolverOptions(order=2))


def _psi(forms, modes, row):
    """The port terms' value ``Psi``, written out for the oracle."""
    tang, field, gam = forms.tangential, modes.field, modes.gamma
    a, u = row.adjoint, row.solution
    x = np.where(tang[:, None], field * gam, field)
    h = forms.coupling @ x
    e, s = forms.select @ field, forms.robin @ field
    r = h.T @ e
    pairing = -0.5j * forms.scale / (row.omega * MU0)
    path = ~np.isnan(modes.voltage)
    with np.errstate(invalid="ignore"):  # NaN voltages: the other branch
        kappa = np.where(
            path,
            modes.voltage / np.abs(modes.voltage) * np.sqrt(modes.phase.real),
            np.sqrt(pairing * np.diag(r) + 0j),
        )
    f = kappa[:, None] * np.linalg.solve(r, h.T) / forms.scale
    gam0 = gam[forms.lead]
    p = np.concatenate([h, gam0 * s], axis=1)
    n = len(gam)
    r_sym = 0.5 * (r + r.T)
    g = gam0 * (s.T @ e)
    pa, pu = p.T @ a, p.T @ u
    modal = np.sum(pa[:n] * np.linalg.solve(r_sym, pu[:n])) - np.sum(
        pa[n:] * np.linalg.solve(g, pu[n:])
    )
    robin = np.sum(a * (forms.robin @ forms.embed(u)))
    total = np.sum(row.weights * (f @ u)) - gam0 * robin - modal
    for k, col in enumerate(forms.excited):
        if col >= 0:
            total += a[:, col] @ (2 * forms.scale * h[:, k] / kappa[k])
    z = np.abs(modes.voltage) ** 2 * modes.phase / 2
    total += np.sum(row.gamma * gam)
    total += np.sum(np.where(path, row.impedance * z, 0.0))
    return total.real


# --- the pullback on forms with law pieces -----------------------------------------


def _theta(omega):
    """Two pieces' weights, analytic and not linear in ``omega``."""
    x = omega / OMEGA
    return np.array([0.4 + 0.2j * x**2, -0.3 + 0.1j * math.exp(x)], complex)


def _theta_slope(omega):
    x = omega / OMEGA
    return np.array([0.4j * x, 0.1j * math.exp(x)], complex) / OMEGA


def _piece_forms(rng, excited, lead):
    """Forms of three pieces (stored, two laws): the Robin ones tangential only."""
    tangential = np.arange(N_FREE) < 6
    tang_dof = rng.permutation(N_T)[:6]
    select = sp.csr_matrix((np.ones(6), (tang_dof, np.arange(6))), shape=(N_T, N_FREE))
    pieces = []
    for _ in range(3):
        t = _random(rng, N_T, N_FREE)
        t[:, ~tangential] = 0.0
        g = _random(rng, N_T, N_FREE)
        g[:, tangential] = 0.0
        pieces.append((sp.csr_matrix(g), sp.csr_matrix(t)))
    stored = FaceForms(
        coupling=sp.csr_matrix(pieces[0][0] + pieces[0][1]),
        robin=pieces[0][1],
        select=select,
        tangential=tangential,
        scale=SCALE,
        lead=lead,
        excited=excited,
        free_t=tang_dof,
        pieces=tuple(pieces),
        thetas=_theta,
        theta_slopes=_theta_slope,
    )
    return stored


def _case(seed, n_modes, excited, lead):
    rng = np.random.default_rng(seed)
    forms = _piece_forms(rng, excited, lead).at(OMEGA)
    modes = ModeValues(
        field=_random(rng, N_FREE, n_modes),
        gamma=_random(rng, n_modes) * 100,
        voltage=np.full(n_modes, complex(math.nan, math.nan)),
        phase=np.ones(n_modes, complex),
    )
    row = RowInputs(
        omega=OMEGA,
        adjoint=_random(rng, N_T, WIDTH),
        solution=_random(rng, N_T, WIDTH),
        weights=_random(rng, n_modes, WIDTH),
        gamma=_random(rng, n_modes),
        impedance=np.zeros(n_modes, complex),
    )
    return forms, modes, row


@pytest.mark.parametrize(
    ("n_modes", "excited", "lead"),
    [(1, [0], 0), (2, [1, -1], 1), (2, [0, 2], 0)],
    ids=["lone", "shared", "shared-columns"],
)
def test_the_pullback_at_a_law_face_matches_finite_differences(n_modes, excited, lead):
    forms, modes, row = _case(3, n_modes, excited, lead)
    assert forms.omega == OMEGA
    bars = pullback_row(forms, modes, row)
    # every pair names the frequency its forms were read at
    assert {p.omega for p in bars.pairs} == {OMEGA}
    # The central difference errs by h^2 |Psi'''| / 6 plus the round-off of
    # Psi (some 1e4, ulps of 1.8e-12 that move with the BLAS build) over 2h:
    # h = 5e-5 keeps both under the 2e-6 relative and 1e-6 absolute bounds of
    # the constant-permeability twin (the same forms and magnitudes)
    h = 5e-5

    def derivatives(name, index):
        out = []
        for step in (1.0, 1j):
            values = []
            for sign in (1, -1):
                shifted = getattr(modes, name).copy()
                shifted[index] += sign * h * step
                moved = ModeValues(**{**vars(modes), name: shifted})
                values.append(_psi(forms, moved, row))
            out.append((values[0] - values[1]) / (2 * h))
        return out

    def check(name, bar, index):
        dx, dy = derivatives(name, index)
        assert bar.real == pytest.approx(dx, rel=2e-6, abs=1e-6)
        assert -bar.imag == pytest.approx(dy, rel=2e-6, abs=1e-6)

    for k in range(n_modes):
        check("gamma", bars.gamma[k], k)
    for index in ((0, 0), (5, n_modes - 1), (N_FREE - 1, 0)):
        check("field", bars.field[index], index)


def test_the_forms_slope_is_the_derivative_of_the_forms_by_omega():
    forms = _piece_forms(np.random.default_rng(5), [0, 1], 0)
    slope = forms.slope(OMEGA)
    assert set(slope) == {"coupling_g", "coupling_t"}
    # fourth-order stencil of at(omega).coupling (g + t) at h = 1e-3 omega:
    # truncation h^4 |f^(5)| / 30 ~ 3e-14 relative (f^(5) ~ f / omega^5 for the
    # exponential and its square), round-off eps / 1e-3 ~ 2e-13
    h = 1e-3 * OMEGA

    def value(omega):
        return forms.at(omega).coupling.toarray()

    fd = (
        value(OMEGA - 2 * h)
        - 8 * value(OMEGA - h)
        + 8 * value(OMEGA + h)
        - value(OMEGA + 2 * h)
    ) / (12 * h)
    got = (slope["coupling_g"] + slope["coupling_t"]).toarray()
    assert np.abs(got - fd).max() <= 1e-9 * np.abs(got).max()
    assert np.abs(got).max() > 0


def test_forms_without_laws_are_their_own_frequency_reading():
    # no pieces: `at` is the identity, no slope, the pairs carry no frequency
    rng = np.random.default_rng(2)
    stored = _piece_forms(rng, [0], 0)
    plain = FaceForms(
        **{
            **{
                f: getattr(stored, f)
                for f in ("coupling", "robin", "select", "tangential")
            },
            "scale": SCALE,
            "lead": 0,
            "excited": [0],
            "free_t": stored.free_t,
        }
    )
    assert plain.at(OMEGA) is plain
    assert plain.slope(OMEGA) is None
    _, modes, row = _case(3, 1, [0], 0)
    assert {p.omega for p in pullback_row(plain, modes, row).pairs} == {None}


# --- the frequency term on a line with a law --------------------------------------


def _mu_line():
    mesh = _wave_mesh()
    return face_line(mesh, "face_mu")


def _wave_mesh():
    from gradient_cases import wave_mesh

    return wave_mesh(Path(tempfile.mkdtemp()))


def _face_psi(pp, position, row, omega):
    r"""``Psi`` of surface ``position`` at ``omega``, its stored row's traces held.

    As `test_port_pass._face_psi`, with the forms and the pencil read at
    ``omega`` (the law's weights included).
    """
    from gfem._engine.port_mode import FullReduction
    from gfem._engine.port_mode_adjoint import polish
    from gfem._engine.port_mode_normalization import normalize_rows
    from gfem._engine.port_rows import sample_factor
    from gfem._sweep.port_mode import _branch_gamma, _wavenumbers

    face = pp.faces[position]
    space, tang = face.space, face.forms.tangential
    factor = sample_factor(space, row.omega / (2 * math.pi))
    a, b = space.pencil.at(_wavenumbers(space.section, omega / (2 * math.pi))[0])
    n_modes = len(face.coupling.ports)
    field = np.zeros((len(space.free), n_modes), complex)
    gamma = np.zeros(n_modes, complex)
    voltage = np.full(n_modes, complex(math.nan, math.nan))
    phase = np.ones(n_modes, complex)
    for k, c in enumerate(face.coupling.ports):
        stored = c.sweep.basis[space.free] @ c.sweep.coords[0]
        gam = c.sweep.gamma[0] * space.section.scale
        x, lam = np.where(tang, gam * stored, stored), gam**2
        # Newton converges quadratically from a pair 1e-3 off in k0: four
        # steps reach the pair to round-off
        for _ in range(4):
            lam, x = polish(a, b, lam, x, factor=factor)
        gam = _branch_gamma(lam)
        norm = normalize_rows(
            FullReduction(space),
            space.mass,
            x[None, :],
            np.array([gam]),
            np.array([omega]),
            volts=pp._volts(space, c),
            reference=stored,
        )
        field[:, k], gamma[k] = norm.z[0], gam
        voltage[k], phase[k] = norm.voltage[0], norm.phase[0]
    a_tr, u_tr = row.traces[position]
    inputs = RowInputs(
        omega=omega,
        adjoint=a_tr,
        solution=u_tr,
        weights=row.weights[face.index],
        gamma=row.gamma[face.index],
        impedance=row.impedance[face.index],
    )
    return _psi(face.forms.at(omega), ModeValues(field, gamma, voltage, phase), inputs)


@pytest.fixture(scope="module")
def frequency_case():
    model = _mu_line()
    f0 = 12e9
    rule = _rule(model, gfem.Driven(frequency=(f0,)))
    system, network = rule.system(model)
    pp = port_pass.PortPass(rule, model, system, network, frozenset({FREQUENCY_KIND}))
    assert len(pp.faces) == 2
    assert all(f.space.section.mu_laws for f in pp.faces)
    rng = np.random.default_rng(1)
    n_ports, width = len(rule.port_names), pp.width
    traces = [
        (_random(rng, f.space.n_t, width), _random(rng, f.space.n_t, width))
        for f in pp.faces
    ]
    omega = 2 * math.pi * f0
    pp.rows[0] = Row(
        omega,
        traces,
        _random(rng, n_ports, width),
        _random(rng, n_ports),
        _random(rng, n_ports),
    )
    return pp, omega


def _frequency_difference(pp, position, omega, s):
    h = s * omega
    values = [
        _face_psi(pp, position, pp.rows[0], omega + j * h) for j in (-2, -1, 1, 2)
    ]
    return (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h)


@pytest.mark.parametrize("position", [0, 1])
def test_the_frequency_term_at_a_law_face_matches_finite_differences(
    frequency_case, position
):
    pp, omega = frequency_case
    bar = pp._face(position, pp.faces[position])[3][0]
    # Psi moves on the scale of omega itself (k0, the pairing and the law's
    # weights, whose resonance sits at 40 GHz), so the truncation at a
    # relative step s is about s^4 / 30, 3e-14 at s = 1e-3. Round-off: Psi
    # carries ulps (1e-14 each) from the Newton steps and the dense solves,
    # about 1e-12 relative over h = s omega (the constant-permeability twin's
    # measurement). The bound 1e-6 leaves six orders over both. Measured
    # relative errors (faces 0 and 1, s = 1e-3 and 5e-4): 1.5e-12, 2.0e-12,
    # 2.5e-12, 2.1e-13.
    for s in (1e-3, 5e-4):
        fd = _frequency_difference(pp, position, omega, s)
        assert bar == pytest.approx(fd, rel=1e-6), s


def test_the_frequency_term_fails_without_the_slope_of_the_law(
    frequency_case, monkeypatch
):
    pp, omega = frequency_case
    monkeypatch.setattr(FaceForms, "slope", lambda *_: None)
    for position in (0, 1):
        bar = pp._face(position, pp.faces[position])[3][0]
        fd = _frequency_difference(pp, position, omega, 1e-3)
        # the dropped theta' term is 1.9e-2 (face 0) and 6.0e-2 (face 1) of the
        # term, measured; the bound leaves a factor 19 under the smaller
        assert abs(bar - fd) > 1e-3 * abs(fd)


# --- the driven solve: a wave port on a face that holds a law -------------------------


WIDTH_MM, HEIGHT_MM = anisotropy.WR28[:2]
SLAB_LENGTH, CORE_WIDTH = 4.0, 3.0  # mm
#: The port mode is solved tightly: a reduced row is off by up to the tolerance,
#: which a difference sees and the polished gradient does not.
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct", port_mode_tolerance=1e-12)
#: Above the slab's cutoff (14.3 GHz with the law), below the law's 30 GHz pole.
FREQUENCIES = (16e9, 18e9)
#: A resonant, weakly lossy law: Re mu 1.8 to 2.0 over the band.
LAW = gfem.PermeabilityLaw(
    mu_inf=1.5,
    terms=[gfem.Lorentz(delta_eps=0.6, resonance_frequency=30e9, damping=1e9)],
)


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    """WR-28 with a 3 mm core ("core", the law) between cladding ("clad")."""
    edges = (
        np.linspace(0.0, WIDTH_MM, 9),
        np.linspace(0.0, HEIGHT_MM, 3),
        np.linspace(0.0, SLAB_LENGTH, 4),
    )
    tol = 1e-9

    def volume(c):
        return "core" if abs(c[0] - WIDTH_MM / 2) < CORE_WIDTH / 2 else "clad"

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - SLAB_LENGTH) < tol:
            return "port2"
        return "walls"

    mesh = sm.structured(edges, volume, surface)
    path = sm.write_msh22(tmp_path_factory.mktemp("slab") / "slab.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _slab_model(mesh, law):
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=8.0, mu_r=law),
            "clad": gfem.Material(eps_r=4.0),
        },
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _objective(mesh, make):
    def objective(x):
        result = gfem.solve(
            _slab_model(mesh, make(x)),
            gfem.Driven(frequency=FREQUENCIES),
            options=OPTIONS,
        )
        s = result.s.values
        return jnp.sum(jnp.abs(s[:, 1, 0]) ** 2 + 0.5 * jnp.real(s[:, 0, 0]))

    return objective


def _fourth_order(objective, x0, h):
    """Central difference of 4th order: truncation h^4 |f^(5)| / 30."""
    return (
        8 * (objective(x0 + h) - objective(x0 - h))
        - (objective(x0 + 2 * h) - objective(x0 - 2 * h))
    ) / (12 * h)


def _term(**changes):
    return dataclasses.replace(LAW.terms[0], **changes)


PARAMETERS = {
    "mu_inf": (lambda x: dataclasses.replace(LAW, mu_inf=x), 1.5),
    "delta_eps": (lambda x: dataclasses.replace(LAW, terms=[_term(delta_eps=x)]), 0.6),
    "resonance_frequency": (
        lambda x: dataclasses.replace(LAW, terms=[_term(resonance_frequency=x)]),
        30e9,
    ),
    "damping": (lambda x: dataclasses.replace(LAW, terms=[_term(damping=x)]), 1e9),
}


@pytest.mark.parametrize("name", sorted(PARAMETERS))
def test_law_parameters_at_a_wave_port_face_match_a_fourth_order_difference(slab, name):
    make, x0 = PARAMETERS[name]
    objective = _objective(slab, make)
    grad = float(jax.grad(objective)(x0))
    assert grad != 0
    # step h = 1e-3 x0: truncation h^4 |f^(5)| / 30 ~ 1e-13 |f| (f^(5) of
    # order f / x0^5), round-off delta |f| / h with delta ~ 1e-14 (direct
    # solves repeat to ~1e-12 relative of S; the port modes solved to 1e-12)
    # ~ 1e-11 |f| / x0: both far below the 1e-6 asked; a second step 2h
    # checks the pair
    a = _fourth_order(objective, x0, 1e-3 * x0)
    b = _fourth_order(objective, x0, 2e-3 * x0)
    scale = abs(grad) * x0
    assert abs(a - grad) * x0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)
    assert abs(b - grad) * x0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)


def test_node_gradients_at_a_wave_port_face_with_a_law_match_a_difference(slab):
    nodes = jnp.asarray(slab.nodes)
    # the nodes inside the walls' x extent slide along x, in the planes of the
    # PEC walls and of the port faces, which stay planar: the face's triangles
    # (the law region's edge among them) move in their plane
    x = np.asarray(nodes)[:, 0]
    inside = (x > x.min() + 1e-9) & (x < x.max() - 1e-9)
    direction = np.zeros(nodes.shape)
    direction[inside, 0] = np.random.default_rng(3).standard_normal(inside.sum())
    direction /= np.linalg.norm(direction)
    law = LAW

    def objective(t):
        moved = slab.with_nodes(nodes + t * direction)
        result = gfem.solve(
            _slab_model(moved, law),
            gfem.Driven(frequency=FREQUENCIES),
            options=OPTIONS,
        )
        s = result.s.values
        return jnp.sum(jnp.abs(s[:, 1, 0]) ** 2 + 0.5 * jnp.real(s[:, 0, 0]))

    grad = float(jax.grad(objective)(0.0))
    assert grad != 0
    # h = 1e-6 m against 1e-3 m edges: truncation (h/edge)^4 is nil, and
    # round-off is delta |f| / h ~ 1e-14 / 1e-6 = 1e-8 of f
    a = _fourth_order(objective, 0.0, 1e-6)
    b = _fourth_order(objective, 0.0, 2e-6)
    assert abs(a - grad) <= 1e-5 * abs(grad), (a, b, grad)
    assert abs(b - grad) <= 1e-5 * abs(grad), (a, b, grad)


def test_the_frequency_gradient_at_a_wave_port_face_with_a_law_matches_a_difference(
    slab,
):
    def objective(f):
        result = gfem.solve(
            _slab_model(slab, LAW), gfem.Driven(frequency=[f]), options=OPTIONS
        )
        s = result.s.values[0]
        return jnp.abs(s[1, 0]) ** 2 + 0.5 * jnp.real(s[0, 0])

    # The derivative is small here (the objective is near a turning point), so
    # the relative truncation error h^4 |f^(5)| / (30 |f'|) is large for a given
    # step: measured at 16 GHz, 1.1e-8 (h = 5e-4 f0) and 1.8e-7 (h = 1e-3 f0),
    # a factor 16 per doubling as a fourth-order stencil gives. A 2e-3 f0 step
    # would sit at 2.8e-6, truncation and not a gradient error.
    f0 = 16e9
    grad = float(jax.grad(objective)(f0))
    assert grad != 0
    a = _fourth_order(objective, f0, 5e-4 * f0)
    b = _fourth_order(objective, f0, 1e-3 * f0)
    scale = abs(grad) * f0
    assert abs(a - grad) * f0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)
    assert abs(b - grad) * f0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)
