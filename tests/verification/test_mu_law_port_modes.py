r"""Port modes on a face whose cross-section holds a permeability law.

A WR-28 guide filled with a permeability law, and the leaky slab of
`bend_cases` with a law in its core. Each law mode equals the mode of the
frozen constant section :math:`\mu(f)` solved at that one frequency (the law
section's pencil is :math:`(1/\mu_\infty) K + \theta K` against
:math:`(1/\mu) K`, which differ by round-off, 1e-14 relative), and in a uniform
guide TE10 has the closed form

.. math:: \gamma = \sqrt{(\pi/a)^2 - \varepsilon\,\mu(f)\,k_0^2}.

Tolerances. The eigenvector of a port mode is converged to ARPACK's
:math:`10^{-10}` over the gap to the next mode (about 0.5 here), so the
normalized field and the impedances agree to 1e-9 of the largest field entry;
the eigenvalue agrees to 1e-10 relative (the swept :math:`\gamma` 1e-10, the
swept bend :math:`\nu` the 2e-12 of the permittivity-law precedent). The closed
form differs from the discrete :math:`\gamma` by the mesh's cutoff error, 2e-8
at order 3 on 8 x 4 cells (the permittivity-law precedent measured 9e-9). Each
measured value is recorded beside its bound.
"""

import math
from pathlib import Path

import anisotropy
import bend_cases as bc
import numpy as np
import pytest
import scipy.constants

import gfem
from gfem._engine.dispersion import mu_at
from gfem._engine.port_mode import PortModeSpace
from gfem._port_section import port_section
from gfem._sweep.port_mode import port_mode_sweep

C0 = scipy.constants.c
A, B = (x * 1e-3 for x in anisotropy.WR28[:2])
EPS = 3.0
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
THREE = (14e9, 16e9, 18e9)
GRID = np.linspace(14e9, 18e9, 9)
CHECKED = (0, 4, 8)
VOLTAGE = ((A / 2, 0.0, 0.0), (A / 2, B, 0.0))
CURRENT = ((A / 4, B / 2, 0.0), (3 * A / 4, B / 2, 0.0))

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


def frozen(law, f):
    """The constant material of the law's permeability at ``f``."""
    mu = mu_at(law, 2 * math.pi * f)
    if law is LOSSLESS:
        return gfem.Material(eps_r=EPS, mu_r=mu.real)
    return gfem.MaterialField(eps_r=EPS, mu_r=complex(mu))


def te10(law, f):
    """TE10's propagation constant in the filled guide, 1/m, as ``alpha + i beta``.

    :math:`\\beta > 0` for a lossless guide (the branch the solver takes), and
    :math:`\\alpha > 0` for a lossy one.
    """
    k0 = 2 * math.pi * f / C0
    mu = mu_at(law, 2 * math.pi * f)
    gamma = np.sqrt(complex((math.pi / A) ** 2 - EPS * mu * k0**2))
    # a propagating lossless mode has Re gamma = 0 up to a signed zero
    lossless = abs(gamma.real) <= 1e-12 * abs(gamma)
    flip = gamma.imag < 0 if lossless else gamma.real < 0
    return -gamma if flip else gamma


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


def guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls")],
        ports=[
            gfem.WavePort("p1", "port1", voltage_path=VOLTAGE),
            gfem.WavePort("p2", "port2"),
        ],
    )


def points(n=10):
    """Ten points spread over the WR-28 port at z = 0, m."""
    x = (np.arange(5) + 0.5) / 5 * A
    y = (np.arange(2) + 0.5) / 2 * B
    xx, yy = np.meshgrid(x, y)
    return np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)[:n]


def field(result):
    return np.asarray(result.e_field.at(points()))


def gap(e, ref):
    """Largest entry difference of two fields, on the largest field entry."""
    return float(np.abs(e - ref).max() / np.abs(ref).max())


def aligned(e, ref):
    """``e`` times the unit phase that makes it overlap ``ref`` positively."""
    c = np.vdot(e, ref)
    return e * (c / abs(c))


def solve_one(model, f):
    return gfem.solve(model, gfem.PortMode("p1", f), options=OPTIONS)


@pytest.fixture(scope="module", params=sorted(LAWS))
def law(request):
    return LAWS[request.param]


@pytest.fixture(scope="module")
def law_model(mesh, law):
    return guide(mesh, gfem.Material(eps_r=EPS, mu_r=law))


# --- C3: each frequency solved alone ------------------------------------------------


@pytest.mark.parametrize("f", THREE)
def test_c3_a_law_mode_equals_the_frozen_mode_and_the_closed_form(
    mesh, law, law_model, f
):
    got = solve_one(law_model, f)
    want = solve_one(guide(mesh, frozen(law, f)), f)
    gamma, ref = complex(np.asarray(got.gamma)[0]), complex(np.asarray(want.gamma)[0])
    # measured over the three laws and frequencies: gamma 2.8e-15 (bound 1e-10),
    # Z_PV 4.6e-15 and the field 2.9e-13 of max |E| (bound 1e-9), the closed
    # form 9.2e-9 (Debye at 14 GHz; bound 2e-8, the precedent's)
    assert abs(gamma - ref) <= 1e-10 * abs(ref)
    n_eff, n_ref = complex(np.asarray(got.n_eff)[0]), complex(np.asarray(want.n_eff)[0])
    assert abs(n_eff - n_ref) <= 1e-10 * abs(n_ref)
    z, z_ref = complex(np.asarray(got.Z_PV)[0]), complex(np.asarray(want.Z_PV)[0])
    assert abs(z - z_ref) <= 1e-9 * abs(z_ref)
    assert gap(field(got), field(want)) <= 1e-9
    assert abs(gamma - te10(law, f)) <= 2e-8 * abs(gamma)


# The two cores assemble pencils that agree to round-off (1e-14); each solve's
# eigenvalue is within ARPACK's 1e-10 |lambda - sigma| of its pencil's, the
# shift at the closed straight mode with |lambda - sigma| / |lambda| = 0.013:
# the two nu agree to 1.3e-12 at worst, the bound 2e-12 of the permittivity-law
# precedent. Measured 3.5e-16 (the same Krylov path on both); the law frozen at
# the slab's frequency instead of the solve's is 1.5e-3 off at 0.95 and 1.05.
NU_RTOL = 2e-12


@pytest.fixture(scope="module")
def slab_mesh(tmp_path_factory):
    return bc.slab_mesh(tmp_path_factory.mktemp("slab") / "slab_Ey.msh", "Ey")


def slab_law():
    f = bc.SLAB_F
    return gfem.PermeabilityLaw(
        mu_inf=1.0,
        terms=[
            gfem.Lorentz(delta_eps=0.3, resonance_frequency=3 * f, damping=0.05 * f)
        ],
    )


def slab_pair(slab_mesh, f):
    base = bc.slab_model(slab_mesh)
    law = slab_law()
    mu = mu_at(law, 2 * math.pi * f)
    with_law = base.with_material("core", gfem.Material(eps_r=4.0, mu_r=law))
    constant = base.with_material(
        "core", gfem.MaterialField(eps_r=4.0, mu_r=complex(mu))
    )
    return with_law, constant


@pytest.mark.parametrize("scale", [0.95, 1.0, 1.05])
def test_c3_a_bent_law_mode_equals_the_frozen_bent_mode(slab_mesh, scale):
    f = bc.SLAB_F * scale
    with_law, constant = slab_pair(slab_mesh, f)
    radius = 5e-6
    bend = bc.slab_bend_m(radius)
    got = bc.solve_mode(with_law, f, bend, order=2)
    want = bc.solve_mode(constant, f, bend, order=2)
    nu, nu_ref = bc.nu_of(got, radius), bc.nu_of(want, radius)
    assert abs(nu - nu_ref) <= NU_RTOL * abs(nu_ref)
    if scale != 1.0:
        # discrimination: the core frozen at the slab's frequency is 1e-3 off
        _, at_f0 = slab_pair(slab_mesh, bc.SLAB_F)
        other = bc.nu_of(bc.solve_mode(at_f0, f, bend, order=2), radius)
        assert abs(other - nu_ref) > 1e-4 * abs(nu_ref)


# --- R3: a swept mode against the frozen mode at each frequency -----


@pytest.fixture(scope="module")
def swept(law_model):
    return gfem.solve(law_model, gfem.PortMode("p1", GRID), options=OPTIONS)


def test_r3_the_swept_mode_equals_the_frozen_mode_at_each_frequency(mesh, law, swept):
    gammas = np.asarray(swept.gamma)
    z_pv = np.asarray(swept.Z_PV)
    e = field(swept)
    for i in CHECKED:
        ref = solve_one(guide(mesh, frozen(law, GRID[i])), GRID[i])
        want = complex(np.asarray(ref.gamma)[0])
        # measured at worst over the laws: gamma 3.6e-15 (bound 1e-10), Z_PV
        # 4.3e-15 and the field 2.9e-13 of max |E| (bound 1e-9)
        assert abs(gammas[i] - want) < 1e-10 * abs(want)
        zr = complex(np.asarray(ref.Z_PV)[0])
        assert abs(z_pv[i] - zr) <= 1e-9 * abs(zr)
        e_ref = field(ref)[0]
        # the swept phase continues from row 0; the gauge of an exact solve is
        # its own: align, then compare on the largest field entry
        assert gap(aligned(e[i], e_ref), e_ref) <= 1e-9
        if i == 0:
            # the first row has the exact solve's gauge: no alignment
            assert gap(e[i], e_ref) <= 1e-9
    closed = np.array([te10(law, f) for f in GRID])
    # measured 4.8e-9 (Debye), 1.6e-9, 5.0e-10
    assert np.abs(gammas - closed).max() <= 2e-8 * np.abs(closed).max()


# --- R4: a lossy law on the slab of the sweep tests, 50 points -----

SLAB_DATA = Path(__file__).parents[1] / "unit" / "data" / "slab_waveguide.msh"
WR90_A, WR90_B = 22.86e-3, 10.16e-3
FINE = np.linspace(10e9, 20e9, 50)
ROWS = (3, 17, 30, 44)
# below the pole at 30 GHz and Re mu > 0 over the band; lossy. A weaker law than
# the C-law Lorentz (delta 0.5): with it the slab's mode 1 crosses mode 2 before
# 19 GHz, where a single-frequency solve ranks the other mode first
SLAB_LAW = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=0.3, resonance_frequency=30e9, damping=1e9)],
)


def wr90_slab(material):
    mesh = gfem.Mesh.from_gmsh(SLAB_DATA, length_unit="mm")
    return gfem.Model(
        mesh,
        materials={"slab": material, "air": gfem.Material()},
        boundaries=[gfem.PEC("walls")],
        ports=[
            gfem.WavePort("p1", "port1", voltage_path=((4e-3, 0, 0), (4e-3, WR90_B, 0)))
        ],
    )


def wr90_points(n=12):
    x = (np.arange(n) + 0.5) / n * WR90_A
    y = (np.arange(n // 2) + 0.5) / (n // 2) * WR90_B
    xx, yy = np.meshgrid(x, y)
    return np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)


@pytest.fixture(scope="module")
def slab_model():
    return wr90_slab(gfem.Material(eps_r=4.0, mu_r=SLAB_LAW))


@pytest.fixture(scope="module")
def slab_sweep(slab_model):
    space = PortModeSpace(port_section(slab_model, slab_model.ports[0]), 2)
    [sweep] = port_mode_sweep(
        space, FINE, [1], tolerance=1e-6, ports=[slab_model.ports[0]]
    )
    return space, sweep


def test_r4_the_swept_slab_mode_equals_exact_solves_of_the_same_law(slab_model):
    swept = gfem.solve(slab_model, gfem.PortMode("p1", FINE))
    solved = np.asarray(swept.solved)
    assert solved[0]
    assert solved[-1]
    # the count of exact solves is reported, not gated: 5 of 50 (measured)
    assert np.asarray(swept.residual).max() <= 1e-6
    pts = wr90_points()
    for i in ROWS:
        ref = gfem.solve(slab_model, gfem.PortMode("p1", FINE[i]))
        assert bool(np.asarray(ref.solved)[0])
        got, want = np.asarray(swept.gamma)[i], np.asarray(ref.gamma)[0]
        # the precedent's bounds, 1e-8 and 1e-5 (the sweep's tolerance is 1e-6 on
        # the backward error); measured 5.9e-15 and 3.8e-7 at worst. The swept
        # phase continues from row 0 and the lossy law rotates it (1e-3 to 3e-2
        # unaligned): align, as in the WR-28 check
        np.testing.assert_allclose(got, want, rtol=1e-8)
        e = np.asarray(swept.e_field.at(pts))[i]
        e_ref = np.asarray(ref.e_field.at(pts))[0]
        e = aligned(e.ravel(), e_ref.ravel())
        assert np.linalg.norm(e - e_ref.ravel()) / np.linalg.norm(e_ref) < 1e-5


def test_r4_every_row_carries_one_watt_and_the_power_of_the_law_at_its_frequency(
    slab_sweep,
):
    space, sweep = slab_sweep
    mu_inf = wr90_slab(gfem.Material(eps_r=4.0, mu_r=1.0))
    inf_space = PortModeSpace(port_section(mu_inf, mu_inf.ports[0]), 2)
    worst_unit = worst_direct = worst_inf = 0.0
    far = 0.0
    for i, f in enumerate(FINE):
        c = sweep.basis @ sweep.coords[i]
        gamma = sweep.gamma[i] * space.section.scale
        omega = 2 * math.pi * f
        power = space.power(c, gamma, omega)
        worst_unit = max(worst_unit, abs(abs(power) - 1.0))
        worst_direct = max(worst_direct, abs(power - sweep.power[i]))
        # the same field read with the frozen mu_inf section: the law's
        # frequency dependence is what keeps the power at one watt
        far = max(far, abs(inf_space.power(c, gamma, omega) - power))
        worst_inf = max(worst_inf, abs(abs(inf_space.power(c, gamma, omega)) - 1.0))
    # measured 2.2e-15 and 2.2e-15 against 1e-10 (the precedent's bound); the
    # mu_inf reading is 0.89 off one watt at its worst row
    assert worst_unit < 1e-10
    assert worst_direct < 1e-10
    assert far > 1e-3
    np.testing.assert_allclose(
        sweep.z_pv,
        np.abs(sweep.voltage) ** 2 / (2 * np.conj(sweep.power)),
        rtol=1e-12,
    )
    assert np.abs(sweep.z_pv.imag).max() > 0  # a lossy law


# --- R6: the impedances of a three-frequency law mode -----


def test_r6_the_path_impedances_equal_the_frozen_ones_per_frequency(
    mesh, law, law_model
):
    mode = gfem.solve(law_model, gfem.PortMode("p1", THREE), options=OPTIONS)
    kinds = {
        "Z_PV": {"voltage_path": VOLTAGE},
        "Z_PI": {"current_path": CURRENT},
        "Z_VI": {"voltage_path": VOLTAGE, "current_path": CURRENT},
    }
    for i, f in enumerate(THREE):
        ref = solve_one(guide(mesh, frozen(law, f)), f)
        for name, paths in kinds.items():
            got = complex(np.asarray(gfem.characteristic_impedance(mode, **paths))[i])
            want = complex(np.asarray(gfem.characteristic_impedance(ref, **paths))[0])
            # eigenvector level (ARPACK 1e-10 over a gap of about 0.5); measured
            # 7.8e-14 at worst (Z_PI, Debye), 6e-14 and 2e-14 for the others
            assert abs(got - want) <= 1e-9 * abs(want), name


# --- R7: the junction of two law modes -----


def test_r7_a_wr28_junction_equals_the_frozen_one(mesh, law, law_model):
    f = THREE[1]
    ref_model = guide(mesh, frozen(law, f))
    bend = gfem.Bend(0.012, outward="+x", at=(A / 2, 0.0, 0.0))
    tau = []
    for model in (law_model, ref_model):
        straight = bc.solve_mode(model, f, order=3)
        bent = bc.solve_mode(model, f, bend, order=3)
        tau.append(
            complex(np.asarray(gfem.junction_coupling(model, straight, bent))[0])
        )
    # a pairing of two eigenvectors, each to 1e-9; measured 1.7e-15 at worst
    assert abs(tau[0] - tau[1]) <= 1e-9 * abs(tau[1])
    # the bend changes the mode (measured 1.4e-4 off one at worst). A uniform
    # fill's mu cancels in the normalized pairing: the slab below, whose core
    # differs from its cladding, is the check that reads theta
    assert abs(tau[1] - 1.0) > 1e-5


def test_r7_a_bent_slab_junction_equals_the_frozen_one(slab_mesh):
    # off the law's reference frequency: mu(f) differs from mu(f0)
    f = bc.SLAB_F * 1.05
    with_law, constant = slab_pair(slab_mesh, f)
    bend = bc.slab_bend_m(5e-6)
    tau = []
    for model in (with_law, constant):
        straight = bc.solve_mode(model, f, order=2)
        bent = bc.solve_mode(model, f, bend, order=2)
        tau.append(
            complex(np.asarray(gfem.junction_coupling(model, straight, bent))[0])
        )
    # measured 3.4e-16 against 1e-9
    assert abs(tau[0] - tau[1]) <= 1e-9 * abs(tau[1])
    assert abs(tau[1]) < 1.0 - 1e-3
    # discrimination: the core frozen at the slab's own frequency gives another
    # coupling: 8.1e-5 relative, 1e-6 leaves a factor 80
    _, at_f0 = slab_pair(slab_mesh, bc.SLAB_F)
    straight = bc.solve_mode(at_f0, f, order=2)
    bent = bc.solve_mode(at_f0, f, bend, order=2)
    other = complex(np.asarray(gfem.junction_coupling(at_f0, straight, bent))[0])
    assert abs(other - tau[1]) > 1e-6 * abs(tau[1])


# --- A3: absorbing edges beside a law ---------------------------------------------


@pytest.fixture(scope="module")
def open_mesh(tmp_path_factory):
    """WR-28's cross-section with absorbing sides (x = 0, a), 2 mm long."""
    import structured_meshes as sm

    a, b = anisotropy.WR28
    length = 2.0
    edges = (np.linspace(0, a, 9), np.linspace(0, b, 5), np.linspace(0, length, 3))
    tol = 1e-9 * a

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if abs(c[0]) < tol or abs(c[0] - a) < tol:
            return "sides"
        return "walls"

    mesh = sm.structured(edges, lambda _: "fill", surface)
    path = sm.write_msh22(Path(tmp_path_factory.mktemp("open")) / "open.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def open_guide(mesh, material):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls"), gfem.Absorbing("sides")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def test_a3_the_swept_mode_beside_order_1_absorbing_edges_equals_the_frozen_mode(
    open_mesh,
):
    """A lossless law: the frozen section's stored admittance is sqrt(eps / mu(f)).

    A lossy law has no exact frozen twin (a complex constant mu is stored as
    1 / Re(1 / mu), the law reads Re mu: they differ at order tan^2).
    """
    material = gfem.Material(eps_r=EPS, mu_r=LOSSLESS)
    swept = np.asarray(
        gfem.solve(
            open_guide(open_mesh, material), gfem.PortMode("p1", GRID), options=OPTIONS
        ).gamma
    )
    errors = []
    for i in CHECKED:
        ref = solve_one(open_guide(open_mesh, frozen(LOSSLESS, GRID[i])), GRID[i])
        want = complex(np.asarray(ref.gamma)[0])
        errors.append(abs(swept[i] - want) / abs(want))
    # bound 1e-10 as the permittivity-law precedent (measured 1e-15 there):
    # round-off of the few-term pencil sum 1e-14, the eigenvalue tolerance 1e-10
    assert max(errors) < 1e-10
    # discrimination: the edges frozen at mu_inf move gamma by far more
    inf = open_guide(open_mesh, gfem.Material(eps_r=EPS, mu_r=LOSSLESS.mu_inf))
    stale = np.asarray(solve_one(inf, GRID[0]).gamma)[0]
    assert abs(swept[0] - stale) > 1e-3 * abs(swept[0])
