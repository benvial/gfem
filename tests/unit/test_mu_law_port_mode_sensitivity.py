r"""Port-section cotangents of a permeability law's parameters against assembled forms.

The reference of every check is the form re-assembled on a section rebuilt
with the moved law: ``F(p) = Re q^T (A(p) - lam B(p)) x`` for the pencil, and
the explicit power, gauge and coupling forms read at ``omega``, for fixed
random complex ``q``, ``x``, ``lam``. The derivative by ``p`` is the fourth
order central stencil
$(-F(2h) + 8F(h) - 8F(-h) + F(-2h))/(12h)$ at $h = 10^{-3}p_0$.

Tolerance. The stencil's truncation is $h^4|F^{(5)}|/30$ with $h=10^{-3}p_0$
and $F^{(5)}\sim F'/\ell^4$ for the parameter's scale $\ell\ge p_0/30$ (the
resonance and damping sit within a factor 30 of the frequency), so at most
$(h/\ell)^4/30\approx3\times10^{-9}\cdot|F'|\cdot 10^{-3}$, about $10^{-10}$
relative. The round-off is $\delta|F|/h$ with $\delta\approx10^{-16}$ of the
assembled sums, so $10^{-13}|F|/(p_0|F'|)$ relative: $10^{-9}$ at most for the weak
Debye strength ($p_0=10^{-3}$, $|F|/(p_0|F'|)\approx10^{4}$). The bound
$10^{-8}$ leaves a factor 3.5 over the worst measured error (the explicit
forms) and 10 over the pencil's, which is round-off (the Debye strength).
Measured at $h$ and $2h$ (truncation grows 16-fold, round-off halves): pencil
worst $9.2\times10^{-10}$ (Debye strength, round-off; $2.9\times10^{-10}$ for a
Lorentz resonance at 24 GHz, truncation, 16 times larger at $2h$), explicit
forms worst $2.9\times10^{-9}$.
The slot check compares the same sums regrouped: $10^{-12}$ is a few hundred
$\varepsilon$ over the 10^2 triangles.
"""

import dataclasses
import math

import anisotropy
import numpy as np
import pytest
import scipy.constants

import gfem
from gfem._engine.dispersion import d_mu
from gfem._engine.port_mode import PortModeSpace
from gfem._engine.port_mode_adjoint import scalar_cotangents
from gfem._engine.port_mode_sensitivity import (
    FormPair,
    SectionKernel,
    mu_law_cotangents,
    owned,
)
from gfem._port_section import port_section

C0 = scipy.constants.c
ORDER = 2
EPS = 3.0
# 4th-order stencil bound, derived in the module docstring
FD_RTOL = 1e-8
# the slot cotangent and the per-triangle sum are the same sums, regrouped
SLOT_RTOL = 1e-12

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
FREQUENCIES = (12e9, 18e9, 24e9)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


def section_of(mesh, law, *, beside=None):
    materials = {"fill": gfem.Material(eps_r=EPS, mu_r=law)}
    if beside is not None:
        materials = beside(law)
    model = gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    return port_section(model, model.ports[0])


def moved(law, key, value):
    """``law`` with parameter ``key`` (a `d_mu` key) set to ``value``."""
    if key == ("mu_inf",):
        return gfem.PermeabilityLaw(mu_inf=value, terms=list(law.terms))
    i, name = key
    terms = list(law.terms)
    fields = {f: getattr(terms[i], f) for f in terms[i].__dataclass_fields__}
    fields[name] = value
    terms[i] = type(terms[i])(**fields)
    return gfem.PermeabilityLaw(mu_inf=law.mu_inf, terms=terms)


def parameter(law, key):
    return (
        float(law.mu_inf) if key == ("mu_inf",) else getattr(law.terms[key[0]], key[1])
    )


def stencil(at, p0):
    h = 1e-3 * p0
    return (-at(p0 + 2 * h) + 8 * at(p0 + h) - 8 * at(p0 - h) + at(p0 - 2 * h)) / (
        12 * h
    )


def random_vectors(space, n_left, seed=0):
    rng = np.random.default_rng(seed)
    cplx = lambda m: rng.standard_normal(m) + 1j * rng.standard_normal(m)  # noqa: E731
    n = len(space.free)
    return cplx(n), cplx(n), complex(rng.standard_normal() + 0.3j), cplx(n_left)


def omega_k0(section, f):
    omega = 2 * math.pi * f
    return omega, omega / C0 * section.scale


CASES = [(name, f) for name in LAWS for f in FREQUENCIES]
IDS = [f"{name}-{f / 1e9:g}GHz" for name, f in CASES]


@pytest.mark.parametrize(("name", "f"), CASES, ids=IDS)
def test_pencil_cotangents_match_the_assembled_forms(mesh, name, f):
    law = LAWS[name]
    section = section_of(mesh, law)
    space = PortModeSpace(section, ORDER)
    omega, k0 = omega_k0(section, f)
    q, x, lam, _ = random_vectors(space, 0)
    cot = SectionKernel(space, k0).cotangents([(q, x, lam)])
    got = mu_law_cotangents(section, cot, omega)
    assert set(got) == {("mu_law", "fill", *k) for k in d_mu(law, omega)}

    def value(sec):
        a, b = PortModeSpace(sec, ORDER).pencil.at(k0)
        return complex(q @ (a @ x) - lam * (q @ (b @ x))).real

    for key in d_mu(law, omega):
        p0 = parameter(law, key)
        if p0 == 0.0:  # a lossless law's damping: no two-sided step
            continue
        fd = stencil(lambda p, key=key: value(section_of(mesh, moved(law, key, p))), p0)
        g = got[("mu_law", "fill", *key)]
        assert g == pytest.approx(fd, rel=FD_RTOL, abs=1e-12 * abs(fd)), key


FORMS = ("power_g", "power_t", "gauge_n", "gauge_t", "coupling_g", "coupling_t")


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(("name", "f"), CASES[::4], ids=IDS[::4])
def test_explicit_forms_match_the_assembled_forms(mesh, name, f, form):
    law = LAWS[name]
    section = section_of(mesh, law)
    space = PortModeSpace(section, ORDER)
    omega, k0 = omega_k0(section, f)
    n_left = space.n_t if form.startswith("coupling") else len(space.free)
    _, right, _, left = random_vectors(space, n_left, seed=3)
    weight = 0.7 - 0.4j
    pair = FormPair(
        form, None if form.startswith("gauge") else left, right, weight, omega=omega
    )
    cot = SectionKernel(space, k0).explicit([pair])
    got = mu_law_cotangents(section, cot, omega)

    def value(sec):
        sp = PortModeSpace(sec, ORDER)
        if form.startswith("power"):
            g, t = sp.power_forms_at(omega)
            return weight * (left @ ((g if form.endswith("_g") else t) @ right))
        if form.startswith("gauge"):
            ln, lt = sp.gauge_forms_at(omega)
            return weight * ((ln if form.endswith("_n") else lt) @ right)
        g, t = sp.coupling_forms_at(omega)
        return weight * (left @ ((g if form.endswith("_g") else t) @ right))

    for key in d_mu(law, omega):
        p0 = parameter(law, key)
        if p0 == 0.0:
            continue
        fd = stencil(
            lambda p, key=key: value(section_of(mesh, moved(law, key, p))).real, p0
        )
        g = got[("mu_law", "fill", *key)]
        assert g == pytest.approx(fd, rel=FD_RTOL, abs=1e-12 * abs(fd)), (form, key)


def test_the_slot_cotangent_is_the_row_sum_of_the_nu_cotangents(mesh):
    section = section_of(mesh, LORENTZ)
    space = PortModeSpace(section, ORDER)
    _, k0 = omega_k0(section, 18e9)
    q, x, lam, _ = random_vectors(space, 0, seed=5)
    cot = SectionKernel(space, k0).cotangents([(q, x, lam)])
    slots = scalar_cotangents(space.pencil, lam, q, x)
    (slot,) = {item.slot for item in space.form_items if item.input == ("mu_law", 0)}
    rows = section.mu_law_rows(0)
    total = (
        cot.nu_nn[rows].sum()
        + cot.nu_tt[rows][:, 0, 0].sum()
        + cot.nu_tt[rows][:, 1, 1].sum()
    )
    assert slots[slot] == pytest.approx(total, rel=SLOT_RTOL)


def test_owned_drops_the_nu_cotangent_of_the_mu_law_rows_only():
    from pathlib import Path

    slab = gfem.Mesh.from_gmsh(
        Path(__file__).parent / "data" / "slab_waveguide.msh", length_unit="mm"
    )
    model = gfem.Model(
        slab,
        materials={
            "slab": gfem.Material(eps_r=4.0, mu_r=LORENTZ),
            "air": gfem.Material(mu_r=1.7),
        },
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    section = port_section(model, model.ports[0])
    assert [r for r, _ in section.mu_laws] == ["slab"]
    space = PortModeSpace(section, ORDER)
    _, k0 = omega_k0(section, 18e9)
    q, x, lam, _ = random_vectors(space, 0, seed=6)
    cot = SectionKernel(space, k0).cotangents([(q, x, lam)])
    kept = owned(cot, section)
    rows = section.mu_law_rows(0)
    assert rows.any()
    assert not rows.all()
    assert not np.any(kept.nu_tt[rows])
    assert not np.any(kept.nu_nn[rows])
    assert np.any(cot.nu_nn[rows])
    # the frozen-mu region keeps its mu_r cotangent, bit for bit
    np.testing.assert_array_equal(kept.nu_nn[~rows], cot.nu_nn[~rows])
    np.testing.assert_array_equal(kept.nu_tt[~rows], cot.nu_tt[~rows])
    assert np.any(kept.nu_nn[~rows])


# --- refusals ----------------------------------------------------------------

A, B = (x * 1e-3 for x in anisotropy.WR28[:2])
VOLTAGE = ((A / 2, 0.0, 0.0), (A / 2, B, 0.0))
CURRENT = ((A / 4, B / 4, 0.0), (3 * A / 4, B / 4, 0.0))
SOLVE = gfem.SolverOptions(order=3, linear_solver="direct")


@pytest.fixture(scope="module")
def halves(tmp_path_factory):
    """A WR-28 guide, "fill" (a mu law) below y = b/2 and "other" above it."""
    from pathlib import Path

    import structured_meshes as sm

    edges = (
        np.linspace(0, A * 1e3, 9),
        np.linspace(0, B * 1e3, 5),
        np.linspace(0, 2.0, 3),
    )
    tol = 1e-9 * A * 1e3

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - 2.0) < tol:
            return "port2"
        if abs(c[0]) < tol or abs(c[0] - A * 1e3) < tol:
            return "sides"
        return "walls"

    mesh = sm.structured(
        edges, lambda c: "fill" if c[1] < B * 500 else "other", surface
    )
    directory = tmp_path_factory.mktemp("halves")
    path = sm.write_msh22(Path(directory) / "halves.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def halves_model(mesh, eps, *, side):
    other = gfem.MaterialField(eps_r=eps * np.ones(len(mesh.elements("other"))))
    return gfem.Model(
        mesh,
        materials={"fill": gfem.Material(eps_r=EPS, mu_r=LORENTZ), "other": other},
        boundaries=[gfem.PEC("walls"), side],
        ports=[
            gfem.WavePort("p1", "port1", voltage_path=VOLTAGE),
            gfem.WavePort("p2", "port2"),
        ],
    )


def test_explicit_pairs_are_grouped_by_frequency_only_with_a_mu_law(
    halves, monkeypatch
):
    import jax

    calls = []
    original = SectionKernel.explicit

    def counting(self, pairs):
        calls.append(sorted({p.omega for p in pairs}, key=repr))
        return original(self, pairs)

    monkeypatch.setattr(SectionKernel, "explicit", counting)
    frequencies = (15e9, 17e9)

    def objective(eps, law):
        other = gfem.MaterialField(eps_r=eps * np.ones(len(halves.elements("other"))))
        fill = gfem.Material(eps_r=EPS, mu_r=LORENTZ if law else 1.3)
        model = gfem.Model(
            halves,
            materials={"fill": fill, "other": other},
            boundaries=[gfem.PEC("walls"), gfem.PEC("sides")],
            ports=[
                gfem.WavePort("p1", "port1", voltage_path=VOLTAGE),
                gfem.WavePort("p2", "port2"),
            ],
        )
        result = gfem.solve(model, gfem.PortMode("p1", frequencies), options=SOLVE)
        return jax.numpy.abs(result.Z_PV).sum() + result.gamma.imag.sum()

    jax.grad(objective)(3.0, False)
    assert len(calls) == 1
    calls.clear()
    jax.grad(objective)(3.0, True)
    # one call per row frequency, each with its own omega
    assert [len(c) for c in calls] == [1, 1]
    assert {c[0] for c in calls} == {2 * np.pi * f for f in frequencies}


# --- the absorbing edges beside the law ----------------------------------------------


@pytest.fixture(scope="module")
def open_mesh(tmp_path_factory):
    """WR-28's cross-section with absorbing sides (x = 0, a), 2 mm long."""
    from pathlib import Path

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


def open_section(mesh, law):
    model = gfem.Model(
        mesh,
        materials={"fill": gfem.Material(eps_r=EPS, mu_r=law)},
        boundaries=[gfem.PEC("walls"), gfem.Absorbing("sides", order=1)],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    return port_section(model, model.ports[0])


@pytest.mark.parametrize("name", ["lorentz", "lossless"])
@pytest.mark.parametrize("f", FREQUENCIES)
def test_the_absorbing_edge_cotangent_matches_the_assembled_pencil(open_mesh, name, f):
    # F(p) = Re q^T (A(p) - lam B(p)) x with the edges' stored admittance and
    # the law's scalar rebuilt at each p; the derivative adds the edge slot's
    # cotangent, -1/2 theta Re(d_p mu) / Re mu per parameter. The stencil's
    # bound is the module docstring's (1e-8, h = 1e-3 p0). Measured at h and 2h
    # over both laws and the three frequencies: worst 4.2e-10 at h and 6.8e-9
    # at 2h (the resonance frequency at 24 GHz: truncation, 16-fold from h to
    # 2h); the other parameters stay at or under 1e-11 (round-off)
    law = LAWS[name]
    section = open_section(open_mesh, law)
    assert (section.absorbing_mu_law == 0).all()
    space = PortModeSpace(section, ORDER)
    omega, k0 = omega_k0(section, f)
    q, x, lam, _ = random_vectors(space, 0, seed=7)
    cot = SectionKernel(space, k0).cotangents([(q, x, lam)])
    assert set(cot.absorbing_mu_law) == {0}
    got = mu_law_cotangents(section, cot, omega)

    def value(sec):
        a, b = PortModeSpace(sec, ORDER).pencil.at(k0)
        return complex(q @ (a @ x) - lam * (q @ (b @ x))).real

    for key in d_mu(law, omega):
        p0 = parameter(law, key)
        if p0 == 0.0:
            continue
        fd = stencil(
            lambda p, key=key: value(open_section(open_mesh, moved(law, key, p))), p0
        )
        g = got[("mu_law", "fill", *key)]
        assert g == pytest.approx(fd, rel=FD_RTOL, abs=1e-12 * abs(fd)), key
        if key[-1] not in ("mu_inf", "delta_eps"):
            # the damping moves Re mu by a factor (gamma / f)^2 less: its edge
            # term is below the discrimination's margin
            continue
        # the edge term is part of the sum: without it the check fails
        bare = dataclasses.replace(cot, absorbing_mu_law={})
        without = mu_law_cotangents(section, bare, omega)[("mu_law", "fill", *key)]
        assert abs(without - fd) > 1e-3 * abs(fd), key
