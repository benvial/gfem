r"""Traced path impedances on a section with a permeability law, and stretched rows.

The impedance of a traced port mode is the same sums as the concrete one,
with each law's weight $\theta_g(\omega)$ (the conjugate for the power's
form) read on the host at the mode's own frequencies and the pieces of the
section's $\nu_{tt}$ contracted with the traced DOF vector.

Tolerances. The gradients meet the fourth-order central difference of
`finite_differences` at the step $h=10^{-3}p_0$: truncation
$(h/\ell)^4/30\le3\times10^{-13}$ for a scale $\ell\ge p_0/30$, round-off
$1.5\,\epsilon\,|f|/(h|f'|)$ with the direct solves' $\epsilon\approx10^{-14}$
and $|f|/(p_0|f'|)$ up to $10^2$: up to $1.5\times10^{-9}$. The bound is
$10^{-8}$. Measured at $h$ and $2h$ (relative error of the gradient):
the eps of the neighbour, $h=3\times10^{-3}$ and $6\times10^{-3}$: Z_PV
$1.4\times10^{-11}$ and $1.1\times10^{-10}$ (truncation), Z_PI
$2.5\times10^{-9}$ and $4.2\times10^{-10}$ (round-off, the largest), Z_VI
$1.4\times10^{-10}$ and $5.6\times10^{-11}$; the law inside the bend,
$\le1.5\times10^{-11}$ and $\le3.8\times10^{-11}$; inside the slab's
stretched cladding, core and layer, $\le1.3\times10^{-9}$ at $h$ and
$\le3.3\times10^{-9}$ at $2h$. The concrete and traced values run the same
operations on the same section and differ only by the order of the sums:
measured $5\times10^{-16}$, bound $10^{-12}$ (a few hundred $\epsilon$ over
the $10^2$ DOFs).
"""

from __future__ import annotations

from pathlib import Path

import anisotropy
import bend_cases as bc
import bloch_port_cases as bpc
import finite_differences as fd
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine.port_mode import PortModeSpace

EPS = 3.0
LORENTZ = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=30e9, damping=1e9)],
)
A, B = (x * 1e-3 for x in anisotropy.WR28[:2])
VOLTAGE = ((A / 2, 0.0, 0.0), (A / 2, B, 0.0))
CURRENT = ((A / 4, B / 4, 0.0), (3 * A / 4, B / 4, 0.0))
SOLVE = gfem.SolverOptions(order=3, linear_solver="direct")


@pytest.fixture(scope="module")
def halves(tmp_path_factory):
    """A WR-28 guide, "fill" (a mu law) below y = b/2 and "other" above it.

    The interface between them carries no boundary: the field crosses it.
    """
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
        if abs(c[1] - B * 500) < tol:
            return ""  # the interface between the halves is not a wall
        return "walls"

    mesh = sm.structured(
        edges, lambda c: "fill" if c[1] < B * 500 else "other", surface
    )
    path = sm.write_msh22(Path(tmp_path_factory.mktemp("halves")) / "halves.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


FD_RTOL = 1e-8
VALUE_RTOL = 1e-12
FREQUENCIES = (15e9, 17e9)
PATHS = {
    "Z_PV": {"voltage_path": VOLTAGE},
    "Z_PI": {"current_path": CURRENT},
    "Z_VI": {"voltage_path": VOLTAGE, "current_path": CURRENT},
}


def model_of(mesh, eps, mu_r):
    other = gfem.MaterialField(eps_r=eps * np.ones(len(mesh.elements("other"))))
    return gfem.Model(
        mesh,
        materials={"fill": gfem.Material(eps_r=EPS, mu_r=mu_r), "other": other},
        boundaries=[gfem.PEC("walls"), gfem.PEC("sides")],
        ports=[
            gfem.WavePort("p1", "port1", voltage_path=VOLTAGE),
            gfem.WavePort("p2", "port2"),
        ],
    )


def impedance(mesh, eps, mu_r, paths):
    model = model_of(mesh, eps, mu_r)
    result = gfem.solve(model, gfem.PortMode("p1", FREQUENCIES), options=SOLVE)
    return gfem.characteristic_impedance(result, **paths)


def real_part(z):
    return jnp.abs(z).sum() + jnp.real(z).sum() + 0.3 * jnp.imag(z).sum()


@pytest.mark.parametrize("name", PATHS)
def test_the_traced_value_equals_the_concrete_impedance(halves, name):
    paths = PATHS[name]
    concrete = np.asarray(impedance(halves, 3.0, LORENTZ, paths))
    seen = []

    def objective(eps):
        z = impedance(halves, eps, LORENTZ, paths)
        seen.append(np.asarray(jax.lax.stop_gradient(z)))
        return real_part(z)

    jax.grad(objective)(3.0)
    np.testing.assert_allclose(seen[-1], concrete, rtol=VALUE_RTOL, atol=0)


@pytest.mark.parametrize("name", PATHS)
def test_the_eps_gradient_of_a_traced_impedance_matches_differences(halves, name):
    paths = PATHS[name]

    def objective(p):
        return real_part(impedance(halves, p[0], LORENTZ, paths))

    p = jnp.asarray([3.0])
    # h = 1e-3 p0
    fd.assert_gradient_matches(objective, p, [np.ones(1)], step=3e-3, rel=FD_RTOL)


@pytest.mark.parametrize("name", ["Z_PI", "Z_VI"])
def test_a_traced_law_through_the_host_functionals_is_refused_by_name(halves, name):
    paths = PATHS[name]

    def objective(t):
        law = bpc.scaled_law(LORENTZ, t)
        return real_part(impedance(halves, 3.0, law, paths))

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"permeability law of region 'fill'"
    ):
        jax.grad(objective)(jnp.zeros(4))


def test_z_pv_by_the_law_still_differentiates(halves):
    def objective(t):
        law = bpc.scaled_law(LORENTZ, t)
        model = model_of(halves, 3.0, law)
        result = gfem.solve(model, gfem.PortMode("p1", FREQUENCIES), options=SOLVE)
        return real_part(result.Z_PV)

    fd.assert_gradient_matches(
        objective,
        jnp.zeros(4),
        fd.unit_directions(np.random.default_rng(1), 4, 2),
        step=1e-3,
        rel=FD_RTOL,
    )


def test_without_a_law_the_single_piece_path_is_taken(halves, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the piece path ran without a permeability law")

    monkeypatch.setattr(PortModeSpace, "magnetic_part_pieces", refuse)
    monkeypatch.setattr(PortModeSpace, "mu_thetas", refuse)

    def objective(eps):
        return real_part(impedance(halves, eps, 1.3, PATHS["Z_VI"]))

    assert np.isfinite(float(jax.grad(objective)(3.0)))
    # the power form too
    assert np.isfinite(
        float(
            jax.grad(lambda e: real_part(impedance(halves, e, 1.3, PATHS["Z_PI"])))(3.0)
        )
    )


# --- stretched rows --------------------------------------------------------

BEND_LAW = gfem.PermeabilityLaw(
    mu_inf=1.5,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=40e9, damping=2e9)],
)
OPTIONS = gfem.SolverOptions(order=2, threads=1)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("mu_bend")


def test_a_mu_law_inside_a_bend_has_the_gradient_of_its_differences(workdir):
    mesh = gfem.Mesh.from_gmsh(bc.wr90_mesh(workdir / "wr90.msh"), length_unit="mm")

    def objective(t):
        model = gfem.Model(
            mesh,
            materials={"air": gfem.Material(mu_r=bpc.scaled_law(BEND_LAW, t))},
            boundaries=[gfem.PEC("walls")],
            ports=[gfem.WavePort("p1", "p1")],
        )
        problem = gfem.PortMode("p1", (bc.WR90_F,), bend=bc.wr90_bend_m(30e-3))
        gamma = gfem.solve(model, problem, options=OPTIONS).gamma[0]
        return jnp.imag(gamma) + 0.2 * jnp.real(gamma)

    fd.assert_gradient_matches(
        objective,
        jnp.zeros(4),
        fd.unit_directions(np.random.default_rng(2), 4, 2),
        step=1e-3,
        rel=FD_RTOL,
    )


@pytest.mark.parametrize("region", ["core", "clad", "pml"])
def test_a_mu_law_in_a_stretched_layer_has_the_gradient_of_its_differences(
    workdir, region
):
    mesh = gfem.Mesh.from_gmsh(bc.slab_mesh(workdir / "slab.msh", "Hy"))
    # a weaker law in the layer: the layer stays close to matched to the cladding
    strength = 0.05 if region == "pml" else 0.3
    law = gfem.PermeabilityLaw(
        mu_inf=1.02 if region == "pml" else 1.2,
        terms=[
            gfem.Lorentz(delta_eps=strength, resonance_frequency=400e12, damping=20e12)
        ],
    )

    def objective(t):
        base_model = bc.slab_model(workdir / "slab.msh")
        materials = dict(base_model.materials)
        eps = materials[region].eps_r
        materials[region] = gfem.Material(eps_r=eps, mu_r=bpc.scaled_law(law, t))
        model = gfem.Model(
            mesh,
            materials=materials,
            boundaries=base_model.boundaries,
            ports=base_model.ports,
            pml=base_model.pml,
        )
        problem = gfem.PortMode("p1", (bc.SLAB_F,), bend=bc.slab_bend_m(5e-6))
        gamma = gfem.solve(model, problem, options=OPTIONS).gamma[0]
        return jnp.imag(gamma) + 0.2 * jnp.real(gamma)

    fd.assert_gradient_matches(
        objective,
        jnp.zeros(4),
        fd.unit_directions(np.random.default_rng(3), 4, 2),
        step=1e-3,
        rel=FD_RTOL,
    )
