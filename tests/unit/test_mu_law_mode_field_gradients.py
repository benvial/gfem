r"""Mode-field gradients of an eigenmode model with a permeability law.

The mode energy of a permeability-law region adds a magnetic term,
:math:`\tfrac12\varepsilon_0 W_\mu(\omega)\int_r|\nabla\times E|^2/
(\mu_0\varepsilon_0\omega^2)` with
:math:`W_\mu = \mathrm{Re}[-(\omega/2)\,\mathrm{d}(1/\mu)/\mathrm{d}\omega]`,
to the total energy only (no region's share). The mode-field adjoint carries
it: its weight per mode, its slope in the frequency (through ``kappa``) and its
curl form's node transport. The law's own parameters and a periodic model stay
refused.

The references: the PEC core box of ``test_eigenmode_permeability`` with the
law on its core, and fixture J with a lossy Lorentz law on its cover
(`gradient_cases.junction_mu_line`, the magnetic term 7 % of its 2.87 GHz
mode's energy).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from finite_differences import derivative
from gradient_cases import (
    JUNCTION_MU_LAW,
    JUNCTION_TARGET,
    junction_mesh,
    junction_mu_line,
    junction_values,
    tight,
)
from periodic_cases import EG_BLOCH_TARGET, EG_K, eigen_cell_mesh

import gfem
from gfem._eigen import ratios as ratios_module
from gfem._eigen import rule as eigen_rule
from gfem._engine import dispersion
from gfem.conventions import MODE_ENERGY

GHZ = 1e9

#: A lossless law with its pole far above the core box's 15 GHz mode, and a
#: lossy one (the box's omega gradient cell).
LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=25 * GHZ, damping=0.0)],
)
LOSSY = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=40 * GHZ, damping=2e9)],
)
BOX_TARGET = 15 * GHZ
BOX_OPTIONS = gfem.SolverOptions(order=2, eigen_tolerance=1e-12)


@pytest.fixture(scope="module")
def core_box(tmp_path_factory):
    """A 10 x 8 x 5 mm PEC box: a 3 mm "host" under a 2 mm "core"."""
    path = tmp_path_factory.mktemp("core") / "box.msh"
    sm.write_msh22(path, sm.plate(10.0, 8.0, (("host", 3.0), ("core", 2.0)), (6, 5, 3)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def cored(mesh, mu_r):
    """The core box with ``mu_r`` on "core" (eps 3), eps 4 on "host"."""
    return gfem.Model(
        mesh,
        materials={
            "host": gfem.Material(eps_r=4.0),
            "core": gfem.Material(eps_r=3.0, mu_r=mu_r),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.PEC("side")],
    )


# --- D1: the magnetic weight's slope ------------------------------------------------


@pytest.mark.parametrize(
    ("law", "f"),
    [(LOSSLESS, 15 * GHZ), (LOSSY, 15 * GHZ), (JUNCTION_MU_LAW, 2.87 * GHZ)],
    ids=["lossless", "lossy", "junction"],
)
def test_the_magnetic_weights_slope_is_its_frequency_derivative(law, f):
    # a fourth-order difference at h = 1e-3 omega: W_mu is a rational function
    # of omega, its nearest pole 0.67 omega away (the lossless law's 25 GHz
    # against 15 GHz), so the truncation h^4 |W^(5)| / 30 is the error
    # measured: 1.6e-11, 6.8e-13 and 2.0e-12 here, 16x more at 2e-3 omega;
    # the round-off 1.5 eps |W| / (h |W'|), with |W| / (omega |W'|) at most
    # 0.41, is 7e-14
    omega = 2 * math.pi * f
    slope = dispersion.d_mu_energy_weight(law, omega)

    def weight(w):
        return dispersion.mu_energy_weight(law, float(w))

    fd = derivative(weight, omega, 1.0, 1e-3 * omega)
    np.testing.assert_allclose(slope, fd, rtol=1e-8)


# --- D2: the adjoint's mode energy is the forward's normalization -------------------


@pytest.fixture
def kept(monkeypatch):
    """The rule and driven operator of the last forward."""
    out = {}
    post = eigen_rule.EigenmodeRule._postprocess

    def wrapped(self, model, op, divfree, modes):
        out.update(rule=self, op=op)
        return post(self, model, op, divfree, modes)

    monkeypatch.setattr(eigen_rule.EigenmodeRule, "_postprocess", wrapped)
    return out


@pytest.mark.parametrize("law", [LOSSLESS, LOSSY], ids=["lossless", "lossy"])
def test_the_adjoints_mode_energy_is_the_forwards_normalization(core_box, kept, law):
    result = gfem.solve(
        cored(core_box, law), gfem.Eigenmode(target=BOX_TARGET), options=BOX_OPTIONS
    )
    rule, op = kept["rule"], kept["op"]
    ratios = rule._ratios(
        cored(core_box, law),
        op,
        regions=rule.physical,
        anisotropic=rule.anisotropic,
        resistive=rule.resistive,
        inductive=rule.inductive,
        kinetic=rule.kinetic,
    )
    k = complex(result.omega[0]) * op.built.scale / const.c
    e = np.asarray(result.e_fields[0].coefficients)
    mode = ratios_module._Mode(ratios, e, k)
    (magnetic,) = mode.magnetic_energy
    # the magnetic term is a real part of the energy (7.7 % on the lossless
    # law), so a normalization missing it is off by far more than the bound
    assert 0.01 * MODE_ENERGY < magnetic < 0.1 * MODE_ENERGY
    # the same forms assembled twice (forward and adjoint), each summed over
    # the ~1e4 DOFs: their round-off is a few ulp times sqrt(n), 1e-14
    # (measured 2.2e-16 on the lossless law)
    np.testing.assert_allclose(mode.energy, MODE_ENERGY, rtol=1e-13)


# --- D3: the ratios and the probed field by a permittivity ------------------------

#: Probe points in fixture J's sub and cover layers (m), off every element face.
POINTS = np.array([[3.37, 0.93, 0.41], [6.41, 1.27, 0.77]]) * 1e-3


@pytest.fixture(scope="module")
def junction(tmp_path_factory):
    return junction_mesh(tmp_path_factory.mktemp("junction"))


def _objective(mesh):
    """The cover's share, 1 / Q of port "r", the junction's participation and
    the probed field (scaled to O(1)), of mode 0 by the sub layer's eps_r."""
    problem = gfem.Eigenmode(target=JUNCTION_TARGET)
    options = tight("direct", eigen_tolerance=1e-13)

    def objective(sub):
        result = gfem.solve(junction_mu_line(mesh, sub), problem, options=options)
        e = result.e_fields[0].at(POINTS)
        return (
            0.7 * result.bulk_participation["cover"][0]
            + 3.0 / result.q_port["r"][0]
            + result.participation["jj"][0]
            + 1e-9 * jnp.sum(jnp.real(jnp.exp(0.7j) * e[:, 2]))
        )

    return objective


def test_the_ratios_and_fields_differentiate_by_a_permittivity_beside_the_law(
    junction, monkeypatch
):
    objective = _objective(junction)
    p = junction_values(junction)["sub"]["eps_r"]
    rng = np.random.default_rng(0)
    d = rng.standard_normal(p.shape)
    d = jnp.asarray(d / np.linalg.norm(d))
    grad = float(jnp.sum(jax.grad(objective)(p) * d))
    # the matrix's eps_r step on a unit direction (eps 3.5 to 4.5): measured
    # 6.5e-10 at 2e-2, 2.3e-10 at 1e-2 and 2.7e-9 at 5e-3, the round-off
    # 1.5 delta |f| / (h |f'|) (|f| / |f'| = 340, delta 1e-15 from the
    # eigenpair's 1e-13) ahead of the truncation h^4 |f^(5)| / 30 below 1e-2
    fd = derivative(objective, p, d, 1e-2)
    np.testing.assert_allclose(grad, fd, rtol=1e-6)
    # without the magnetic term the adjoint misses 7 % of the energy and its
    # slope: the junction's participation gradient is 42 % off, 1 / Q's 6.9 %,
    # the objective's 1.5 %, 1e4 times the bound
    monkeypatch.setattr(ratios_module, "magnetic_parts", lambda _model, _op: [])
    dropped = float(jnp.sum(jax.grad(objective)(p) * d))
    assert abs(dropped - fd) > 1e3 * 1e-6 * abs(fd)


# --- D4: what stays refused -------------------------------------------------------


@pytest.mark.parametrize(
    "read",
    [
        lambda r: r.bulk_participation["core"][0],
        lambda r: jnp.real(r.e_fields[0].coefficients[5]),
    ],
    ids=["bulk_participation", "e_fields"],
)
def test_mode_fields_refuse_the_laws_own_parameters_naming_the_region(core_box, read):
    def objective(mu_inf):
        law = gfem.PermeabilityLaw(mu_inf=mu_inf, terms=LOSSY.terms)
        result = gfem.solve(
            cored(core_box, law), gfem.Eigenmode(target=BOX_TARGET), options=BOX_OPTIONS
        )
        return read(result)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"with respect to the permeability law of model\.materials\['core'\]",
    ):
        jax.make_jaxpr(jax.grad(objective))(1.2)


def test_mode_fields_of_a_bloch_cell_with_a_law_refuse(tmp_path):
    mesh = eigen_cell_mesh(tmp_path)
    model = gfem.Model(
        mesh,
        materials={"cell": gfem.Material(eps_r=4.0, mu_r=LOSSY)},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
            gfem.PEC("z_max"),
        ],
    )
    problem = gfem.Eigenmode(target=EG_BLOCH_TARGET, wave_vector=EG_K)
    nodes = jnp.asarray(mesh.imported_nodes)
    tree = jax.tree_util.tree_structure(mesh)

    def objective(t):
        # the whole cell scaled: a periodic cell stays periodic
        moved = jax.tree_util.tree_unflatten(tree, [nodes * (1 + t)])
        result = gfem.solve(model.replace(mesh=moved), problem, options=BOX_OPTIONS)
        return jnp.real(result.e_fields[0].coefficients[5])

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"periodic model with the permeability law of model\.materials\['cell'\]",
    ):
        jax.make_jaxpr(jax.grad(objective))(0.0)
