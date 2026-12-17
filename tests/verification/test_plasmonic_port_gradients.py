r"""Gradients through a plasmonic wave port match fourth-order differences.

A 50 nm air gap between two Drude gold layers carries a plasmonic mode at both
wave ports; the driven transmission $S_{21}$ reads the port modes of the
section, so a parameter that lives in the port face (the metal law, the gap
permittivity, the position of the interfaces) reaches $S_{21}$ through the
mode problem as well as through the 3D matrix. The objective is

.. math:: J = \operatorname{Re}\left(\bar w\, S_{21}\right), \qquad
    w = (1 + 2i)/\sqrt{5},

and `jax.grad` is checked against the fourth-order central difference of
`finite_differences`.

Tolerances. The objective carries round-off noise $\delta \approx 1.3\times10^{-15}$
(a few $\varepsilon$ of $|J| \approx 0.5$, from central differences at relative
step $10^{-5}$ agreeing to $2\times10^{-10}$). With the step $h = 10^{-3}\,p$
($p$ the scale of the parameter) the fourth-order truncation is
$(h/p)^4 \approx 10^{-12}$ relative and the round-off is about
$1.5\,\delta/(h\,|J'|)$, which is $3\times10^{-12}$ for the plasma frequency
and up to $6.5\times10^{-10}$ for the damping (scaled sensitivity 85 times
smaller). The gate $10^{-8}$ is seven times the worst of the measured errors
($1.4\times10^{-9}$, the high-frequency permittivity). A smaller step is
round-off dominated and larger ones truncation dominated, so the step is not
tuned per test.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import plasmonic_cases as pc
import pytest
from finite_differences import assert_gradient_matches

import gfem

REL_STEP = 1e-3  # relative to the parameter scale: truncation 1e-12, round-off 1e-10
RTOL = 1e-8  # 7x the worst measured error, see the module docstring
FREQUENCY = 350e12
BAND = tuple(250e12 + 10e12 * i for i in range(21))
WEIGHT = (1 + 2j) / np.sqrt(5)
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
SCALE_NODES = 0.025e-6  # m, a quarter of the gap: the cell size at the interfaces
DRUDE = pc.GOLD.terms[0]


def _stack(gold=pc.GOLD):
    return tuple(
        lay._replace(material=gold) if lay.name == "gold" else lay for lay in pc.MIM_50
    )


@pytest.fixture(scope="module")
def slab():
    return pc.layered_slab(pc.MIM_50, nz=6)


def _transmission(model, frequencies):
    result = gfem.solve(model, gfem.Driven(frequencies), options=OPTIONS)
    s21 = result.s.values[:, 1, 0]
    return jnp.sum(jnp.real(jnp.conj(WEIGHT) * s21))


def _check(objective, p0, scale):
    p0 = jnp.asarray(p0, float)
    assert_gradient_matches(
        objective, p0, [np.float64(1.0)], step=REL_STEP * scale, rel=RTOL
    )


def _law(**changes):
    term = dataclasses.replace(
        DRUDE,
        **{k: changes[k] for k in ("plasma_frequency", "damping") if k in changes},
    )
    return dataclasses.replace(
        pc.GOLD,
        eps_inf=changes.get("eps_inf", pc.GOLD.eps_inf),
        terms=(term,),
    )


def _drude_check(value, key):
    model_of = lambda law: pc.layered_slab(_stack(law), nz=6)  # noqa: E731

    def objective(p):
        return _transmission(model_of(_law(**{key: p})), FREQUENCY)

    _check(objective, value, abs(value))


def test_plasma_frequency_gradient():
    _drude_check(DRUDE.plasma_frequency, "plasma_frequency")


def test_damping_gradient():
    _drude_check(DRUDE.damping, "damping")


def test_eps_inf_gradient():
    _drude_check(pc.GOLD.eps_inf, "eps_inf")


def test_gap_permittivity_gradient(slab):
    template = gfem.MaterialField.uniform("air", gfem.Material(eps_r=pc.AIR))

    def objective(p):
        values = {n: getattr(template, n) for n in template.properties}
        values["eps_r"] = jnp.ones_like(jnp.asarray(values["eps_r"], float)) * p
        model = slab.with_material("air", gfem.MaterialField(**values))
        return _transmission(model, FREQUENCY)

    _check(objective, pc.AIR, pc.AIR)


def test_interface_node_gradient(slab):
    x = np.asarray(slab.mesh.nodes, float)
    direction = np.zeros_like(x)
    # both gold/gap interfaces move outward (the gap widens), port faces included;
    # the mesh coordinates are in m and the node coordinates are mesh-generated
    # to well below 1e-12 m of the interface planes
    direction[np.abs(x[:, 0] - 0.06e-6) < 1e-12, 0] = -1.0
    direction[np.abs(x[:, 0] - 0.11e-6) < 1e-12, 0] = 1.0
    assert np.count_nonzero(direction) > 0

    def objective(p):
        moved = slab.mesh.with_nodes(jnp.asarray(x) + p * direction)
        return _transmission(slab.replace(mesh=moved), FREQUENCY)

    _check(objective, 0.0, SCALE_NODES)


@pytest.mark.slow
def test_band_gradient():
    def objective(p):
        model = pc.layered_slab(_stack(_law(plasma_frequency=p)), nz=6)
        return _transmission(model, BAND)

    _check(objective, DRUDE.plasma_frequency, DRUDE.plasma_frequency)
