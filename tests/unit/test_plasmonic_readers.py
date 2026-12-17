r"""Guards of the readers of a plasmonic port mode.

A mode that carries its power against its phase direction raises at the
sweep, and the Kerr and Raman overlaps, which read $\sqrt{\mathrm{Re}\,
\varepsilon}$, refuse a metal region that carries their property. The only
numeric check is finiteness (`numpy.isfinite`): no tolerance enters.
"""

from __future__ import annotations

import dataclasses

import jax
import numpy as np
import plasmonic_cases as pc
import pytest
import raman_cases as rc

import gfem
from gfem._sweep import port_mode

OPTIONS = gfem.SolverOptions(order=3)
#: Visible frequency of the gap plasmon of `plasmonic_cases.MIM_50`; Re eps of
#: the gold is about -52 there.
FREQUENCY = 350e12
#: A Kerr index and a Raman spectrum of the order of silica's (values only
#: need to be finite and nonzero).
N2 = 3e-20
SPECTRUM = rc.flat_spectrum(1e-13, symmetry="isotropic")


@pytest.fixture(scope="module")
def mim():
    return pc.layered_slab(pc.MIM_50)


@pytest.fixture(scope="module")
def mode(mim):
    return gfem.solve(mim, gfem.PortMode("p1", FREQUENCY), options=OPTIONS)


# --- backward power ----------------------------------------------------------------


def test_a_backward_power_mode_raises():
    with pytest.raises(gfem.PortModeError, match="against its phase direction") as e:
        port_mode._check_forward_power(
            "WavePort 'p'", 1, 1.1e15, -1e-3 + 0j, metal=True
        )
    message = str(e.value)
    assert "WavePort 'p': mode 1" in message
    assert "LumpedPort" in message  # the remedy
    port_mode._check_forward_power("WavePort 'p'", 1, 1.1e15, 1e-3 + 0j, metal=True)
    # a dielectric section never reads the sign
    port_mode._check_forward_power("WavePort 'p'", 1, 1.1e15, -1e-3 + 0j, metal=False)


def test_a_mim_mode_carries_forward_power(mode):
    assert np.all(np.isfinite(np.asarray(mode.n_eff)))
    assert float(np.real(np.asarray(mode.n_eff).ravel()[0])) > 1.0


# --- Kerr and Raman ------------------------------------------------------------------


def test_kerr_refuses_a_kerr_index_on_the_metal(mim, mode):
    gold = gfem.Material(eps_r=pc.GOLD, nonlinear_index=N2)
    with pytest.raises(NotImplementedError, match="gold") as e:
        gfem.kerr_nonlinearity(mim.with_material("gold", gold), mode)
    message = str(e.value)
    assert "gfem.kerr_nonlinearity" in message
    assert "'p1'" in message
    assert "Re eps = -" in message
    assert "350 THz" in message
    assert "Leave the Kerr properties off the metal region" in message


def test_kerr_reads_a_mim_mode_with_a_linear_metal(mim, mode):
    gap = gfem.Material(eps_r=pc.AIR, nonlinear_index=N2)
    result = gfem.kerr_nonlinearity(mim.with_material("air", gap), mode)
    assert np.all(np.isfinite(np.asarray(result.gamma_nl)))


def test_free_carriers_refuses_a_metal_read_for_its_carriers(mim, mode):
    gold = gfem.Material(eps_r=pc.GOLD, two_photon_absorption=1e-11)
    with pytest.raises(NotImplementedError, match="gold") as e:
        gfem.free_carriers(mim.with_material("gold", gold), mode, regions="gold")
    message = str(e.value)
    assert "gfem.free_carriers" in message
    assert "Re eps = -" in message
    assert "350 THz" in message


def test_kerr_refuses_a_metal_crystal_with_principal_indices_under_grad(mim, mode):
    # A constant eps_r must be positive at construction, so the principal
    # values of a crystal field reach the guard only traced: a value to read
    # under jax.grad (the crystal branch, not the law's). Scaled by p = -2 they
    # are -4, -6 and -8.
    base = gfem.MaterialField.uniform(
        "gold", gfem.Material(eps_r=(2.0, 3.0, 4.0), nonlinear_index=N2)
    )

    def value(p):
        crystal = dataclasses.replace(base, eps_r=p * base.eps_r)
        result = gfem.kerr_nonlinearity(mim.with_material("gold", crystal), mode)
        return jax.numpy.real(jax.numpy.sum(result.gamma_nl))

    with pytest.raises(NotImplementedError, match="Re eps = -8") as e:
        jax.grad(value)(-2.0)
    assert "Leave the Kerr properties off the metal region" in str(e.value)


def _gold_with_traced_law(p, **properties):
    """Gold whose law's eps_inf is ``p`` (a tracer under ``jax.grad``)."""
    law = gfem.PermittivityLaw(eps_inf=p, terms=pc.GOLD.terms)
    return gfem.Material(eps_r=law, **properties)


def test_the_kerr_guard_holds_under_grad(mim, mode):
    # a traced permittivity has a value: the guard reads it, and the metal is
    # refused as without grad (it used to pass, and the overlap gave NaN)
    def value(p):
        gold = _gold_with_traced_law(p, nonlinear_index=N2)
        result = gfem.kerr_nonlinearity(mim.with_material("gold", gold), mode)
        return jax.numpy.real(jax.numpy.sum(result.gamma_nl))

    with pytest.raises(NotImplementedError, match="Re eps = -"):
        jax.grad(value)(1.0)


def test_the_raman_guard_holds_under_grad(mim, mode):
    def value(p):
        gold = _gold_with_traced_law(p, raman_spectrum=SPECTRUM)
        result = gfem.raman_gain(mim.with_material("gold", gold), [mode])
        return jax.numpy.real(jax.numpy.sum(result.gain))

    with pytest.raises(NotImplementedError, match="Re eps = -"):
        jax.grad(value)(1.0)


def test_raman_refuses_a_spectrum_on_the_metal(mim, mode):
    gold = gfem.Material(eps_r=pc.GOLD, raman_spectrum=SPECTRUM)
    with pytest.raises(NotImplementedError, match="gold") as e:
        gfem.raman_gain(mim.with_material("gold", gold), [mode])
    message = str(e.value)
    assert "gfem.raman_gain" in message
    assert "carries a Raman spectrum" in message
    assert "Re eps = -" in message


def test_raman_reads_a_mim_mode_with_a_linear_metal(mim, mode):
    gap = gfem.Material(eps_r=pc.AIR, raman_spectrum=SPECTRUM)
    result = gfem.raman_gain(mim.with_material("air", gap), [mode])
    assert np.all(np.isfinite(np.asarray(result.gain)))
