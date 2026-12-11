r"""`gfem.optical_force` on 2D driven fields against closed forms.

A uniform channel between two line ports carries the TEM mode of one
polarization (Ez between perfect magnetic walls, the default; Hz between
`gfem.PEC` walls) at 1 W/m, whose momentum flux is $P/c$ per metre. A full
reflection (a perfect mirror) pushes with $2P/c$ and a lossless or lossy
slab with $(1 + R - T)P/c$, $R$ and $T$ the power reflected and transmitted
at normal incidence (the transfer matrix of the slab, written out below). The
mesh is in um: a wrong power of the length unit fails by a factor $10^6$.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import gfem

sys.path.insert(0, str(Path(__file__).parents[1]))
from channel2d import write_channel
from finite_differences import RTOL, assert_gradient_matches, unit_directions

F0 = c / 1.55e-6
WAVELENGTH = 1.55  # um
LENGTH, HEIGHT = 2.0, 0.4  # um
SLAB = (0.9, 1.2)  # um: 0.3 um thick, full height
EPS = 4.0


def _slab_pressure(tan_delta):
    r"""$1 + R - T$ of a slab $\varepsilon_r = 4 (1 - i\tan\delta)$, 0.3 um thick.

    gfem's phasors vary as $e^{+i\omega t}$: the complex index carries the loss
    with the sign that decays the wave.
    """
    k = 2 * np.pi / WAVELENGTH
    n = np.sqrt(EPS * (1 + 1j * tan_delta))
    r12 = (1 - n) / (1 + n)
    e = np.exp(2j * n * k * 0.3)
    r = r12 * (1 - e) / (1 - r12**2 * e)
    t = (1 - r12**2) * np.exp(1j * n * k * 0.3) / (1 - r12**2 * e)
    return 1 + abs(r) ** 2 - abs(t) ** 2


#: $F_x c / P$ by case.
EXACT = {
    "mirror": 2.0,
    "lossless": _slab_pressure(0.0),
    "lossy": _slab_pressure(0.1),
}
TAN = {"mirror": 0.0, "lossless": 0.0, "lossy": 0.1}

#: The relative error of $F_x c$ against `EXACT` measured at h = 0.05 um, per
#: case, polarization and order (rounded up to two digits). The gate is three
#: times it: the discretization error of the same mesh and field, which only a
#: change of the kernel moves. The error of an order-3 solve is well below an
#: order-2 one (checked below).
MEASURED = {
    ("mirror", "Ez", 2): 9.8e-6,
    ("mirror", "Ez", 3): 1.5e-10,
    ("mirror", "Hz", 2): 5.2e-7,
    ("mirror", "Hz", 3): 3.4e-9,
    ("lossless", "Ez", 2): 1.02e-4,
    ("lossless", "Ez", 3): 3.1e-8,
    ("lossless", "Hz", 2): 3.04e-5,
    ("lossless", "Hz", 3): 1.12e-7,
    ("lossy", "Ez", 2): 3.3e-5,
    ("lossy", "Ez", 3): 1.4e-8,
    ("lossy", "Hz", 2): 5.7e-6,
    ("lossy", "Hz", 3): 3.0e-8,
}


def channel(path, pol, case, *, h=0.05, eps=EPS, material=None):
    """The model of ``case`` ("mirror" is an excluded slab with a PEC face)."""
    mesh = gfem.Mesh.from_gmsh(
        write_channel(path, length=LENGTH, height=HEIGHT, block=SLAB, h=h),
        length_unit="um",
    )
    mirror = case == "mirror"
    boundaries = [gfem.PEC("walls")] if pol == "Hz" else []
    if mirror:
        boundaries.append(gfem.PEC("face"))
    body = material or gfem.Material(eps_r=eps, tan_delta=TAN[case])
    model = gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "block": body},
        boundaries=boundaries,
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        excluded=("block",) if mirror else (),
    )
    return model


def solve(model, pol, order):
    result = gfem.solve(
        model,
        gfem.Driven(F0, polarization=pol, keep_fields=True),
        options=gfem.SolverOptions(order=order, linear_solver="direct"),
    )
    get = result.e_field if pol == "Ez" else result.h_field
    return result, get(F0, "p1")


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
@pytest.mark.parametrize("case", ["mirror", "lossless", "lossy"])
def test_the_radiation_pressure_matches_the_closed_form_and_converges(
    tmp_path, case, pol
):
    errors = {}
    for order in (2, 3):
        model = channel(tmp_path / f"{case}{order}.msh", pol, case)
        result, field = solve(model, pol, order)
        force = gfem.optical_force(field, "block", model=model)
        fx = float(force.force[0]) * c  # F_x c / P at 1 W/m
        errors[order] = abs(fx - EXACT[case]) / EXACT[case]
        assert errors[order] <= 3 * MEASURED[case, pol, order], (order, errors)
        # the scattering reading of the same solve: the pressure is
        # 1 + |S11|^2 - |S21|^2 (S21 is zero behind a mirror), and S is the more
        # accurate reading, so its distance from the force is below the
        # force's own error: the same gate
        s = np.asarray(result.s.values[0])
        by_s = 1 + abs(s[0, 0]) ** 2 - (0 if case == "mirror" else abs(s[1, 0]) ** 2)
        assert abs(fx - by_s) / EXACT[case] <= 3 * MEASURED[case, pol, order]
        # the body spans the channel and slides along its walls: F_y, tau are NaN
        assert np.isnan(float(force.force[1]))
        assert np.isnan(float(force.torque))
    assert errors[3] < errors[2]


def test_the_lossless_slab_and_the_lossy_slab_match_their_published_values():
    # the closed forms the table above evaluates: 2R and 1 + R - T
    assert EXACT["lossless"] == pytest.approx(0.385353, abs=1e-6)
    assert EXACT["lossy"] == pytest.approx(0.513739, abs=1e-6)


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_the_gradient_of_the_force_in_the_body_permittivity_matches_differences(
    tmp_path, pol
):
    model = channel(tmp_path / "grad.msh", pol, "lossless", h=0.1)
    n = len(model.mesh.elements("block"))
    rng = np.random.default_rng(4)
    eps = jnp.asarray(rng.uniform(3.0, 5.0, n))

    def objective(eps):
        body = gfem.MaterialField(eps_r=eps)
        other = model.replace(materials={**model.materials, "block": body})
        _, field = solve(other, pol, 2)
        return gfem.optical_force(field, "block", model=other).force[0] * c

    # fourth-order central difference along a unit direction of the permittivities,
    # step 1e-2: truncation ~ step^4 f^(5) / 30 and round-off eps |f| / step, both
    # far below the gate; the gradient reaches the force through the field (the
    # permittivity of the body is a leaf the kernel does not read)
    directions = unit_directions(rng, eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2, rel=RTOL)


def test_the_gradient_of_a_sum_over_two_meshes_is_the_sum_of_the_gradients(
    tmp_path, monkeypatch
):
    # with the discretization cache bound to one entry, the second mesh's solve
    # evicts the first's before the backward pass reads it
    from gfem._engine import cache

    models = [
        channel(tmp_path / f"cache{k}.msh", "Ez", "lossless", h=h)
        for k, h in enumerate((0.1, 0.12))
    ]

    def objective(model, eps):
        n = len(model.mesh.elements("block"))
        moved = model.replace(
            materials={
                **model.materials,
                "block": gfem.MaterialField(eps_r=eps * jnp.ones(n)),
            }
        )
        _, field = solve(moved, "Ez", 2)
        return gfem.optical_force(field, "block", model=moved).force[0] * c

    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)
    alone = [float(jax.grad(lambda e, m=m: objective(m, e))(EPS)) for m in models]
    both = float(jax.grad(lambda e: sum(objective(m, e) for m in models))(EPS))
    # the same operations on the same data, up to the order of the sum: round-off
    # of the direct solves (measured below 1e-12); the gate is 1e-8
    assert both == pytest.approx(sum(alone), rel=1e-8)
