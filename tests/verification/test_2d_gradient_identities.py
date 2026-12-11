r"""Differentiated identities across the 2D kernels, and the 2D shape loop.

A uniform core of constant loss tangent $t$ obeys, per element and at any
field, $P_\mathrm{diss} = 2\omega t\,W_e$ (Ez: $\tfrac12\omega\varepsilon_0
\varepsilon_r t |E|^2$ against $\tfrac14\varepsilon_0\varepsilon_r|E|^2$; Hz:
the same with the weight $\mathrm{Re}(1/\varepsilon_c)$). Both measurements come
from the same solve, so the identity differentiates by the nodes and by the
material leaves; each side is a separate adjoint pass of a different kernel.

Tolerances. The two sides are two kernels' assemblies at one direct solve:
they agree to the solve's residual and the assembly sums. The value ratio
$P / (2\omega t W_e)$ measures $1 - 1.2\cdot10^{-12}$ in Ez ($10^{-15}$ in Hz):
a constant relative offset of the two kernels' constants, which the gradient
inherits (measured gap $1.2\cdot10^{-12}$ in Ez, $5\cdot10^{-15}$ in Hz).
Allowing the assembly sums of about $10^3$ random-sign terms two decades over
that, the gate is $10^{-9}$ (norm of the difference relative to the norm of
$\nabla P$).

The shape loop compares `jax.grad` with fourth-order central differences of
re-morphed meshes: the step is derived beside the test.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import gfem
from gfem.shape import boundary_morph

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
import test_2d_energy_gradients as energy_cases
from finite_differences import RTOL, assert_gradient_matches

jax.config.update("jax_enable_x64", True)

#: The identity's gate, relative to the norm of the gradient of $P$ (see the
#: module docstring).
IDENTITY = 1e-9
TAN = 0.02
EPS = 4.0
OMEGA = energy_cases.OMEGA
POLS = energy_cases.POLS


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(energy_cases.DATA / "line2d.msh", length_unit="mm")


def _both(mesh, pol, nodes, eps, tan):
    """Dissipated power and electric energy of the design region, one solve."""
    n = len(mesh.elements("design"))
    model = energy_cases.build(mesh, nodes, eps * jnp.ones(n), tan=tan)
    field = energy_cases.solved(model, pol)
    return (
        gfem.dissipated_power(field, model=model)["design"],
        gfem.electric_energy(field, model=model)["design"],
    )


@pytest.mark.parametrize("pol", POLS)
def test_dissipated_power_is_twice_omega_tan_delta_times_the_energy_by_nodes(mesh, pol):
    x0 = jnp.asarray(mesh.imported_nodes)
    p = jax.grad(lambda x: 1e12 * _both(mesh, pol, x, EPS, TAN)[0])(x0)
    w = jax.grad(lambda x: 1e12 * _both(mesh, pol, x, EPS, TAN)[1])(x0)
    gap = np.linalg.norm(np.asarray(p - 2 * OMEGA * TAN * w))
    ratio = gap / np.linalg.norm(np.asarray(p))
    assert np.linalg.norm(np.asarray(p)) > 0
    assert ratio <= IDENTITY


@pytest.mark.parametrize("pol", POLS)
@pytest.mark.parametrize("leaf", ["eps_r", "tan_delta"])
def test_the_material_identity_holds_for_a_uniform_leaf(mesh, pol, leaf):
    # p is the scalar broadcast over the design elements, so t and eps are
    # uniform and P = 2 omega t W exactly: dP/dp = 2 omega (t dW/dp + W dt/dp)
    def terms(p):
        eps, tan = (p, TAN) if leaf == "eps_r" else (EPS, p)
        return _both(mesh, pol, jnp.asarray(mesh.imported_nodes), eps, tan)

    x0 = jnp.asarray(EPS if leaf == "eps_r" else TAN)
    dp = jax.grad(lambda p: 1e12 * terms(p)[0])(x0)
    dw = jax.grad(lambda p: 1e12 * terms(p)[1])(x0)
    w_val = 1e12 * terms(x0)[1]
    dt = 1.0 if leaf == "tan_delta" else 0.0
    rhs = 2 * OMEGA * (TAN * dw + w_val * dt)
    ratio = abs(float(dp - rhs)) / abs(float(dp))
    assert abs(float(dp)) > 0
    assert ratio <= IDENTITY


# --- the shape loop: rod radius -> boundary_morph -> Driven -> |S21|^2 ----------

#: The free-space wavelength of the loop, 1.55 um.
F_LOOP = c / 1.55e-6
#: Fourth-order central step on the radius, m. A measured scan of this model
#: gives a truncation error of the difference of 1.4e-7 (relative to the
#: gradient) at 1e-9 and a factor 16 per doubling of the step, i.e. $\delta^4$
#: growth (the characteristic length is about a fifth of a mesh segment,
#: 1.5e-7 m): at 3e-10 it is 1.4e-7 (0.3)^4 = 1.1e-8. Round-off is
#: 1.5 eps |f| / delta = 1.5 * 2.2e-16 * 0.19 / 3e-10 = 2e-7 absolute on a
#: derivative of 5.7e5 per m: 4e-13 relative. Both sit orders below RTOL = 1e-6.
STEP_RADIUS = 3e-10


def _rod_mesh(path):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        occ = gmsh.model.occ
        box = occ.addRectangle(-2, -1, 0, 4, 2)
        rod = occ.addDisk(0.3, 0.2, 0, 0.3, 0.3)
        occ.fragment([(2, box)], [(2, rod)])
        occ.synchronize()
        areas = [t for _, t in gmsh.model.getEntities(2)]
        centre = {t: np.array(occ.getCenterOfMass(2, t))[:2] for t in areas}
        rod_t = [t for t in areas if np.allclose(centre[t], [0.3, 0.2], atol=1e-4)]
        clad_t = [t for t in areas if t not in rod_t]
        gmsh.model.addPhysicalGroup(2, rod_t, name="rod")
        gmsh.model.addPhysicalGroup(2, clad_t, name="clad")
        lines: dict[str, list[int]] = {
            k: [] for k in ("rod_wall", "port1", "port2", "bottom", "top")
        }
        for _, tag in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, tag)
            near = lambda a, b: abs(a - b) < 1e-5  # noqa: E731
            if near(x0, -2) and near(x1, -2):
                lines["port1"].append(tag)
            elif near(x0, 2) and near(x1, 2):
                lines["port2"].append(tag)
            elif near(y0, -1) and near(y1, -1):
                lines["bottom"].append(tag)
            elif near(y0, 1) and near(y1, 1):
                lines["top"].append(tag)
            else:
                lines["rod_wall"].append(tag)
        for name, tags in lines.items():
            gmsh.model.addPhysicalGroup(1, tags, name=name)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.15)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _rod_model(mesh):
    return gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(eps_r=2.0, tan_delta=0.01),
            "rod": gfem.Material(eps_r=6.0),
        },
        ports=(
            gfem.WavePort("p1", "port1", pec_edges=("bottom", "top")),
            gfem.WavePort("p2", "port2", pec_edges=("bottom", "top")),
        ),
        boundaries=(gfem.PEC("bottom"), gfem.PEC("top")),
    )


def test_the_rod_radius_gradient_through_boundary_morph_matches_differences(tmp_path):
    pytest.importorskip("gmsh")
    mesh = gfem.Mesh.from_gmsh(_rod_mesh(tmp_path / "rod.msh"), length_unit="um")
    morph = boundary_morph(_rod_model(mesh), "rod_wall", grows="rod")
    problem = gfem.Driven(F_LOOP, excite="p1", polarization="Ez")
    options = gfem.SolverOptions(order=2, linear_solver="direct")

    def transmission(t):
        model = _rod_model(morph(t))
        s = gfem.solve(model, problem, options=options).s.values[0]
        return jnp.abs(s[1, 0]) ** 2

    t0 = jnp.asarray(0.0)
    grad = jax.grad(transmission)(t0)
    assert abs(float(grad)) > 0
    assert_gradient_matches(
        transmission, t0, [np.asarray(1.0)], step=STEP_RADIUS, rel=RTOL, grad=grad
    )
