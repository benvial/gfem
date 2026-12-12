r"""Gradients through the line Floquet ports of a native 2D periodic cell.

The cell is the ridge grating of `test_floquet_2d` on a coarser mesh (8 x 8
elements of a 1.2 um period, a ridge of 3 x 2 elements), solved at order 2 on
one thread with a direct solver, under an oblique Bloch vector, so that the
operator is not complex symmetric and the adjoint is the transposed solve at
$-\mathbf{k}$. Each gradient is checked against a fourth-order central
difference (`finite_differences.derivative`) of the same objective

.. math::

    J=\sum_{pq}\big(|S_{pq}|^2+\mathrm{Re}(w_{pq}S_{pq})\big)

over every Floquet order of both lines, with fixed complex weights
$w_{pq}$.

Error budget of one check. The difference of step $h$ along $d$ has the
truncation error $h^4 J^{(5)}/30$ (it falls by 16 per halving of $h$) and the
round-off error $1.5\,\delta/h$ with $\delta\approx 10^{-15}\,|J|$, the noise of
one serial direct solve. Each step below is the one whose truncation, read off
the measured error at $h$, $h/2$ and $h/4$ (a factor 16 apart each), is about
$10^{-9}$ relative and whose round-off sits at or under $10^{-10}$ (or
$5\times10^{-10}$ for the nodes, whose derivative is the smallest); the gate
$10^{-6}$ is a hundred times the worst measured error. Every gradient is
compared on the scale of the difference itself.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import derivative, unit_directions
from floquet_2d_cases import (
    FREQUENCY,
    PORT_POLARIZATION,
    UM,
    _model,
    _ports,
    _write_cell,
)

import gfem

# the grating declares the orders it reads; the glass carries others a test
# does not read, and says so
pytestmark = pytest.mark.filterwarnings("ignore::gfem.UnrequestedOrderWarning")

THETA = 0.3  # rad: oblique, so the operator is not complex symmetric
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
#: The relative gate on a directional derivative against the difference.
GATE = 1e-6


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("floquet_2d_gradients") / "cell.msh"
    return gfem.Mesh.from_gmsh(
        _write_cell(path, a=1.2, nx=8, ny=8, ridge=(0.45, 0.25)), length_unit="um"
    )


def _weights(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _value(result, w):
    s = result.s.values[0]
    return jnp.sum(jnp.abs(s) ** 2) + jnp.sum(jnp.real(w * s))


class _Cell:
    """The grating with a Floquet port per line, as a function of its inputs."""

    def __init__(self, mesh, polarization, theta=THETA):
        self.mesh, self.polarization = mesh, polarization
        self.model = _model(
            mesh,
            _ports(PORT_POLARIZATION[polarization], offset=0.25 * UM),
            ridge=True,
        )
        bare = _model(mesh, [], ridge=True)
        self.k = np.asarray(bare.bloch_wave_vector("top", FREQUENCY, theta=theta))
        self.w = _weights((2, 2), 3)

    def solve(self, model=None, wave_vector=None):
        problem = gfem.Driven(
            [FREQUENCY],
            polarization=self.polarization,
            wave_vector=self.k if wave_vector is None else wave_vector,
        )
        return gfem.solve(model or self.model, problem, options=OPTIONS)

    def value(self, model=None, wave_vector=None):
        return _value(self.solve(model, wave_vector), self.w)

    def uniform(self, region, **leaves):
        field = gfem.MaterialField.uniform(region, self.model.materials[region])
        return self.model.with_material(region, dataclasses.replace(field, **leaves))


def _error(objective, p, direction, step):
    """Relative error of ``grad . d`` against the fourth-order difference."""
    grad = np.asarray(jax.grad(objective)(p))
    d = np.asarray(direction)
    got = float(np.sum(grad * d))
    fd = derivative(objective, p, jnp.asarray(d), step)
    assert fd != 0.0
    return abs(got - fd) / abs(fd)


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def cell(request, mesh):
    return _Cell(mesh, request.param)


# --- materials ---------------------------------------------------------------------

#: A permittivity moves S on the scale of one unit: the step 5e-3 (the norm of
#: the perturbation over the ridge's 12 triangles) truncates at 6e-10 relative
#: at worst (Ez, a random direction: 6.5e-10 at 1e-2, 6e-11 at 5e-3, then the
#: round-off floor of 7e-11), measured on both polarizations.
PIXEL_STEP = 5e-3


def test_a_pixel_field_in_the_ridge_matches_differences(cell):
    n = len(cell.mesh.elements("ridge"))
    p0 = jnp.full(n, 2.25)

    def objective(eps):
        model = cell.model.with_material("ridge", gfem.MaterialField(eps_r=eps))
        return cell.value(model)

    rng = np.random.default_rng(1)
    for d in unit_directions(rng, p0.shape, 2):
        assert _error(objective, p0, d, PIXEL_STEP) < GATE


def test_a_uniform_field_in_the_ridge_matches_differences(cell):
    def objective(eps):
        return cell.value(cell.uniform("ridge", eps_r=eps))

    assert _error(objective, jnp.asarray(2.25), np.asarray(1.0), PIXEL_STEP) < GATE


# --- the half-space medium ---------------------------------------------------------

#: The medium behind a line: eps_r of the glass (n = 1.5) or mu_r of the air.
#: The stencil keeps the order set of the cell (the nearest Rayleigh anomaly is
#: far in these values), so S is analytic over it. mu_r of the air responds the
#: strongest: measured 3e-4 (Hz) at 4e-2, then 1.2e-6, 7.6e-8, 4.7e-9 at
#: 1e-2, 5e-3, 2.5e-3, the h^4 law; the step is the last one.
HALF_SPACE = {"glass": "eps_r", "air": "mu_r"}
MEDIUM_STEP = 2.5e-3


@pytest.mark.parametrize("region", ["glass", "air"])
def test_the_half_space_medium_matches_differences(cell, region):
    leaf = HALF_SPACE[region]
    value = float(getattr(cell.model.materials[region], leaf))

    def objective(x):
        return cell.value(cell.uniform(region, **{leaf: x}))

    assert _error(objective, jnp.asarray(value), np.asarray(1.0), MEDIUM_STEP) < GATE


# --- the wave vector ---------------------------------------------------------------

#: The step is 5e-3 of kx (1.9e6 rad/m at 0.3 rad), that is 9.4e3 rad/m: the
#: h^4 truncation measured 1.4e-4 (Hz) at 4e-2 of kx, 3.3e-8 at 5e-3 (and
#: 2e-9 at 2.5e-3), the round-off about 1e-12.
K_STEP = 5e-3


def test_the_wave_vector_along_the_pair_matches_differences(cell):
    kx = float(cell.k[0])

    def objective(x):
        return cell.value(wave_vector=jnp.stack([x, cell.k[1] + 0.0 * x, 0.0 * x]))

    assert _error(objective, jnp.asarray(kx), np.asarray(1.0), K_STEP * kx) < GATE


# --- node positions ----------------------------------------------------------------

#: The step of the nodes, m: 2e-9 on 0.15 um elements. Measured at 8, 4, 2, 1
#: and 0.5 nm: the error falls by 16 per halving down to 1 nm (worst case, the
#: rim in Hz: 1.3e-6, 8.4e-8, 5.1e-9, 2.2e-10) and then flattens at the
#: round-off of 5e-10 to 1.5e-9 (1.5 delta / h with delta of 1e-15 of J over
#: a derivative of 1 to 10), so 2e-9 reads 5e-9 at worst.
NODE_STEP = 2e-9


def _node_objective(cell):
    mesh = cell.mesh

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(mesh), [nodes]
        )
        return cell.value(cell.model.replace(mesh=moved))

    return objective


def _motion(cell, kind):
    """A unit direction of the nodes: interior, sliding along a line, or a rim."""
    x = np.asarray(cell.mesh.imported_nodes)
    a, eps = 1.2 * UM, 1e-9 * UM
    inner = (x[:, 0] > eps) & (x[:, 0] < a - eps)
    on_line = np.abs(np.abs(x[:, 1]) - 0.5 * UM) < eps
    d = np.zeros(x.shape)
    rng = np.random.default_rng(5)
    if kind == "interior":
        sel = inner & (np.abs(x[:, 1]) < 0.45 * UM)
        d[sel] = rng.standard_normal((sel.sum(), 2))
    elif kind == "line":
        # the nodes of the two open lines slide along them
        sel = inner & on_line
        d[sel, 0] = rng.standard_normal(sel.sum())
    else:
        # the end points of the lines move together with their twins
        sel = on_line & ((np.abs(x[:, 0]) < eps) | (np.abs(x[:, 0] - a) < eps))
        d[sel, 0] = 1.0
    return d / np.linalg.norm(d)


@pytest.mark.parametrize("kind", ["interior", "line", "rim"])
def test_the_nodes_match_differences(cell, kind):
    objective = _node_objective(cell)
    p = jnp.asarray(cell.mesh.imported_nodes)
    assert _error(objective, p, _motion(cell, kind), NODE_STEP) < GATE


# --- what stays refused ------------------------------------------------------------


def test_a_bump_of_a_floquet_line_raises_from_the_forward(cell):
    # a node of the line moves along its normal: the line is not straight
    # any more, and the forward refuses it
    x = np.asarray(cell.mesh.imported_nodes)
    on_line = (np.abs(x[:, 1] - 0.5 * UM) < 1e-9 * UM) & (x[:, 0] > 1e-9 * UM)
    node = int(np.flatnonzero(on_line & (x[:, 0] < 1.1 * UM))[0])
    p = jnp.asarray(cell.mesh.imported_nodes)

    def objective(dy):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(cell.mesh), [p.at[node, 1].add(dy)]
        )
        return cell.value(cell.model.replace(mesh=moved))

    with pytest.raises(jax.errors.JaxRuntimeError, match="not straight"):
        jax.grad(objective)(1e-9)


def test_the_loss_of_a_half_space_names_its_refusal(mesh):
    # an absorbing half-space medium keeps its gradients refused by name
    cell = _Cell(mesh, "Ez")

    def objective(loss):
        return cell.value(cell.uniform("glass", tan_delta=loss))

    with pytest.raises(jax.errors.JaxRuntimeError, match="does not lose at every"):
        jax.grad(objective)(jnp.asarray(0.0))
