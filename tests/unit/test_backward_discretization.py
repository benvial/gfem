"""A backward reads the NGSolve mesh its forward solved on, whatever was evicted.

The discretization cache is bounded by count while a solve entry is bounded by
bytes. A backward whose discretization was evicted by later forwards used to
look its mesh up again and mix the rebuilt NGSolve mesh with the kept fields,
which live on the forward's: boundary integrals of a field on another mesh are
point-searched and wrong. The guard sets the bound to one, so two node sets
suffice, and compares the gradient of a sum with the sum of the isolated
gradients.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from gradient_cases import LAYERS, _mesh, layered_line, with_fields

import gfem
from gfem._engine import cache

#: Both sides assemble and factor the same operators at the same nodes and
#: differ in summation order only (plan-pool refactorization, cotangent
#: accumulation): round-off times the conditioning of this 4x2x1 mesh, about
#: 1e-14 measured. A stale mesh gives 0.5, so 1e-8 leaves seven orders each way.
RTOL = 1e-8
#: Largest node move, m: an edge is 1e-3 m, so the sets differ but stay valid.
SHIFT = 1e-5


def _rel(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


@pytest.fixture
def bound_one(monkeypatch):
    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    directory = tmp_path_factory.mktemp("line")
    model = layered_line(directory, absorbing_order=1)
    mesh = _mesh(
        directory,
        "line.msh",
        sm.strip_line(4.0, 2.0, 1.0, (4, 2, 1), layers=LAYERS),
    )
    return model.replace(mesh=mesh)


@pytest.fixture(scope="module")
def design(line):
    rng = np.random.default_rng(0)
    mesh = line.mesh
    eps = jnp.asarray(rng.uniform(2, 6, len(mesh.tetrahedra)) * (1 - 0.02j))
    x0 = np.asarray(mesh.nodes, float)
    triangles = np.asarray(mesh.triangles)
    ports = np.unique(
        np.concatenate([triangles[mesh.elements(s)] for s in ("port1", "port2")])
    )
    shift = rng.normal(size=x0.shape)
    shift[ports] = 0.0  # lumped ports keep their faces
    shift *= SHIFT / np.abs(shift).max()
    return eps, (jnp.asarray(x0), jnp.asarray(x0 + shift))


def _objective(line):
    problem = gfem.Driven(10e9)
    options = gfem.SolverOptions(order=1, linear_solver="direct")

    def j(nodes, eps):
        model = with_fields(
            line.replace(mesh=line.mesh.with_nodes(nodes)), {"eps_r": eps}
        )
        s = gfem.solve(model, problem, options=options).s.values[0]
        return jnp.abs(s[0, 0]) ** 2 + jnp.real((0.3 - 0.7j) * s[1, 0])

    return j


def _evicted(nodes):
    digest = cache._digest(np.asarray(nodes, float))
    return all(k[1] != digest for k in cache._DISCRETIZATIONS)


@pytest.mark.usefixtures("bound_one")
def test_the_gradients_of_a_sum_over_node_sets_are_the_sums_of_the_gradients(
    line, design
):
    eps, sets = design
    j = _objective(line)
    alone = [jax.grad(j, argnums=(0, 1))(x, eps) for x in sets]

    # the precondition: the first set's discretization is gone before its
    # backward, while its solve entry is kept
    jax.vjp(lambda e: j(sets[0], e) + j(sets[1], e), eps)
    assert _evicted(sets[0])

    both = jax.grad(lambda x0, x1, e: j(x0, e) + j(x1, e), argnums=(0, 1, 2))(
        *sets, eps
    )
    assert _rel(both[0], alone[0][0]) < RTOL
    assert _rel(both[1], alone[1][0]) < RTOL
    assert _rel(both[2], alone[0][1] + alone[1][1]) < RTOL


# --- field functionals ---------------------------------------------------------------
#
# A field functional's backward looks its meshes up outside `solve_vjp`
# (`power_flow`, `optical_force`, `cross_sections`): the same guard, on the
# gradient of the sum of two objectives that differ by their node set only.


def _moved(mesh, rng, *, free=None):
    """Two node sets of ``mesh``: its own and one moved by at most ``SHIFT`` x edge."""
    x0 = np.asarray(mesh.nodes, float)
    shift = rng.normal(size=x0.shape)
    if free is not None:
        shift[~free] = 0.0
    shift *= SHIFT * np.ptp(x0) / np.abs(shift).max()
    return jnp.asarray(x0), jnp.asarray(x0 + shift)


def _off_layer(mesh):
    """The nodes no "pml" tetrahedron touches: the layer's geometry stays put."""
    layer = np.zeros(len(mesh.nodes), bool)
    layer[np.asarray(mesh.tetrahedra)[mesh.elements("pml")].ravel()] = True
    return ~layer


def _at(model, nodes):
    return model.replace(mesh=model.mesh.with_nodes(nodes))


def _check_sum(j, sets, *args):
    """``grad(j(X0) + j(X1))`` equals the isolated gradients, the first set evicted."""
    alone = [jax.grad(j, argnums=range(1 + len(args)))(x, *args) for x in sets]
    both_j = lambda x0, x1, *a: j(x0, *a) + j(x1, *a)  # noqa: E731
    jax.vjp(both_j, *sets, *args)
    # the guard bites only if the first set's mesh is gone before its backward
    assert _evicted(sets[0])
    both = jax.grad(both_j, argnums=range(2 + len(args)))(*sets, *args)
    assert _rel(both[0], alone[0][0]) < RTOL
    assert _rel(both[1], alone[1][0]) < RTOL
    for k in range(len(args)):
        assert _rel(both[2 + k], alone[0][1 + k] + alone[1][1 + k]) < RTOL


def _check_sum_in_material(j, models, eps):
    """`_check_sum` for objectives of two models of one mesh read twice.

    Two `gfem.Mesh` objects of one file have their own topology, hence their
    own discretization key, at equal nodes.
    """
    alone = [jax.grad(lambda e, m=m: j(m, e))(eps) for m in models]
    both = lambda e: j(models[0], e) + j(models[1], e)  # noqa: E731
    jax.vjp(both, eps)
    topology = id(models[0].mesh._topology)
    assert all(k[0] != topology for k in cache._DISCRETIZATIONS)
    assert _rel(jax.grad(both)(eps), alone[0] + alone[1]) < RTOL


@pytest.mark.usefixtures("bound_one")
def test_the_power_flow_node_pullback_reads_the_forwards_mesh(tmp_path):
    import free_space_cases as fsc

    model = fsc.lid_box(tmp_path / "lid.msh")
    model = model.with_material("block", gfem.Material(eps_r=2.0, tan_delta=0.2))
    dipole = gfem.ElectricDipole(
        "d", position=np.array([0.24, 0.27, 0.22]) * fsc.UM, moment=(0, 0, 1e-30)
    )
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    field = gfem.solve(model, problem, options=options).e_field(fsc.F0, "d")
    sets = _moved(model.mesh, np.random.default_rng(1))

    def power(x):
        moved = _at(model, x)
        at = dataclasses.replace(field, mesh=moved.mesh)
        return gfem.power_flow(at, ("block",), model=moved)

    _check_sum(power, sets)


@pytest.mark.usefixtures("bound_one")
def test_the_optical_force_pullback_reads_the_forwards_mesh(tmp_path):
    import pml_cases as pc

    lo, hi = 1 / 3, 2 / 3

    def inside(c, a, b):
        return bool(((c > a) & (c < b)).all())

    def volume(c):
        if inside(c, lo, hi):
            return "scat"
        return "air" if inside(c, 0, 1) else "pml"

    mesh = gfem.Mesh.from_gmsh(
        pc.box(tmp_path / "cube.msh", pc.SIDES, thickness=1 / 3, cells=6, volume=volume)
    )
    air = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={"air": air, "pml": air, "scat": gfem.Material(eps_r=4.0)},
        pml=gfem.PML("pml"),
        background=air,
    )
    wave = gfem.PlaneWave("pw", theta=0.0, phi=0.0, polarization="TM")
    problem = gfem.Driven(pc.F0, sources=[wave], keep_fields=True)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    n_scat = len(mesh.elements("scat"))
    twin = gfem.Mesh.from_gmsh(tmp_path / "cube.msh")
    models = [model, model.replace(mesh=twin)]

    def force(model, eps):
        model = model.with_material(
            "scat", gfem.MaterialField(eps_r=eps * jnp.ones(n_scat))
        )
        result = gfem.solve(model, problem, options=options)
        field = result.e_field(pc.F0, "pw")
        return gfem.optical_force(field, "scat", model=model).force[2]

    _check_sum_in_material(force, models, jnp.asarray(4.0))


@pytest.mark.usefixtures("bound_one")
def test_a_pinned_mesh_survives_eviction_and_comes_back_under_its_key(line):
    meshes = []
    with cache.collecting() as seen:
        first = cache.discretization(line.mesh)
        meshes.extend(seen)
    assert [m[1] for m in meshes] == [first.built]
    key = meshes[0][0]

    other = line.mesh.with_nodes(np.asarray(line.mesh.nodes) * (1 + 1e-9))
    with cache.pinned(meshes):
        cache.discretization(other)
        # pinned: the bound of one is exceeded rather than the key evicted
        assert cache._DISCRETIZATIONS[key].built is first.built
    cache.discretization(other)
    assert key not in cache._DISCRETIZATIONS

    # absent: put back as it was, without building an NGSolve mesh again
    with cache.pinned(meshes):
        assert cache.discretization(line.mesh).built is first.built
