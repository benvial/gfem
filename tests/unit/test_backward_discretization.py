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
import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import structured_meshes as sm
from gradient_cases import LAYERS, _mesh, layered_line, with_fields
from slab2d import write_slab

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
    # the key built under the pin stays (the bound is exceeded until the next
    # miss); that miss evicts the key the pin freed, not the one it builds
    assert len(cache._DISCRETIZATIONS) == 2
    third = line.mesh.with_nodes(np.asarray(line.mesh.nodes) * (1 + 2e-9))
    cache.discretization(third)
    assert key not in cache._DISCRETIZATIONS

    # absent: put back as it was, without building an NGSolve mesh again
    with cache.pinned(meshes):
        assert cache.discretization(line.mesh).built is first.built


# --- a face term: a 2D cut crossing absorbing lines ---------------------------------
#
# Mixing a rebuilt mesh with the kept flux is wrong only where the backward
# integrates over boundary pieces, which NGSolve evaluates by point search. The
# volume-only cases above cannot tell; a cut that crosses an `Absorbing` line
# reads a face term. With the pin disabled the first node set's gradient is off
# by 0.54 (measured: relative difference to the isolated gradient); pinned, the
# two sides run the same operations at the same nodes and differ by round-off
# times the conditioning, RTOL as above.

F2D = scipy.constants.c / 1.55e-6
LENGTH2D = 2.0e-6


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        thick=0.22,
        clear=0.6,
        h_core=0.055,
        h_clad=0.165,
        length=2.0,
        n_x=8,
        split_core=True,
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")

    def build(m):
        core = gfem.Material(eps_r=3.476**2)
        return gfem.Model(
            m,
            materials={
                "core_left": core,
                "core_mid": gfem.Material(eps_r=3.476**2, tan_delta=0.02),
                "core_right": core,
                "clad": gfem.Material(eps_r=1.444**2),
            },
            boundaries=[gfem.Absorbing("outer")],
            ports=[
                gfem.WavePort("p1", "port1", pec_edges=("outer",)),
                gfem.WavePort("p2", "port2", pec_edges=("outer",)),
            ],
        )

    problem = gfem.Driven([F2D], excite="p1", polarization="Ez", keep_fields=True)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    field = gfem.solve(build(mesh), problem, options=options).e_field(F2D)
    x0 = np.asarray(mesh.imported_nodes, float)
    shift = np.random.default_rng(1).normal(size=x0.shape)
    # a node moves by 1e-3 of the smallest cell scale 0.055 um: valid, distinct
    shift *= 1e-3 * 0.055e-6 / np.abs(shift).max()
    return mesh, build, field, (jnp.asarray(x0), jnp.asarray(x0 + shift))


def _slab_power(slab):
    """The power through the cut at ``x``, as a function of the nodes."""
    mesh, build, field, _ = slab

    def power(x):
        moved = mesh.with_nodes(x)
        at = dataclasses.replace(field, mesh=moved)
        return gfem.power_flow(
            at, lambda r: r[:, 0] < 0.5 * LENGTH2D, model=build(moved)
        )

    return power


def _check_sum_2d(power, sets):
    alone = [jax.grad(power)(x) for x in sets]
    both = lambda a, b: power(a) + power(b)  # noqa: E731
    jax.vjp(both, *sets)
    assert _evicted(sets[0])
    got = jax.grad(both, argnums=(0, 1))(*sets)
    return [_rel(g, a) for g, a in zip(got, alone, strict=True)]


@pytest.mark.usefixtures("bound_one")
def test_the_2d_power_flow_node_pullback_reads_the_forwards_mesh_on_a_face_term(slab):
    errors = _check_sum_2d(_slab_power(slab), slab[3])
    assert max(errors) < RTOL


def _kernel_run(slab, scale):
    """The kernel and inputs of a power flow forward at ``scale`` times the field."""
    from gfem._adjoint import measure

    seen = {}
    real = measure._forward

    def grab(kernel, values):
        seen["kernel"], seen["values"] = kernel, dict(values)
        return real(kernel, values)

    power = _slab_power(slab)
    measure._forward = grab
    try:
        jax.vjp(power, slab[3][0])  # forward only, to build the kernel
    finally:
        measure._forward = real
    values = dict(seen["values"])
    values["coefficients"] = scale * values["coefficients"]
    return seen["kernel"], values


def _kernel_node_gradient(measure, kernel, values):
    names = tuple(values)
    wanted = tuple(i for i, n in enumerate(names) if n.startswith("model.mesh"))
    cts = (np.asarray(1.0),)
    out = measure._host_backward(
        *values.values(),
        *cts,
        kernel=kernel,
        names=names,
        wanted=wanted,
        live=("power",),
    )
    return np.concatenate([np.ravel(o) for o in out])


def test_a_forward_that_hits_the_kernels_cache_keeps_the_mesh_of_its_state(
    slab, monkeypatch
):
    # One kernel runs two coefficient sets at one node set (what lax.map, scan
    # or a sequential vmap do): the second forward finds the flux cached and
    # looks no mesh up. Its backward must still pin the mesh the flux lives
    # on, after later lookups evicted it. The reference is a fresh kernel that
    # saw no eviction; both run the same operations at the same nodes, so they
    # differ by round-off times the conditioning only: RTOL as above.
    from gfem._adjoint import measure

    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 100)
    reference, v1 = _kernel_run(slab, 1.0)
    v2 = dict(v1, coefficients=(0.3 + 0.8j) * v1["coefficients"])
    measure._forward(reference, v2)
    ref = _kernel_node_gradient(measure, reference, v2)

    cache._DISCRETIZATIONS.clear()
    monkeypatch.setattr(cache, "_MAX_DISCRETIZATIONS", 1)
    kernel, v1 = _kernel_run(slab, 1.0)
    measure._forward(kernel, v2)  # a cache hit: no lookup
    mesh = slab[0]
    cache.discretization(mesh.with_nodes(np.asarray(mesh.imported_nodes) * (1 + 1e-9)))
    assert _evicted(slab[3][0])
    assert _rel(_kernel_node_gradient(measure, kernel, v2), ref) < RTOL


def test_the_meshes_a_kernel_keeps_die_with_its_state(slab):
    from gfem._adjoint import measure

    class Kernel:
        pass

    kernel = Kernel()

    def alive():
        return len(measure._alive(kernel))

    def look_up():
        # no local keeps the mesh: pytest's rewritten asserts hold their operands
        # nodes no other test looks up: kernels of earlier tests may live on
        mesh = slab[0].with_nodes(np.asarray(slab[0].imported_nodes) * (1 + 3e-9))
        with cache.collecting() as seen:
            cache.discretization(mesh)
        measure._remember(kernel, seen)
        return alive()

    assert look_up() == 1
    # a call that looked nothing up (state cached) leaves the kept set alone
    measure._remember(kernel, [])
    assert alive() == 1
    # nothing else holds the mesh once the cache lets go
    cache._DISCRETIZATIONS.clear()
    gc.collect()
    assert alive() == 0


@pytest.mark.usefixtures("bound_one")
def test_a_miss_never_evicts_the_key_it_just_built(slab):
    mesh = slab[0]
    with cache.collecting() as seen:
        cache.discretization(mesh)
    other = mesh.with_nodes(np.asarray(mesh.imported_nodes) * (1 + 1e-9))
    with cache.pinned(list(seen)):
        first = cache.discretization(other).built
        assert cache.discretization(other).built is first


def test_nested_collecting_contexts_each_keep_their_own_list(slab):
    mesh = slab[0]
    with cache.collecting() as outer:
        cache.discretization(mesh)
        with cache.collecting() as inner:
            cache.discretization(mesh)
        # equal records in both lists: the inner exit must remove the inner list
        assert inner == outer
        assert [outer] == cache._COLLECTING
        other = mesh.with_nodes(np.asarray(mesh.imported_nodes) * (1 + 1e-9))
        cache.discretization(other)
    assert len(outer) == 2
    assert cache._COLLECTING == []
