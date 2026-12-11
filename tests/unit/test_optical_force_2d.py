r"""`gfem.optical_force` on 2D driven fields: per-metre force and torque.

A rectangular body in a channel between two line ports, in um, 1 W/m at
`port1`. The force is the exact derivative of the discrete Lagrangian under a
rigid motion of the body's nodes, so the kernel is checked against finite
differences of the stress form at a frozen field, and the cotangents of the
coefficients and the frequency against differences of the force itself.
"""

import copy
import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gfem

sys.path.insert(0, str(Path(__file__).parents[1]))
from channel2d import write_channel

F0 = c / 1.55e-6
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
H = 0.1  # um, the cell size
BLOCK = (0.8, 1.1, 0.25, 0.55)  # um, off-centre and interior: every motion is free


def make(path, pol, *, block=BLOCK, eps=4.0, h=H, excluded=False):
    mesh = gfem.Mesh.from_gmsh(
        write_channel(path, length=2.0, height=0.8, block=block, h=h),
        length_unit="um",
    )
    boundaries = [gfem.PEC("walls")] if pol == "Hz" else []
    if excluded:
        boundaries.append(gfem.PEC("face"))
    model = gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "block": gfem.Material(eps_r=eps)},
        boundaries=boundaries,
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        excluded=("block",) if excluded else (),
    )
    result = gfem.solve(
        model,
        gfem.Driven(F0, polarization=pol, keep_fields=True),
        options=OPTIONS,
    )
    get = result.e_field if pol == "Ez" else result.h_field
    return model, get(F0, "p1")


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def case(request, tmp_path_factory):
    model, field = make(tmp_path_factory.mktemp(request.param) / "c.msh", request.param)
    return model, field, request.param


def wrench(field, model):
    """Force then torque about the centroid, ``(3,)``."""
    got = gfem.optical_force(field, "block", model=model)
    return jnp.concatenate([got.force, got.torque[None]])


def scales(values):
    """The largest magnitude of the force (N/m) and of the torque (N), per output."""
    values = np.abs(np.asarray(values))
    return np.array([values[:2].max()] * 2 + [values[2]])


def fd4(f, x, h):
    """The five-point derivative of ``f`` at ``x`` with step ``h``."""
    return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)


def test_the_force_is_the_derivative_of_the_stress_form_by_the_body_motion(case):
    from gfem._engine import optical_force as engine

    model, field, pol = case
    got = gfem.optical_force(field, "block", model=model)  # before any node moves
    where = engine.shell(field, ("block",), model)
    omega = 2 * np.pi * F0
    kappa = -1 / (4 * (mu_0 if pol == "Ez" else epsilon_0) * omega**2)
    x = np.asarray(model.mesh.nodes)
    center = where.centroid
    motion = np.zeros((3, *x.shape))
    motion[0, where.nodes] = [1, 0]
    motion[1, where.nodes] = [0, 1]
    arm = x[where.nodes] - center
    motion[2, where.nodes] = np.stack([-arm[:, 1], arm[:, 0]], axis=1)
    coefficients = np.asarray(field.coefficients)

    def stress(a, k):
        moved = model.replace(mesh=model.mesh.with_nodes(x + a * motion[k]))
        op = engine.build(field, moved, where).op
        form = op.form(omega)
        form.Assemble()
        right = form.mat.CreateRowVector()
        right.FV().NumPy()[:] = coefficients
        left = form.mat.CreateColVector()
        left.data = form.mat * right
        return float(np.real(np.vdot(coefficients, left.FV().NumPy())))

    expected = []
    for k in range(3):
        # a step that moves the farthest body node 1e-2 h: fourth-order central
        # difference, truncation ~ (delta/h)^4 / 30 ~ 1e-9 of the form's
        # variation scale, round-off eps |S| / delta over the force, measured
        # 3.4e-8 at most (both polarizations, all motions): gate 1e-6
        step = 1e-2 * H * 1e-6 / np.abs(motion[k]).max()
        expected.append(kappa * fd4(lambda a, k=k: stress(a, k), 0.0, step))
    values = np.concatenate([np.asarray(got.force), np.asarray(got.torque)[None]])
    # the torque is the moment of the force about the centroid: the difference of
    # a rotation has the force's round-off times the arm, so it is gated against
    # the force scale times the body's radius, not against its own (small,
    # cancelling) size
    radius = np.linalg.norm(arm, axis=1).max()
    gate = 1e-6 * np.array([*[scales(expected)[0]] * 2, scales(expected)[0] * radius])
    assert np.all(np.abs(values - expected) <= gate)
    # the body is off-centre: no component is a symmetry zero
    # every component is a real test: none is a symmetry zero
    assert np.abs(expected).min() > 1e-3 * scales(expected).min()


def test_the_cotangent_of_the_coefficients_is_twice_the_conjugate_of_the_form(case):
    model, field, _ = case
    e = np.asarray(field.coefficients)
    rng = np.random.default_rng(0)
    direction = rng.standard_normal(e.shape) + 1j * rng.standard_normal(e.shape)
    direction *= np.linalg.norm(e) / np.linalg.norm(direction)

    def f(t):
        return wrench(
            dataclasses.replace(field, coefficients=field.coefficients + t * direction),
            model,
        )

    _, pull = jax.vjp(
        lambda c_: wrench(dataclasses.replace(field, coefficients=c_), model),
        jnp.asarray(e),
    )
    # a quadratic form of the coefficients: the central difference over t = +-1 is
    # its exact directional derivative, up to round-off of the form, a few eps
    # times the cancellation of its stiffness and mass parts (1e-12 of the scale)
    exact = (np.asarray(f(1.0)) - np.asarray(f(-1.0))) / 2
    scale = scales(exact)
    for k in range(3):
        (g,) = pull(jnp.zeros(3).at[k].set(1.0))
        assert float(np.real(np.sum(np.asarray(g) * direction))) == pytest.approx(
            exact[k], abs=1e-12 * scale[k]
        )


def test_the_cotangent_of_the_frequency_is_minus_twice_the_gradient_force_over_omega(
    case,
):
    model, field, _ = case

    def f(s):
        return wrench(dataclasses.replace(field, omega=s * field.omega), model)

    # F(omega) = A / omega^2 + B at fixed coefficients: the five-point truncation
    # is 12 (h / omega)^4 relative, 1.2e-7 at h = 0.01 omega, and the round-off
    # over h is 1e-12: gate 1e-6
    _, pull = jax.vjp(f, 1.0)
    fd = fd4(lambda s: np.asarray(f(s)), 1.0, 1e-2)
    scale = scales(fd)
    for k in range(3):
        (g,) = pull(jnp.zeros(3).at[k].set(1.0))
        assert float(g) == pytest.approx(fd[k], abs=1e-6 * scale[k])


def test_the_result_is_a_pytree_of_2d_shapes_and_the_origin_shifts_the_torque(case):
    model, field, _ = case
    got = gfem.optical_force(field, "block", model=model)
    leaves = jax.tree_util.tree_leaves(got)
    assert [np.shape(x) for x in leaves] == [(2,), (), (2,)]
    assert all(np.isfinite(np.asarray(x)).all() for x in leaves)
    origin = jnp.array([0.3e-6, 0.7e-6])
    other = gfem.optical_force(field, "block", model=model, origin=origin)
    assert np.shape(other.origin) == (2,)
    arm = np.asarray(got.origin - origin)
    force = np.asarray(got.force)
    shift = arm[0] * force[1] - arm[1] * force[0]
    # one product and one sum: round-off of a few eps of the larger term
    assert float(other.torque) == pytest.approx(
        float(got.torque) + shift, rel=1e-12, abs=1e-12 * abs(float(got.torque))
    )
    np.testing.assert_array_equal(other.force, got.force)
    with pytest.raises(TypeError, match="two real numbers"):
        gfem.optical_force(field, "block", model=model, origin=jnp.zeros(3))


def test_the_torque_shift_does_not_spread_a_nan_force_component():
    from gfem.measurements import _shift_2d

    force = jnp.array([1.0, jnp.nan])
    # no arm: nothing is added whatever the force holds
    assert float(_shift_2d(jnp.zeros(2), force)) == 0.0
    # an arm along x multiplies F_y, which is NaN; an arm along y multiplies F_x
    assert np.isnan(float(jax.jit(_shift_2d)(jnp.array([2.0, 0.0]), force)))
    assert float(_shift_2d(jnp.array([0.0, 2.0]), force)) == -2.0
    arm, finite = jnp.array([0.5, -1.0]), jnp.array([2.0, 3.0])
    assert float(_shift_2d(arm, finite)) == 0.5 * 3.0 + 1.0 * 2.0


def test_a_wall_makes_its_components_nan_and_a_nonzero_cotangent_makes_the_gradient_nan(
    tmp_path,
):
    model, field = make(tmp_path / "c.msh", "Ez", block=(0.8, 1.1), h=0.2)
    got = gfem.optical_force(field, "block", model=model)
    # the full-height body slides along both walls: F_y and tau are NaN, F_x is not
    assert np.isfinite(got.force[0])
    assert np.isnan(got.force[1])
    assert np.isnan(got.torque)

    def grad(weights):
        def f(coefficients):
            r = gfem.optical_force(
                dataclasses.replace(field, coefficients=coefficients),
                "block",
                model=model,
            )
            force = jnp.where(jnp.isnan(r.force), 0.0, r.force)
            return jnp.dot(weights, force)

        return jax.grad(f)(field.coefficients)

    assert np.isfinite(np.asarray(grad(jnp.array([1.0, 0.0])))).all()

    def y_force(coefficients):
        r = gfem.optical_force(
            dataclasses.replace(field, coefficients=coefficients), "block", model=model
        )
        return r.force[1]

    # the NaN output gives a NaN cotangent
    assert np.isnan(np.asarray(jax.grad(y_force)(field.coefficients))).any()


def test_the_four_2d_refusals_are_in_order_and_name_their_remedies(case):
    model, field, _ = case
    eigen = dataclasses.replace(field, omega=field.omega * (1 + 1e-3j))
    with pytest.raises(NotImplementedError, match=r"eigenmode field.*2D mesh.*driven"):
        gfem.optical_force(eigen, "block", model=model)
    column = dataclasses.replace(field, _point_sources=(("dipole", (0.0, 0.0)),))
    with pytest.raises(NotImplementedError, match=r"source column.*line dipole.*port"):
        gfem.optical_force(column, "block", model=model)
    scattered = dataclasses.replace(field, _scattered=True)
    with pytest.raises(NotImplementedError, match=r"source column"):
        gfem.optical_force(scattered, "block", model=model)
    # a model with a plane on a 2D mesh is not constructible through the public
    # API here (the plane must lie on a named face): the refusal reads the
    # attribute, so a copy that holds one stands in for it
    planes = copy.copy(model)
    object.__setattr__(
        planes, "symmetry_planes", (gfem.SymmetryPlane("y", "PEC", position=0.0),)
    )
    with pytest.raises(NotImplementedError, match=r"symmetry planes.*drop the planes"):
        gfem.optical_force(field, "block", model=planes)
    reduced = dataclasses.replace(field, _reduced=True)
    with pytest.raises(NotImplementedError, match=r'adaptive sweep.*sweep="uniform"'):
        gfem.optical_force(reduced, "block", model=model)
    # an eigen field that is also a source column reports the eigen refusal first
    both = dataclasses.replace(eigen, _scattered=True, _reduced=True)
    with pytest.raises(NotImplementedError, match=r"eigenmode field"):
        gfem.optical_force(both, "block", model=planes)


def test_a_2d_field_of_another_quantity_is_refused(case):
    model, field, _ = case
    with pytest.raises(ValueError, match="2D driven solve"):
        gfem.optical_force(
            dataclasses.replace(field, quantity="E"), "block", model=model
        )


def test_the_node_coordinates_and_the_shell_material_raise_by_name(case):
    model, field, _ = case
    x = jnp.asarray(model.mesh.nodes)

    def moved(s):
        other = model.replace(mesh=model.mesh.with_nodes(s * x))
        return gfem.optical_force(field, "block", model=other).force[0]

    with pytest.raises(gfem.NonDifferentiableError, match=r"model\.mesh\.nodes\)"):
        jax.grad(moved)(1.0)

    n_air = len(model.mesh.elements("air"))

    def shell_field(s):
        other = model.replace(
            materials={
                **model.materials,
                "air": gfem.MaterialField(eps_r=s * jnp.ones(n_air)),
            }
        )
        return gfem.optical_force(field, "block", model=other).force[0]

    with pytest.raises(ValueError, match=r"air.*MaterialField"):
        jax.grad(shell_field)(1.0)


def test_a_lossy_shell_and_a_surface_body_are_refused(case):
    model, field, _ = case
    lossy = model.replace(
        materials={**model.materials, "air": gfem.Material(eps_r=1.0, tan_delta=0.1)}
    )
    with pytest.raises(ValueError, match="lossy"):
        gfem.optical_force(field, "block", model=lossy)
    with pytest.raises(ValueError, match="surface"):
        gfem.optical_force(field, "port1", model=model)


def test_a_body_beside_a_port_or_an_absorbing_line_is_refused(tmp_path):
    for path, boundary in (("port", None), ("absorbing", gfem.Absorbing("walls"))):
        mesh = gfem.Mesh.from_gmsh(
            write_channel(
                tmp_path / f"{path}.msh",
                length=2.0,
                height=0.8,
                block=(0.1, 0.4, 0.25, 0.55),
                h=0.2,
            ),
            length_unit="um",
        )
        model = gfem.Model(
            mesh,
            materials={"air": gfem.Material(), "block": gfem.Material(eps_r=4.0)},
            boundaries=() if boundary is None else (boundary,),
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        )
        field = gfem.Field(
            coefficients=jnp.zeros(1, complex),
            mesh=mesh,
            quantity="Ez",
            unit="V/m",
            space="h1",
            order=1,
            support=("air", "block"),
            omega=F0 * 2 * np.pi,
        )
        # the shell is built before any coefficient is read
        with pytest.raises(ValueError, match=r"port|absorbing"):
            gfem.optical_force(field, "block", model=model)
