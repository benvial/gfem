r"""Gradients through a split solve against the full mirrored device.

The loss is the transmission $|S[p1{\sim}z, p1]|^2$ of a plate cut at its middle
by a "both" plane, as a function of the block's relative permittivity (scaled by
one number, the design variable). The meshed port is imaged by the plane, so no
plane cuts a port surface and no sector borrows a port coefficient. The full
device is the same plate meshed by mirroring the half cell by cell, and its
port ``p2`` is the image.

Tolerances. A gradient is one more solve with the transposed operator of each
sector: the split and the full gradient are two operation sequences on the same
discrete problem, so they differ by $\kappa\epsilon$ of about $10^{-12}$ per
solve (the measured value is in the assertion message), and $10^{-7}$ leaves
five orders. The central difference of step $h$ has truncation error
$h^2 |f'''| / 6$ and round-off error $\epsilon_s |f| / h$, where $\epsilon_s$ is
the relative accuracy of one solve ($\kappa\epsilon$, measured below as the
scatter of the split and the full values); their sum is smallest at
$h^* = (3 \epsilon_s |f| / |f'''|)^{1/3}$. Measured: $f = 0.998$,
$f' = -0.01518$, $|f'''| = 7.4\times10^{-4}$, split minus full gradient
$9\times10^{-16}$, so with $\epsilon_s = 10^{-12}$ $h^* = 1.6\times10^{-3}$, and
``STEP`` $= 4\times10^{-3}$ gives truncation $2\times10^{-9}$ ($1.3\times10^{-7}$
of $|f'|$) and round-off $2.5\times10^{-10}$ ($1.6\times10^{-8}$ of $|f'|$),
both far below $10^{-5}$.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from symmetry_cases import (
    LINE_H,
    LINE_W,
    D,
    F,
    L,
    W,
    line_eigen_mesh,
    line_eigen_model,
    plate_materials,
    plate_mesh,
    split_plate_model,
)

import gfem
from gfem._engine import wave_ports
from gfem._sweep import port_mode

OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Z = gfem.SymmetryPlane("z", "both", position=L / 2)
POLARITY_POINT = (-0.137 * W, 0.41 * D)
#: Split against full gradients: two operation sequences, kappa * eps ~ 1e-12
#: per solve, so 1e-7 is five orders above round-off (measured below).
GRAD_RTOL = 1e-7
#: Central difference step on the scale factor, near h* (module docstring).
STEP = 4e-3
#: FD against the adjoint gradient. Truncation h^2 |f'''| / 6 and round-off
#: eps_s |f| / h are both far below 1e-5 |f'|, see the test's message.
FD_RTOL = 1e-5


def _ports(z):
    name = "p1" if z == 0.0 else "p2"
    surface = "port1" if z == 0.0 else "port2"
    return gfem.WavePort(
        name,
        surface,
        polarity=((POLARITY_POINT[0], POLARITY_POINT[1], z), "+y"),
    )


def _model(mesh, planes, ports):
    return gfem.Model(
        mesh,
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=ports,
        symmetry_planes=planes,
    )


def _loss(model):
    field = gfem.MaterialField.uniform("block", gfem.Material(eps_r=6.0))

    def loss(scale):
        # the block's permittivity is a design field scaled by one number
        eps = scale * jnp.asarray(field.eps_r)
        m = model.with_material("block", dataclasses.replace(field, eps_r=eps))
        m = m.replace(mesh=jax.lax.stop_gradient(m.mesh))
        result = gfem.solve(m, gfem.Driven(F[:1]), options=OPTIONS)
        return jnp.abs(result.s.values[0, 1, 0]) ** 2

    return loss


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("grad")
    full = plate_mesh(folder / "full.msh", mirror_z=True)
    half = plate_mesh(folder / "half.msh", half_z=True)
    return {
        "full": _loss(_model(full, (), [_ports(0.0), _ports(L)])),
        "split": _loss(_model(half, (BOTH_Z,), [_ports(0.0)])),
    }


def test_v12_the_split_gradient_is_the_full_devices_and_the_finite_difference(plates):
    one = jnp.asarray(1.0)
    full_value, full_slope = jax.value_and_grad(plates["full"])(one)
    value, slope = jax.value_and_grad(plates["split"])(one)
    assert abs(float(full_slope)) > 1e-6  # the block moves the transmission
    np.testing.assert_allclose(float(value), float(full_value), rtol=1e-8)
    np.testing.assert_allclose(
        float(slope),
        float(full_slope),
        rtol=GRAD_RTOL,
        err_msg=(
            "split vs full gradient: relative discrepancy "
            f"{abs(float(slope) - float(full_slope)) / abs(float(full_slope)):.2e}"
        ),
    )
    f = plates["split"]
    h = STEP
    values = {k: float(f(one + k * h)) for k in (-2, -1, 1, 2)}
    fd = (values[1] - values[-1]) / (2 * h)
    # |f'''| from the second central stencil of the third difference
    third = (values[2] - 2 * values[1] + 2 * values[-1] - values[-2]) / (2 * h**3)
    truncation = h**2 * abs(third) / 6
    roundoff = 1e-12 * abs(float(value)) / h
    print(  # noqa: T201
        f"V12: f={float(value):.6g} f'={float(slope):.6g} fd={fd:.6g} "
        f"|f'''|~{abs(third):.3g} truncation={truncation:.2e} "
        f"roundoff={roundoff:.2e} split-full="
        f"{abs(float(slope) - float(full_slope)):.2e}"
    )
    np.testing.assert_allclose(
        fd,
        float(slope),
        rtol=FD_RTOL,
        err_msg=(
            f"finite difference: |fd - grad| / |grad| = "
            f"{abs(fd - float(slope)) / abs(float(slope)):.2e}, truncation "
            f"bound {truncation:.2e}, round-off bound {roundoff:.2e}"
        ),
    )


# --- the scheme of V12 for any design, entry and device -----------------------------

#: Round-off of one solve relative to its value (kappa * eps of a direct solve).
EPS_SOLVE = 1e-12


def _central(f, x0, h):
    return (float(f(x0 + h)) - float(f(x0 - h))) / (2 * h)


def _fd_bounds(f, x0, h0):
    r"""Step $h^\ast$, central difference, truncation and round-off bounds of ``f``.

    $|f'''|$ is the five-point third difference at the trial step ``h0``; the
    step is $h^\ast = (3 \epsilon_s |f| / |f'''|)^{1/3}$.
    """
    v = {k: float(f(x0 + k * h0)) for k in (-2, -1, 0, 1, 2)}
    third = abs(v[2] - 2 * v[1] + 2 * v[-1] - v[-2]) / (2 * h0**3)
    step = (3 * EPS_SOLVE * abs(v[0]) / third) ** (1 / 3)
    truncation = step**2 * third / 6
    roundoff = EPS_SOLVE * abs(v[0]) / step
    return step, _central(f, x0, step), truncation, roundoff


def _assert_gradient(label, split, full, x0, h0, *, jit=False):
    r"""Split gradient = full gradient (``GRAD_RTOL``) = central difference.

    The finite difference is taken at $h^\ast$ and must satisfy truncation +
    round-off $\le 0.1\,$``FD_RTOL``$\,|f'|$ (both printed), so that its
    distance to the exact gradient is below ``FD_RTOL``.
    """
    value, slope = jax.value_and_grad(split)(x0)
    full_value, full_slope = jax.value_and_grad(full)(x0)
    slope, full_slope = float(slope), float(full_slope)
    np.testing.assert_allclose(float(value), float(full_value), rtol=1e-8)
    assert abs(full_slope) > 1e-6 * abs(float(value)), label  # a live gradient
    np.testing.assert_allclose(
        slope,
        full_slope,
        rtol=GRAD_RTOL,
        err_msg=f"{label} split vs full: "
        f"{abs(slope - full_slope) / abs(full_slope):.2e}",
    )
    step, fd, truncation, roundoff = _fd_bounds(split, x0, h0)
    print(  # noqa: T201
        f"{label}: f={float(value):.6g} f'={slope:.6g} split-full="
        f"{abs(slope - full_slope) / abs(full_slope):.2e} h*={step:.2e} "
        f"truncation={truncation:.2e} roundoff={roundoff:.2e} "
        f"|fd-f'|/|f'|={abs(fd - slope) / abs(slope):.2e}"
    )
    assert truncation + roundoff <= 0.1 * FD_RTOL * abs(slope), label
    np.testing.assert_allclose(fd, slope, rtol=FD_RTOL, err_msg=label)
    if jit:
        # the same solves staged: the host callbacks run the same operations
        staged = float(jax.jit(jax.grad(split))(x0))
        np.testing.assert_allclose(staged, slope, rtol=GRAD_RTOL, err_msg=label)


def _entry_loss(model, design, entry):
    """``|S[entry]|^2`` of ``model`` as a function of the scale of one input.

    ``design`` is ``"frequency"`` (the first frequency scaled) or the name of
    a region whose permittivity field is scaled.
    """
    if design != "frequency":
        field = gfem.MaterialField.uniform(design, model.materials[design])

    def loss(scale):
        m = model
        problem = gfem.Driven(F[:1])
        if design == "frequency":
            problem = gfem.Driven(jnp.reshape(scale * F[0], (1,)))
        else:
            eps = scale * jnp.asarray(field.eps_r)
            m = model.with_material(design, dataclasses.replace(field, eps_r=eps))
        result = gfem.solve(m, problem, options=OPTIONS)
        ports = list(result.s.ports)
        row, column = (ports.index(name) for name in entry)
        return jnp.abs(result.s.values[0, row, column]) ** 2

    return loss


@pytest.fixture(scope="module")
def ghost(tmp_path_factory):
    """The plate cut by the x plane with side ports, and its full twin.

    The plane cuts both end ports, so the sector of parity $-1$ borrows their
    lead modes' propagation constants. The image of ``out`` is ``out~x`` in
    the split result and the meshed ``out_m`` in the full one.
    """
    folder = tmp_path_factory.mktemp("ghost")
    half = plate_mesh(folder / "half.msh", half_x=True, side=True)
    full = plate_mesh(folder / "full.msh", side=True)
    return {
        "split": split_plate_model(half, (BOTH_X,), side=True),
        "full": split_plate_model(full, side=True),
    }


GHOST_ENTRIES = {
    # the columns of ``out`` are solved in the borrowing sector, those of
    # ``p1`` only in the sector that holds the leads
    "S[out,out]": (("out", "out"), ("out", "out")),
    "S[out_m,out]": (("out~x", "out"), ("out_m", "out")),
    "S[p2,p1]": (("p2", "p1"), ("p2", "p1")),
}


@pytest.mark.parametrize("name", list(GHOST_ENTRIES))
def test_a_design_off_the_ports_has_the_full_devices_gradient_beside_a_borrowed_lead(
    ghost, name
):
    # the block touches no port face, so nothing the borrowed propagation
    # constant depends on moves: the split gradient is the full device's to
    # the round-off of the two solves, eager and jitted, and the finite
    # difference agrees to FD_RTOL (bounds printed). Measured split vs full:
    # 3.7e-15 for the entry (out, out), 2.8e-15 for (out_m, out), 1.3e-14 for (p2, p1);
    # |fd - f'| / |f'| 1.8e-8, 3.6e-9, 2.0e-8 at h* of 5e-4 to 8e-4
    # (truncation 1e-11 to 7e-10, round-off 3e-11 to 1.3e-9).
    split_entry, full_entry = GHOST_ENTRIES[name]
    _assert_gradient(
        f"ghost {name}",
        _entry_loss(ghost["split"], "block", split_entry),
        _entry_loss(ghost["full"], "block", full_entry),
        jnp.asarray(1.0),
        4e-3,
        jit=True,
    )


@pytest.mark.parametrize("design", ["fill", "frequency", "nodes"])
def test_an_input_a_borrowed_port_coefficient_reads_is_refused(ghost, design):
    # the fill is on the port faces, the frequency and the nodes enter every
    # propagation constant: the borrowing sector would differentiate them with
    # the borrowed constant held, which is wrong (a few tens of percent)
    model = ghost["split"]
    if design == "nodes":
        arg = jnp.asarray(model.mesh.nodes)

        def loss(nodes):
            m = model.replace(mesh=model.mesh.with_nodes(nodes))
            result = gfem.solve(m, gfem.Driven(F[:1]), options=OPTIONS)
            return jnp.abs(result.s.values[0, 2, 2]) ** 2

    else:
        arg = jnp.asarray(1.0)
        loss = _entry_loss(model, design, ("out", "out"))
    with pytest.raises(
        gfem.NonDifferentiableError, match=r"borrowed port coefficient"
    ) as error:
        jax.grad(loss)(arg)
    assert "wave port surface 'port" in str(error.value)
    assert "jax.lax.stop_gradient" in str(error.value)


@pytest.mark.parametrize("design", ["fill", "frequency"])
def test_a_staged_input_a_port_section_reads_is_refused_before_any_port_solve(
    ghost, monkeypatch, design
):
    def fail(*_args, **_kwargs):
        raise AssertionError("a port eigensolve ran")

    monkeypatch.setattr(port_mode, "lowest_modes", fail)
    monkeypatch.setattr(wave_ports, "_with_ghost", fail)
    loss = _entry_loss(ghost["split"], design, ("out", "out"))
    with pytest.raises(NotImplementedError, match=r"jax\.jit or jax\.vmap") as error:
        jax.jit(jax.grad(loss))(jnp.asarray(1.0))
    assert "jax.lax.stop_gradient" in str(error.value)


# --- the z-split plate: an imaged port, no borrowed lead ---------------------------


@pytest.fixture(scope="module")
def imaged(tmp_path_factory):
    """The z-split plate and its mirrored full twin: ``p1~z`` images ``p2``."""
    folder = tmp_path_factory.mktemp("imaged")
    half = plate_mesh(folder / "half.msh", half_z=True)
    full = plate_mesh(folder / "full.msh", mirror_z=True)
    return {
        "split": _model(half, (BOTH_Z,), [_ports(0.0)]),
        "full": _model(full, (), [_ports(0.0), _ports(L)]),
    }


@pytest.mark.parametrize(("design", "h0"), [("frequency", 1e-3), ("fill", 4e-3)])
def test_a_port_face_or_frequency_design_on_an_imaged_port_has_the_full_gradient(
    imaged, design, h0
):
    # the port is imaged by the plane, so every sector holds its mode: the
    # rank merge reads values and the solves stay traced (this was a raw
    # TracerArrayConversionError). Measured split vs full: 1.4e-13
    # (frequency), 4.5e-14 (fill); |fd - f'| / |f'| 1.8e-7 and 1.4e-7 at
    # h* = 6.5e-4 and 2.7e-4 (truncation + round-off below 4e-9 of f' 4e-3).
    _assert_gradient(
        f"imaged {design}",
        _entry_loss(imaged["split"], design, ("p1~z", "p1")),
        _entry_loss(imaged["full"], design, ("p2", "p1")),
        jnp.asarray(1.0),
        h0,
    )


def test_the_node_gradient_along_a_mirror_symmetric_motion_is_the_full_devices(
    imaged,
):
    # The nodes move by t * s * (x - c): a stretch about the plate's centre,
    # which keeps the z plane's mirror symmetry (the plane's nodes stay in it).
    # The split and the full derivative are two operation sequences on one
    # discrete problem, so GRAD_RTOL as for the material designs. Measured
    # split vs full: 3.1e-13.
    centre = np.array([0.0, D / 2, L / 2])
    stretch = np.array([0.30, 0.15, 0.20])

    def along(model, entry):
        nodes0 = jnp.asarray(model.mesh.nodes)
        velocity = (nodes0 - centre) * stretch

        def loss(t):
            moved = model.mesh.with_nodes(nodes0 + t * velocity)
            result = gfem.solve(
                model.replace(mesh=moved), gfem.Driven(F[:1]), options=OPTIONS
            )
            ports = list(result.s.ports)
            return jnp.abs(result.s.values[0, ports.index(entry), 0]) ** 2

        return loss

    zero = jnp.asarray(0.0)
    split = float(jax.grad(along(imaged["split"], "p1~z"))(zero))
    full = float(jax.grad(along(imaged["full"], "p2"))(zero))
    print(  # noqa: T201
        f"imaged nodes: f'={split:.6g} split-full={abs(split - full) / abs(full):.2e}"
    )
    assert abs(full) > 1e-6
    np.testing.assert_allclose(split, full, rtol=GRAD_RTOL)


# --- passive lumped sheets: the driven line cut at its middle ----------------------

LINE_FREQUENCY = 7.5e9
LINE_R = 100.0
LINE_C = 3e-14
LINE_Y = gfem.SymmetryPlane("y", "both", position=LINE_W / 2 * 1e-3)
LINE_Z = gfem.SymmetryPlane("z", "both", position=LINE_H / 2 * 1e-3)


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lumped_grad")
    return {
        name: line_eigen_mesh(folder / f"{name}.msh", ends=True, **kwargs)
        for name, kwargs in (
            ("full", {}),
            ("half", {"half": True}),
            ("quarter", {"quarter": True}),
        )
    }


def _line_loss(mesh, planes, design):
    r"""$|S_{21}|^2 + \tfrac12|S_{11}|^2 + \tfrac14|S_{22}|^2$ against one scale.

    Both ends are lumped ports of ``LINE_R`` and ``LINE_C``, cut by the planes:
    the sector that does not keep a port's voltage holds it as a passive
    sheet, which the capacitance and the frequency must still reach. ``design``
    scales the dielectric's permittivity field, the first port's capacitance
    or the frequency.
    """
    base = line_eigen_model(mesh, planes)
    field = gfem.MaterialField.uniform("dielectric", base.materials["dielectric"])

    def loss(scale):
        capacitance = scale * LINE_C if design == "capacitance" else LINE_C
        ports = [
            gfem.LumpedPort(
                name, f"port{i}", "+z", resistance=LINE_R, capacitance=capacity
            )
            for i, (name, capacity) in enumerate(
                (("p1", capacitance), ("p2", LINE_C)), 1
            )
        ]
        model = base.replace(ports=ports)
        frequency = LINE_FREQUENCY
        if design == "dielectric":
            eps = scale * jnp.asarray(field.eps_r)
            model = model.with_material(
                "dielectric", dataclasses.replace(field, eps_r=eps)
            )
        if design == "frequency":
            frequency = scale * LINE_FREQUENCY
        result = gfem.solve(
            model, gfem.Driven(jnp.reshape(frequency, (1,))), options=OPTIONS
        )
        s = result.s.values[0]
        return (
            jnp.abs(s[1, 0]) ** 2
            + 0.5 * jnp.abs(s[0, 0]) ** 2
            + 0.25 * jnp.abs(s[1, 1]) ** 2
        )

    return loss


@pytest.mark.parametrize("design", ["dielectric", "capacitance", "frequency"])
@pytest.mark.parametrize(
    ("mesh", "planes"),
    [("half", (LINE_Y,)), ("quarter", (LINE_Y, LINE_Z))],
    ids=["y-both", "y-and-z-both"],
)
def test_a_lumped_port_cut_by_split_planes_has_the_full_lines_gradient(
    lines, mesh, planes, design
):
    # no wave port, so no borrowed lead and no rank merge: the capacitance of
    # a cut port reaches the sector that holds it as a passive sheet, and the
    # frequency is traced without being read by the plan. Measured split vs
    # full, half and quarter: dielectric 1.9e-13 and 2.2e-13, capacitance
    # 6.9e-14 and 8.7e-15, frequency 4.6e-14 and 7.6e-14; |fd - f'| / |f'|
    # at most 2.9e-7 (h* from 1.4e-4 to 2.2e-3).
    _assert_gradient(
        f"lumped {mesh} {design}",
        _line_loss(lines[mesh], planes, design),
        _line_loss(lines["full"], (), design),
        jnp.asarray(1.0),
        2e-3,
    )
