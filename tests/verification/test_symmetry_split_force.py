r"""`gfem.optical_force` on split symmetry planes: the full mirrored device's.

A lossless block ($\varepsilon_r = 4$) straddles the planes $x = 0$ and $y = 0$ of
the free-space source box, and an off-plane dipole drives it. The device is
solved on the full mirrored mesh and on its half (one `"both"` plane), its
quarter (two) and its quarter with the plane $y = 0$ fixed to a PMC wall. The
split model reports the full block's force and torque, the plane $x = 0$ giving
the force along $x$ a share that no part carries alone: it is the image sum
$F_j = \sum_h \sigma_j(h)\,F_j(\tilde e_h)$ of `gfem.optical_force`.

Tolerances. Both sides are one discrete problem (the cut meshes are cell-exact
parts of the full one, order 1, direct solver): the fields differ by
$\kappa\epsilon \approx 10^{-12}$ per entry (`test_symmetry_split.py`), the
force, quadratic in them, by about twice that plus $n\epsilon \lesssim 10^{-12}$
from the sum over the shell. The sum of $2^m \le 4$ images may cancel, so a
component is held to ``RTOL`` of the largest one; ``RTOL = 1e-8`` leaves more
than three orders over round-off (the measured discrepancy is printed by each
comparison). Measured on this machine: force and torque 5.6e-15 and 4.2e-15 of
max|F| (and max|F| L) for the half and the quarter, 2.6e-15 and 2.1e-15 for the
mixed case, the quadratic's derivative 2.3e-16 of |Q(e)| + |Q(d)|, the chain
gradient 2.2e-14 relative: about three orders below the round-off bound, and
six above ``RTOL``'s margin to it.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from symmetry_cases import (
    BLOCK_EPS,
    BOX_F,
    source_box_mesh,
    source_box_model,
)

import gfem
from gfem import _split

OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Y = gfem.SymmetryPlane("y", "both")
PMC_Y = gfem.SymmetryPlane("y", "PMC")
#: An off-plane dipole in the quadrant x, y < 0 and a generic moment (m, A m).
#: Its cell, (-0.4, -0.2) x (-0.6, -0.4) x (0.6, 0.8) um, shares no vertex with
#: the block (a vertex of the shell's cells), so it is one element outside the
#: stress shell.
POINT = (-0.337e-6, -0.413e-6, 0.737e-6)
MOMENT = (1e-15, 2e-15, 3e-15)
#: The mixed case's dipole, on the plane y = 0 with a moment tangential to it.
ON_PLANE = (-0.437e-6, 0.0, 0.737e-6)
ON_PLANE_MOMENT = (1e-15, 0.0, 3e-15)
#: Round-off of two sequences of the same discrete problem (module docstring).
RTOL = 1e-8
#: The torque's arm scale, m: the block's half diagonal.
ARM = 1e-6 * float(np.hypot(0.4, 0.2))
#: An origin off every plane, m.
ORIGIN = np.array([0.31e-6, -0.27e-6, 0.43e-6])


def _fields(model, source):
    result = gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=[source], keep_fields=True),
        options=OPTIONS,
    )
    return result.e_field(BOX_F, source.name)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split_force")
    return {
        "full": source_box_mesh(folder / "full.msh", block=True),
        "half": source_box_mesh(folder / "half.msh", half_x=True, block=True),
        "quarter": source_box_mesh(
            folder / "quarter.msh", half_x=True, half_y=True, block=True
        ),
    }


def _case(meshes, key, planes, source):
    model = source_box_model(meshes[key], planes)
    return _fields(model, source), model


def _force(case, **kwargs):
    field, model = case
    return gfem.optical_force(field, "block", model=model, **kwargs)


@pytest.fixture(scope="module")
def off_plane(meshes):
    source = gfem.ElectricDipole("d", position=POINT, moment=MOMENT)
    return {
        "full": _case(meshes, "full", (), source),
        "half": _case(meshes, "half", (BOTH_X,), source),
        "quarter": _case(meshes, "quarter", (BOTH_X, BOTH_Y), source),
    }


@pytest.fixture(scope="module")
def mixed(meshes):
    source = gfem.ElectricDipole("d", position=ON_PLANE, moment=ON_PLANE_MOMENT)
    return {
        "full": _case(meshes, "full", (), source),
        "split": _case(meshes, "quarter", (BOTH_X, PMC_Y), source),
    }


def _assert_same(got, want, label):
    f, g = np.asarray(want.force), np.asarray(got.force)
    t, u = np.asarray(want.torque), np.asarray(got.torque)
    scale = np.abs(f).max()
    print(  # noqa: T201
        f"{label}: |F|={np.linalg.norm(f):.3e} N, force "
        f"{np.abs(g - f).max() / scale:.2e}, torque "
        f"{np.abs(u - t).max() / (scale * ARM):.2e} (of max|F| L)"
    )
    np.testing.assert_allclose(g, f, rtol=0, atol=RTOL * scale)
    np.testing.assert_allclose(u, t, rtol=0, atol=RTOL * scale * ARM)


@pytest.mark.parametrize("key", ["half", "quarter"])
@pytest.mark.parametrize("shifted", [False, True], ids=["centroid", "origin"])
def test_c9_split_force_and_torque_are_the_full_blocks(off_plane, key, shifted):
    kwargs = {"origin": ORIGIN} if shifted else {}
    want = _force(off_plane["full"], **kwargs)
    got = _force(off_plane[key], **kwargs)
    _assert_same(got, want, f"{key} {'origin' if shifted else 'centroid'}")


def test_c9_the_force_along_the_split_normal_is_live_and_needs_the_images(off_plane):
    half = _force(off_plane["half"])
    f = np.asarray(half.force)
    # non-vacuity: the block feels a force along the split plane's normal
    assert abs(f[0]) > 1e-3 * np.linalg.norm(f)
    # negative control: the per-part (diagonal) sum, the rule for a plane no
    # force component is normal to, drops the x term of the images
    field, model = off_plane["half"]
    sector = _split._sector(model, (1,))
    diagonal = sum(
        np.asarray(
            gfem.optical_force(
                p, "block", model=_split._sector(model, _split.character(p, model))
            ).force
        )
        for p in field.parts
    )
    print(  # noqa: T201
        f"Fx={f[0]:.3e} diagonal-only Fx={diagonal[0]:.3e} |F|={np.linalg.norm(f):.3e}"
    )
    assert abs(diagonal[0] - f[0]) > 1e-3 * np.linalg.norm(f)
    assert sector is not None


@pytest.mark.parametrize("shifted", [False, True], ids=["centroid", "origin"])
def test_c9_mixed_split_x_and_fixed_pmc_y_is_the_full_blocks(mixed, shifted):
    kwargs = {"origin": ORIGIN} if shifted else {}
    want = _force(mixed["full"], **kwargs)
    got = _force(mixed["split"], **kwargs)
    _assert_same(got, want, "mixed")
    # the fixed plane's normal component is exactly zero, not a rounding residue
    assert float(got.force[1]) == 0.0
    assert abs(float(got.force[0])) > 1e-3 * np.linalg.norm(np.asarray(got.force))


def test_c9_the_reader_derivative_is_the_central_difference_of_a_quadratic(off_plane):
    field, model = off_plane["half"]
    rng = np.random.default_rng(7)
    parts = field.parts
    base = tuple(p.coefficients for p in parts)
    scale = float(np.abs(np.asarray(base[0])).mean())
    n = base[0].shape
    d = tuple(
        jnp.asarray(scale * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))
        for _ in parts
    )

    def fx(coefficients):
        split = gfem.SplitField(
            tuple(
                dataclasses.replace(p, coefficients=c)
                for p, c in zip(parts, coefficients, strict=True)
            )
        )
        return gfem.optical_force(split, "block", model=model).force[0]

    # the reader is a custom_vjp: the derivative along d is the pullback of 1
    # contracted with d, Re(g d) for a real output of complex inputs
    _, pullback = jax.vjp(fx, base)
    (grads,) = pullback(jnp.asarray(1.0))
    tangent = sum(jnp.sum(jnp.real(g * k)) for g, k in zip(grads, d, strict=True))
    plus = fx(tuple(b + k for b, k in zip(base, d, strict=True)))
    minus = fx(tuple(b - k for b, k in zip(base, d, strict=True)))
    central = (plus - minus) / 2
    q_e, q_d = abs(float(fx(base))), abs(float(fx(d)))
    print(  # noqa: T201
        f"derivative {float(tangent):.6e} central {float(central):.6e} "
        f"rel {abs(float(tangent) - float(central)) / (q_e + q_d):.2e}"
    )
    # Q is quadratic, so (Q(e+d) - Q(e-d)) / 2 is exactly the derivative along
    # d; the two differ by round-off of the sums only
    np.testing.assert_allclose(
        float(tangent), float(central), rtol=0, atol=RTOL * (q_e + q_d)
    )


def _block_force(meshes, key, planes):
    source = gfem.ElectricDipole("d", position=POINT, moment=MOMENT)
    base = source_box_model(meshes[key], planes)
    design = gfem.MaterialField.uniform("block", gfem.Material(eps_r=BLOCK_EPS))

    def fx(scale):
        # the block's permittivity is a design field scaled by one number
        eps = scale * jnp.asarray(design.eps_r)
        model = base.with_material("block", dataclasses.replace(design, eps_r=eps))
        model = model.replace(mesh=jax.lax.stop_gradient(model.mesh))
        field = _fields(model, source)
        return gfem.optical_force(field, "block", model=model).force[0]

    return fx


def test_c9_the_chain_gradient_of_the_split_force_is_the_full_blocks(meshes):
    one = jnp.asarray(1.0)
    full_value, full_slope = jax.value_and_grad(_block_force(meshes, "full", ()))(one)
    value, slope = jax.value_and_grad(_block_force(meshes, "half", (BOTH_X,)))(one)
    larger = max(abs(float(slope)), abs(float(full_slope)))
    print(  # noqa: T201
        f"dFx/ds split {float(slope):.6e} full {float(full_slope):.6e} rel "
        f"{abs(float(slope) - float(full_slope)) / larger:.2e}; value rel "
        f"{abs(float(value) - float(full_value)) / abs(float(full_value)):.2e}"
    )
    assert larger > 0.0
    # two solves' adjoints on one discrete problem: kappa eps ~ 1e-12 each
    np.testing.assert_allclose(
        float(slope), float(full_slope), rtol=0, atol=RTOL * larger
    )
    np.testing.assert_allclose(float(value), float(full_value), rtol=RTOL)
