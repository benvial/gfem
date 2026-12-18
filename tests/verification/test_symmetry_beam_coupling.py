r"""Beam coupling of cut models is the full device's coupling into the same beam.

A dipole in a free-space box (or a block in a source box), meshed whole or cut
by declared planes. The coupling of the cut result into a beam that need not
be symmetric is the full device's: the test field is the beam summed over its
images with the walls' signs. The cut meshes are the exact meshed part of the
full one (mirror-symmetric cells), so a cut and a full solve are one discrete
problem evaluated in a different operation order.

Tolerances. The two solves differ by round-off amplified by the conditioning,
$\kappa\epsilon \le 10^6 \times 2.2\times10^{-16} = 2\times10^{-10}$ at these
few-thousand-DOF sizes; the image sum reorders the same quadrature sums. A
quantity that vanishes by symmetry is read against `1e-8` of the largest
value. `RTOL = 1e-8` is 50 times the conditioning bound, and far below the
O(1) error of a missing image or a factor $2^n$ in the normalization.
A gradient is one more (transposed) solve with the same operator, and the
coupling's gradient is the forward one's budget: `1e-8` too. A beam of the
wrong parity cancels in the image sum to round-off of the layer's quadrature
(a sum of $n\approx10^3$ terms of ratio $\sum|t|/|\sum t|\lesssim 20$, so
$n\epsilon\sum|t|/|\sum t|\lesssim 5\times10^{-12}$ of the unsummed beam's
coupling): the coupling is held to `1e-10` of the matched beam's.

Measured discrepancies (relative to the full device's coupling): B5
$7\times10^{-15}$ (tilted Gaussian), $1\times10^{-15}$ (vortex),
$7\times10^{-15}$ (plane wave); B6 $3\times10^{-15}$; B7 $4\times10^{-15}$
(on the plane and off it); B8 wrong over matched $6\times10^{-17}$; B9 value
$4\times10^{-15}$, material gradient $1\times10^{-14}$ (gate `1e-8`: the
forward budget, as the transposed solve adds one more discrete problem of the
same conditioning). The finite-difference steps are derived at their tests:
`EPS_STEP = 1e-2` on a permittivity of 4 (a quarter percent), where the
fourth-order truncation $(\Delta\epsilon/\epsilon)^4\approx4\times10^{-11}$
and round-off $\epsilon_\mathrm{mach}\kappa/\Delta\epsilon \lesssim 2\times10^{-8}$
stay far under the gate `1e-6` of `assert_gradient_matches`.
"""

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
from finite_differences import assert_gradient_matches, unit_directions
from symmetry_cases import (
    BLOCK_EPS,
    BOX_F,
    interior_point,
    radiation_box_mesh,
    radiation_box_model,
    source_box_mesh,
    source_box_model,
)

import gfem
from gfem.shape import boundary_morph

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
UM = 1e-6
Z = 0.7 * UM
PMC_PMC = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PMC"))
PMC_PEC = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PEC"))

#: A z dipole on the axis of both planes: tangential to PMC walls.
DZ = gfem.ElectricDipole("dz", position=(0.0, 0.0, Z), moment=(0.0, 0.0, 1e-15))
#: A y dipole on the axis: kept by a PMC x plane (tangential) and a PEC y plane
#: (normal).
DY = gfem.ElectricDipole("dy", position=(0.0, 0.0, Z), moment=(0.0, 1e-15, 0.0))
#: A dipole off both planes with every moment component, and its signed images
#: across a PMC x plane and a PEC y plane: a PMC plane keeps the tangential
#: moment of the image and flips the normal one, a PEC plane the opposite.
P0 = np.array([0.4e-15, 0.7e-15, 1.1e-15])
R0 = np.array([-0.27e-6, -0.13e-6, 0.71e-6])


def _images(p0, r0):
    out = []
    for flip in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        signs = np.ones(3)
        sign = 1.0
        for axis, (f, wall) in enumerate(zip(flip, ("PMC", "PEC"), strict=True)):
            if f < 0:
                sign *= 1.0 if wall == "PMC" else -1.0
                signs[axis] = -1.0
        pos = r0 * np.array([flip[0], flip[1], 1.0])
        out.append(
            gfem.ElectricDipole(
                f"img{len(out)}", position=tuple(pos), moment=tuple(sign * signs * p0)
            )
        )
    return out


GENERIC = gfem.ElectricDipole("gen", position=tuple(R0), moment=tuple(P0))
IMAGES = _images(P0, R0)


def _tilted(focus=(0.07, 0.05, 1.2)):
    """A tilted, off-axis, elliptically polarized beam: no symmetry of its own."""
    return gfem.GaussianBeam(
        "gauss",
        waist=0.3 * UM,
        focus=tuple(f * UM for f in focus),
        theta=math.pi - 0.2,
        phi=0.3,
        polarization=(1, 0.5j),
    )


#: A vortex is wider than a Gaussian beam at the same waist: 0.6 um keeps the
#: power that crosses the truncation under the coupling's limit.
VORTEX = gfem.LaguerreGaussianBeam(
    "vortex",
    waist=0.6 * UM,
    focus=(0.07 * UM, 0.05 * UM, 1.2 * UM),
    theta=math.pi - 0.2,
    phi=0.3,
    charge=1,
    polarization=(1, 0.5j),
)


def _plane_wave(points, frequency):
    r"""An oblique plane wave travelling down: $E = \hat e\,e^{-i k\cdot r}$.

    Peak V/m under $e^{+i\omega t}$; the polarization is elliptical and
    transverse. Its amplitude is irrelevant: the coupling is normalized to 1 W.
    """
    k0 = 2 * math.pi * frequency / scipy.constants.c
    theta, phi = math.pi - 0.15, 0.3
    k = np.array(
        [
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            math.cos(theta),
        ]
    )
    e_theta = np.array(
        [
            math.cos(theta) * math.cos(phi),
            math.cos(theta) * math.sin(phi),
            -math.sin(theta),
        ]
    )
    e_phi = np.array([-math.sin(phi), math.cos(phi), 0.0])
    polarization = e_theta + 0.5j * e_phi
    return polarization[None, :] * np.exp(-1j * k0 * (points @ k))[:, None]


PLANE_WAVE = gfem.IncidentField("wave", _plane_wave)


def _solve(model, sources):
    return gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=sources, keep_fields=True),
        options=OPTIONS,
    )


def _coupling(result, model, name, beam):
    c = gfem.beam_coupling(result, name, beam, model=model)
    return complex(np.asarray(c)[0])


def _same(got, want):
    # one complex coupling: the floor is a fraction of the largest reference
    assert abs(want) > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * abs(want))


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    """The full free-space box and its quarter (PMC/PMC) and mixed (PMC/PEC) cuts."""
    folder = tmp_path_factory.mktemp("beam_planes")
    full = radiation_box_model(radiation_box_mesh(folder / "full.msh"))
    cut = radiation_box_mesh(folder / "cut.msh", half_x=True, half_y=True)
    quarter = radiation_box_model(cut, PMC_PMC)
    mixed = radiation_box_model(cut, PMC_PEC)
    return {
        "full": (full, _solve(full, [DZ, DY, GENERIC, *IMAGES])),
        "quarter": (quarter, _solve(quarter, [DZ])),
        "mixed": (mixed, _solve(mixed, [GENERIC, DY])),
    }


# --- B5: a quarter of the device reads the full device's coupling ------------------


def _warns(model, result, name, beam):
    with pytest.warns(UserWarning, match="clips it"):
        return _coupling(result, model, name, beam)


def _quiet(model, result, name, beam):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _coupling(result, model, name, beam)


def test_b5_the_coupling_of_a_quarter_into_a_tilted_beam_is_the_full_devices(boxes):
    # the focus is at the layer's far side, so the side clips the beam: both
    # models warn alike, and the 1 W normalization is the sum of the images'
    # powers (without it the quarter would read a quarter of the clipped power)
    beam = _tilted()
    want = _warns(*boxes["full"], "dz", beam)
    got = _warns(*boxes["quarter"], "dz", beam)
    _same(got, want)


@pytest.mark.parametrize("beam", [VORTEX, PLANE_WAVE], ids=["vortex", "plane_wave"])
def test_b5_the_coupling_of_a_quarter_into_other_beams_is_the_full_devices(boxes, beam):
    want = _quiet(*boxes["full"], "dz", beam)
    got = _quiet(*boxes["quarter"], "dz", beam)
    _same(got, want)


# --- B6: mixed walls (x PMC, y PEC) ------------------------------------------------


def test_b6_a_dipole_off_the_planes_couples_as_the_sum_of_its_signed_images(boxes):
    # coupling is linear in the column: the full device holds the dipole and its
    # three signed images, each solved alone, and their couplings add
    beam = _tilted()
    full_model, full = boxes["full"]
    want = sum(_quiet(full_model, full, image.name, beam) for image in IMAGES)
    got = _quiet(*boxes["mixed"], "gen", beam)
    _same(got, want)


# --- B7: a plane off the origin ----------------------------------------------------

#: The plane's position, um: a multiple of the cell size, so the box stays on its grid.
OFFSET = 0.4


def test_b7_a_plane_off_the_origin_couples_as_the_full_device(tmp_path):
    # the beam is referred to the origin, so the image across x = OFFSET carries
    # the phase of the 2 * OFFSET shift: a plane at 0 cannot tell
    x0 = OFFSET * UM
    plane = (gfem.SymmetryPlane("x", "PMC", position=x0),)
    on = gfem.ElectricDipole("on", position=(x0, 0.0, Z), moment=(0.0, 0.0, 1e-15))
    p = np.array([0.4e-15, 0.7e-15, 1.1e-15])
    r = np.array([x0 - 0.27e-6, -0.13e-6, 0.71e-6])
    gen = gfem.ElectricDipole("gen", position=tuple(r), moment=tuple(p))
    # a PMC plane keeps the tangential (y, z) moment of the image and flips x
    image = gfem.ElectricDipole(
        "image", position=(2 * x0 - r[0], r[1], r[2]), moment=(-p[0], p[1], p[2])
    )
    full = radiation_box_model(radiation_box_mesh(tmp_path / "f.msh", shift_x=OFFSET))
    cut = radiation_box_model(
        radiation_box_mesh(tmp_path / "c.msh", half_x=True, shift_x=OFFSET), plane
    )
    full_result = _solve(full, [on, gen, image])
    cut_result = _solve(cut, [on, gen])
    beam = _tilted((0.07 + OFFSET, 0.05, 1.2))
    for name, partners in (("on", ("on",)), ("gen", ("gen", "image"))):
        want = sum(_quiet(full, full_result, other, beam) for other in partners)
        _same(_quiet(cut, cut_result, name, beam), want)


# --- B8: the sector projection -----------------------------------------------------


def _centred(phi, name):
    return gfem.GaussianBeam(
        name,
        waist=0.3 * UM,
        focus=(0.0, 0.0, 1.0 * UM),
        theta=math.pi,
        phi=phi,
        polarization="TE",
    )


def test_b8_a_centred_beam_of_the_wrong_parity_couples_to_nothing(boxes):
    # TE at theta = pi is along phi-hat: y for phi = 0, x for phi = pi/2. The
    # y dipole on the axis of a PMC x and a PEC y plane keeps its y moment, and
    # a y beam is even under both signed mirrors (tangential to the PMC x
    # plane, normal to the PEC y plane): the images add. An x beam is normal to
    # the x plane (flips, sign +1) and tangential to the y plane (kept, sign
    # -1): its images cancel.
    model, result = boxes["mixed"]
    matched = abs(_quiet(model, result, "dy", _centred(0.0, "even")))
    wrong = abs(_quiet(model, result, "dy", _centred(math.pi / 2, "odd")))
    assert matched > 0.0
    # the cancellation is to round-off of the layer's quadrature, measured
    # 2.7e-14 of the unsummed beam times the solve's conditioning; the full
    # model's own value is O(kappa eps) and is not the reference
    assert wrong <= 1e-10 * matched


# --- B9: gradients -----------------------------------------------------------------

EPS_STEP = 1e-2
NODE_STEP = 1e-9


@pytest.fixture(scope="module")
def blocks(tmp_path_factory):
    folder = tmp_path_factory.mktemp("beam_planes_block")
    air = gfem.Material()
    full = source_box_model(source_box_mesh(folder / "f.msh", block=True, lid=True))
    cut = source_box_model(
        source_box_mesh(
            folder / "c.msh", half_x=True, half_y=True, block=True, lid=True
        ),
        PMC_PMC,
    )
    return full.replace(background=air), cut.replace(background=air)


def _power(model):
    result = _solve(model, [DZ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = gfem.beam_coupling(result, "dz", _tilted(), model=model)
    return jnp.abs(c[0]) ** 2


def _design(model, scale):
    n = len(model.mesh.elements("block"))
    return model.with_material("block", gfem.MaterialField(eps_r=scale * np.ones(n)))


@pytest.mark.slow
def test_b9_the_material_gradient_of_a_quarter_is_the_full_devices(blocks):
    import jax

    def read(model):
        return jax.value_and_grad(lambda e: _power(_design(model, e)))(BLOCK_EPS)

    full_value, full_grad = read(blocks[0])
    value, grad = read(blocks[1])
    assert abs(float(full_grad)) > 0.0
    assert float(value) == pytest.approx(float(full_value), rel=1e-8)
    assert float(grad) == pytest.approx(float(full_grad), rel=1e-8)


def test_b9_the_material_gradient_of_a_quarter_matches_finite_differences(blocks):
    model = blocks[1]
    n = len(model.mesh.elements("block"))

    def power(p):
        return _power(model.with_material("block", gfem.MaterialField(eps_r=p)))

    p = jnp.full(n, BLOCK_EPS)
    directions = unit_directions(np.random.default_rng(0), p.shape, 2)
    assert_gradient_matches(power, p, directions, step=EPS_STEP)


def test_b9_the_node_gradient_of_a_half_matches_finite_differences(tmp_path):
    # A dipole on a plane lies on the faces of the structured cells, where the
    # node gradient of its point load is not that of the difference quotient
    # (a face is shared by two cells): a dipole in the interior of one cell
    # keeps the load smooth. So the cut is the half with the PMC x plane and
    # the dipole is off the plane (its image is the beam coupling's concern).
    # Step: the lid moves by NODE_STEP = 5e-3 of the 0.2 um cell, so the fourth
    # order difference truncates at (5e-3)^4 = 6e-10 of the response's scale and
    # rounds at 1e-16 / 5e-3 per unit of conditioning; the gate is the module's
    # default of 1e-6 and the measured discrepancy is 1e-9.
    source = gfem.ElectricDipole(
        "dz", position=(-0.27e-6, -0.13e-6, 0.71e-6), moment=(0.0, 0.0, 1e-15)
    )
    mesh = source_box_mesh(tmp_path / "h.msh", half_x=True, block=True, lid=True)
    assert interior_point(mesh, source.position) >= 0
    plane = (gfem.SymmetryPlane("x", "PMC"),)
    model = source_box_model(mesh, plane).replace(background=gfem.Material())
    morph = boundary_morph(model, "lid", grows="block")
    assert morph.n_params > 0

    def power(t):
        moved = model.replace(mesh=morph(t))
        result = _solve(moved, [source])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = gfem.beam_coupling(result, "dz", _tilted(), model=moved)
        return jnp.abs(c[0]) ** 2

    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(1), t.shape, 2)
    assert_gradient_matches(power, t, directions, step=NODE_STEP)


# --- the solved-on guard -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["pec_x", "no_planes"])
def test_a_quarter_result_read_with_another_models_planes_is_refused(boxes, kind):
    model, result = boxes["quarter"]
    other = {
        "pec_x": model.replace(
            symmetry_planes=(gfem.SymmetryPlane("x", "PEC"), PMC_PMC[1])
        ),
        "no_planes": model.replace(symmetry_planes=()),
    }[kind]
    with pytest.raises(ValueError, match="not solved on this model"):
        gfem.beam_coupling(result, "dz", _tilted(), model=other)
