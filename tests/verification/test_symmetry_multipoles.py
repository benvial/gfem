r"""Multipoles and induced-current moments of cut models equal the full device's.

A block in a source box, meshed whole, cut at $x = 0$ (PEC plane) or cut at
$x = 0$ and $y = 0$ (PEC and PMC planes), under a plane wave at normal
incidence. The cut meshes are the exact meshed part of the full one
(mirror-symmetric cells), so the cut and the full solve are one discrete
problem evaluated in a different operation order.

Tolerances. The two solves differ by round-off amplified by the conditioning,
$\kappa\epsilon \le 10^6 \times 2.2\times10^{-16} = 2\times10^{-10}$ at these
few-thousand-DOF sizes; the image sums reorder the same quadrature sums
($10^{-15}$). `RTOL = 1e-8` is 50 times that bound, and far below the O(1)
error of a missing image or a factor $2^n$; `1e-8` of the largest reference
value is the absolute floor of the components that vanish by symmetry.
Measured: $1.8\times10^{-15}$ to $3.9\times10^{-15}$. A gradient is one more
solve with the transposed operator: `1e-7`, measured $\le 4\times10^{-14}$.
The radii depend on node-coordinate arithmetic only: `rel=1e-12`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from symmetry_cases import BOX_F, source_box_mesh, source_box_model

import gfem
from gfem import _incident, _multipoles
from gfem._field import unsplit

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
PLANE_WAVE = gfem.PlaneWave("pw", theta=0.0, phi=0.0, polarization="TM")
PEC_X = gfem.SymmetryPlane("x", "PEC")
PMC_Y = gfem.SymmetryPlane("y", "PMC")
CUTS = {
    "half": (dict(half_x=True), (PEC_X,)),
    "quarter": (dict(half_x=True, half_y=True), (PEC_X, PMC_Y)),
}
ON_PLANES = (0.0, 0.0, 0.9e-6)
OFF_PLANES = (-0.3e-6, -0.3e-6, 0.9e-6)
SHIFT = 0.3  # um


def _solve(model):
    return gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=[PLANE_WAVE], keep_fields=True),
        options=OPTIONS,
    )


def _case(path, planes, **mesh):
    model = source_box_model(source_box_mesh(path, block=True, **mesh), planes)
    model = model.replace(background=gfem.Material())
    return model, _solve(model)


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    """Full, half and quarter block box: models and driven results."""
    folder = tmp_path_factory.mktemp("multipoles")
    out = {"full": _case(folder / "full.msh", ())}
    for tag, (mesh, planes) in CUTS.items():
        out[tag] = _case(folder / f"{tag}.msh", planes, **mesh)
    return out


@pytest.fixture(scope="module")
def shifted(tmp_path_factory):
    """Full and half block box whose mirror plane is x = 0.3 um."""
    folder = tmp_path_factory.mktemp("multipoles_shifted")
    plane = gfem.SymmetryPlane("x", "PEC", position=SHIFT * 1e-6)
    return {
        "full": _case(folder / "full.msh", (), shift_x=SHIFT),
        "half": _case(folder / "half.msh", (plane,), half_x=True, shift_x=SHIFT),
    }


def _compare(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert np.abs(want).max() > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * np.abs(want).max())


def _moments(m):
    return {
        "alpha": m.alpha,
        "beta": m.beta,
        "electric_scattering": m.electric_scattering,
        "magnetic_scattering": m.magnetic_scattering,
        "scattering": m.scattering,
        "electric_dipole": m.electric_dipole,
        "magnetic_dipole": m.magnetic_dipole,
        "electric_quadrupole": m.electric_quadrupole,
        "magnetic_quadrupole": m.magnetic_quadrupole,
    }


def _same_multipoles(got, want):
    assert got.lmax == want.lmax
    ref = _moments(want)
    for name, value in _moments(got).items():
        # a part that vanishes by symmetry is held by the floor of the largest
        # coefficient, not of its own (a few of them are exact zeros)
        floor = RTOL * max(np.abs(np.asarray(v)).max() for v in ref.values())
        np.testing.assert_allclose(
            np.asarray(value), np.asarray(ref[name]), rtol=RTOL, atol=floor
        )


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_multipoles_of_a_cut_block_are_the_full_blocks(boxes, cut):
    model, result = boxes[cut]
    full_model, full_result = boxes["full"]
    got = gfem.multipoles(result, "pw", model=model, origin=ON_PLANES, lmax=4)
    want = gfem.multipoles(
        full_result, "pw", model=full_model, origin=ON_PLANES, lmax=4
    )
    assert float(want.scattering[0]) > 0.0
    _same_multipoles(got, want)


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_multipoles_about_an_origin_off_the_planes_are_the_full_blocks(boxes, cut):
    model, result = boxes[cut]
    full_model, full_result = boxes["full"]
    # the default degree comes from the full device's circumradius about the
    # origin: the origin sits in the removed quadrant, nearer the cut nodes
    got = gfem.multipoles(result, "pw", model=model, origin=OFF_PLANES)
    want = gfem.multipoles(full_result, "pw", model=full_model, origin=OFF_PLANES)
    assert got.lmax == want.lmax
    _same_multipoles(got, want)


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_radii_and_default_degree_of_a_cut_model_are_the_full_devices(boxes, cut):
    model, result = boxes[cut]
    full_model, full_result = boxes["full"]
    origin = np.asarray(OFF_PLANES)
    got = _multipoles._scatterer_radius(model, origin)
    want = _multipoles._scatterer_radius(full_model, origin)
    assert got == pytest.approx(want, rel=1e-12)

    def layer_radius(m, r):
        fields = [unsplit(r.e_field(BOX_F, "pw", part="scattered"))]
        layer = _multipoles._build_layer(fields, m, True)
        return _multipoles._layer_radius(m, layer, origin)

    got_layer = layer_radius(model, result)
    want_layer = layer_radius(full_model, full_result)
    assert got_layer == pytest.approx(want_layer, rel=1e-12)
    # the degree is an integer function of the radii: equal radii give equal
    # degrees unless an argument sits on a step, which this guard excludes
    k = _incident.wavenumber(model.background, BOX_F)
    for radius in (got, got_layer):
        x = k * radius
        wiscombe = x + 4 * x ** (1 / 3) + 2
        assert abs(wiscombe - round(wiscombe)) > 1e-6
    assert abs(k * got_layer - round(k * got_layer)) > 1e-6
    assert _multipoles._default_lmax(model, origin, BOX_F) == (
        _multipoles._default_lmax(full_model, origin, BOX_F)
    )


@pytest.mark.parametrize("origin", [(SHIFT * 1e-6, 0.0, 0.9e-6), (0.0, 0.0, 0.9e-6)])
def test_multipoles_about_a_plane_off_the_origin_are_the_full_blocks(shifted, origin):
    model, result = shifted["half"]
    full_model, full_result = shifted["full"]
    got = gfem.multipoles(result, "pw", model=model, origin=origin, lmax=4)
    want = gfem.multipoles(full_result, "pw", model=full_model, origin=origin, lmax=4)
    assert float(want.scattering[0]) > 0.0
    _same_multipoles(got, want)


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("origin", [ON_PLANES, OFF_PLANES])
def test_current_moments_of_a_cut_block_are_the_full_blocks(boxes, cut, origin):
    model, result = boxes[cut]
    full_model, full_result = boxes["full"]
    got = gfem.current_moments(result, "pw", model=model, origin=origin)
    want = gfem.current_moments(full_result, "pw", model=full_model, origin=origin)
    # without the unfolding the cut block's p0 would miss by a factor 2 or 4
    for name in ("long_wavelength_dipole", "toroidal_dipole"):
        _compare(getattr(got, name), getattr(want, name))


def test_volume_coefficients_of_a_cut_block_are_the_full_blocks(boxes):
    model, result = boxes["half"]
    full_model, full_result = boxes["full"]
    got = _multipoles._volume_coefficients(
        result, "pw", model=model, origin=OFF_PLANES, lmax=2
    )
    want = _multipoles._volume_coefficients(
        full_result, "pw", model=full_model, origin=OFF_PLANES, lmax=2
    )
    for g, w in zip(got, want, strict=True):
        _compare(g, w)


# --- gradients -----------------------------------------------------------------------


def _objective(model):
    mu = gfem.multipoles(_solve(model), "pw", model=model, origin=ON_PLANES, lmax=3)
    return jnp.real(mu.electric_scattering[0, 1] / mu.scattering[0]) + (
        jnp.abs(mu.alpha[0, 1]) ** 2
    )


def _material_gradient(model):
    eps = jnp.asarray(model.materials["block"].eps_r)

    def loss(scale):
        mm = model.replace(
            materials={
                **model.materials,
                "block": gfem.MaterialField(eps_r=scale * eps),
            }
        )
        return _objective(mm)

    return jax.value_and_grad(loss)(1.0)


def _node_gradient(model):
    nodes = np.asarray(model.mesh.nodes)
    block = np.unique(np.asarray(model.mesh.tetrahedra)[model.mesh.elements("block")])
    direction = np.zeros_like(nodes)
    direction[block, :2] = nodes[block, :2]

    def loss(s):
        moved = model.mesh.with_nodes(jnp.asarray(nodes) + s * jnp.asarray(direction))
        return _objective(model.replace(mesh=moved))

    return jax.value_and_grad(loss)(0.0)


@pytest.mark.parametrize("kind", ["material", "node"])
@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_gradients_of_the_multipoles_of_a_cut_block_are_the_full_blocks(
    boxes, kind, cut
):
    # one more (transposed) solve than the value: 1e-7 against the 2e-10
    # conditioning bound, far below the O(1) error of a missing image
    read = _material_gradient if kind == "material" else _node_gradient
    value, grad = read(boxes[cut][0])
    want_value, want_grad = read(boxes["full"][0])
    assert abs(float(want_grad)) > 0.0
    assert float(value) == pytest.approx(float(want_value), rel=1e-7)
    assert float(grad) == pytest.approx(float(want_grad), rel=1e-7)


# --- the solved-on guard -------------------------------------------------------------


NEVER = ("quarter_planes", "pmc_x", "no_planes")


@pytest.mark.parametrize("kind", NEVER)
@pytest.mark.parametrize("reader", ["multipoles", "current_moments"])
def test_a_cut_result_read_with_another_models_planes_is_refused(boxes, kind, reader):
    # a PEC-solved half read with a PMC model passes the wall check (derived
    # walls are skipped): only the planes the field was solved on can read it
    model, result = boxes["half"]
    other = {
        "quarter_planes": boxes["quarter"][0],
        "pmc_x": model.replace(symmetry_planes=(gfem.SymmetryPlane("x", "PMC"),)),
        "no_planes": model.replace(symmetry_planes=()),
    }[kind]
    with pytest.raises(ValueError, match="not solved on this model"):
        getattr(gfem, reader)(result, "pw", model=other, origin=ON_PLANES)
