"""Far field of cut models over a layered background equals the full device's.

Over a stack the planes enter the far field as images of the directions: the
stack's own test field at the reflected direction and polarization, weighted
by the plane walls' signs and the phase of the planes' offsets. A source on
the meshed side of the declared planes of a film-on-glass stack (a lossy film,
with and without a PEC floor as the stack's ground plane) radiates the same
far field as the full mirrored device holding it and its images, and a lossy
membrane does so over a z plane at z = 0.2 um. The cut meshes are the exact
meshed part of the full one (`structured(mirror=...)`; for z the lower half,
which is the Kuhn-split half), so the two solves are the same discrete
problem. One full solve holds every image dipole as a column.

Tolerances. A cut and a full solve differ by round-off amplified by the
conditioning, kappa * eps = 1e6 * 2.2e-16 = 2e-10 at most for these
few-thousand-DOF meshes; the image sum reorders the same quadrature sums
(1e-15). 1e-8 relative (and 1e-8 of the largest value as the absolute floor,
for components that vanish by symmetry) is 50 times that bound and far below
the O(1) error a missing image, a halved power or a wrong polarization sign
makes. The gradients are the same linear map (the vjp) applied to fields that
agree to kappa * eps: the same gate on their relative difference.

Measured: amplitudes 1.0e-15 to 3.5e-15 of the largest value (every case, the
split and on-plane ones included); gradients 3.8e-15 (film top) and 1.7e-14
(ground height).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import structured_meshes as sm
from finite_differences import _alone

import gfem

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
F = scipy.constants.c / 1e-6
UM = 1e-6

#: The box: half width of the air, PML thickness, mesh step and the film's
#: planes (um): interfaces on grid planes of the step.
H, AIR_HALF, PML, ZB = 0.2, 0.6, 0.4, 0.8
ZI, ZF = 0.6, 0.8
TOP = ZB + 2 * PML
GLASS = gfem.Material(eps_r=2.25)
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.1)
AIR = gfem.Material()

#: Directions in every octant (both half-spaces), and above the ground only.
THETA = np.array([0.4, 1.2, 2.0, 2.7, 1.0, 2.3])
PHI = np.array([0.3, 2.0, 3.6, 5.2, 4.4, 1.1])
THETA_UP = np.array([0.3, 0.9, 1.4, 0.6, 1.1])
PHI_UP = np.array([0.3, 2.0, 3.6, 5.2, 4.4])

#: A dipole off the planes in the meshed quadrant (above the film).
P0 = np.array([0.4e-15, 0.7e-15, 1.1e-15])
R0 = np.array([-0.27e-6, -0.13e-6, 0.91e-6])
GEN = gfem.ElectricDipole("gen", position=tuple(R0), moment=tuple(P0))
#: A z dipole on x = 0, tangential to a PMC x plane, loaded by half of itself.
ON = gfem.ElectricDipole(
    "on", position=(0.0, -0.13e-6, 0.91e-6), moment=(0.0, 0.0, 1e-15)
)

#: The wall pairs of the fixed-plane cases: (x, y), None for no plane there.
X_PMC, Y_PEC, QUARTER = ("PMC", None), (None, "PEC"), ("PEC", "PMC")


def _images(p0, r0, walls, tag, *, z_mirror=0.0):
    """The full device's dipoles that a dipole at ``r0`` stands for under ``walls``.

    ``walls`` maps an axis to its wall. A PMC plane keeps the tangential
    moment of the image and flips the normal one, a PEC plane the opposite.
    """
    out = []
    axes = list(walls)
    for bits in range(2 ** len(axes)):
        sign, flip = 1.0, np.ones(3)
        pos = np.array(r0, float)
        for i, axis in enumerate(axes):
            if bits >> i & 1:
                k = "xyz".index(axis)
                sign *= 1.0 if walls[axis] == "PMC" else -1.0
                flip[k] = -1.0
                pos[k] = 2 * (z_mirror if axis == "z" else 0.0) - pos[k]
        out.append(
            gfem.ElectricDipole(
                f"{tag}{bits}", position=tuple(pos), moment=tuple(sign * flip * p0)
            )
        )
    return out


def _solve(model, sources):
    return gfem.solve(
        model, gfem.Driven([F], sources=sources, keep_fields=True), options=OPTIONS
    )


def _stack(ground, film_top=ZF * UM, floor=0.0):
    interfaces = [ZI * UM, film_top]
    if ground:
        return gfem.Background([GLASS, LOSSY, AIR], interfaces=interfaces, ground=floor)
    return gfem.Background([GLASS, LOSSY, AIR], interfaces=interfaces)


def _stack_mesh(path, ground, half_x=False, half_y=False):
    """The film-on-glass box (a PEC floor at z = 0 under the ground one)."""
    half = AIR_HALF + PML
    n = round(2 * half / H)
    x = np.linspace(-half, 0.0 if half_x else half, n // 2 + 1 if half_x else n + 1)
    y = np.linspace(-half, 0.0 if half_y else half, n // 2 + 1 if half_y else n + 1)
    z = np.linspace(0.0, TOP, round(TOP / H) + 1)
    air_top = PML + ZB

    def volume(c):
        inside = abs(c[0]) < AIR_HALF and abs(c[1]) < AIR_HALF and c[2] < air_top
        inside = inside and (ground or c[2] > PML)
        layer = "glass" if c[2] < ZI else ("film" if c[2] < ZF else "air")
        return layer if inside else f"pml_{layer}"

    def surface(c):
        if ground and abs(c[2]) < 1e-9:
            return "ground"
        on = (
            abs(abs(c[0]) - half) < 1e-9,
            abs(abs(c[1]) - half) < 1e-9,
            abs(c[2] - TOP) < 1e-9,
            (not ground) and abs(c[2]) < 1e-9,
        )
        return "outer" if any(on) else ""

    mesh = sm.structured(
        (x, y, z), volume, surface, mirror=(not half_x, not half_y, False)
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _stack_model(mesh, ground, planes=(), **stack):
    materials = {
        "glass": GLASS,
        "film": LOSSY,
        "air": AIR,
        "pml_glass": GLASS,
        "pml_film": LOSSY,
        "pml_air": AIR,
    }
    materials = {k: v for k, v in materials.items() if k in mesh.volumes}
    walls = [gfem.PEC(n) for n in ("outer", "ground") if n in mesh.surfaces]
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=walls,
        pml=gfem.PML(tuple(k for k in materials if k.startswith("pml_"))),
        background=_stack(ground, **stack),
        symmetry_planes=planes,
    )


def _planes(walls):
    return tuple(
        gfem.SymmetryPlane(axis, wall)
        for axis, wall in zip("xy", walls, strict=True)
        if wall is not None
    )


def _amplitude(far):
    return np.stack([np.asarray(far.e_theta)[0], np.asarray(far.e_phi)[0]])


def _read(result, model, name, theta, phi):
    return gfem.far_field(result, name, theta=theta, phi=phi, model=model)


def _compare(got, want, record_property, label="amplitude"):
    assert np.abs(want).max() > 0.0
    # the measured discrepancy, relative to the largest value
    error = np.abs(got - want).max() / np.abs(want).max()
    record_property(f"{label} relative error", str(error))
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * np.abs(want).max())


def _walls(pair):
    return {a: w for a, w in zip("xy", pair, strict=True) if w is not None}


@pytest.fixture(scope="module", params=[False, True], ids=["film", "grounded"])
def stack(request, tmp_path_factory):
    """The full stack box with every image as a column, and the cut boxes."""
    ground = request.param
    folder = tmp_path_factory.mktemp("stack_radiation")
    cases = {"x": X_PMC, "quarter": QUARTER}
    if not ground:
        cases["y"] = Y_PEC
    images = {}
    sources = [GEN, ON]
    for key, pair in cases.items():
        images[key] = _images(P0, R0, _walls(pair), key)
        sources += images[key]
    full_mesh = _stack_mesh(folder / "full.msh", ground)
    full = _stack_model(full_mesh, ground)
    out = {
        "ground": ground,
        "keys": tuple(cases),
        "full": (full, _solve(full, sources)),
        "moving": (
            (lambda t: _stack(True, floor=t), _ground_hat)
            if ground
            else (lambda t: _stack(False, film_top=ZF * UM + t), _film_hat)
        ),
        "images": images,
        "theta": THETA_UP if ground else THETA,
        "phi": PHI_UP if ground else PHI,
    }
    for key, pair in cases.items():
        mesh = _stack_mesh(
            folder / f"{key}.msh",
            ground,
            half_x=pair[0] is not None,
            half_y=pair[1] is not None,
        )
        model = _stack_model(mesh, ground, _planes(pair))
        extra = [ON] if key == "x" else []
        out[key] = (model, _solve(model, [GEN, *extra]))
    split_mesh = _stack_mesh(folder / "split.msh", ground, half_x=True)
    split = _stack_model(split_mesh, ground, (gfem.SymmetryPlane("x", "both"),))
    out["split"] = (split, _solve(split, [GEN]))
    return out


def test_far_field_of_a_dipole_off_the_planes_sums_its_signed_images(
    stack, record_property
):
    # the full box solves each image alone: its far field is linear in the
    # columns, so the cut box's equals the sum over the images
    full_model, full = stack["full"]
    theta, phi = stack["theta"], stack["phi"]
    for key in stack["keys"]:
        model, result = stack[key]
        want = sum(
            _amplitude(_read(full, full_model, d.name, theta, phi))
            for d in stack["images"][key]
        )
        got = _amplitude(_read(result, model, "gen", theta, phi))
        _compare(got, want, record_property)


def test_a_dipole_on_the_plane_has_the_full_boxs_power_and_directivity(
    stack, record_property
):
    full_model, full = stack["full"]
    model, result = stack["x"]
    theta, phi = stack["theta"], stack["phi"]
    want = _read(full, full_model, "on", theta, phi)
    got = _read(result, model, "on", theta, phi)
    _compare(_amplitude(got), _amplitude(want), record_property)
    np.testing.assert_allclose(
        np.asarray(got.radiated_power), np.asarray(want.radiated_power), rtol=RTOL
    )
    np.testing.assert_allclose(
        np.asarray(got.directivity), np.asarray(want.directivity), rtol=RTOL
    )


def test_a_split_plane_reads_the_full_boxs_amplitude_power_and_directivity(
    stack, record_property
):
    full_model, full = stack["full"]
    model, result = stack["split"]
    theta, phi = stack["theta"], stack["phi"]
    want = _read(full, full_model, "gen", theta, phi)
    got = _read(result, model, "gen", theta, phi)
    _compare(_amplitude(got), _amplitude(want), record_property)
    np.testing.assert_allclose(
        np.asarray(got.radiated_power), np.asarray(want.radiated_power), rtol=RTOL
    )
    np.testing.assert_allclose(
        np.asarray(got.directivity), np.asarray(want.directivity), rtol=RTOL
    )


# --- e: z planes over a mirror-symmetric membrane --------------------------------

#: The membrane's mirror plane, um: the film is |z - Z0| < 0.2.
Z0 = 0.2
FILM = gfem.Material(eps_r=4.0, tan_delta=0.1)
MEMBRANE = gfem.Background([AIR, FILM, AIR], interfaces=[0.0, 0.4 * UM])
#: A dipole in the lower half (air below the film).
R_Z = np.array([-0.27e-6, -0.13e-6, -0.11e-6])


def _membrane_mesh(path, half):
    """The membrane box, whole or its lower half (the Kuhn-split one)."""
    h = AIR_HALF + PML
    n = round(2 * h / H)
    x = np.linspace(-h, h, n + 1)
    z = Z0 + np.linspace(-h, 0.0 if half else h, n // 2 + 1 if half else n + 1)
    centre = np.array([0.0, 0.0, Z0])

    def volume(c):
        inside = (np.abs(c - centre) < AIR_HALF).all()
        layer = "film" if abs(c[2] - Z0) < 0.2 else "air"
        return layer if inside else f"pml_{layer}"

    def surface(c):
        on = [abs(abs(c[i] - centre[i]) - h) < 1e-9 for i in range(3)]
        return "outer" if any(on) else ""

    mesh = sm.structured(
        (x, x.copy(), z), volume, surface, mirror=(True, True, not half)
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _membrane_model(mesh, planes=()):
    materials = {"film": FILM, "air": AIR, "pml_film": FILM, "pml_air": AIR}
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("outer")],
        pml=gfem.PML(("pml_film", "pml_air")),
        background=MEMBRANE,
        symmetry_planes=planes,
    )


@pytest.fixture(scope="module")
def membrane(tmp_path_factory):
    folder = tmp_path_factory.mktemp("membrane_radiation")
    images = {
        wall: _images(P0, R_Z, {"z": wall}, wall.lower(), z_mirror=Z0 * UM)
        for wall in ("PMC", "PEC")
    }
    full = _membrane_model(_membrane_mesh(folder / "full.msh", half=False))
    sources = [d for wall in images.values() for d in wall]
    half = _membrane_mesh(folder / "half.msh", half=True)
    out = {"full": (full, _solve(full, sources)), "images": images}
    for wall in ("PMC", "PEC"):
        plane = gfem.SymmetryPlane("z", wall, position=Z0 * UM)
        model = _membrane_model(half, (plane,))
        out[wall] = (
            model,
            _solve(
                model,
                [gfem.ElectricDipole("gen", position=tuple(R_Z), moment=tuple(P0))],
            ),
        )
    return out


@pytest.mark.parametrize("wall", ["PMC", "PEC"])
def test_a_z_plane_over_a_membrane_reads_the_signed_images(
    membrane, wall, record_property
):
    full_model, full = membrane["full"]
    model, result = membrane[wall]
    want = sum(
        _amplitude(_read(full, full_model, d.name, THETA, PHI))
        for d in membrane["images"][wall]
    )
    got = _amplitude(_read(result, model, "gen", THETA, PHI))
    _compare(got, want, record_property)


# --- gradients by the plane heights ----------------------------------------------


def _at(result, model, x):
    """``result`` and ``model`` with node coordinates ``x``, coefficients kept."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(result)
    moved = [
        x if jax.tree_util.keystr(p).endswith("mesh.nodes") else v for p, v in leaves
    ]
    mesh = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(model.mesh), [x])
    return jax.tree_util.tree_unflatten(treedef, moved), model.replace(mesh=mesh)


def _film_hat(z):
    """1 on the film's top plane, 0 at its bottom and at the box's top."""
    up = np.clip((z - ZI) / (ZF - ZI), 0, 1)
    return np.minimum(up, np.clip((TOP - z) / (TOP - ZF), 0, 1))


def _ground_hat(z):
    """1 on the ground plane, 0 at the glass's top."""
    return np.clip(1.0 - z / ZI, 0, 1)


def _gradient(case, names, directions, stack_at, hat):
    r"""``jax.grad`` of a random-weighted :math:`\sum|F|^2` by the plane's height."""
    theta, phi = directions
    model, result = case
    x0 = jnp.asarray(model.mesh.nodes)
    velocity = np.zeros(x0.shape)
    velocity[:, 2] = hat(np.asarray(x0)[:, 2] / UM)
    velocity = jnp.asarray(velocity)

    def amplitudes(t):
        moved, moved_model = _at(result, model, x0 + t * velocity)
        moved_model = moved_model.replace(background=stack_at(t))
        out = 0
        for name in names:
            far = gfem.far_field(moved, name, theta=theta, phi=phi, model=moved_model)
            out = out + jnp.stack([far.e_theta[0], far.e_phi[0]])
        return out

    a0 = np.asarray(amplitudes(jnp.asarray(0.0)))
    weights = np.random.default_rng(3).standard_normal(a0.shape) / np.abs(a0).max()

    def objective(t):
        return jnp.sum(weights * jnp.abs(amplitudes(t)) ** 2)

    return float(_alone(jax.grad(objective), jnp.asarray(0.0)))


def test_the_gradient_by_a_plane_height_of_a_cut_box_is_the_full_boxs(
    stack, record_property
):
    # the film's top over the film stack, the ground over the grounded one,
    # through the stack rebuilt from the height and the nodes moved with it
    stack_at, hat = stack["moving"]
    theta, phi = stack["theta"], stack["phi"]
    names = [d.name for d in stack["images"]["x"]]
    full = _gradient(stack["full"], names, (theta, phi), stack_at, hat)
    cut = _gradient(stack["x"], ["gen"], (theta, phi), stack_at, hat)
    assert full != 0.0
    record_property("gradient relative error", str(abs(cut - full) / abs(full)))
    assert abs(cut - full) <= RTOL * abs(full), (cut, full)
