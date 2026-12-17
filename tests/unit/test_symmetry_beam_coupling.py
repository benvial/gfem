r"""Beam coupling on symmetry planes: the image-beam kernel, without a solve.

A small structured layer meeting declared planes (the half or quarter) and
its exact mirror (the full layer), both with the same symmetric field
$E$, the image sum of a second beam. The half's reaction with the image
beams $w_g = \sigma_g R_g\,w(R_g x + t_g)$ and the sum of their own powers
are the full layer's reaction and power: the same quadrature terms in
another order. No solve runs.

Tolerance of the identities (B1, B2): both sides are $n\approx10^2$-$10^3$
quadrature terms summed in different orders, so the recursive-summation
bound is $n\varepsilon\sum|t_i|/|\sum t_i|\lesssim5\times10^{-11}$ with
$\sum|t_i|/|\sum t_i|\lesssim20$; the gate is `1e-10`. The measured
discrepancy is a few $10^{-16}$.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from symmetry_cases import BOX_F, radiation_box_mesh, radiation_box_model

import gfem
from gfem._engine import beam_coupling as bc
from gfem._engine import far_field as ff

UM = 1e-6
FREQUENCY = const.c / (1.55 * UM)
OMEGA = 2 * math.pi * FREQUENCY
SILICA = gfem.Material(eps_r=1.44**2)
CELL = 0.25 * UM
#: The ``kuhn`` split of a cube along its main diagonal, by corner index.
KUHN = [
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
]
ORDER = 2
BARY, WEIGHTS = ff.rule(ORDER)
RTOL = 1e-10

#: The incoming beam (off the axis, tilted across the planes, complex Jones
#: vector) and the beam whose image sum is the field read.
BEAM = gfem.GaussianBeam(
    "fiber",
    waist=2 * UM,
    focus=(0.4 * UM, 0.9 * UM, 1 * UM),
    theta=math.pi - math.radians(12),
    phi=math.radians(70),
    polarization=(0.6, 0.8j),
)
SOURCE = gfem.GaussianBeam(
    "source",
    waist=2.5 * UM,
    focus=(-0.3 * UM, 0.5 * UM, 0.5 * UM),
    theta=math.radians(8),
    phi=math.radians(30),
    polarization="TE",
)

#: Planes as ``(axis, position (um), wall)``.
CASES = {
    "pec": [("y", 0.0, "PEC")],
    "pmc": [("y", 0.0, "PMC")],
    "x-pmc-y-pec": [("x", 0.0, "PMC"), ("y", 0.0, "PEC")],
    "off-origin": [("y", 0.4, "PEC")],
}


def _grounds(planes):
    out = []
    for axis, position, wall in planes:
        normal = np.zeros(3)
        normal["xyz".index(axis)] = 1.0
        out.append(
            ff.Ground(
                point=normal * position * UM,
                normal=normal,
                sign=-1 if wall == "PEC" else 1,
                kind=wall,
            )
        )
    return tuple(out)


def _layer(planes, cells, *, mirrored):
    """The structured layer of ``planes`` and its tetrahedra, as a `CouplingLayer`.

    One cell thick in ``z``; the nodes of its lower face are inside the
    side (``chi = 1``). The meshed part lies on the positive side of every
    plane (centred on the beam's side along an axis without a plane);
    ``mirrored`` returns the full layer, the images of the part under the
    planes' group, as a mesh of its own.
    """
    spans = []
    for axis in "xy":
        at = [p for p in planes if p[0] == axis]
        start = at[0][1] * UM if at else -cells[axis] * CELL / 2
        spans.append(start + CELL * np.arange(cells[axis] + 1))
    zs = np.array([0.0, CELL])
    grid = np.stack(np.meshgrid(*spans, zs, indexing="ij"), axis=-1)
    index = np.arange(grid.size // 3).reshape(grid.shape[:3])
    nodes = grid.reshape(-1, 3)
    tets = []
    for i in range(cells["x"]):
        for j in range(cells["y"]):
            corner = [
                index[i + (q >> 2 & 1), j + (q >> 1 & 1), q & 1] for q in range(8)
            ]
            tets += [[corner[c] for c in tet] for tet in KUHN]
    tets = np.array(tets)
    chi = (nodes[:, 2] < CELL / 2).astype(float)
    images = [(np.eye(3), np.zeros(3), 1), *ff.reflections(_grounds(planes))]
    if mirrored:
        nodes = np.concatenate([nodes @ r.T + t for r, t, _ in images])
        tets = np.concatenate(
            [tets + g * len(grid.reshape(-1, 3)) for g in range(len(images))]
        )
        chi = np.tile(chi, len(images))
        images = [images[0]]
    layer = bc.CouplingLayer(
        chi=chi,
        tetrahedra=np.arange(len(tets)),
        eps_r=1.44**2,
        mu_r=1.0,
        material=SILICA,
        images=tuple(images),
    )
    return layer, nodes, tets


def _reference(images_layer, corners):
    """The reference values of the image sum of ``SOURCE`` on ``corners``.

    ``images_layer`` carries the half's images: on the full layer too, so
    that the field is the same symmetric one.
    """
    jac = ff.jacobians(corners)
    points = corners[:, 3][:, None] + jnp.einsum("tij,pj->tpi", jac, BARY[:, :3])
    e, curl = bc.gaussian_test(SOURCE, images_layer, FREQUENCY)(points, jac)
    return ff.reference_values(
        corners, e.sum(axis=0).reshape(-1, 3), curl.sum(axis=0).reshape(-1, 3)
    )


def _reaction(layer, tets, corners, refs):
    """``(R, flux)`` of ``BEAM`` on the layer for fixed reference values."""
    return bc.reaction(
        corners,
        *refs,
        chi=layer.chi[tets],
        bary=BARY,
        weights=WEIGHTS,
        test=bc.gaussian_test(BEAM, layer, FREQUENCY),
    )


def _power(flux):
    return jnp.imag(flux) / (2 * OMEGA * const.mu_0)


def _flux_of_sum(layer, tets, corners, beam):
    """The power form of the image-summed beam ``W``, with its cross terms."""
    inner = bc.gaussian_test(beam, layer, FREQUENCY)

    def summed(points, jac):
        w, curl = inner(points, jac)
        return w.sum(axis=0, keepdims=True), curl.sum(axis=0, keepdims=True)

    zero = jnp.zeros((len(tets), len(BARY), 3), complex)
    _, flux = bc.reaction(
        corners,
        zero,
        zero,
        chi=layer.chi[tets],
        bary=BARY,
        weights=WEIGHTS,
        test=summed,
    )
    return float(_power(flux))


def _cells(planes):
    return {"x": 8, "y": 8} if len(planes) < 2 else {"x": 6, "y": 6}


@pytest.mark.parametrize("planes", CASES.values(), ids=list(CASES))
def test_b1_the_image_beams_react_and_carry_power_as_the_full_layer(planes):
    half, h_nodes, h_tets = _layer(planes, _cells(planes), mirrored=False)
    full, f_nodes, f_tets = _layer(planes, _cells(planes), mirrored=True)
    assert len(half.images) == 2 ** len(planes)
    h_corners, f_corners = jnp.asarray(h_nodes[h_tets]), jnp.asarray(f_nodes[f_tets])
    r_half, flux_half = _reaction(half, h_tets, h_corners, _reference(half, h_corners))
    r_full, flux_full = _reaction(full, f_tets, f_corners, _reference(half, f_corners))
    # the same quadrature terms in another order: see the module docstring
    assert complex(r_half) == pytest.approx(complex(r_full), rel=RTOL)
    assert float(_power(flux_half)) == pytest.approx(float(_power(flux_full)), rel=RTOL)
    # the discrimination guard: the power form of the image-summed beam keeps
    # the cross terms (the power of the beam's sector projection), off the
    # beam's watt by 1e-2 (measured), far above the gate
    cross = _flux_of_sum(half, h_tets, h_corners, BEAM)
    assert abs(cross - float(_power(flux_full))) > 1e-3 * float(_power(flux_full))


@pytest.mark.parametrize("part", [jnp.real, jnp.imag], ids=["re", "im"])
def test_b2_the_node_gradient_of_the_half_is_the_folded_full_gradient(part):
    # 3 x 3 cells, 54 tetrahedra: the eager gradient of the closed form on
    # thousands of tetrahedra takes minutes
    planes = CASES["pec"]
    cells = {"x": 3, "y": 3}
    half, h_nodes, h_tets = _layer(planes, cells, mirrored=False)
    full, f_nodes, f_tets = _layer(planes, cells, mirrored=True)
    h_corners, f_corners = jnp.asarray(h_nodes[h_tets]), jnp.asarray(f_nodes[f_tets])
    # the field is held fixed: only the beam's and the geometry's dependence
    h_refs, f_refs = _reference(half, h_corners), _reference(half, f_corners)

    def coupling(layer, tets, refs):
        def function(corners):
            r, flux = _reaction(layer, tets, corners, refs)
            return part(bc.coupling(r, flux, OMEGA, 1.0)[0])

        return function

    g_half = np.asarray(jax.grad(coupling(half, h_tets, h_refs))(h_corners))
    g_full = np.asarray(jax.grad(coupling(full, f_tets, f_refs))(f_corners))
    n = len(h_tets)
    mirror = np.diag([1.0, -1.0, 1.0])
    # each corner's own gradient plus the mirror's carried back by R
    folded = g_full[:n] + g_full[n:] @ mirror.T
    # the same terms in another order, as in B1 (measured 5e-16)
    assert np.linalg.norm(g_half - folded) <= RTOL * np.linalg.norm(folded)


def test_b3_a_beam_of_the_wrong_parity_cancels_across_a_pec_plane():
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.6 * UM, 0.6 * UM, (2000, 3))
    points[:, 2] = rng.uniform(1.0 * UM, 1.4 * UM, 2000)
    beam = gfem.GaussianBeam(
        "centred",
        waist=0.3 * UM,
        focus=(0, 0, 1.2 * UM),
        theta=math.pi,
        phi=math.pi / 2,
        polarization="TE",
    )
    layer = bc.CouplingLayer(
        chi=np.zeros(1),
        tetrahedra=np.zeros(0, int),
        eps_r=1.0,
        mu_r=1.0,
        material=gfem.Material(),
        images=(
            (np.eye(3), np.zeros(3), 1),
            (np.diag([1.0, -1.0, 1.0]), np.zeros(3), -1),  # a PEC y plane
        ),
    )
    w, _ = bc.gaussian_test(beam, layer, const.c / UM)(jnp.asarray(points)[None], None)
    # the beam centred on the axis, TE at phi = pi/2: its field is along x,
    # tangential to the y plane, so its mirror image equals itself and the
    # PEC image (sign -1) cancels it, as a conductor admits no tangential E
    # (a PMC plane would double it). Residue: cos(pi/2) = 6e-17 times
    # k|x| <~ 10, and about 10 operations at epsilon: 2e-14 (measured 2.7e-14),
    # gate 1e-12, a 40-fold margin; phi = 0 would cancel bit-exactly and is
    # avoided on purpose.
    total = np.abs(np.asarray(w.sum(axis=0))).max()
    assert total <= 1e-12 * np.abs(np.asarray(w[0])).max()


# --- B4: the wall checks over the image beams ------------------------------------


def _ground_bump(points, frequency):
    """``x`` field: a bump on the unmeshed side plus a ramp from the ground.

    Its tangential field on the ground ``z = 0`` is the bump alone: at most
    ``exp(-(0.5/0.15)^2) = 1.5e-5`` over the meshed half ``x <= 0`` against a
    layer peak of the ramp's 0.15 to 0.2 (the layer is the cell above the
    ground), about 1e-4 of it and under the wall check's `CONTACT` of 1e-3,
    but 1 at the mirror image across ``x = 0``, where the bump sits.
    """
    del frequency
    x, z = points[:, 0] / UM, points[:, 2] / UM
    out = np.zeros((len(points), 3), complex)
    out[:, 0] = np.exp(-(((x - 0.5) / 0.15) ** 2)) + z
    return out


def _ground_ramp(points, frequency):
    """``x`` field growing from zero at the ground: no tangential ``E`` on it."""
    del frequency
    out = np.zeros((len(points), 3), complex)
    out[:, 0] = points[:, 2] / UM
    return out


@pytest.fixture(scope="module")
def ground_box(tmp_path_factory):
    """The meshed half ``x <= 0`` of a box over a PEC ground, planes or not."""
    path = tmp_path_factory.mktemp("walls") / "box.msh"
    mesh = radiation_box_mesh(path, half_x=True, ground=True)
    planes = (gfem.SymmetryPlane("x", "PMC"),)
    return radiation_box_model(mesh, planes), radiation_box_model(mesh)


def _check(model, beam, *, images=None):
    """``_check_walls`` of the layer one cell above the ground."""
    mesh = model.mesh
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.tetrahedra)
    pml = np.zeros(len(tets), bool)
    for region in model.pml.regions:
        pml[mesh.elements(region)] = True
    chi = (nodes[:, 2] < 0.1 * UM).astype(float)
    at = chi[tets]
    varies = ~pml & (at.min(axis=1) < 1) & (at.max(axis=1) > 0)
    layer = bc.CouplingLayer(
        chi=chi,
        tetrahedra=np.flatnonzero(varies),
        eps_r=1.0,
        mu_r=1.0,
        material=gfem.Material(),
        images=bc._images(model) if images is None else images,
    )
    bc._check_walls(
        model,
        layer=layer,
        varies=varies,
        pml=pml,
        beam=beam,
        frequency=BOX_F,
        nodes=nodes,
    )
    return layer


def test_b4_a_beam_violating_the_plane_wall_passes_the_wall_check(ground_box):
    with_plane, without = ground_box
    ramp = gfem.IncidentField("ramp", _ground_ramp)
    layer = _check(with_plane, ramp)
    assert len(layer.images) == 2
    # the ramp's curl is tangential to x = 0: a PMC wall there would reflect
    # it, as the same layer on a model that declares no plane shows
    with pytest.raises(ValueError, match="PMC wall"):
        _check(without, ramp)


def test_b4_a_physical_pec_wall_violated_by_an_image_beam_raises(ground_box):
    with_plane, without = ground_box
    bump = gfem.IncidentField("bump", _ground_bump)
    # on the ground of the meshed half the beam itself holds the PEC wall
    # (see `_ground_bump`): without the plane the check fails only on the
    # natural PMC face at x = 0, where the bump's curl is tangential
    with pytest.raises(ValueError, match="PMC wall"):
        _check(without, bump)
    # the plane model's identity image alone holds every wall: only an image
    # beam violates the ground
    _check(with_plane, bump, images=((np.eye(3), np.zeros(3), 1),))
    with pytest.raises(ValueError, match=r"PEC wall.*tangential electric field"):
        _check(with_plane, bump)


# --- a beam crossing a declared plane --------------------------------------------


def test_a_beam_crossing_a_declared_plane_is_refused_not_given_an_entrance(ground_box):
    from gfem._engine.incident import region_of

    with_plane, _ = ground_box
    mesh = with_plane.mesh
    tets = np.asarray(mesh.tetrahedra)
    pml = np.zeros(len(tets), bool)
    for region in with_plane.pml.regions:
        pml[mesh.elements(region)] = True
    # along x through the PMC plane x = 0: the beam enters the meshed face
    # x = -L as +P and its image leaves it as -P, so the faces' power sums to
    # round-off whatever the entrance
    along_x = gfem.GaussianBeam(
        "along",
        waist=1 * UM,
        focus=(0.0, 0.0, 1 * UM),
        theta=math.pi / 2,
        phi=0.0,
        polarization="TE",
    )
    with pytest.raises(ValueError, match="crosses a declared symmetry plane"):
        bc._entrance(
            with_plane,
            support=np.ones(len(tets), bool),
            pml=pml,
            beam=along_x,
            frequency=BOX_F,
            nodes=np.asarray(mesh.nodes),
            regions=region_of(mesh),
            images=bc._images(with_plane),
        )


def test_the_clipping_warning_names_the_callers_file():
    from gfem import _beam_coupling

    # the warning is raised several gfem frames below the call: it is
    # attributed to the first frame outside the package, this file
    with pytest.warns(UserWarning, match="clips it") as record:
        _beam_coupling._warn_clipped(BEAM, "carries 0.5 W", FREQUENCY)
    assert record[0].filename == __file__
