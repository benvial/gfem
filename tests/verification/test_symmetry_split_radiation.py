"""Radiation of a split box equals the full device's: far field and radiated power.

A dipole off both planes of the quarter box, the planes declared ``"both"``,
is solved in each parity sector and its far field read part by part: the
amplitude and the radiated power add over the sectors, each read on its own
walls, and the directivity and gain come from the summed amplitude. The
quarter mesh is the exact meshed part of the full one, so the split result
and the full box solved with the dipole alone are the same discrete problem.

Tolerances. As for the fixed-wall cut boxes: the two solves differ by
round-off amplified by the conditioning, kappa * eps = 1e6 * 2.2e-16 = 2e-10
at most for these few-thousand-DOF meshes, and the image sum reorders the
same quadrature sums. 1e-8 relative, with 1e-8 of the largest value as the
absolute floor for components that vanish by symmetry, is 50 times that bound
and far below the factor-2 error of a missing sector. The identity with the
sum of the fixed-wall solves is the same discrete problem, only the order of
a sum of four terms differs: a few eps, 1e-13 relative plus 1e-13 of the
largest value. Measured: split against full 1.2e-15 (free) and 2.1e-15 (ground)
of the largest amplitude, radiated power 9e-16; split against the sum of the
fixed-wall solves 0.0 (the same operations); the negative control's gap 0.40
(free) and 0.14 (ground) of the largest intensity, above its 1e-3 bound.
"""

import math

import numpy as np
import pytest
from symmetry_cases import (
    BOX_F,
    radiation_box_mesh,
    radiation_box_model,
)

import gfem
from gfem import _split

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
#: Directions in every quadrant on both sides of x = 0, y = 0 (rad).
THETA = np.array([0.4, 1.2, 2.0, 2.7, 1.0, 2.3])
PHI = np.array([0.3, 2.0, 3.6, 5.2, 4.4, 1.1])
#: The same, over a ground plane: the upper half space only.
THETA_UP = np.array([0.3, 0.9, 1.4, 0.6, 1.1])
PHI_UP = np.array([0.3, 2.0, 3.6, 5.2, 4.4])

BOTH = (gfem.SymmetryPlane("x", "both"), gfem.SymmetryPlane("y", "both"))
#: A dipole off both planes, in the meshed quadrant (the radiation tests' one).
GENERIC = gfem.ElectricDipole(
    "gen",
    position=(-0.27e-6, -0.13e-6, 0.71e-6),
    moment=(0.4e-15, 0.7e-15, 1.1e-15),
)


def _solve(model, sources):
    return gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=sources, keep_fields=True),
        options=OPTIONS,
    )


def _far(result, model, theta, phi):
    return gfem.far_field(result, "gen", theta=theta, phi=phi, model=model)


@pytest.fixture(scope="module", params=["free", "ground"])
def box(request, tmp_path_factory):
    """The full box, the split quarter box and their directions."""
    folder = tmp_path_factory.mktemp("split_radiation")
    ground = request.param == "ground"
    full_mesh = radiation_box_mesh(folder / "full.msh", ground=ground)
    quarter = radiation_box_mesh(
        folder / "quarter.msh", half_x=True, half_y=True, ground=ground
    )
    full = radiation_box_model(full_mesh)
    split = radiation_box_model(quarter, BOTH)
    theta, phi = (THETA_UP, PHI_UP) if ground else (THETA, PHI)
    return {
        "full": (full, _solve(full, [GENERIC])),
        "split": (split, _solve(split, [GENERIC])),
        "theta": theta,
        "phi": phi,
    }


def _stack(far):
    return np.stack([np.asarray(far.e_theta), np.asarray(far.e_phi)])


def test_the_far_field_of_a_split_box_is_the_full_boxs(box):
    want = _far(*box["full"][::-1], box["theta"], box["phi"])
    got = _far(*box["split"][::-1], box["theta"], box["phi"])
    scale = np.abs(_stack(want)).max()
    assert scale > 0.0
    np.testing.assert_allclose(_stack(got), _stack(want), rtol=RTOL, atol=RTOL * scale)
    for name in ("radiated_power", "directivity", "gain"):
        a, b = np.asarray(getattr(got, name)), np.asarray(getattr(want, name))
        np.testing.assert_allclose(a, b, rtol=RTOL, atol=RTOL * np.abs(b).max())
    # lossless: the accepted power is the emitted one, so gain is directivity
    # lossless: the accepted power is the emitted one, so gain is directivity.
    # They are not the same operations: gain divides by the dipole's emitted
    # power, directivity by the far-field layer's flux, and the two agree only
    # to the solve's round-off kappa * eps = 2e-10 (see above), so RTOL, not a
    # few eps. Measured 9.7e-16 (free) and 0.0 (ground).
    np.testing.assert_allclose(
        np.asarray(got.gain), np.asarray(got.directivity), rtol=RTOL
    )


def _parts(box):
    """The far fields of the fixed-wall solves of the projected dipole."""
    model = box["split"][0]
    out = []
    for chi in _split.sectors(model):
        (kept,) = _split.project_sources(model, [GENERIC], chi)
        sector = _split._sector(model, chi)
        out.append(_far(_solve(sector, [kept]), sector, box["theta"], box["phi"]))
    return out


def test_the_split_far_field_is_the_sum_of_the_fixed_wall_solves(box):
    got = _far(*box["split"][::-1], box["theta"], box["phi"])
    parts = _parts(box)
    assert len(parts) == 4
    want = sum(_stack(p) for p in parts)
    # the same discrete problem, summation order only
    np.testing.assert_allclose(
        _stack(got), want, rtol=1e-13, atol=1e-13 * np.abs(want).max()
    )
    power = sum(np.asarray(p.radiated_power) for p in parts)
    np.testing.assert_allclose(np.asarray(got.radiated_power), power, rtol=1e-13)


def test_the_parts_intensities_miss_the_cross_terms(box):
    # negative control: the pattern is the square of the summed amplitude, not
    # the sum of the parts' squares (each part is a full-device pattern of its
    # own projected dipole, so the two are comparable)
    got = _far(*box["split"][::-1], box["theta"], box["phi"])
    parts = _parts(box)
    incoherent = sum(np.asarray(p.intensity) for p in parts)
    mine = np.asarray(got.intensity)
    gap = np.abs(mine - incoherent).max() / np.abs(mine).max()
    assert gap > 1e-3


def test_a_model_the_result_was_not_solved_on_is_refused(box):
    model, result = box["split"]
    other = model.replace(symmetry_planes=())
    with pytest.raises(ValueError, match="not solved on this model"):
        _far(result, other, box["theta"], box["phi"])


#: An off-axis, tilted, elliptically polarized beam: no symmetry of its own, its
#: focus at the layer's far side so the side clips it.
BEAM = gfem.GaussianBeam(
    "gauss",
    waist=0.3e-6,
    focus=(0.07e-6, 0.05e-6, 1.2e-6),
    theta=math.pi - 0.2,
    phi=0.3,
    polarization=(1, 0.5j),
)


@pytest.mark.parametrize("box", ["free"], indirect=True)
def test_the_beam_coupling_of_a_split_box_is_the_full_boxs(box):
    # Free box only: a beam does not satisfy the grounded box's PEC floor.
    # Split and full are one discrete problem, as in the far field above: the
    # solves differ by kappa * eps = 2e-10 at most, and the sum of the four
    # parts adds 2**2 terms. 1e-8 relative with 1e-8 of the coupling as floor
    # is 50 times that bound, far below the O(1) error of a missing sector.
    # Measured: see the report of the run (a few 1e-15 expected).
    def coupling(model, result):
        with pytest.warns(UserWarning, match="clips it"):
            c = gfem.beam_coupling(result, "gen", BEAM, model=model)
        return complex(np.asarray(c)[0])

    want = coupling(*box["full"])
    got = coupling(*box["split"])
    assert abs(want) > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * abs(want))
