r"""The field estimate on a periodic cell: phased recovery, and what it refuses.

On a periodic model the flux recovery lives in phased periodic spaces on the
paired mesh (seams are interior faces, the phase is the field's Bloch phase).
F2 is the lamellar grating between Floquet ports (`periodic_cases.f2`), excited
at 25 degrees on the coarse mesh.
"""

import math
import types

import ngsolve as ngs
import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem._engine import estimate as est
from gfem._engine.cache import discretization
from gfem._engine.domain import em_region
from gfem._field import unsplit

F = pc.F1_FREQUENCY
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)


def _solved(model, theta, wave_vector=True):
    k = model.bloch_wave_vector("z_max", F, theta=math.radians(theta), phi=0.0)
    problem = gfem.Driven(
        [F],
        excite=["R0,0_TE"],
        wave_vector=k if wave_vector else None,
        keep_fields=True,
    )
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module")
def f2_case(tmp_path_factory):
    model = pc.f2(pc.f2_mesh(tmp_path_factory.mktemp("f2")))
    return model, _solved(model, 25.0)


def test_a_phased_recovery_reproduces_a_member_of_its_space(f2_case):
    model, result = f2_case
    field = unsplit(result.e_fields[0])
    phases = est._field_phases(model, field)
    assert phases is not None
    recovery = est.RecoveryCache().recovery(model, 2, cracks=True, phases=phases)
    rng = np.random.default_rng(1)
    for projection in (recovery._hdiv, _hcurl(recovery)):
        space = projection.space
        member = ngs.GridFunction(space)
        member.vec.FV().NumPy()[:] = rng.normal(size=space.ndof) * (1 + 0.5j)
        back = projection.project(member)
        diff = back.vec.FV().NumPy() - member.vec.FV().NumPy()
        # a mass-matrix LU solve loses cond(M) u: M is the order-1 H(div) or
        # H(curl) mass on a quasi-uniform mesh, cond <~ 1e3, u = 1.1e-16, so
        # 1e-13 relative; measured 1e-14, bound 1e-12
        assert np.linalg.norm(diff) / np.linalg.norm(member.vec.FV().NumPy()) <= 1e-12


def _hcurl(recovery):
    return recovery._projection(ngs.HCurl, type1=False)


def test_a_phased_recovery_at_zero_phase_is_the_plain_recovery(f2_case):
    model, _ = f2_case
    result = _solved(model, 0.0)
    field = unsplit(result.e_fields[0])
    assert est._field_phases(model, field) is None
    plain = est.driven(model, result, threads=1)[0][0]
    cache = est.RecoveryCache()
    recovery = cache.recovery(model, 2, cracks=True, phases=(1 + 0j, 1 + 0j))
    phased = est._wave(recovery, field, cache)
    # the two recoveries differ by the LU against the Cholesky solve of one
    # mass matrix: cond(M) u ~ 1e-13 on the recovered flux, relative to the
    # flux; the indicator is the square of the recovered error, a fraction
    # ~0.05 of the flux, so relative 1e-13 / 0.05 per factor, 1e-11 in all.
    # Measured 6e-15; bound 1e-9, far under any effect on an effectivity
    assert np.max(np.abs(phased - plain)) <= 1e-9 * np.max(plain)


def test_the_paired_mesh_view_of_a_field_has_the_energy_of_the_unpaired_one(f2_case):
    model, result = f2_case
    field = unsplit(result.e_fields[0])
    cache = est.RecoveryCache()
    unpaired = discretization(model.mesh).built
    paired = discretization(model.mesh, model._periodic).built
    energies = []
    for built in (unpaired, paired):
        parts = cache.parts(field, None if built is unpaired else built)
        region = em_region(model, built)
        energies.append(
            sum(
                float(
                    ngs.Integrate(
                        g * g + ngs.curl(g) * ngs.curl(g),
                        built.mesh,
                        definedon=region,
                        order=6,
                    )
                )
                for g in parts
            )
        )
    # same DOF layout, same elements: the integrals differ by summation order
    # only, ~1e-15; bound 1e-12
    assert energies[1] == pytest.approx(energies[0], rel=1e-12)


def test_the_estimate_is_invariant_under_a_half_period_shift(tmp_path):
    mesh = pc.f2_mesh(tmp_path, cells=pc.F2_FINE_CELLS)
    model = pc.f2(mesh)
    # ridge and groove swapped: the mesh maps onto itself under x -> x + 0.6 um,
    # so this is the same problem shifted by half a period
    swapped = gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material(eps_r=pc.F1_EPS_SUB),
            "ridge": gfem.Material(),
            "groove": gfem.Material(eps_r=pc.F2_EPS_RIDGE),
            "air": gfem.Material(),
        },
        boundaries=list(model.boundaries),
        ports=list(model.ports),
    )
    values = [
        gfem.error_estimate(_solved(m, 25.0), gfem.FieldEstimator(), model=m).value
        for m in (model, swapped)
    ]
    # the two direct solves permute one linear system: they agree to
    # cond(A) u, cond ~ 1e5 for a Helmholtz system of this size, so 1e-11 on
    # the solution; the recovered error loses a further 1/0.05 to the
    # cancellation R(f) - f, and the estimate is a square root of a quadratic form.
    # Measured 9e-16
    assert values[1] == pytest.approx(values[0], rel=1e-9)


# --- what a periodic cell's estimate refuses --------------------------------------


@pytest.fixture(scope="module")
def c1_model(tmp_path_factory):
    return pc.c1(pc.c1_mesh(tmp_path_factory.mktemp("c1")))


def _c1(model, *, wave_vector=None, sources=(), excite="p1"):
    problem = gfem.Driven(
        pc.C1_FREQUENCY,
        excite=excite,
        sources=sources,
        wave_vector=wave_vector,
        keep_fields=True,
    )
    return gfem.solve(model, problem, options=OPTIONS)


def _refusal(result, estimator, model):
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as caught:
        gfem.error_estimate(result, estimator, model=model)
    return caught.value


def test_a_lumped_port_cell_with_pec_walls_is_estimated_plain_and_under_bloch(c1_model):
    # PMC y walls (the default) are natural surfaces: the phased recovery holds
    # their trace DOFs at zero
    for wave_vector in (None, pc.C1_K):
        result = _c1(c1_model, wave_vector=wave_vector)
        estimate = gfem.error_estimate(result, gfem.FieldEstimator(), model=c1_model)
        assert 0 < estimate.value < 1, (wave_vector, estimate.value)


@pytest.mark.parametrize(
    ("wave_vector", "feature", "what"),
    [
        (None, "periodic", "a periodic model"),
        (pc.C1_K, "bloch", "a Bloch wave vector"),
    ],
)
def test_a_quantity_estimate_on_a_periodic_cell_is_refused(
    c1_model, wave_vector, feature, what
):
    result = _c1(c1_model, wave_vector=wave_vector)
    error = _refusal(result, gfem.QuantityEstimator(s=("p1", "p1")), c1_model)
    assert error.feature == feature
    assert str(error) == (
        f"gfem.QuantityEstimator has no path for {what}: its dual is the solve at "
        "the opposite wave vector, which has no verified identity here. "
        "Estimate the field with gfem.FieldEstimator()."
    )


def test_a_quantity_estimate_on_a_floquet_port_is_refused(f2_case):
    model, result = f2_case
    error = _refusal(result, gfem.QuantityEstimator(s=("R0,0_TE", "R0,0_TE")), model)
    assert error.feature == "floquet port"
    assert str(error).startswith(
        "gfem.QuantityEstimator has no path for a Floquet port:"
    )


@pytest.mark.parametrize(
    ("source", "feature"),
    [
        (
            gfem.ElectricDipole(
                "d", position=(5e-3, 1e-3, 0.5e-3), moment=(0.0, 0.0, 1e-30)
            ),
            "point dipole",
        ),
        (
            gfem.LineCurrent(
                "d", start=(5e-3, 1e-3, 0.2e-3), end=(5e-3, 1e-3, 0.8e-3), current=1.0
            ),
            "line current",
        ),
    ],
    ids=["dipole", "line current"],
)
def test_a_source_on_a_periodic_cell_is_refused_by_name(c1_model, source, feature):
    # a source needs a lossless region: C1's, without its loss
    lossless = gfem.Model(
        c1_model.mesh,
        materials={"cell": gfem.Material(eps_r=pc.C1_EPS)},
        boundaries=list(c1_model.boundaries),
        ports=list(c1_model.ports),
    )
    result = _c1(lossless, sources=source, excite=())
    error = _refusal(result, gfem.FieldEstimator(), lossless)
    assert error.feature == feature
    assert str(error) == (
        f"gfem.FieldEstimator has no path for the {feature} 'd' on a periodic "
        "model: on a periodic cell it estimates port-driven fields. Excite the "
        "cell through its ports."
    )


def test_an_interior_pec_sheet_on_a_periodic_cell_is_refused(c1_model):
    sheet = gfem.Model(
        c1_model.mesh,
        materials=dict(c1_model.materials),
        boundaries=[*c1_model.boundaries, gfem.PEC("sheet2")],
        ports=[c1_model.ports[0]],
    )
    result = _c1(sheet)
    error = _refusal(result, gfem.FieldEstimator(), sheet)
    assert error.feature == "PEC sheet"
    assert str(error) == (
        "gfem.FieldEstimator has no path for the interior PEC sheet 'sheet2' on a "
        "periodic model: its recovery is cut along the sheet, which a phased "
        "space does not yet support."
    )


def test_a_perfectly_matched_layer_on_a_periodic_cell_is_refused(c1_model):
    from gfem._estimate_admission import _check_periodic

    result = _c1(c1_model)
    layered = types.SimpleNamespace(
        pml=object(), ports=c1_model.ports, _periodic=c1_model._periodic
    )
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as caught:
        _check_periodic(result, gfem.FieldEstimator(), layered)
    assert caught.value.feature == "perfectly matched layer"
    assert str(caught.value) == (
        "gfem.FieldEstimator has no path for a perfectly matched layer on a "
        "periodic model: use gfem.FloquetPort faces instead of a layer on a "
        "periodic cell."
    )


@pytest.mark.parametrize(
    "estimator", [gfem.FieldEstimator(), gfem.QuantityEstimator(omega=0)]
)
def test_an_eigenmode_on_a_periodic_cell_is_refused(tmp_path, estimator):
    model = pc.c2(pc.c2_mesh(tmp_path, cells=(4, 4, 1)))
    k = (0.3 * math.pi / (pc.C2_AX * pc.MM), 0.0, 0.0)
    result = gfem.solve(
        model,
        gfem.Eigenmode(1e10, n_modes=1, wave_vector=k),
        options=OPTIONS,
    )
    error = _refusal(result, estimator, model)
    assert error.feature == "periodic"
    assert str(error) == (
        f"gfem.{type(estimator).__name__} has no path for an eigenmode result on a "
        "periodic model: it estimates port-driven fields of a driven result on a "
        "periodic cell only."
    )
