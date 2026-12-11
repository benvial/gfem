"""Absorbing faces on a permeability-law region (3D driven).

A law region's faces on an `Absorbing` surface leave the shared absorbing
pieces for the law's face pieces: the coefficient at mu_inf, and a theta that
carries sqrt(mu_inf / Re mu(omega)) (order 1) or its 3/2 power (order 2).
Each sweep must equal, frequency by frequency, the same model with a constant
permeability holding the law's value there.

The line is a 10 x 2 x 1 mm parallel-plate line with lumped ports at both
ends; its 2 mm "core" (x in [4, 6]) holds the law, and its "side" walls are
absorbing.
"""

import jax
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import coefficients, dispersion, terms
from gfem._engine.cache import discretization

GHZ = 1e9
OPTIONS = gfem.SolverOptions(linear_solver="direct")
EPS_HOST = 4.0
EPS_CORE = 2.0

LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.0)],
)
LOSSY = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[
        gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.8 * GHZ),
        gfem.Debye(delta_eps=0.3, relaxation_frequency=4 * GHZ),
    ],
)
#: Re mu > 0 at each (the lossless law is negative between 10 and 11.9 GHz).
FREQS = [3 * GHZ, 7 * GHZ, 9.5 * GHZ, 12.5 * GHZ]


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(10.0, 2.0, 1.0, (20, 2, 2), core=(4.0, 6.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, core, order, host=None):
    return gfem.Model(
        mesh,
        materials={"dielectric": host or gfem.Material(eps_r=EPS_HOST), "core": core},
        boundaries=[
            gfem.PEC("bottom"),
            gfem.PEC("top"),
            gfem.Absorbing("side", order=order),
        ],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _frozen(mesh, mu, f, order, eps=EPS_CORE):
    """The model with a constant core holding ``mu`` (one value, at ``f``)."""
    name = f"frozen {f:g} {mu!r} {eps!r}"
    if mu.imag == 0:
        core = gfem.Material(eps_r=eps, mu_r=mu.real, name=name)
    else:
        core = gfem.MaterialField(region="core", eps_r=eps, mu_r=mu)
    return _model(mesh, core, order)


def _s(model, freqs):
    problem = gfem.Driven(frequency=freqs)
    return np.asarray(gfem.solve(model, problem, options=OPTIONS).s.values)


def _faces(model):
    surfaces, owner = terms.absorbing_faces(model, order=1)
    return surfaces, owner


def _pieces(model):
    engine = discretization(model.mesh, model._periodic, None).built
    pieces, _ = terms.pieces(model, engine, 1, ())
    return {p.name: p for p in pieces}, engine.scale


# --- the face pieces -----------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("law", [LOSSLESS, LOSSY], ids=["lossless", "lossy"])
def test_theta_times_the_coefficient_is_the_frozen_shared_coefficient(mesh, order, law):
    model = _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=law, name="a1"), order)
    pieces, scale = _pieces(model)
    name = "absorbing mu core" if order == 1 else "absorbing order 2 mu core"
    piece = pieces[name]
    surfaces, owner = _faces(model)
    first, curl = terms.absorbing_coefficients(model, surfaces, owner, at_infinity=True)
    # the shared pieces hold no face of the law region: owner -1
    for shared in ("absorbing", "absorbing order 2")[:order]:
        on_law = np.asarray(pieces[shared].owner)
        core = np.isin(owner, np.flatnonzero(_core_mask(model)))
        assert np.all(on_law[core] == -1)
    on = np.asarray(piece.owner) >= 0
    assert on.any()
    c = (first if order == 1 else curl)[on]
    assert np.all(c > 0)
    worst = 0.0
    for f in [3 * GHZ, 7 * GHZ, 9.5 * GHZ, 12.5 * GHZ]:
        w = 2 * np.pi * f
        mu = complex(law(f))
        frozen = _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=mu.real), order)
        f_first, f_curl = terms.absorbing_coefficients(frozen, *_faces(frozen))
        want = (f_first if order == 1 else f_curl)[on]
        k0 = w * scale / 299792458.0
        factor = piece.theta(w) / (1j * k0) if order == 1 else piece.theta(w) * 2j * k0
        rel = np.max(np.abs(factor * c - want) / np.abs(want))
        worst = max(worst, rel)
    # split rounding: a division, a power and a product, a few ulp (2.2e-16);
    # measured at most 2.1e-16 here
    assert worst <= 1e-15, worst


def _core_mask(model):
    mask = np.zeros(len(model.mesh.volume_elements), bool)
    mask[model.mesh.elements("core")] = True
    return mask


def _central(f, x, h):
    """Fourth-order central difference: truncation h^4 |f^(5)| / 30."""
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("law", [LOSSLESS, LOSSY], ids=["lossless", "lossy"])
def test_the_slope_and_the_parameter_weights_are_the_derivatives(mesh, order, law):
    model = _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=law, name="a1d"), order)
    pieces, scale = _pieces(model)
    piece = pieces["absorbing mu core" if order == 1 else "absorbing order 2 mu core"]
    mu_inf = float(law.mu_inf)
    w = 2 * np.pi * 7 * GHZ
    # slope: h = 1e-3 w, truncation h^4 |theta^(5)| / 30 is (h / distance to
    # the nearest resonance)^4 / 30, below 1e-12 relative; round-off
    # eps / h about 2e-13. Bound 1e-6; measured at most 4.2e-11.
    h = 1e-3 * w
    fd = _central(piece.theta, w, h)
    slope_error = abs(piece.d_theta(w) - fd) / abs(fd)
    assert slope_error <= 1e-6, slope_error

    leaves, tree = jax.tree.flatten(law)
    leaves = [float(v) for v in leaves]
    k0 = w * scale / 299792458.0
    exponent = -0.5 if order == 1 else -1.5

    def unit(j, x):
        # theta of the law with leaf j at x, times the coefficient's mu_inf
        # power at the original law: the weight is per unit coefficient
        values = list(leaves)
        values[j] = x
        changed = jax.tree.unflatten(tree, values)
        m = float(changed.mu_inf) + dispersion.susceptibility(changed, w).real
        g = 1j * k0 * mu_inf**0.5 if order == 1 else mu_inf**1.5 / (2j * k0)
        return g * m**exponent

    weights = piece.law[1](w)
    assert len(weights) == len(leaves)
    worst = 0.0
    for j, key in enumerate(weights):
        # relative step 1e-3 of the parameter: truncation (1e-3 scale of the
        # parameter variation)^4 / 30 and round-off 2e-13, both far below 1e-6
        if leaves[j] == 0:
            # the lossless damping: d mu / d damping is purely imaginary, so
            # its real part (what the face reads) is exactly zero
            assert weights[key] == 0
            continue
        # relative step 1e-3 of the parameter: truncation and round-off far
        # below 1e-6 (truncation (step / parameter scale)^4 / 30 < 1e-13,
        # round-off eps / 1e-3 = 2e-13); measured at most 2.2e-10
        want = _central(lambda x, j=j: unit(j, x), leaves[j], 1e-3 * abs(leaves[j]))
        err = abs(weights[key] - want) / abs(want)
        worst = max(worst, err)
        assert err <= 1e-6, (key, err)


@pytest.mark.parametrize("order", [1, 2])
def test_an_isotropic_model_without_a_mu_law_keeps_the_shared_coefficients(mesh, order):
    model = _model(mesh, gfem.Material(eps_r=EPS_CORE, name="plain"), order)
    surfaces, owner = _faces(model)
    first, curl = terms.absorbing_coefficients(model, surfaces, owner)
    e = np.real(coefficients.element_values(model, "eps_r", per_axis=1.0, law=1.0))
    m = np.real(coefficients.element_values(model, "mu_r", per_axis=1.0, mu_law=1.0))
    ok = owner >= 0
    # the same operations as the shared formulas; exact equality holds only
    # because the fixture's tan delta is 0 (no loss term enters either side)
    np.testing.assert_array_equal(first[ok], np.sqrt(e / m)[owner[ok]])
    np.testing.assert_array_equal(curl[ok], (1 / (m * np.sqrt(e * m)))[owner[ok]])
    pieces, _ = _pieces(model)
    assert not [n for n in pieces if "mu core" in n]
    assert np.any(np.asarray(pieces["absorbing"].owner) >= 0)


# --- driven solves -------------------------------------------------------------------


def _check_against_frozen(mesh, law, order, eps=EPS_CORE, anisotropic=None):
    core = gfem.Material(eps_r=anisotropic or eps, mu_r=law, name=f"a2 {order}")
    s = _s(_model(mesh, core, order), FREQS)
    mu_inf = _s(
        _model(
            mesh,
            gfem.Material(eps_r=anisotropic or eps, mu_r=float(law.mu_inf)),
            order,
        ),
        FREQS,
    )
    worst, moved = 0.0, np.inf
    for n, f in enumerate(FREQS):
        mu = complex(law(f))
        assert mu.real > 0
        ref = _s(_frozen(mesh, mu, f, order, anisotropic or eps), [f])[0]
        worst = max(worst, np.max(np.abs(s[n] - ref)))
        moved = min(moved, np.max(np.abs(s[n] - mu_inf[n])))
    return worst, moved


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("law", [LOSSLESS, LOSSY], ids=["lossless", "lossy"])
def test_an_absorbing_face_on_a_mu_law_region_solves_as_a_constant_material(
    mesh, order, law
):
    worst, moved = _check_against_frozen(mesh, law, order)
    # a few ulp of the split, amplified by the direct solve; measured at most
    # 1.2e-14 (order 2), 2.4e-15 (order 1); moved from the mu_inf model by
    # at least 1.4e-2
    assert worst < 1e-11, worst
    # guard: the law is felt
    assert moved > 1e-3, moved


def test_an_anisotropic_permittivity_beside_a_mu_law_face_solves(mesh):
    worst, moved = _check_against_frozen(mesh, LOSSLESS, 1, anisotropic=(2.0, 3.0, 2.5))
    assert worst < 1e-11, worst
    assert moved > 1e-3, moved


# --- refusals ------------------------------------------------------------------------


def _no_assembly(monkeypatch):
    def no_assembly(*_args, **_kwargs):
        raise AssertionError("assembled")

    monkeypatch.setattr(terms, "pieces", no_assembly)


def test_an_eigenmode_with_an_absorbing_face_on_a_mu_law_region_raises(mesh):
    model = _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=LOSSLESS, name="e"), 1)
    with pytest.raises(NotImplementedError, match=r"'side'.*'core'.*not analytic"):
        terms.check_absorbing(model)
    with pytest.raises(NotImplementedError, match=r"'side'.*'core'.*not analytic"):
        gfem.solve(
            model.replace(ports=[]), gfem.Eigenmode(target=5 * GHZ), options=OPTIONS
        )
    # a Driven sweep admits it
    terms.check_absorbing(model, dispersive=True)


EPS_LAW = gfem.PermittivityLaw(
    eps_inf=2.0, terms=[gfem.Debye(delta_eps=1.0, relaxation_frequency=5 * GHZ)]
)


def test_a_region_with_both_laws_behind_an_absorbing_face_raises(mesh, monkeypatch):
    core = gfem.Material(eps_r=EPS_LAW, mu_r=LOSSLESS, name="both")
    model = _model(mesh, core, 1)
    both = r"'side'.*region 'core'.*both a permittivity law and a permeability law"
    for dispersive in (False, True):
        with pytest.raises(NotImplementedError, match=both):
            terms.check_absorbing(model, dispersive=dispersive)
    _no_assembly(monkeypatch)
    with pytest.raises(NotImplementedError, match=both):
        gfem.solve(model, gfem.Driven(frequency=[3 * GHZ]), options=OPTIONS)
    with pytest.raises(NotImplementedError, match=both):
        gfem.solve(
            model.replace(ports=[]), gfem.Eigenmode(target=5 * GHZ), options=OPTIONS
        )


@pytest.mark.parametrize("order", [1, 2])
def test_a_non_positive_permeability_behind_an_absorbing_face_raises(
    mesh, order, monkeypatch
):
    model = _model(
        mesh, gfem.Material(eps_r=EPS_CORE, mu_r=LOSSLESS, name="neg"), order
    )
    _no_assembly(monkeypatch)
    value = complex(LOSSLESS(11.5 * GHZ)).real
    assert value < 0
    with pytest.raises(ValueError, match=r"'side'.*region 'core'.*Re mu") as err:
        gfem.solve(model, gfem.Driven(frequency=[3 * GHZ, 11.5 * GHZ]), options=OPTIONS)
    assert "1.15e+10 Hz" in str(err.value)
    assert f"{value:.3g}" in str(err.value)
    assert "Re mu > 0" in str(err.value)
