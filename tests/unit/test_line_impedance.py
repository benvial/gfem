r"""Characteristic impedance of the Hz mode of a line port, in ohm metre.

Fixture: the line tutorial's mesh (``docs/tutorials/data/line2d.msh``, mm): port
``port1`` is the line x = 0, from y = 0 to y = 6 mm, in the area ``feed``
(:math:`\varepsilon_r = 4`). With ``PEC("side")`` the Hz mode is uniform (a
parallel-plate TEM mode), so :math:`Z' = \eta_0 d/\sqrt{\varepsilon_r}` for
the three definitions. With the default PMC ends the mode is a half sine, and
the definitions differ by closed forms of its :math:`n_\mathrm{eff}`.

Tolerances: a constant (TEM) or a half sine lies in (or near) the order-3
space, every integral is a Gauss rule exact on it, so only round-off and the
eigensolver's convergence remain; the half sine carries the order-3
interpolation error, measured at 2.6e-7 for the voltage-power definition.
"""

import math
from pathlib import Path

import bend_cases as bc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from slab2d import write_slab

import gfem
from gfem.errors import NonDifferentiableError

jax.config.update("jax_enable_x64", True)

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
F = 50e9
OMEGA = 2 * math.pi * F
GAP = 6e-3  # the port's length, m
EPS = 4.0
ETA0 = mu_0 * c
OPTIONS = gfem.SolverOptions(order=3)
LINE = ((0.0, 0.0), (0.0, GAP))
MID = (0.0, GAP / 2)


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def hz_mode(
    mesh, eps=EPS, *, tem=True, tan_delta=0.0, conductivity=0.0, traced=False, **port
):
    """The Hz mode of ``port1``; ``tem`` puts PEC on the line's ends (uniform mode).

    ``traced`` gives the region a `gfem.MaterialField`, the way a value
    computed by JAX reaches a model.
    """
    if traced:
        n = len(mesh.elements("feed"))
        material = gfem.MaterialField(
            eps_r=jnp.full(n, eps),
            tan_delta=jnp.full(n, tan_delta),
            conductivity=jnp.full(n, conductivity),
        )
    else:
        material = gfem.Material(
            eps_r=eps, tan_delta=tan_delta, conductivity=conductivity
        )
    model = gfem.Model(
        mesh,
        materials={"feed": material, "design": gfem.Material(eps_r=EPS)},
        boundaries=(gfem.PEC("side"),) if tem else (),
        ports=(gfem.WavePort("p1", "port1", **port), gfem.WavePort("p2", "port2")),
    )
    problem = gfem.PortMode("p1", [F], polarization="Hz")
    return gfem.solve(model, problem, options=OPTIONS)


def z_of(mode, kind):
    """The impedance by definition: PV (voltage path), PI (a point), VI (both)."""
    paths = {
        "PV": {"voltage_path": LINE},
        "PI": {"current_path": MID},
        "VI": {"voltage_path": LINE, "current_path": MID},
    }[kind]
    return gfem.characteristic_impedance(mode, **paths)


# --- closed forms ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_a_parallel_plate_tem_mode_has_the_closed_form_impedance(mesh, kind):
    """$Z' = \\eta_0 d / \\sqrt{\\varepsilon_r}$ for the three definitions.

    rtol 1e-8: the constant mode is in the discrete space and every Gauss rule is
    exact, so only round-off and the eigensolver remain (measured 1.2e-12).
    """
    z = np.asarray(z_of(hz_mode(mesh), kind))
    assert z.shape == (1,)
    assert z[0] == pytest.approx(ETA0 * GAP / math.sqrt(EPS), rel=1e-8)


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_a_lossy_tem_mode_has_the_complex_closed_form(mesh, kind):
    r"""$Z' = \eta_0 d/\sqrt{\varepsilon_r (1 - i\tan\delta)}$, $\mathrm{Im}\,Z>0$."""
    tan_delta = 0.02
    z = complex(np.asarray(z_of(hz_mode(mesh, tan_delta=tan_delta), kind))[0])
    expected = ETA0 * GAP / np.sqrt(EPS * (1 - 1j * tan_delta))
    assert z == pytest.approx(expected, rel=1e-8)
    assert z.imag > 0


def test_the_three_definitions_differ_on_a_non_tem_mode(mesh):
    r"""Half sine: $Z_{PV} = 8 n L \eta_0/(\pi^2 \varepsilon_r)$; $Z_{VI}$, $Z_{PI}$.

    The last two are read at the middle of the line. rtol 1e-5: the order-3
    mode-shape error, measured at 2.6e-7 for $Z_{PV}$, with a margin of 40.
    """
    mode = hz_mode(mesh, tem=False)
    n = complex(np.asarray(mode.n_eff)[0])
    z = {k: complex(np.asarray(z_of(mode, k))[0]) for k in ("PV", "VI", "PI")}
    assert z["PV"] == pytest.approx(8 * n * GAP * ETA0 / (math.pi**2 * EPS), rel=1e-5)
    assert z["VI"] == pytest.approx(2 * n * GAP * ETA0 / (math.pi * EPS), rel=1e-5)
    assert z["PI"] == pytest.approx(n * GAP * ETA0 / (2 * EPS), rel=1e-5)


# --- the paths ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["PV", "VI"])
def test_a_reversed_voltage_path_gives_the_same_impedance(mesh, kind):
    """rtol 1e-12: the same Gauss sum run backwards (sign folded), round-off only."""
    mode = hz_mode(mesh, tem=False)
    paths = {"voltage_path": LINE[::-1]}
    if kind == "VI":
        paths["current_path"] = MID
    forward = z_of(mode, kind)
    backward = gfem.characteristic_impedance(mode, **paths)
    np.testing.assert_allclose(backward, forward, rtol=1e-12)


def test_a_path_over_half_the_gap_has_a_quarter_of_the_power_voltage_impedance(mesh):
    """In TEM $V$ halves and $P'$ does not: $Z_{PV}/4$; rtol 1e-8 as the TEM case."""
    mode = hz_mode(mesh)
    half = gfem.characteristic_impedance(
        mode, voltage_path=((0.0, 0.0), (0.0, GAP / 2))
    )
    np.testing.assert_allclose(half, z_of(mode, "PV") / 4, rtol=1e-8)


def test_a_multi_point_path_equals_its_straight_union(mesh):
    """Three collinear points are one integral: rtol 1e-12 (the same sum split)."""
    mode = hz_mode(mesh, tem=False)
    split = gfem.characteristic_impedance(
        mode, voltage_path=((0.0, 0.0), (0.0, 0.0017), (0.0, GAP))
    )
    np.testing.assert_allclose(split, z_of(mode, "PV"), rtol=1e-12)


# --- refusals ----------------------------------------------------------------------


def test_an_ez_mode_is_refused_with_a_remedy_naming_hz(mesh):
    model = gfem.Model(
        mesh,
        materials={"feed": gfem.Material(eps_r=EPS), "design": gfem.Material()},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    mode = gfem.solve(
        model, gfem.PortMode("p1", [F], polarization="Ez"), options=OPTIONS
    )
    with pytest.raises(NotImplementedError, match=r"characteristic_impedance.*Hz"):
        gfem.characteristic_impedance(mode, voltage_path=LINE)


@pytest.mark.parametrize(
    ("paths", "match"),
    [
        ({"voltage_path": ((0, 0, 0), (0, GAP, 0))}, "2-vector"),
        ({"voltage_path": ((0.001, 0.0), (0.001, GAP))}, "leaves the port.s line"),
        ({"voltage_path": ((0.0, 0.0), (0.0, 2 * GAP))}, "leaves the port.s line"),
        ({"current_path": ((0.0, 0.001), (0.0, 0.002))}, "single point|one point"),
        ({"current_path": (0.001, GAP / 2)}, "leaves the port.s line"),
        ({"current_path": (0.0, 2 * GAP)}, "leaves the port.s line"),
    ],
)
def test_malformed_paths_are_value_errors(mesh, paths, match):
    mode = hz_mode(mesh)
    with pytest.raises(ValueError, match=match) as raised:
        gfem.characteristic_impedance(mode, **paths)
    assert not isinstance(raised.value, NonDifferentiableError)


def test_a_wave_port_voltage_path_on_a_line_still_raises(mesh):
    with pytest.raises(NotImplementedError, match="voltage_path"):
        hz_mode(mesh, voltage_path=((0.0, 0.0, 0.0), (0.0, GAP, 0.0)))
    mode = hz_mode(mesh)
    assert np.isnan(np.asarray(mode.Z_PV)).all()


# --- traced ------------------------------------------------------------------------


def traced_z(kind, mesh, *, tem=True, quantity="eps"):
    """``part -> (leaf -> part of Z)`` where the mode is solved inside the trace."""

    def make(part):
        def objective(leaf):
            eps = leaf if quantity == "eps" else EPS
            sigma = leaf if quantity == "sigma" else 0.0
            mode = hz_mode(mesh, eps, tem=tem, conductivity=sigma, traced=True)
            z = z_of(mode, kind)[0]
            return jnp.real(z) if part == "re" else jnp.imag(z)

        return objective

    return make


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_the_traced_primal_equals_the_concrete_one(mesh, kind):
    """rtol 1e-10: two quadratures of one polynomial and two reads of one
    permittivity differ by round-off (about 1e-15 per operation, times a few
    hundred, with the 1e-12 eigensolver residual of the mode itself as the floor).
    """
    concrete = complex(np.asarray(z_of(hz_mode(mesh, tem=False), kind))[0])
    make = traced_z(kind, mesh, tem=False)
    # one primal under jax.grad's trace: value_and_grad returns it
    value, _ = jax.value_and_grad(make("re"))(EPS)
    assert float(value) == pytest.approx(concrete.real, rel=1e-10)
    value, _ = jax.value_and_grad(make("im"))(EPS)
    assert float(value) == pytest.approx(concrete.imag, abs=1e-10 * abs(concrete))


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_the_permittivity_gradient_of_a_tem_impedance_is_the_closed_form(mesh, kind):
    """$\\partial Z/\\partial\\varepsilon_r = -Z/(2\\varepsilon_r)$; rtol 1e-6.

    A kernel reading the permittivity on the host would return the opposite sign
    (only $\\gamma$ moves). Round-off of the gradient is ~1e-10 relative (the
    adjoint of the eigenproblem), four orders under the tolerance.
    """
    z = ETA0 * GAP / math.sqrt(EPS)
    grad = jax.grad(traced_z(kind, mesh)("re"))(EPS)
    assert float(grad) == pytest.approx(-z / (2 * EPS), rel=1e-6)


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_the_conductivity_gradient_of_a_tem_impedance_is_the_closed_form(mesh, kind):
    r"""$\partial_\sigma Z = i\eta_0 d\,\varepsilon_c^{-3/2}/(2\omega\varepsilon_0)$.

    $\varepsilon_c = \varepsilon_r - i\sigma/(\omega\varepsilon_0)$, at
    $\sigma = 0.1$ S/m; rtol 1e-6 as the permittivity gradient.
    """
    sigma = 0.1
    eps_c = EPS - 1j * sigma / (OMEGA * epsilon_0)
    expected = 1j * ETA0 * GAP / (2 * OMEGA * epsilon_0) * eps_c**-1.5
    make = traced_z(kind, mesh, quantity="sigma")
    assert float(jax.grad(make("re"))(sigma)) == pytest.approx(expected.real, rel=1e-6)
    assert float(jax.grad(make("im"))(sigma)) == pytest.approx(expected.imag, rel=1e-6)


@pytest.mark.parametrize("kind", ["VI", "PI"])
def test_the_permittivity_gradient_of_a_non_tem_impedance_matches_finite_differences(
    mesh, kind
):
    """Central difference $h = 10^{-4}\\varepsilon_r$; rtol 1e-5.

    Truncation $O(h^2)$ is about 1e-8 relative and round-off about
    $10^{-12}/h$ = 1e-8, both far under the tolerance.
    """
    h = 1e-4 * EPS

    def concrete(eps):
        return complex(np.asarray(z_of(hz_mode(mesh, eps, tem=False), kind))[0])

    fd = (concrete(EPS + h) - concrete(EPS - h)) / (2 * h)
    make = traced_z(kind, mesh, tem=False)
    assert float(jax.grad(make("re"))(EPS)) == pytest.approx(fd.real, rel=1e-5)
    assert float(jax.grad(make("im"))(EPS)) == pytest.approx(fd.imag, rel=1e-5)


def test_traced_node_coordinates_are_refused(mesh):
    def objective(nodes):
        model = gfem.Model(
            mesh.with_nodes(nodes),
            materials={"feed": gfem.Material(eps_r=EPS), "design": gfem.Material()},
            boundaries=(gfem.PEC("side"),),
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        )
        mode = gfem.solve(
            model, gfem.PortMode("p1", [F], polarization="Hz"), options=OPTIONS
        )
        return jnp.real(z_of(mode, "PV")[0])

    with pytest.raises(NonDifferentiableError, match="node coordinates"):
        jax.grad(objective)(jnp.asarray(mesh.nodes))


def test_a_mode_solved_inside_jit_is_a_type_error(mesh):
    @jax.jit
    def objective(eps):
        return jnp.real(z_of(hz_mode(mesh, eps, traced=True), "PV")[0])

    with pytest.raises(TypeError):
        objective(EPS)


def test_the_impedance_reads_every_frequency_of_the_mode(mesh):
    """Two frequencies give two impedances, each the TEM closed form (rtol 1e-8)."""
    model = gfem.Model(
        mesh,
        materials={"feed": gfem.Material(eps_r=EPS), "design": gfem.Material()},
        boundaries=(gfem.PEC("side"),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    mode = gfem.solve(
        model, gfem.PortMode("p1", [F, 0.8 * F], polarization="Hz"), options=OPTIONS
    )
    z = gfem.characteristic_impedance(mode, voltage_path=LINE)
    np.testing.assert_allclose(z, ETA0 * GAP / math.sqrt(EPS), rtol=1e-8)


def test_a_call_without_a_path_is_a_type_error(mesh):
    with pytest.raises(TypeError, match="needs a voltage_path"):
        gfem.characteristic_impedance(hz_mode(mesh))


def test_a_line_cut_by_symmetry_planes_is_refused(tmp_path):
    path = write_slab(
        tmp_path / "half.msh", 0.4, 0.4, h_core=0.2, h_clad=0.2, half=True
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"core": gfem.Material(eps_r=4.0), "clad": gfem.Material()},
        boundaries=(gfem.Absorbing("outer"),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        symmetry_planes=gfem.SymmetryPlane("y", "PEC", position=0.0),
    )
    mode = gfem.solve(
        model, gfem.PortMode("p1", [3e14], polarization="Hz"), options=OPTIONS
    )
    with pytest.raises(NotImplementedError, match="symmetry planes"):
        gfem.characteristic_impedance(
            mode, voltage_path=((0.0, -0.2e-6), (0.0, -0.1e-6))
        )


def test_a_bent_line_port_is_refused(tmp_path):
    model = bc.line_port_model(tmp_path / "wr90.msh", bc.WR90_A)
    problem = gfem.PortMode(
        "p1", (bc.WR90_F,), bend=bc.line_port_bend(30.0, bc.WR90_A), polarization="Hz"
    )
    mode = gfem.solve(model, problem, options=OPTIONS)
    with pytest.raises(NotImplementedError, match="bent"):
        gfem.characteristic_impedance(mode, voltage_path=((0.0, 0.0), (1e-3, 0.0)))


# --- a layer grid beside the line, mixed regions, traced mu_r ----------------------


def grid_mode(rho, mesh, grid):
    """The Hz mode of ``port1`` with the ``feed`` region a layer-grid design."""
    feed = gfem.MaterialField.interpolate(
        grid.to_elements(rho),
        gfem.Material(eps_r=2.0, tan_delta=0.01),
        gfem.Material(eps_r=4.0),
        scheme="linear",
    )
    model = gfem.Model(
        mesh,
        materials={"feed": feed, "design": gfem.Material(eps_r=4.0)},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    return gfem.solve(
        model, gfem.PortMode("p1", [F], polarization="Hz"), options=OPTIONS
    )


@pytest.fixture(scope="module")
def grid_case(mesh):
    from gfem import design

    grid = design.LayerGrid(mesh, "feed", pitch=1e-3)
    rng = np.random.default_rng(1)
    return grid, 0.2 + 0.6 * rng.random(grid.shape), rng.standard_normal(grid.shape)


@pytest.mark.parametrize("kind", ["PV", "PI"])
def test_the_traced_power_beside_a_layer_grid_is_the_solves_own(mesh, grid_case, kind):
    """The power impedances of a traced mode equal the concrete ones, rtol 1e-10.

    The traced power must be summed on the rule and the density the solve's
    normalization used (a layer grid's density is read per quadrature point, so a
    finer rule gives another number, 1e-4 apart). Both then sum the same
    products: round-off only (1e-15 per operation, a few hundred operations, the
    1e-12 eigensolver residual as the floor).
    """
    grid, rho, _ = grid_case
    concrete = complex(np.asarray(z_of(grid_mode(rho, mesh, grid), kind))[0])

    def objective(r, part):
        z = z_of(grid_mode(r, mesh, grid), kind)[0]
        return jnp.real(z) if part == "re" else jnp.imag(z)

    re, _ = jax.value_and_grad(objective)(jnp.asarray(rho), "re")
    im, _ = jax.value_and_grad(objective)(jnp.asarray(rho), "im")
    assert complex(float(re), float(im)) == pytest.approx(concrete, rel=1e-10)


@pytest.mark.parametrize("kind", ["PV", "PI"])
def test_the_density_gradient_beside_a_layer_grid_matches_finite_differences(
    mesh, grid_case, kind
):
    """$\\nabla Z\\cdot d$ against a central difference along a random $d$, rtol 1e-6.

    Step h = 1e-4 on densities of order one: truncation $h^2 f'''/6$ is about
    1e-9 relative, round-off (the 1e-12 eigensolver residual over h) about 1e-8;
    the tolerance leaves a factor 100 over the larger.
    """
    grid, rho, d = grid_case
    d = d * grid.sampled

    def value(r):
        return jnp.real(z_of(grid_mode(r, mesh, grid), kind)[0])

    h = 1e-4
    fd = (
        float(value(jnp.asarray(rho + h * d))) - float(value(jnp.asarray(rho - h * d)))
    ) / (2 * h)
    grad = jax.grad(value)(jnp.asarray(rho))
    assert float(jnp.sum(grad * d)) == pytest.approx(fd, rel=1e-6)


def test_a_current_point_in_a_gap_of_the_line_is_refused():
    """A point between two segments of the line reads no field: it is not 0 A."""
    from types import SimpleNamespace

    from gfem._line_impedance import _on_line, _segment_of

    section = SimpleNamespace(
        points=np.array([0.0, 1.0, 2.0, 3.0]),
        segments=np.array([[0, 1], [2, 3]]),
        diameter=3.0,
        to_local=lambda p: (np.asarray(p)[:, 1], np.zeros(len(p))),
    )
    along = _on_line(section, np.array([[0.0, 1.5]]), "current_path", "p1")
    with pytest.raises(ValueError, match="no segment"):
        _segment_of(section, along, "current_path", "p1")


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        0.4,
        0.4,
        h_core=0.1,
        h_clad=0.2,
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    n_core, n_clad = len(mesh.elements("core")), len(mesh.elements("clad"))
    rng = np.random.default_rng(0)
    return mesh, 4.0 + 0.5 * rng.random(n_core), 1.5 + 0.3 * rng.random(n_clad)


SLAB_F = 3e14
# a voltage path from the cladding across the core interface, a point in the core
SLAB_V = ((0.0, -0.5e-6), (0.0, 0.1e-6), (0.0, 0.45e-6))
SLAB_I = (0.0, 0.05e-6)
SLAB_PATHS = {
    "PV": {"voltage_path": SLAB_V},
    "PI": {"current_path": SLAB_I},
    "VI": {"voltage_path": SLAB_V, "current_path": SLAB_I},
}


def slab_z(slab, kind, core, clad, mu=1.0):
    mesh, _, _ = slab
    n = len(mesh.elements("core"))
    model = gfem.Model(
        mesh,
        materials={
            "core": gfem.MaterialField(
                eps_r=core, tan_delta=jnp.full(n, 0.01), mu_r=jnp.full(n, mu)
            ),
            "clad": gfem.MaterialField(eps_r=clad),
        },
        boundaries=(gfem.Absorbing("outer"),),
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    mode = gfem.solve(
        model, gfem.PortMode("p1", [SLAB_F], polarization="Hz"), options=OPTIONS
    )
    return gfem.characteristic_impedance(mode, **SLAB_PATHS[kind])[0]


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_per_element_core_and_cladding_gradients_match_finite_differences(slab, kind):
    """Both per-element regions, a voltage path across their interface; rtol 1e-6.

    Directional derivative against a central difference, h = 1e-4 along a
    standard-normal direction on permittivities of order 1-4: truncation about
    1e-8 relative, round-off (1e-12 solver residual over h) about 1e-8; the
    tolerance keeps a factor 100. The measured error was about 1e-9.
    """
    _, core, clad = slab
    rng = np.random.default_rng(3)
    dc, dl = rng.standard_normal(core.shape), rng.standard_normal(clad.shape)

    def value(c, cl):
        return jnp.real(slab_z(slab, kind, c, cl))

    grad_c, grad_l = jax.grad(value, argnums=(0, 1))(
        jnp.asarray(core), jnp.asarray(clad)
    )
    h = 1e-4
    fd = (
        float(value(jnp.asarray(core + h * dc), jnp.asarray(clad + h * dl)))
        - float(value(jnp.asarray(core - h * dc), jnp.asarray(clad - h * dl)))
    ) / (2 * h)
    assert float(grad_c @ dc + grad_l @ dl) == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("kind", ["PV", "PI", "VI"])
def test_the_permeability_gradient_matches_finite_differences(slab, kind):
    """A traced $\\mu_r$ of the core; central difference h = 1e-4, rtol 1e-5.

    Truncation and round-off as above (about 1e-8); the probe measured 4e-7 (the
    eigenvalue's own conditioning), so the tolerance keeps a factor 25.
    """
    _, core, clad = slab

    def value(mu):
        return jnp.real(slab_z(slab, kind, jnp.asarray(core), jnp.asarray(clad), mu))

    h = 1e-4
    fd = (float(value(1.2 + h)) - float(value(1.2 - h))) / (2 * h)
    assert float(jax.grad(value)(1.2)) == pytest.approx(fd, rel=1e-5)


def test_the_current_point_is_checked_against_the_segments_of_the_line(
    mesh, monkeypatch
):
    """The impedance asks for the current point's segment, so a gap refuses it."""
    import gfem._line_impedance as module

    asked = []
    real = module._segment_of

    def spy(section, along, what, name):
        asked.append(what)
        return real(section, along, what, name)

    monkeypatch.setattr(module, "_segment_of", spy)
    z_of(hz_mode(mesh), "PI")
    assert asked == ["current_path"]
