"""A wave port's section refuses what a permeability law cannot be solved at.

The frequency checks run before any exact solve and name the wave port and the
region; a second-order absorbing edge beside a permeability-law triangle, or
a first- or second-order one beside a region that holds both a permittivity
law and a permeability law, refuses when the section is built; and the solves
that cannot yet read a section with a permeability law (a wave port in a
driven or eigenmode solve, any traced input of a port mode) refuse with the
user-facing message.
"""

import math
from pathlib import Path

import anisotropy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
import wave_port_cases as wp

import gfem
from gfem._engine.port_mode import PortModeSpace
from gfem._port_section import port_section
from gfem._sweep import port_mode as sweep_module
from gfem._sweep.port_mode import PortModeRule, port_mode_sweep

OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
# 40 GHz: 2 pi f / 2 pi returns it exactly, so the pole is hit exactly
F_R = 40e9
STRONG = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=2.0, resonance_frequency=F_R, damping=0.0)],
)
# mu = 1 + 0.5 f_r^2 / (f_r^2 - f^2) vanishes at f = f_r sqrt(1.5)
ZERO = gfem.PermeabilityLaw(
    mu_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=F_R, damping=0.0)],
)
F_ZERO = F_R * math.sqrt(1.5)
EPS_LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=40e9, damping=1e9)],
)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return anisotropy.wr28(tmp_path_factory.mktemp("wr28"), length=2.0, cells=(8, 4, 2))


@pytest.fixture(scope="module")
def open_mesh(tmp_path_factory):
    """WR-28's cross-section with absorbing sides (x = 0, a), 2 mm long."""
    a, b = anisotropy.WR28
    length = 2.0
    edges = (np.linspace(0, a, 9), np.linspace(0, b, 5), np.linspace(0, length, 3))
    tol = 1e-9 * a

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if abs(c[0]) < tol or abs(c[0] - a) < tol:
            return "sides"
        return "walls"

    mesh = sm.structured(edges, lambda _: "fill", surface)
    path = sm.write_msh22(Path(tmp_path_factory.mktemp("open")) / "open.msh", mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, material, *boundaries):
    return gfem.Model(
        mesh,
        materials={"fill": material},
        boundaries=[gfem.PEC("walls"), *boundaries],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


@pytest.fixture
def no_exact_solve(monkeypatch):
    """Fail any exact solve of the port mode sweep."""

    def solve(*_args, **_kwargs):
        raise AssertionError("an exact solve ran")

    monkeypatch.setattr(sweep_module._Greedy, "_solve", solve)


def _sweep(model, frequencies):
    section = port_section(model, model.ports[0])
    space = PortModeSpace(section, 2)
    return port_mode_sweep(
        space, frequencies, [1], tolerance=1e-8, ports=[model.ports[0]]
    )


# --- frequencies -------------------------------------------------------------------


@pytest.mark.usefixtures("no_exact_solve")
def test_a_pole_refuses_before_any_exact_solve(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=STRONG))
    with pytest.raises(
        ValueError, match=r"WavePort 'p1'.*lossless pole.*permeability law.*'fill'"
    ) as info:
        _sweep(model, [16e9, F_R])
    assert "40 GHz" in str(info.value)


@pytest.mark.usefixtures("no_exact_solve")
def test_a_zero_of_mu_refuses_before_any_exact_solve(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=ZERO))
    with pytest.raises(
        ValueError, match=r"WavePort 'p1'.*zero of the permeability law.*'fill'"
    ):
        _sweep(model, [16e9, F_ZERO])


@pytest.mark.usefixtures("no_exact_solve")
def test_a_negative_permeability_refuses_before_any_exact_solve(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=STRONG))
    # 1 GHz above the pole mu = 1 + 2 * 1600 / (1600 - 1681) = -38.5
    with pytest.raises(
        ValueError, match=r"WavePort 'p1'.*region 'fill' has Re mu = -38.*41 GHz"
    ):
        _sweep(model, [41e9])


def test_a_positive_permeability_is_accepted(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=STRONG))
    section = port_section(model, model.ports[0])
    section.check_frequencies([10e9, 20e9, 39e9])


def test_a_section_without_a_law_has_nothing_to_check(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=3.0))
    port_section(model, model.ports[0]).check_frequencies([F_R])


# --- absorbing edges ----------------------------------------------------------------


def test_a_second_order_absorbing_edge_beside_a_mu_law_refuses(open_mesh):
    model = _model(
        open_mesh,
        gfem.Material(eps_r=2.0, mu_r=STRONG),
        gfem.Absorbing("sides", order=2),
    )
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1'.*second-order absorbing surface 'sides'.*"
        r"region 'fill'.*permeability law",
    ):
        port_section(model, model.ports[0])


@pytest.mark.parametrize("order", [1, 2])
def test_an_absorbing_edge_beside_an_eps_law_and_a_mu_law_refuses(open_mesh, order):
    model = _model(
        open_mesh,
        gfem.Material(eps_r=EPS_LAW, mu_r=STRONG),
        gfem.Absorbing("sides", order=order),
    )
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'p1'.*absorbing surface 'sides'.*region 'fill'.*"
        r"both a permittivity law and a permeability law.*gfem\.PML",
    ):
        port_section(model, model.ports[0])


def test_a_first_order_absorbing_edge_beside_a_mu_law_is_built(open_mesh):
    model = _model(
        open_mesh,
        gfem.Material(eps_r=2.0, mu_r=STRONG),
        gfem.Absorbing("sides"),
    )
    section = port_section(model, model.ports[0])
    assert [region for region, _ in section.mu_laws] == ["fill"]
    assert len(section.absorbing_edges) > 0
    assert (section.absorbing_mu_law == 0).all()


def test_an_absorbing_edge_beside_a_constant_mu_is_built(open_mesh):
    model = _model(
        open_mesh,
        gfem.Material(eps_r=EPS_LAW, mu_r=2.0),
        gfem.Absorbing("sides"),
    )
    assert port_section(model, model.ports[0]).mu_laws == ()


# --- the interim refusals of the solves ---------------------------------------------

LAW = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10e9, damping=0.5e9)],
)
MENTIONS = r"WavePort 'p1'.*permeability law \(region 'fill'\)"


def test_a_driven_solve_with_a_wave_port_on_a_mu_law_face_runs(mesh):
    """The split Robin term reads the law at each frequency (above the cutoff)."""
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=LAW))
    result = gfem.solve(model, gfem.Driven([20e9], excite=["p1"]), options=OPTIONS)
    assert np.isfinite(np.asarray(result.s.values)).all()


def test_an_eigenmode_solve_with_a_wave_port_on_a_mu_law_face_refuses(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=LAW))
    with pytest.raises(NotImplementedError, match=MENTIONS):
        gfem.solve(model, gfem.Eigenmode(target=40e9, n_modes=1), options=OPTIONS)


def test_a_port_mode_solve_on_a_mu_law_face_runs(mesh):
    """A port mode reads the law at its own frequency (above WR-28's cutoff)."""
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=LAW))
    result = gfem.solve(model, gfem.PortMode("p1", frequency=[20e9]), options=OPTIONS)
    assert np.isfinite(np.asarray(result.gamma)).all()


def test_a_traced_input_of_a_port_mode_on_a_mu_law_face_is_differentiable(mesh):
    """Every input has a rule: the face's law has cotangents."""
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=LAW))
    rule = PortModeRule(model, gfem.PortMode("p1", frequency=[12e9]), OPTIONS)
    for kind in (
        ("material", "fill", "eps_r"),
        ("nodes",),
        ("mu_law", "fill", "mu_inf"),
    ):
        assert rule.unsupported_input(kind) is None


def test_a_traced_input_of_a_port_mode_beside_a_mu_law_absorbing_edge_is_differentiable(
    open_mesh,
):
    """The edge's admittance has its cotangent: no refusal, and the nodes agree."""
    model = _model(
        open_mesh, gfem.Material(eps_r=2.0, mu_r=LAW), gfem.Absorbing("sides")
    )
    rule = PortModeRule(model, gfem.PortMode("p1", frequency=[12e9]), OPTIONS)
    for kind in (
        ("material", "fill", "eps_r"),
        ("nodes",),
        ("mu_law", "fill", "mu_inf"),
    ):
        assert rule.unsupported_input(kind) is None

    structure = jax.tree_util.tree_structure(open_mesh)
    nodes = jnp.asarray(open_mesh.nodes)

    def objective(t):
        # stretch the cross-section along x: the edges and the face move together
        x = nodes * jnp.asarray([1.0 + t, 1.0, 1.0])
        moved = jax.tree_util.tree_unflatten(structure, [x])
        result = gfem.solve(
            model.replace(mesh=moved),
            gfem.PortMode("p1", frequency=[20e9]),
            options=OPTIONS,
        )
        return jnp.imag(result.gamma[0])

    grad = float(jax.grad(objective)(0.0))
    h = 1e-3
    # 4th order: truncation h^4 |f^(5)| / 30 with f^(5) of the order of f' for a
    # gamma smooth in a stretch of order 1 (about 3e-14 |f'|), round-off
    # 1e-16 |f| / h about 1e-13 |f|; measured 6.5e-11 relative (the polished
    # mode's tolerance dominates), so 1e-8 leaves a margin of 150
    fd = (
        8 * (objective(h) - objective(-h)) - (objective(2 * h) - objective(-2 * h))
    ) / (12 * h)
    assert abs(grad - fd) <= 1e-8 * abs(fd), (grad, fd)


def test_a_port_mode_away_from_a_mu_law_region_has_no_refusal(mesh):
    model = _model(mesh, gfem.Material(eps_r=2.0, mu_r=2.0))
    rule = PortModeRule(model, gfem.PortMode("p1", frequency=[12e9]), OPTIONS)
    assert rule.unsupported_input(("nodes",)) is None


def test_a_wave_port_away_from_the_law_is_not_refused(tmp_path):
    """The port section reads only the regions on its face."""
    layers = [("g", gfem.Material(), 6.0), ("h", gfem.Material(mu_r=LAW), 3.0)]
    path = tmp_path / "two.msh"
    mesh = wp.ported_guide(path, layers, left_port=True)
    model = wp.ported_model(
        mesh, layers, [gfem.WavePort("l", "portl"), gfem.WavePort("r", "port")]
    )
    assert port_section(model, model.ports[0]).mu_laws == ()
    assert [r for r, _ in port_section(model, model.ports[1]).mu_laws] == ["h"]
