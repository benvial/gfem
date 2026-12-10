"""`gfem.SteadyThermal` with a temperature-dependent conductivity, against closed forms.

V1, the Kirchhoff bar: a square bar along z, insulated sides, fixed
temperatures on its ends, $k = k_0 (T/T_0)^a$ with $a = -1.3$ (silicon).
The Kirchhoff transform

    U(T) = k_0 T_0 (T / T_0)^{a + 1} / (a + 1),    dU/dT = k,

turns $-\\nabla \\cdot (k \\nabla T) = q$ into $-U'' = q$, so $U$ is linear in z
between the ends without a source and quadratic, $q z (L - z) / 2$ added, with
a uniform one: the exact temperature is $U^{-1}$ of that.

V2, a manufactured solution: $T = T_0 + A \\sin(\\pi x / L) \\sin(\\pi y / L)$ in a
box held at $T_0$ on its four walls (insulated z faces), $k = k_0 [1 + \\alpha
(T - T_0)]$, and the source $q = -\\nabla \\cdot (k \\nabla T)$ evaluated at the
tetrahedra's centroids (one value per tetrahedron).

Every mesh refines in all three directions (cells of one size h, a Kuhn
split), because a bar refined along z alone leaves the in-plane element size,
and so the in-plane part of the error, fixed.
"""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem.thermal import HeatSource

pytestmark = pytest.mark.verification

UM = 1e-6
TL = gfem.TemperatureLaw
K0, T0, EXPONENT = 148.0, 300.0, -1.3
LENGTH = 4.0  # um, the bar's length and the box's side
POWER = TL.power(K0, EXPONENT, reference_temperature=T0)

#: Gauss-Legendre points of the unit interval, three of them.
_G, _W = np.polynomial.legendre.leggauss(3)
_G, _W = (_G + 1) / 2, _W / 2


def _direct(order):
    return gfem.SolverOptions(order=order, linear_solver="direct", threads=1)


def _tet_rule():
    """Barycentric points and weights (summing to 1) of a collapsed 3 x 3 x 3 rule.

    Exact for polynomials of degree 5 on a tetrahedron; the smooth errors
    integrated below carry the same rate under it.
    """
    points, weights = [], []
    for a, wa in zip(_G, _W, strict=True):
        for b, wb in zip(_G, _W, strict=True):
            for c, wc in zip(_G, _W, strict=True):
                x, y, z = a, b * (1 - a), c * (1 - a) * (1 - b)
                points.append((1 - x - y - z, x, y, z))
                weights.append(6 * wa * wb * wc * (1 - a) ** 2 * (1 - b))
    return np.array(points), np.array(weights)


def l2_error(result, mesh, exact):
    """The root-mean-square error of the temperature against ``exact(points)``."""
    bary, weights = _tet_rule()
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.tetrahedra)
    corners = nodes[tets]
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(np.linalg.det(edges)) / 6
    points = np.einsum("pc,tcd->tpd", bary, corners)
    flat = points.reshape(-1, 3)
    got = np.asarray(result.temperature.at(flat)).reshape(points.shape[:2])
    want = exact(flat).reshape(points.shape[:2])
    square = (volume[:, None] * weights[None, :] / 6 * (got - want) ** 2).sum()
    return float(np.sqrt(square / volume.sum()))


def _rates(errors):
    return [float(np.log2(a / b)) for a, b in itertools.pairwise(errors)]


# --- V1 ---------------------------------------------------------------------------


def _transform(t):
    return K0 * T0 / (EXPONENT + 1) * (t / T0) ** (EXPONENT + 1)


def _kirchhoff(z, bottom, top, q):
    """The exact temperature at heights ``z`` (m): $U^{-1}$ of the bar's $U(z)$."""
    length = LENGTH * UM
    u = _transform(bottom) + (_transform(top) - _transform(bottom)) * z / length
    u = u + q * z * (length - z) / 2
    return T0 * (u * (EXPONENT + 1) / (K0 * T0)) ** (1 / (EXPONENT + 1))


def _bar(tmp_path, cells):
    """A bar of ``cells`` cells along z, cubes of the cross-section's cell size."""
    mesh = sm.plate(
        1.0,
        1.0,
        (("bar", LENGTH),),
        (max(cells // 4, 1),) * 2 + (cells,),
    )
    return gfem.Mesh.from_gmsh(sm.write_msh22(tmp_path / f"bar{cells}.msh", mesh))


def _bar_errors(tmp_path, cells, order, ends, q):
    bottom, top = ends
    mesh = _bar(tmp_path, cells)
    model = gfem.Model(
        mesh,
        materials={"bar": gfem.Material(eps_r=1.0, thermal_conductivity=POWER)},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=bottom),
            gfem.FixedTemperature("top", temperature=top),
        ],
    )
    heat = (HeatSource.uniform("bar", power_density=q),) if q else ()
    result = gfem.solve(model, gfem.SteadyThermal(heat), options=_direct(order))
    nodes = np.asarray(mesh.nodes)
    inner = (nodes[:, 2] > 1e-9 * UM) & (nodes[:, 2] < (LENGTH - 1e-9) * UM)
    at_nodes = np.asarray(result.temperature.at(nodes[inner]))
    nodal = np.abs(at_nodes - _kirchhoff(nodes[inner][:, 2], bottom, top, q)).max()
    l2 = l2_error(result, mesh, lambda p: _kirchhoff(p[:, 2], bottom, top, q))
    return float(nodal), l2


# Measured on cells = 4, 8, 16 (both orders), ends 300 and 350 K, source 0 and
# 3e15 W/m^3 (a 50 K rise); the two rates are those of 4 -> 8 and 8 -> 16:
#   order 1, no source : nodal 1.86, 1.97; L2 2.000, 2.000
#   order 1, source    : nodal 1.63, 1.85; L2 1.996, 1.998
#   order 2, no source : nodal 2.98, 2.99; L2 2.79, 2.89
#   order 2, source    : nodal 3.01, 2.96; L2 2.81, 2.91
# Order 1 nodal error: the asymptote is 2 and the source's steeper profile is
# pre-asymptotic on the coarsest pair, so the first rate needs >= 1.5 and the
# last >= 1.75 (below 2.3); the L2 error sits on its asymptote (1.9 to 2.2).
# Order 2 L2: the asymptote is 3 and the rates climb to it from below
# (2.79 -> 2.89, 2.81 -> 2.91), so the first needs >= 2.7 and the last >= 2.85,
# both below 3.3; the nodal error's pre-asymptotic band is >= 2.8.
@pytest.mark.parametrize("q", [0.0, 3e15], ids=["no source", "uniform source"])
def test_the_kirchhoff_bar_at_order_1_converges_at_rate_2(tmp_path, q):
    errors = [_bar_errors(tmp_path, n, 1, (300.0, 350.0), q) for n in (4, 8, 16)]
    nodal = _rates([e[0] for e in errors])
    l2 = _rates([e[1] for e in errors])
    assert nodal[0] >= 1.5
    assert 1.75 <= nodal[1] <= 2.3
    assert all(1.9 <= r <= 2.2 for r in l2)


@pytest.mark.parametrize("q", [0.0, 3e15], ids=["no source", "uniform source"])
def test_the_kirchhoff_bar_at_order_2_converges_at_rate_3_in_l2(tmp_path, q):
    errors = [_bar_errors(tmp_path, n, 2, (300.0, 350.0), q) for n in (4, 8, 16)]
    l2 = _rates([e[1] for e in errors])
    assert 2.7 <= l2[0] <= 3.3
    assert 2.85 <= l2[1] <= 3.3
    assert all(r >= 2.8 for r in _rates([e[0] for e in errors]))


# --- V2 ---------------------------------------------------------------------------

AMPLITUDE, ALPHA, K_REF = 20.0, 5e-3, 148.0


def _mms_temperature(p):
    length = LENGTH * UM
    return T0 + AMPLITUDE * np.sin(np.pi * p[:, 0] / length) * np.sin(
        np.pi * p[:, 1] / length
    )


def _mms_source(p):
    """$q = -\\nabla\\cdot(k \\nabla T)$ for the linear law, W/m^3, at points ``p``."""
    length = LENGTH * UM
    kx = np.pi / length
    sx, cx = np.sin(kx * p[:, 0]), np.cos(kx * p[:, 0])
    sy, cy = np.sin(kx * p[:, 1]), np.cos(kx * p[:, 1])
    s = sx * sy
    laplacian = -2 * kx**2 * s
    gradient_squared = kx**2 * (cx**2 * sy**2 + sx**2 * cy**2)
    # k = k0 (1 + alpha A s): -div(k grad(A s)) = -k0 A [(1 + alpha A s) lap s
    #   + alpha A |grad s|^2]
    return (
        -K_REF
        * AMPLITUDE
        * (
            (1 + ALPHA * AMPLITUDE * s) * laplacian
            + ALPHA * AMPLITUDE * gradient_squared
        )
    )


def _mms_error(tmp_path, cells):
    # cubes of side LENGTH / cells: the box is LENGTH wide and one cell thick
    h = LENGTH / cells
    mesh = gfem.Mesh.from_gmsh(
        sm.write_msh22(
            tmp_path / f"mms{cells}.msh",
            sm.plate(LENGTH, LENGTH, (("bar", h),), (cells, cells, 1)),
        )
    )
    nodes = np.asarray(mesh.nodes)
    centroids = nodes[np.asarray(mesh.tetrahedra)].mean(axis=1)
    law = TL.linear(K_REF, ALPHA, reference_temperature=T0)
    model = gfem.Model(
        mesh,
        materials={"bar": gfem.Material(eps_r=1.0, thermal_conductivity=law)},
        boundaries=[gfem.FixedTemperature("side", temperature=T0)],
    )
    source = HeatSource(
        regions=("bar",), _kind="joule", _density=jnp.asarray(_mms_source(centroids))
    )
    result = gfem.solve(model, gfem.SteadyThermal(source), options=_direct(1))
    return l2_error(result, mesh, _mms_temperature)


# Measured L2 rates on h, h/2, h/4 (cells 4, 8, 16): 1.89, 1.96, climbing to the
# asymptote 2 from below, so the first needs >= 1.8 and the last >= 1.9.
def test_a_manufactured_solution_converges_at_rate_2_in_l2(tmp_path):
    errors = [_mms_error(tmp_path, n) for n in (4, 8, 16)]
    rates = _rates(errors)
    assert 1.8 <= rates[0] <= 2.2, (errors, rates)
    assert 1.9 <= rates[1] <= 2.2, (errors, rates)
