r"""The characteristic impedance of the Hz mode of a line port, in ohm metre.

An Hz line mode has :math:`H_z = u` and the in-plane electric field
:math:`\mathbf E = \frac{i}{\omega\varepsilon_0\varepsilon_r}(\gamma u\,\hat t +
u'\,\hat n)`, so along the line only :math:`E_t` enters a voltage,

.. math::

    V = \frac{i\gamma}{\omega\varepsilon_0}\int_a^b\frac{u}{\varepsilon_r}\,\mathrm dt,
    \quad I' = H_z(p), \quad
    P' = -\frac{i\gamma}{2\omega\varepsilon_0}
    \int\frac{|u|^2}{\varepsilon_r}\,\mathrm dt,

with :math:`V` in V, :math:`I'` in A/m (the current per metre of depth) and
:math:`P'` in W/m, so :math:`Z'` is in :math:`\Omega\cdot\mathrm m`.

One kernel serves a concrete and a traced mode. The mode's values at the path's
points come from `PortModeField.at`, which reads a traced DOF vector in JAX.
:math:`\varepsilon_r` is read from the solve's own section for a concrete mode
and, for a traced one, in JAX from the model the mode was solved on, so a
traced material differentiates through the :math:`1/\varepsilon_r` of the
functionals as well as through the mode.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const
from jax.interpreters import partial_eval

from gfem._checks import check_fixed
from gfem._sweep.port_paths import PLANE_TOLERANCE as _PLANE
from gfem.errors import NonDifferentiableError

if TYPE_CHECKING:
    from gfem.results import PortModeField, PortModeResult

__all__ = ["line_impedance"]

# A cut of the voltage path at a segment end closer than this to a piece's end
# (relative to the line's length) is not made: the piece would be a sliver at
# the round-off of the plane check, 1e-5 of the length, far above it.
_SLIVER = 1e-9


def _path(value: Any, what: str, *, points: int | None) -> np.ndarray:
    """A fixed, finite ``(n, 2)`` path, m: ``points`` of them, or two or more."""
    check_fixed(value, f"{what} must be fixed numbers")
    path = np.asarray(value, dtype=float)
    if points == 1 and path.shape == (2,):
        path = path[None]
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or (len(path) != 1 if points == 1 else len(path) < 2)
    ):
        want = (
            "one point (m), a 2-vector on the port's line"
            if points == 1
            else "two or more points (m), each a 2-vector on the port's line"
        )
        raise ValueError(
            f"{what} must be {want} (the mode of a line port has no third "
            f"coordinate), got shape {path.shape}."
        )
    if not np.isfinite(path).all():
        raise ValueError(f"{what} must hold finite numbers.")
    return path


def _on_line(section: Any, path: np.ndarray, what: str, name: str) -> np.ndarray:
    """The coordinates along the line of ``path``, local units, checked on it."""
    along, dist = section.to_local(path)
    tol = _PLANE * section.diameter
    ends = (float(section.points.min()), float(section.points.max()))
    if (
        (np.abs(dist) > tol).any()
        or (along < ends[0] - tol).any()
        or (along > ends[1] + tol).any()
    ):
        raise ValueError(
            f"{what} of port {name!r} leaves the port's line: give points (m) on "
            "the line, inside its segment."
        )
    return along


def _segment_of(section: Any, along: np.ndarray, what: str, name: str) -> np.ndarray:
    """The segment of the section holding each coordinate along the line."""
    nodes = section.points[np.asarray(section.segments)]
    low, high = nodes.min(axis=1), nodes.max(axis=1)
    tol = _PLANE * section.diameter
    inside = (low[None] - tol <= along[:, None]) & (along[:, None] <= high[None] + tol)
    if not inside.any(axis=1).all():
        raise ValueError(
            f"{what} of port {name!r} passes where the line has no segment."
        )
    return np.argmax(inside, axis=1)


def _voltage_rule(
    section: Any, along: np.ndarray, order: int, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Points (local), weights (m, signed) and segments of the voltage path's rule.

    The path is cut at the section's nodes it crosses, and each piece takes a
    Gauss-Legendre rule of ``order + 1`` points: exact for the polynomial of
    degree ``order`` that :math:`u` is on a segment of constant
    :math:`\varepsilon_r`.
    """
    x, w = np.polynomial.legendre.leggauss(order + 1)
    cuts = np.sort(section.points)
    sliver = _SLIVER * section.diameter
    ts, ws = [], []
    for a, b in itertools.pairwise(along):
        low, high = min(a, b), max(a, b)
        inner = cuts[(cuts > low + sliver) & (cuts < high - sliver)]
        edges = np.concatenate([[low], inner, [high]])
        for lo, hi in itertools.pairwise(edges):
            ts.append((hi - lo) / 2 * x + (hi + lo) / 2)
            ws.append(np.sign(b - a) * (hi - lo) / 2 * w * section.scale)
    if not ts:
        raise ValueError(f"voltage_path of port {name!r} has zero length.")
    t, wt = np.concatenate(ts), np.concatenate(ws)
    return t, wt, _segment_of(section, t, "voltage_path", name)


def _refuse(mode: Any, field: Any, section: Any) -> None:
    """The refusals of what a line impedance does not read yet."""
    if section.images > 1:
        raise NotImplementedError(
            "characteristic_impedance: the line section of port "
            f"{mode.port!r} is cut by symmetry planes, and mirroring a path onto "
            "its meshed part needs a parity rule per polarization. Solve the full "
            "line without the planes."
        )
    if field._bend is not None or section.bend is not None:  # noqa: SLF001
        raise NotImplementedError(
            "characteristic_impedance: the line port "
            f"{mode.port!r} is bent, and the bend's metric enters its electric "
            "field and its power. Read the impedance of a straight line port."
        )


def _staged(*values: Any) -> bool:
    return any(
        isinstance(leaf, partial_eval.DynamicJaxprTracer)
        for value in values
        for leaf in jax.tree.leaves(value)
    )


def line_impedance(
    mode: PortModeResult,
    field: PortModeField,
    voltage_path: Any,
    current_path: Any,
) -> jax.Array:
    r"""`gfem.characteristic_impedance` of an Hz line mode, :math:`\Omega\,\mathrm m`.

    Raises:
        NotImplementedError: The line is cut by symmetry planes or bent.
        TypeError: The mode was solved inside `jax.jit`.
        ValueError: A path is not 2-vectors on the line, or ``current_path`` is
            not one point.
        NonDifferentiableError: The mode is traced by the node coordinates.
    """
    from gfem._mode_overlap import _section_permittivity
    from gfem._sweep.port_paths import impedance

    volts_path = (
        None
        if voltage_path is None
        else _path(voltage_path, "voltage_path", points=None)
    )
    amps_path = (
        None if current_path is None else _path(current_path, "current_path", points=1)
    )
    traced = field._vector is not None  # noqa: SLF001
    if traced:
        if _staged(field._vector, mode.gamma):  # noqa: SLF001
            raise TypeError(
                "characteristic_impedance reads a port mode solved inside "
                "jax.jit at points it cannot locate there: call it outside jit."
            )
        if field._traced_nodes:  # noqa: SLF001
            raise NonDifferentiableError(
                "characteristic_impedance does not differentiate by the node "
                "coordinates: the mode's line integrals read the segments at their "
                "values. Differentiate by the materials, or wrap the node "
                "coordinates in jax.lax.stop_gradient."
            )
        locate = field._locate  # noqa: SLF001
        if locate is None or field._permittivity is None:  # noqa: SLF001
            raise NonDifferentiableError(
                "characteristic_impedance is not available for this traced port mode."
            )
        space: Any = locate(point_read=True)
    else:
        space = field._space  # noqa: SLF001
    section = space.section
    _refuse(mode, field, section)

    frequency = np.atleast_1d(np.asarray(mode.frequency, float))
    omega = jnp.asarray(2 * math.pi * frequency)
    gamma = jnp.atleast_1d(jnp.asarray(mode.gamma, complex))

    def read(element: np.ndarray, points: np.ndarray) -> Any:
        if traced:
            assert field._permittivity is not None  # noqa: S101, SLF001
            return field._permittivity(frequency, element, points)  # noqa: SLF001
        return jnp.asarray(_section_permittivity(section, frequency, element, points))

    volts = amps = None
    if volts_path is not None:
        along = _on_line(section, volts_path, "voltage_path", mode.port)
        t, weights, segment = _voltage_rule(section, along, space.order, mode.port)
        points = section.to_global(t)
        u = jnp.asarray(field.at(points))
        eps = read(segment, points)
        volts = (
            1j
            * gamma
            / (omega * const.epsilon_0)
            * jnp.sum(jnp.asarray(weights) * u / eps, axis=-1)
        )
    if amps_path is not None:
        along = _on_line(section, amps_path, "current_path", mode.port)
        _segment_of(section, along, "current_path", mode.port)
        amps = jnp.asarray(field.at(amps_path))[:, 0]
    power = None
    if volts is None or amps is None:
        power = _power(field, space, read, omega, gamma, traced=traced)
    return impedance(jnp, volts, amps, power)


def _power(
    field: Any, space: Any, read: Any, omega: Any, gamma: Any, *, traced: bool
) -> Any:
    r"""The mode's complex power per metre :math:`P'`, W/m, ``(n_freq,)``.

    A concrete mode's is the number its normalization used (`LineReduction.power`
    on the basis and coordinates); a traced mode's is the sum of
    :math:`|u|^2/\varepsilon_r` in JAX over the rule the normalization sums on
    (degree :math:`2p`, the one a layer grid's density is read at), so a layer grid
    beside the line weighs the power as the solve's own does.
    """
    from gfem._engine.line_mode import LineReduction
    from gfem._mode_overlap import _columns

    if not traced:
        basis = field._basis[space.free]  # noqa: SLF001
        coords = field._coords  # noqa: SLF001
        scale = space.section.scale
        red = LineReduction(space, basis)
        return jnp.asarray(
            np.array(
                [
                    red.power(c, complex(g) * scale, float(w))
                    for c, g, w in zip(
                        coords, np.asarray(gamma), np.asarray(omega), strict=True
                    )
                ]
            )
        )
    cols = _columns(space, -space.order)
    n_el, n_q = cols.measure.shape
    assert cols.line_points is not None  # noqa: S101 - a line's columns
    vector = jnp.asarray(field._vector)  # noqa: SLF001
    picked = vector[:, cols.dofs]
    u = jnp.einsum("eqk,fek->feq", cols.weights[:, :, 0, :], picked)
    eps = read(np.repeat(np.arange(n_el), n_q), cols.line_points.reshape(-1, 2))
    eps = eps.reshape(len(eps), n_el, n_q)
    quad = jnp.sum(jnp.asarray(cols.measure) * jnp.abs(u) ** 2 / eps, axis=(1, 2))
    return -1j * gamma / (2 * omega * const.epsilon_0) * quad
