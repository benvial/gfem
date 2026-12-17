r"""The slowest bound plasmon a port section's geometry suggests at one frequency.

A triangle is a metal at $f$ where $\operatorname{Re}\varepsilon_{nn}(f) \le 0$.
An interface edge is shared by a metal and a non-metal triangle; its unit
normal $\hat n$ points into the dielectric. From each interface edge's midpoint
a ray runs along $+\hat n$ (into the dielectric) and one along $-\hat n$ (into
the metal), each to the nearest edge that faces the ray's edge: unit normals
anti-parallel within 45 degrees, $\hat n_i\cdot\hat n_j < -0.7$.

- The dielectric ray stops at an interface edge at distance $d$ (a gap $d$
  between two metal surfaces) or at a perfectly conducting edge at distance
  $s$, whose normal points into the section: the wall is the mirror plane of
  the gap's even mode, a gap $d = 2s$.
- The metal ray stops at an interface edge at distance $t$, a metal film $t$
  thick; conducting edges are not film ends. An edge of the section on a PMC
  symmetry plane, at $s$ from the interface, is the mirror plane of the
  film's odd mode: a film $t = 2s$.

The estimate is the largest $\operatorname{Re} n^2$ among, for each distinct
metal permittivity $\varepsilon_m$ at an interface and with $\varepsilon_d$
the largest real part of a dielectric permittivity beside the metal (a bound:
a denser dielectric slows every plasmon), the modes of three slabs with
$k_{d,m} = \sqrt{n^2 - \varepsilon_{d,m}}$ (principal root, units of $k_0$):

- the surface plasmon of one interface,
  $n^2 = \varepsilon_d\varepsilon_m/(\varepsilon_d+\varepsilon_m)$;
- the even gap plasmon of the narrowest gap $d$,
  $\varepsilon_m k_d\tanh(k_0 k_d d/2) + \varepsilon_d k_m = 0$;
- the odd (short-range) plasmon of the thinnest film $t$,
  $\varepsilon_d k_m + \varepsilon_m k_d\tanh(k_0 k_m t/2) = 0$.

Both slab modes are bound and slower than the surface plasmon; a root that is
not, or that Newton does not reach, is left out.

A line port's section (Hz) is the one-dimensional case: segments play the
triangles and the nodes between a metal and a non-metal segment the
interface edges, with $\hat n = \pm\hat t$ into the dielectric. Every ray
runs along the line, so the next interface along it faces it and the
distances are exact: the gap and the film are lengths of dielectric and
metal between two interfaces, a PEC end at $s$ past the last interface
is a gap $d = 2s$, and a PMC end inside a metal, at $s$ from its interface,
is a film $t = 2s$ (the mirror plane of the odd mode, $H_z = 0$).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import scipy.constants

from gfem._line_section import LineSection
from gfem._port_section import PortSection, shared_edges
from gfem._symmetry import is_pec, is_split

__all__ = ["PlasmonEstimate", "plasmon_estimate"]

#: Facing edges: unit normals anti-parallel within 45 degrees.
_FACING = -0.7
#: Newton on a slab relation: at most this many steps ...
_NEWTON_STEPS = 50
#: ... to a step below this fraction of the root.
_NEWTON_STEP = 1e-12
#: A slab root is kept down to this fraction below the surface plasmon's
#: $\operatorname{Re} n^2$: a root that equals it up to round-off.
_SLOWER = 1e-9
#: Above this $\operatorname{Re}(k_0 k L)$ at the surface plasmon (the gap's
#: $k_d d$, the film's $k_m t$: the argument of $\tanh$, doubled),
#: $1 - \tanh(k_0 k L/2) \approx 2e^{-k_0 k L} < 0.04$ and the surface plasmon
#: is a closer start than the thin-slab limit.
_WIDE = 4.0
#: Ray-segment hits accept this much round-off of the segment's ends.
_ENDS = 1e-9
#: Ray-target pairs per block of the vectorized intersection (bounds its memory).
_BLOCK = 2**21


@dataclasses.dataclass(frozen=True)
class PlasmonEstimate:
    r"""The plasmon estimate of a section with a metal at one frequency.

    Attributes:
        n2: The largest $\operatorname{Re} n^2$ of the candidates, or ``None``
            when no metal binds a surface plasmon beside the densest dielectric
            that touches metal.
        gap: The narrowest dielectric gap between facing metal surfaces (or
            twice a metal's distance to a facing conducting wall), in the
            section's local unit; ``None`` without one.
        film: The thinnest metal film between facing interfaces, in the
            section's local unit; ``None`` without one.
    """

    n2: complex | None
    gap: float | None
    film: float | None


def plasmon_estimate(
    section: PortSection | LineSection, frequency: float
) -> PlasmonEstimate | None:
    r"""The plasmon estimate of ``section`` at ``frequency`` (Hz).

    ``None`` when no triangle (or segment) is a metal at ``frequency``.
    Lengths are in the section's local unit (``section.scale`` metres); the
    slab relations use $k_0 = 2\pi f\,\mathrm{scale}/c$.
    """
    if isinstance(section, LineSection):
        found = _line_geometry(section, frequency)
    else:
        found = _plane_geometry(section, frequency)
    if found is None:
        return None
    if isinstance(found, PlasmonEstimate):
        return found
    gap, film, ed, metals = found
    k0 = 2 * math.pi * frequency * section.scale / scipy.constants.c
    candidates = [
        n2
        for em in np.unique(metals)
        for n2 in _candidates(complex(ed), complex(em), k0, gap, film)
    ]
    n2 = max(candidates, key=lambda q: q.real) if candidates else None
    return PlasmonEstimate(n2, gap, film)


#: What a section's geometry gives the estimate: the narrowest gap and the
#: thinnest film (or ``None``), the largest dielectric permittivity beside a
#: metal and the metals' permittivities at an interface.
_Geometry = tuple[float | None, float | None, float, np.ndarray]


def _plane_geometry(
    section: PortSection, frequency: float
) -> _Geometry | PlasmonEstimate | None:
    """A 3D port section's rays.

    ``None`` without a metal, an empty estimate without an interface.
    """
    eps_tt, eps_nn = section.eps_at(frequency)
    eps_nn = np.asarray(eps_nn, complex)
    metal = eps_nn.real <= 0
    if not metal.any():
        return None
    found = _geometry(section, metal)
    if found is None:
        return PlasmonEstimate(None, None, None)
    metal_side, dielectric_side, gap, film = found
    ed = _largest_permittivity(
        np.asarray(eps_tt)[dielectric_side], eps_nn[dielectric_side]
    )
    return gap, film, ed, eps_nn[metal_side]


def _line_geometry(
    section: LineSection, frequency: float
) -> _Geometry | PlasmonEstimate | None:
    """A line section's rays, along the line: as `_plane_geometry`."""
    eps = np.asarray(section.eps_at(frequency), complex)
    metal = eps.real <= 0
    if not metal.any():
        return None
    # the segments in order along the line; neighbours share a node
    t = np.asarray(section.points, float)[np.asarray(section.segments)]
    order = np.argsort(t.mean(axis=1), kind="stable")
    lo, hi = t[order].min(axis=1), t[order].max(axis=1)
    metal_o = metal[order]
    cross = np.flatnonzero(metal_o[1:] != metal_o[:-1])
    if not len(cross):
        return PlasmonEstimate(None, None, None)
    at = hi[cross]  # the node between segments cross and cross + 1
    # +1 where the dielectric lies at larger t
    normal = np.where(metal_o[cross], 1.0, -1.0)
    metal_side = order[np.where(metal_o[cross], cross, cross + 1)]
    dielectric_side = order[np.where(metal_o[cross], cross + 1, cross)]
    # the next interface along +t and along -t (inf past the last one)
    ahead = np.append(np.diff(at), np.inf)
    behind = np.insert(np.diff(at), 0, np.inf)
    gaps = np.where(normal > 0, ahead, behind)
    films = np.where(normal > 0, behind, ahead)
    # a PEC end mirrors the gap's even mode: past the last interface, $d = 2s$
    kinds = section.end_kinds
    first, last = 0, len(at) - 1
    if normal[first] < 0 and kinds[0] == "pec":
        gaps[first] = 2 * (at[first] - lo[0])
    if normal[last] > 0 and kinds[1] == "pec":
        gaps[last] = 2 * (hi[-1] - at[last])
    # a PMC end inside a metal mirrors the film's short-range mode: $H_z = 0$ there
    # keeps the Hz-odd mode: the metal's end at $s$ is a film $t = 2s$
    if normal[first] > 0 and kinds[0] == "pmc":
        films[first] = 2 * (at[first] - lo[0])
    if normal[last] < 0 and kinds[1] == "pmc":
        films[last] = 2 * (hi[-1] - at[last])
    ed = float(eps[dielectric_side].real.max())
    return _narrowest(gaps), _narrowest(films), ed, eps[metal_side]


def _narrowest(lengths: np.ndarray) -> float | None:
    return float(lengths.min()) if np.isfinite(lengths).any() else None


def _geometry(section: PortSection, metal: np.ndarray):
    r"""``(metal_side, dielectric_side, gap, film)`` of ``section``'s metal mask.

    The rays read the mesh and the mask only, so every frequency of a sweep
    that leaves the mask unchanged (an admitted grid does not cross
    $\operatorname{Re}\varepsilon = 0$) shares one search: it is kept on the
    section, by mask. ``None`` where the mask has no interface edge.
    """
    cache = section._plasmon_geometry  # noqa: SLF001
    key = metal.tobytes()
    if key not in cache:
        cache[key] = _search_geometry(section, metal)
    return cache[key]


def _search_geometry(section: PortSection, metal: np.ndarray):
    """The interface triangles and the narrowest gap and film (`_geometry`)."""
    points = np.asarray(section.points, float)
    triangles = np.asarray(section.triangles, np.int64)
    edges, metal_side, dielectric_side = _interface_edges(triangles, metal)
    if not len(edges):
        return None
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    mid = (a + b) / 2
    normal = _normals(a, b, _centroids(points, triangles[dielectric_side]) - mid)
    interfaces = (a, b, normal)
    to_metal = _ray(mid, normal, 1.0, interfaces)
    to_wall = _ray(mid, normal, 1.0, _pec_targets(section, points, triangles))
    # the nearer target ends the ray: a wall at $s$ mirrors a gap $2s$
    gaps = np.where(to_metal <= to_wall, to_metal, 2 * to_wall)
    to_film = _ray(mid, normal, -1.0, interfaces)
    # a PMC symmetry plane inside the metal mirrors the film's odd mode: 2 s
    to_mirror = _ray(mid, normal, -1.0, _pmc_targets(section, points, triangles))
    films = np.where(to_film <= to_mirror, to_film, 2 * to_mirror)
    return metal_side, dielectric_side, _narrowest(gaps), _narrowest(films)


# --- geometry -------------------------------------------------------------------


def _edge_keys(triangles: np.ndarray, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle side's sorted node pair and its key, side ``3 t + k``."""
    sides = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    return sides, sides[:, 0] * (n_points + 1) + sides[:, 1]


def _interface_edges(triangles: np.ndarray, metal: np.ndarray):
    """Node pairs of the edges between a metal and a non-metal triangle.

    Returns ``(edges, metal_side, dielectric_side)``: the pairs and the two
    triangles beside each.
    """
    first, second, sides = shared_edges(triangles)
    cross = metal[first] != metal[second]
    first, second = first[cross], second[cross]
    metal_side = np.where(metal[first], first, second)
    dielectric_side = np.where(metal[first], second, first)
    return sides[cross], metal_side, dielectric_side


def _centroids(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    return points[triangles].mean(axis=1)


def _normals(a: np.ndarray, b: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """Unit normals of the segments ``a``-``b`` on the side of ``toward``."""
    tangent = b - a
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    flip = np.einsum("ij,ij->i", toward, normal) < 0
    normal[flip] *= -1
    return normal


def _pec_targets(section: PortSection, points: np.ndarray, triangles: np.ndarray):
    """Conducting edges as ray targets: ends and a normal into each triangle beside.

    An edge inside the section (a conducting sheet) faces both its triangles.
    """
    pec = np.sort(np.asarray(section.pec_edges, np.int64).reshape(-1, 2), axis=1)
    _, keys = _edge_keys(triangles, len(points))
    pec_keys = pec[:, 0] * (len(points) + 1) + pec[:, 1]
    sides = np.flatnonzero(np.isin(keys, pec_keys))
    owner = sides // 3
    k = sides % 3
    a = points[triangles[owner, k]]
    b = points[triangles[owner, (k + 1) % 3]]
    normal = _normals(a, b, _centroids(points, triangles[owner]) - (a + b) / 2)
    return a, b, normal


def _pmc_targets(section: PortSection, points: np.ndarray, triangles: np.ndarray):
    """The section's edges on a PMC symmetry plane, with a normal out of the section.

    The normal points away from the metal behind it, as the normal of the
    interface that ends a film on its other side.

    Boundary edges (one triangle) whose two nodes lie on a plane of the model
    with the wall PMC: the symmetry planes are not conducting edges, so the
    metal rays would not see them. Planes with the wall ``"both"`` are not
    targets (the section is solved per sector).
    """
    planes = [
        p for p, _ in section.symmetry_planes if not is_split(p) and not is_pec(p)
    ]
    if not planes:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2))
    _, keys = _edge_keys(triangles, len(points))
    once = np.unique(keys, return_counts=True)
    boundary = np.flatnonzero(np.isin(keys, once[0][once[1] == 1]))
    owner, k = boundary // 3, boundary % 3
    a = points[triangles[owner, k]]
    b = points[triangles[owner, (k + 1) % 3]]
    axes = {"x": 0, "y": 1, "z": 2}
    ends = section.to_global(np.concatenate([a, b]))
    on = np.zeros(len(a), bool)
    for plane in planes:
        d = np.abs(ends[:, axes[plane.axis]] - plane.position).reshape(2, -1)
        # a node's position is exact to round-off of its coordinate (m)
        on |= (d <= 1e-9 * section.scale * np.ptp(points)).all(axis=0)
    normal = -_normals(a, b, _centroids(points, triangles[owner]) - (a + b) / 2)
    return a[on], b[on], normal[on]


def _ray(start: np.ndarray, normal: np.ndarray, sign: float, targets) -> np.ndarray:
    r"""Distance from each ``start`` along ``sign * normal`` to its nearest target.

    ``targets`` is ``(a, b, target_normal)``: segments ``a``-``b`` and their
    unit normals $\hat m_j$. ``normal`` is the unit normal $\hat n_i$ of the
    ray's own edge; segment $j$ faces it when $\hat n_i\cdot\hat m_j < -0.7$.
    With $r = \pm\hat n_i$ the hit solves $p + s r = a + w u$, $s > 0$,
    $0 \le w \le 1$. ``inf`` where no facing segment is hit.
    """
    a, b, target_normal = targets
    distance = np.full(len(start), np.inf)
    if not len(a):
        return distance
    u = b - a
    block = max(1, _BLOCK // len(a))
    for lo in range(0, len(start), block):
        p, n = start[lo : lo + block], normal[lo : lo + block]
        r = sign * n
        den = r[:, None, 0] * u[None, :, 1] - r[:, None, 1] * u[None, :, 0]
        ax = a[None, :, 0] - p[:, None, 0]
        ay = a[None, :, 1] - p[:, None, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (ax * u[None, :, 1] - ay * u[None, :, 0]) / den
            w = (ax * r[:, None, 1] - ay * r[:, None, 0]) / den
        facing = n @ target_normal.T < _FACING
        hit = facing & (s > 0) & (w >= -_ENDS) & (w <= 1 + _ENDS)
        distance[lo : lo + block] = np.where(hit, s, np.inf).min(axis=1)
    return distance


# --- the slab modes -------------------------------------------------------------


def _largest_permittivity(eps_tt: np.ndarray, eps_nn: np.ndarray) -> float:
    """The largest real part of a principal permittivity of the triangles."""
    tt = eps_tt.real
    in_plane = np.linalg.eigvalsh((tt + np.swapaxes(tt, 1, 2)) / 2).max()
    return float(max(in_plane, eps_nn.real.max()))


def _candidates(ed: complex, em: complex, k0: float, gap, film) -> list[complex]:
    r"""The $n^2$ of the surface, gap and film plasmons of the metal ``em``.

    Empty when $\operatorname{Re}(\varepsilon_d + \varepsilon_m) \ge 0$: no
    surface plasmon is bound there.
    """
    if (ed + em).real >= 0:
        return []
    spp = ed * em / (ed + em)
    found = [spp]
    if gap is not None:
        found.append(_gap_plasmon(ed, em, k0 * gap, spp))
    if film is not None:
        found.append(_film_plasmon(ed, em, k0 * film, spp))
    return [
        n2
        for n2 in found
        if n2 is not None and _bound(n2, ed, em) and n2.real >= spp.real * (1 - _SLOWER)
    ]


def _bound(n2: complex, ed: complex, em: complex) -> bool:
    r"""Whether ``n2`` decays into both media: slower than the dielectric's light line.

    :math:`\mathrm{Re}\,n^2 > \mathrm{Re}\,\varepsilon_d` (the principal
    roots' real parts alone would pass a root with a negative-real
    :math:`n^2 - \varepsilon_d` off the real axis), and
    :math:`\mathrm{Re}\,k_{d,m} > 0`.
    """
    return bool(
        n2.real > ed.real and np.sqrt(n2 - ed).real > 0 and np.sqrt(n2 - em).real > 0
    )


def _gap_plasmon(ed: complex, em: complex, x: float, spp: complex) -> complex | None:
    r"""Root of $\varepsilon_m k_d\tanh(k_d x/2) + \varepsilon_d k_m = 0$, $x = k_0 d$.

    The start is the thin-gap limit $\tanh(z)\approx z$,
    $k_d^2 = -2\varepsilon_d k_m/(\varepsilon_m x)$ (a quadratic in $k_d^2$
    with $k_m^2 = k_d^2 + \varepsilon_d - \varepsilon_m$), or the surface
    plasmon where its $\operatorname{Re}(k_d x) > 4$.
    """

    def relation(n2: complex) -> tuple[complex, complex]:
        kd, km = np.sqrt(n2 - ed), np.sqrt(n2 - em)
        th = np.tanh(kd * x / 2)
        value = em * kd * th + ed * km
        slope = em * (th + kd * (1 - th * th) * x / 2) / (2 * kd) + ed / (2 * km)
        return value, slope

    if (np.sqrt(spp - ed) * x).real > _WIDE:
        return _newton(relation, spp)
    a = -2 * ed / (em * x)
    kd2 = (a * a + np.sqrt(a**4 + 4 * a * a * (ed - em))) / 2
    return _newton(relation, ed + kd2)


def _film_plasmon(ed: complex, em: complex, x: float, spp: complex) -> complex | None:
    r"""Root of $\varepsilon_d k_m + \varepsilon_m k_d\tanh(k_m x/2) = 0$, $x = k_0 t$.

    The start is the thin-film limit $k_d = -2\varepsilon_d/(\varepsilon_m x)$,
    or the surface plasmon where its $\operatorname{Re}(k_m x) > 4$.
    """

    def relation(n2: complex) -> tuple[complex, complex]:
        kd, km = np.sqrt(n2 - ed), np.sqrt(n2 - em)
        th = np.tanh(km * x / 2)
        value = ed * km + em * kd * th
        slope = ed / (2 * km) + em * (th / (2 * kd) + kd * (1 - th * th) * x / (4 * km))
        return value, slope

    if (np.sqrt(spp - em) * x).real > _WIDE:
        return _newton(relation, spp)
    kd = -2 * ed / (em * x)
    return _newton(relation, ed + kd * kd)


def _newton(relation, n2: complex) -> complex | None:
    """Complex Newton from ``n2``; ``None`` if it does not settle."""
    for _ in range(_NEWTON_STEPS):
        value, slope = relation(n2)
        step = value / slope
        if not np.isfinite(step):
            return None
        n2 = complex(n2 - step)
        if abs(step) <= _NEWTON_STEP * abs(n2):
            return n2
    return None
