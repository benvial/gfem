r"""Plasmonic port cases: layered slabs, their closed forms and start points.

The guide is a stack of layers along $x$ between PEC walls, one cell thick
along $y$ between PMC walls (the TM mode $H_y(x)$ does not depend on $y$) and
invariant along $z$; two wave ports sit at $z = 0$ and $z = L$.

The reference is the transfer matrix of the stack on $(H_y,\ H_y'/\varepsilon)$
between the two PEC walls, with
$k_j^2 = k_0^2(n^2 - \varepsilon_j)$ in layer $j$ of thickness $t_j$,

.. math::

    \begin{pmatrix} u \\ w \end{pmatrix} \leftarrow
    \begin{pmatrix} \cosh k_j t_j & \varepsilon_j\,\sinh(k_j t_j)/k_j \\
    k_j \sinh(k_j t_j)/\varepsilon_j & \cosh k_j t_j \end{pmatrix}
    \begin{pmatrix} u \\ w \end{pmatrix},
    \qquad (u, w)_0 = (1, 0),

so that $D(n) = w$ at the far wall vanishes on a bound mode (a PEC wall
makes $E_z \propto H_y'/\varepsilon$ vanish). The entries are even in $k_j$:
no square-root branch enters. The roots come from a complex Newton iteration
in double precision.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.constants
import scipy.optimize
import structured_meshes as sm

import gfem

C0 = scipy.constants.c
UM = 1e-6

#: Drude gold: plasma frequency 2.183e15 Hz (9.03 eV), damping 1.28e13 Hz.
GOLD = gfem.PermittivityLaw(
    eps_inf=1.0, terms=(gfem.Drude(plasma_frequency=2.183e15, damping=1.28e13),)
)
GLASS = 1.45**2
AIR = 1.0


class Layer(NamedTuple):
    """One layer of the stack, from the first PEC wall.

    Attributes:
        name: Region name of the layer's volume.
        material: Relative permittivity, a number or a `PermittivityLaw`.
        thickness: Thickness along $x$, in um.
        cells: Number of mesh cells across the thickness.
    """

    name: str
    material: complex | gfem.PermittivityLaw
    thickness: float
    cells: int


def _read_mesh(path: Path | None, name: str, structured) -> gfem.Mesh:
    """The mesh of a structured grid, written to ``path`` or to a temp dir.

    Without a ``path`` the file lives in a temporary directory that is removed
    once the mesh is read (the mesh holds its arrays, not the file).
    """
    if path is not None:
        sm.write_msh22(path, structured)
        return gfem.Mesh.from_gmsh(path, length_unit="um")
    with tempfile.TemporaryDirectory(prefix=f"plasmonic_{name}_") as directory:
        written = Path(directory) / f"{name}.msh"
        sm.write_msh22(written, structured)
        return gfem.Mesh.from_gmsh(written, length_unit="um")


MIM_50 = (
    Layer("gold", GOLD, 0.06, 3),
    Layer("air", AIR, 0.05, 2),
    Layer("gold", GOLD, 0.06, 3),
)
INTERFACE = (Layer("gold", GOLD, 0.06, 3), Layer("glass", GLASS, 0.4, 6))
FILM_20 = (
    Layer("glass", GLASS, 0.3, 5),
    Layer("gold", GOLD, 0.02, 2),
    Layer("glass", GLASS, 0.3, 5),
)
LENGTH = 0.3  # um
NZ = 6


def eps_of(material, f: float) -> complex:
    """Relative permittivity of a number or a law at ``f``."""
    return complex(material(f)) if callable(material) else complex(material)


# --- closed forms ----------------------------------------------------------------


def _transfer(layers, f: float, n2: complex) -> tuple[complex, float]:
    """``(D, scale)``: the far-wall $w$ and the size of the terms that cancel in it."""
    k0 = 2 * math.pi * f / C0 * UM  # per um
    u, w = 1.0 + 0j, 0.0 + 0j
    scale = 1.0
    for layer in layers:
        eps = eps_of(layer.material, f)
        t = layer.thickness
        k = np.sqrt(k0**2 * (n2 - eps) + 0j)
        kt = k * t
        ch = np.cosh(kt)
        shk = t if abs(kt) < 1e-8 else np.sinh(kt) / k
        a, b = k**2 * shk / eps * u, ch * w
        u, w = ch * u + eps * shk * w, a + b
        scale = abs(a) + abs(b)
    return complex(w), float(scale)


def dispersion(layers, f: float, n: complex) -> complex:
    r"""$D(n)$ of the stack at ``f`` (Hz); zero at a bound TM mode of index ``n``."""
    return _transfer(layers, f, complex(n) ** 2)[0]


def _relative_residual(layers, f: float, n2: complex) -> float:
    d, scale = _transfer(layers, f, n2)
    return abs(d) / scale


def closed_form(layers, f: float, guess: complex) -> complex:
    r"""The index $n$ (Re $n > 0$) of the bound mode near ``guess``, in double.

    Newton in $n^2$ with a central-difference slope (relative step $10^{-6}$).

    Raises:
        RuntimeError: The relative residual is not below $10^{-12}$ after 50 steps.
    """
    n2 = complex(guess) ** 2
    for _ in range(50):
        if _relative_residual(layers, f, n2) < 1e-14:
            break
        h = 1e-6 * max(abs(n2), 1.0)
        slope = (_transfer(layers, f, n2 + h)[0] - _transfer(layers, f, n2 - h)[0]) / (
            2 * h
        )
        n2 -= _transfer(layers, f, n2)[0] / slope
    residual = _relative_residual(layers, f, n2)
    if not residual < 1e-12:
        raise RuntimeError(
            f"closed_form: relative residual {residual:.2e} after 50 steps"
            f" at {f:.4g} Hz"
        )
    n = complex(np.sqrt(n2 + 0j))
    return n if n.real > 0 else -n


def closed_form_ng(layers, f: float, n: complex) -> complex:
    r"""$n_g = \partial_f (f n) = n + f\,\partial_f n$ at the root ``n``, implicitly.

    $\partial_f n = -\partial_f D / \partial_n D$, both partials by a central
    difference of the double-precision $D$ with relative step $10^{-6}$.
    """
    hn = 1e-6 * abs(n)
    hf = 1e-6 * f
    d_n = (dispersion(layers, f, n + hn) - dispersion(layers, f, n - hn)) / (2 * hn)
    d_f = (dispersion(layers, f + hf, n) - dispersion(layers, f - hf, n)) / (2 * hf)
    return n - f * d_f / d_n  # dn/df = -d_f / d_n


# --- semi-infinite forms (start points) -----------------------------------------


def _kappa(n: complex, eps: complex, k0: float) -> complex:
    k = k0 * np.sqrt(n * n - eps + 0j)
    return k if k.real > 0 else -k


def slab_n(eps_c, eps_s, t, k0, *, parity, guess) -> complex:
    r"""Root of the TM slab relation: core $\varepsilon_c$, $t$, in $\varepsilon_s$.

    ``even``: $\varepsilon_s k_c \tanh(k_c t/2) + \varepsilon_c k_s = 0$;
    ``odd``: $\varepsilon_s k_c + \varepsilon_c k_s \tanh(k_c t/2) = 0$.
    A metal-insulator-metal gap plasmon has a dielectric core and is even;
    the short-range film mode has a metal core and is odd, the long-range
    one even. ``k0`` in 1/length of ``t``. NaN if no root.
    """

    def relation(n):
        kc, ks = _kappa(n, eps_c, k0), _kappa(n, eps_s, k0)
        th = np.tanh(kc * t / 2)
        if parity == "even":
            return eps_s * kc * th + eps_c * ks
        return eps_s * kc + eps_c * ks * th

    try:
        n = scipy.optimize.newton(relation, complex(guess), tol=1e-15, maxiter=200)
    except RuntimeError:
        return complex("nan")
    scale = (abs(eps_c) + abs(eps_s)) * k0 * abs(n)
    return complex(n) if abs(relation(n)) < 1e-8 * scale else complex("nan")


def spp_n(ed: complex, em: complex) -> complex:
    r"""Surface plasmon index.

    $n^2 = \varepsilon_d\varepsilon_m/(\varepsilon_d+\varepsilon_m)$ for the dielectric
    ``ed`` and the metal ``em``.
    """
    n = np.sqrt(ed * em / (ed + em) + 0j)
    return complex(n if n.real > 0 else -n)


def mim_n(ed: complex, em: complex, d: float, k0: float) -> complex:
    r"""Gap plasmon of a dielectric gap $d$ between two half-spaces of metal.

    The thin-gap fixed point $k_d^2 = 2\varepsilon_d k_m/(|\varepsilon_m| d)$
    seeds the root.
    """
    ed_re = complex(ed).real
    n2 = max(ed_re, abs((ed * em / (ed + em)).real))
    for _ in range(20):
        km = k0 * math.sqrt(n2 + abs(em.real))
        n2 = ed_re + 2 * ed_re * km / (abs(em.real) * d) / k0**2
    g = math.sqrt(max(n2, abs((ed * em / (ed + em)).real)))
    n = slab_n(ed, em, d, k0, parity="even", guess=complex(g, -0.01 * g))
    return n if np.isfinite(n) else complex(g, 0.0)


def imi_sr_n(em: complex, ed: complex, t: float, k0: float) -> complex:
    r"""Short-range (odd) mode of a metal film $t$ in a dielectric."""
    kd = 2 * ed.real / (abs(em.real) * t)
    g = math.sqrt(ed.real + (kd / k0) ** 2)
    return slab_n(em, ed, t, k0, parity="odd", guess=complex(g, -0.01 * g))


def imi_lr_n(em: complex, ed: complex, t: float, k0: float) -> complex:
    r"""Long-range (even) mode of a metal film $t$ in a dielectric."""
    g = math.sqrt(ed.real) * 1.0005
    return slab_n(em, ed, t, k0, parity="even", guess=complex(g, -1e-4))


# --- the slab model --------------------------------------------------------------


def layered_slab(
    layers,
    length: float = LENGTH,
    nz: int = NZ,
    *,
    width: float = 0.05,
    absorbing: str | None = None,
    voltage_layer: str | None = None,
    cut_layer: str | None = None,
    cut_wall: str = "PEC",
    path: str | Path | None = None,
) -> gfem.Model:
    """A `gfem.Model` of the stack, wave ports ``p1`` ($z = 0$), ``p2`` ($z = L$).

    Args:
        layers: The `Layer` stack from the first $x$ face; its regions are named
            after the layers (same-name layers share a material).
        length: Guide length $L$, um.
        nz: Cells along $z$.
        width: Thickness along $y$, um.
        absorbing: ``"min"`` or ``"max"``: that $x$ face is a first-order
            `gfem.Absorbing` surface instead of PEC.
        voltage_layer: Name of a layer: both ports get a voltage path across
            it at $y = 0$ (the first layer of that name).
        cut_layer: Name of a layer: the mesh starts at its mid-plane, keeps its
            upper half and the layers after it, and the model has a
            `gfem.SymmetryPlane` ``("x", cut_wall)`` there (its cells must be
            even).
        cut_wall: The wall of that plane, ``"PEC"`` or ``"PMC"``.
        path: Mesh file; a temporary one by default (nothing is written under
            the repo).
    """
    layers = list(layers)
    if cut_layer is not None:
        i = [lay.name for lay in layers].index(cut_layer)
        if layers[i].cells % 2:
            raise ValueError(f"cut layer {cut_layer!r} needs an even number of cells")
        if absorbing == "min":
            raise ValueError("the cut face cannot be absorbing")
        layers = [
            layers[i]._replace(
                thickness=layers[i].thickness / 2, cells=layers[i].cells // 2
            ),
            *layers[i + 1 :],
        ]
    xs = [np.zeros(1)]
    bounds = {}
    x0 = 0.0
    for lay in layers:
        xs.append(x0 + np.linspace(0, lay.thickness, lay.cells + 1)[1:])
        bounds.setdefault(lay.name, (x0, x0 + lay.thickness))
        x0 += lay.thickness
    tops = np.cumsum([lay.thickness for lay in layers])
    edges = (np.concatenate(xs), np.array([0.0, width]), np.linspace(0, length, nz + 1))
    tol = 1e-9
    x_end = x0

    def volume(c):
        return layers[min(int(np.searchsorted(tops, c[0])), len(layers) - 1)].name

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - length) < tol:
            return "port2"
        if abs(c[0]) < tol:
            face = "" if cut_layer is not None else "pec"
            return "abc" if absorbing == "min" else face
        if abs(c[0] - x_end) < tol:
            return "abc" if absorbing == "max" else "pec"
        return "pmc" if min(abs(c[1]), abs(c[1] - width)) < tol else ""

    mesh = _read_mesh(path, "slab", sm.structured(edges, volume, surface))
    materials = {lay.name: gfem.Material(eps_r=lay.material) for lay in layers}
    boundaries = [gfem.PEC("pec"), gfem.PMC("pmc")]
    if absorbing is not None:
        boundaries.append(gfem.Absorbing("abc"))
    zs = (0.0, length * UM)
    if voltage_layer is None:
        paths = [None, None]
    else:
        lo, hi = bounds[voltage_layer]
        paths = [((lo * UM, 0.0, z), (hi * UM, 0.0, z)) for z in zs]
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=boundaries,
        ports=[
            gfem.WavePort("p1", "port1", voltage_path=paths[0]),
            gfem.WavePort("p2", "port2", voltage_path=paths[1]),
        ],
        symmetry_planes=(
            gfem.SymmetryPlane("x", cut_wall) if cut_layer is not None else ()
        ),
    )


# --- a 2D section: a slot in a metal film ---------------------------------------


def _graded(a: float, b: float, h0: float, ratio: float, hmax: float) -> np.ndarray:
    """Points from ``a`` to ``b``: spacing ``h0`` at ``a``, times ``ratio`` to ``hmax``.

    The spacings are scaled to land on ``b``; ``b < a`` grades downward.
    """
    length = abs(b - a)
    steps, total, h = [], 0.0, h0
    while total < length - 1e-12:
        steps.append(h)
        total += h
        h = min(h * ratio, hmax)
    x = np.concatenate([[0.0], np.cumsum(steps) * length / total])
    return a + np.sign(b - a) * x


def slot_slab(
    slot: float = 0.03,
    film: float = 0.1,
    box: float = 1.0,
    *,
    path: str | Path | None = None,
) -> gfem.Model:
    r"""A slot ``slot`` um wide in a gold film ``film`` um thick on glass, air above.

    The cross-section is the square $[-\mathrm{box}, \mathrm{box}]^2$ um
    ($x$ across the slot, $y$ up; glass for $y < 0$) in PEC walls, one cell
    thick along $z$ (0.01 um): a wave port ``p1`` at $z = 0$, ``p2`` at the far
    face. The mesh is coarse (about 5k unknowns at order 2): 3 cells across
    the slot, 4 through the film, graded from 10 nm at the gold faces.
    """
    h0, top = 0.01, 0.3  # um: cell size at the metal, largest cell
    core_x = np.linspace(-slot / 2, slot / 2, 4)
    right = _graded(slot / 2, box, h0, 1.8, top)
    xs = np.unique(np.round(np.concatenate([-right[::-1], core_x, right]), 9))
    core_y = np.linspace(0.0, film, 5)
    above = _graded(film, box, h0, 1.8, top)
    below = _graded(0.0, -box, h0, 1.8, top)
    ys = np.unique(np.round(np.concatenate([below, core_y, above]), 9))
    zs = np.array([0.0, 0.01])
    tol = 1e-9

    def volume(c):
        if c[1] < 0:
            return "glass"
        return "gold" if c[1] < film and abs(c[0]) > slot / 2 else "air"

    def surface(c):
        if abs(c[2]) < tol:
            return "port1"
        if abs(c[2] - zs[-1]) < tol:
            return "port2"
        if abs(abs(c[0]) - box) < tol or abs(abs(c[1]) - box) < tol:
            return "pec"
        return ""

    mesh = _read_mesh(path, "slot", sm.structured((xs, ys, zs), volume, surface))
    return gfem.Model(
        mesh,
        materials={
            "gold": gfem.Material(eps_r=GOLD),
            "glass": gfem.Material(eps_r=GLASS),
            "air": gfem.Material(eps_r=AIR),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


# --- the 2D line guide -----------------------------------------------------------


def layered_line(
    layers,
    length: float = LENGTH,
    ny: int = NZ,
    *,
    refine: int = 1,
    absorbing: str | None = None,
    mirror: bool = False,
    path: str | Path | None = None,
) -> gfem.Model:
    r"""The stack of `layered_slab` as a 2D model: line ports ``p1``, ``p2``.

    The layers run along $x$ from the first PEC line, the guide along $y$ from
    the line port ``p1`` ($y = 0$) to ``p2`` ($y = L$). Its Hz mode $H_z(x)$
    solves the same 1D problem as the slab's TM mode $H_y(x)$ (PEC is the
    natural end of Hz), so `closed_form` is its reference too.

    Args:
        layers: The `Layer` stack from the first $x$ line.
        length: Guide length $L$, um.
        ny: Cells along $y$.
        refine: Each cell (of the layers and along $y$) split into this many.
        absorbing: ``"min"`` or ``"max"``: that $x$ line is a first-order
            `gfem.Absorbing` line instead of PEC.
        mirror: The first $x$ line is left untagged by a boundary (a natural
            PMC end for $H_z$), the mirror plane of a symmetric stack.
        path: Mesh file; a temporary one by default.
    """
    layers = list(layers)
    xs = [np.zeros(1)]
    x0 = 0.0
    for lay in layers:
        xs.append(x0 + np.linspace(0, lay.thickness, lay.cells * refine + 1)[1:])
        x0 += lay.thickness
    x = np.concatenate(xs)
    y = np.linspace(0, length, ny * refine + 1)
    tops = np.cumsum([lay.thickness for lay in layers])
    nx = len(x)
    nodes = np.stack(
        [np.tile(x, len(y)), np.repeat(y, nx), np.zeros(nx * len(y))], axis=1
    )

    def nid(i, j):
        return i + j * nx

    tris, names = [], []
    for j in range(len(y) - 1):
        for i in range(nx - 1):
            xc = 0.5 * (x[i] + x[i + 1])
            name = layers[min(int(np.searchsorted(tops, xc)), len(layers) - 1)].name
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
            names += [name, name]
    lo = "abc" if absorbing == "min" else "sym" if mirror else "pec"
    hi = "abc" if absorbing == "max" else "pec"
    segs, seg_names = [], []
    for i in range(nx - 1):
        segs += [
            (nid(i, 0), nid(i + 1, 0)),
            (nid(i + 1, len(y) - 1), nid(i, len(y) - 1)),
        ]
        seg_names += ["port1", "port2"]
    for j in range(len(y) - 1):
        segs += [(nid(0, j + 1), nid(0, j)), (nid(nx - 1, j), nid(nx - 1, j + 1))]
        seg_names += [lo, hi]
    mesh = _read_mesh(
        path, "line", (nodes, np.array(tris), names, np.array(segs), seg_names)
    )
    materials = {lay.name: gfem.Material(eps_r=lay.material) for lay in layers}
    boundaries = [gfem.PEC("pec")] if "pec" in (lo, hi) else []
    if absorbing is not None:
        boundaries.append(gfem.Absorbing("abc"))
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=boundaries,
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
