r"""A dispersive eigenmode solve returns the modes nearest its target, or warns.

The reference is every eigenvalue of the same discrete problem: a closed box of two
layers, one of them a law, on a mesh small enough for a dense solver. With the law's
polarization :math:`p = \chi(k) x` and its derivative :math:`q = k p` as unknowns,

.. math::

    \chi(k) = \frac{s}{k_0^2 - k^2 + i \gamma k}

makes :math:`K x = k^2 (\varepsilon_\infty M_1 x + M_1 p + \varepsilon_2 M_2 x)`
linear in :math:`k`, for a Lorentz term and, at :math:`k_0 = 0`, a Drude one. The
matrices are NGSolve's own, assembled here.
"""

import math
import warnings

import ngsolve as ngs
import numpy as np
import pytest
import scipy.constants as const
import scipy.linalg as sla
import structured_meshes as sm

import gfem
from gfem._eigen import search
from gfem._engine.mesh import to_ngsolve

GHZ = 1e9
A, B, D = 10.0, 8.0, 4.0  # mm, each layer D thick
CELLS = (4, 3, 2)
#: The two solvers' values of one mode, relative. Each comes from a dense or a refined
#: solve at round-off times the condition number of a mode, below 1e-10 on this mesh.
#: Neighbouring modes of these boxes lie 1e-4 or more apart.
SAME = 1e-6


def per_mm(hertz):
    return 2 * math.pi * hertz / const.c * 1e-3


class Box:
    """The box's mesh, and the dense eigenvalues of any law in its lower layer."""

    def __init__(self, directory):
        path = directory / "box.msh"
        sm.write_msh22(path, sm.plate(A, B, (("metal", D), ("air", D)), CELLS))
        self.mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
        mesh = to_ngsolve(self.mesh).mesh
        walls = "bottom|top|side"  # not the surface between the layers
        space = ngs.HCurl(mesh, order=1, type1=True, dirichlet=walls)
        u, v = space.TnT()
        free = np.array(list(space.FreeDofs()))

        def dense(form):
            matrix = ngs.BilinearForm(form).Assemble().mat
            rows, cols, values = matrix.COO()
            out = np.zeros((space.ndof, space.ndof))
            np.add.at(out, (np.array(rows), np.array(cols)), np.array(values))
            return out[np.ix_(free, free)]

        self.curl = dense(ngs.curl(u) * ngs.curl(v) * ngs.dx)
        self.law = dense(u * v * ngs.dx("metal"))
        self.air = dense(u * v * ngs.dx("air"))

    def model(self, law, air=1.0):
        return gfem.Model(
            self.mesh,
            materials={
                "metal": gfem.Material(eps_r=law),
                "air": gfem.Material(eps_r=air),
            },
            boundaries=[gfem.PEC(name) for name in ("bottom", "top", "side")],
        )

    def frequencies(self, eps_inf, strength, resonance, damping, air=1.0):
        """Every eigenvalue of positive real part (Hz), static ones left out.

        ``strength`` is s of the module's formula as a frequency, squared.
        """
        # the unit of k is the target's size, 1e10 Hz: it balances the blocks
        unit = per_mm(10 * GHZ)
        n, held = len(self.curl), np.flatnonzero(np.diag(self.law) > 0)
        m = len(held)
        s, k0, g = (
            strength / (100 * GHZ**2),
            resonance / (10 * GHZ),
            damping / (10 * GHZ),
        )
        mass = (eps_inf * self.law + air * self.air).astype(complex)
        part = self.law[:, held]
        stiff = self.curl / unit**2
        pick = np.eye(n)[held]
        size = 2 * n + 2 * m
        x, u, p, q = slice(0, n), slice(n, 2 * n), slice(2 * n, 2 * n + m), None
        q = slice(2 * n + m, size)
        # k x = u,  k p = q,  k q = k0^2 p + i g q - s x,  k mass u = K x - part (k q)
        out = np.zeros((size, size), complex)
        out[x, u] = np.eye(n)
        out[p, q] = np.eye(m)
        out[q, p] = k0**2 * np.eye(m)
        out[q, q] = 1j * g * np.eye(m)
        out[q, x] = -s * pick
        rhs = -part @ out[q]
        rhs[:, x] += stiff
        out[u] = np.linalg.solve(mass, rhs)
        f = sla.eigvals(out) * 10 * GHZ
        return f[f.real > 0.1 * GHZ]


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return Box(tmp_path_factory.mktemp("box"))


def drude(eps_inf, plasma, damping):
    """A Drude law and the ``strength, resonance, damping`` of the module's formula."""
    terms = [gfem.Drude(plasma_frequency=plasma * GHZ, damping=damping * GHZ)]
    law = gfem.PermittivityLaw(eps_inf=eps_inf, terms=terms)
    return law, (eps_inf, (plasma * GHZ) ** 2, 0.0, damping * GHZ)


def lorentz(eps_inf, strength, resonance, damping):
    """A Lorentz law and the same."""
    f0 = resonance * GHZ
    term = gfem.Lorentz(
        delta_eps=strength, resonance_frequency=f0, damping=damping * GHZ
    )
    law = gfem.PermittivityLaw(eps_inf=eps_inf, terms=[term])
    return law, (eps_inf, strength * f0**2, f0, damping * GHZ)


def nearest(box, formula, air, target, n_modes):
    """The ``n_modes`` modes nearest the target among the dense eigenvalues."""
    eps_inf, strength, resonance, damping = formula
    f = box.frequencies(eps_inf, strength, resonance, damping, air)
    eps = eps_inf + strength / (resonance**2 - f**2 + 1j * damping * f)
    # gradient fields at a zero of eps are no modes, nor is what decays within a period
    f = f[(abs(eps) > 1e-5 * eps_inf) & (f.real > 2 * f.imag)]
    return f[np.argsort(abs(f.real - target))][:n_modes]


def solve(box, law, air, target, n_modes):
    """The frequencies and the warnings on the modes."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        result = gfem.solve(
            box.model(law, air),
            gfem.Eigenmode(target=target, n_modes=n_modes),
            options=gfem.SolverOptions(order=1),
        )
    said = [w for w in said if issubclass(w.category, gfem.ModeCrowdWarning)]
    return np.asarray(result.omega) / (2 * math.pi), said


def assert_nearest(found, wanted):
    assert len(found) == len(wanted)
    found, wanted = np.sort_complex(found), np.sort_complex(wanted)
    np.testing.assert_allclose(found, wanted, rtol=SAME)


@pytest.mark.parametrize(
    ("law", "air", "target", "n_modes"),
    [
        # surface modes lie between the modes that a law frozen at the target gives
        (drude(1.85, 58.5, 0.061), 2.5, 14.07, 3),
        (drude(2.92, 33.1, 1.03), 2.5, 8.11, 5),
        # a target so low that static and relaxation fields lie nearer than any mode
        (drude(1.48, 40.4, 2.66), 1.0, 7.62, 4),
        # the modes that crowd below a resonance
        (lorentz(1.49, 0.20, 15.5, 0.087), 2.5, 15.68, 3),
        # the nearest mode decays 2.5 to 4.5 times as fast as the next one
        (lorentz(1.78, 1.2, 15.1, 4.46), 1.0, 20.6, 1),
        (drude(1.79, 39.7, 6.9), 2.5, 18.8, 1),
        (drude(1.79, 39.7, 6.9), 2.5, 18.8, 2),
    ],
)
def test_the_modes_nearest_the_target_among_a_crowd(box, law, air, target, n_modes):
    """None is left out, and the user is told that the mesh decides them."""
    law, formula = law
    found, said = solve(box, law, air, target * GHZ, n_modes)
    assert_nearest(found, nearest(box, formula, air, target * GHZ, n_modes))
    assert [w.category for w in said] == [gfem.ModeCrowdWarning]


@pytest.mark.parametrize(
    ("law", "air", "target", "n_modes"),
    [
        (lorentz(2.27, 1.42, 46.6, 0.298), 2.5, 15.43, 2),
        (lorentz(2.84, 0.04, 27.3, 1.964), 1.0, 13.40, 2),
        (lorentz(1.68, 2.26, 20.4, 0.528), 2.5, 6.59, 4),
    ],
)
def test_modes_away_from_any_crowd_give_no_warning(box, law, air, target, n_modes):
    law, formula = law
    found, said = solve(box, law, air, target * GHZ, n_modes)
    assert_nearest(found, nearest(box, formula, air, target * GHZ, n_modes))
    assert not said


def test_a_search_that_ends_before_it_has_looked_everywhere_says_so(box, monkeypatch):
    # the nearest mode decays so fast that the first list of pairs ends before it;
    # the modes returned are taken as ones that the mesh can follow
    monkeypatch.setattr(search, "_WIDER_ATTEMPTS", 0)
    monkeypatch.setattr(search.ModeSearch, "_crowded", lambda _self, _x: False)
    law, _ = lorentz(1.78, 1.2, 15.1, 4.46)
    _, said = solve(box, law, 1.0, 20.6 * GHZ, 1)
    assert "before it had looked everywhere" in str(said[0].message)


def test_a_loss_on_one_rank_is_every_ranks(box, monkeypatch):
    """Or one would bound the decay, and look less far than the others."""
    bounds = []
    decay = search.ModeSearch._fastest_decay

    def noted(self, op):
        bounds.append(decay(self, op))
        with monkeypatch.context() as patch:
            # as a rank is told when another has the loss
            patch.setattr(search._mpi, "agree_all", lambda _comm, **_: False)
            bounds.append(decay(self, op))
        return bounds[-2]

    monkeypatch.setattr(search.ModeSearch, "_fastest_decay", noted)
    law, _ = lorentz(2.27, 1.42, 46.6, 0.298)
    solve(box, law, 2.5, 15.43 * GHZ, 2)
    # the bound is the damping itself, in gfem's wavenumbers
    assert bounds[0] == pytest.approx(per_mm(0.298 * GHZ), rel=1e-6)
    assert bounds[1] == math.inf


def test_the_crowd_warning_names_the_point_where_surface_modes_accumulate(box):
    """That is where the law is minus its neighbour: fp / sqrt(eps_inf + eps)."""
    law, _ = drude(2.65, 25.1, 0.012)
    _, said = solve(box, law, 2.5, 13.53 * GHZ, 5)
    text = str(said[0].message)
    assert f"{25.1 / math.sqrt(2.65 + 2.5):.2f} GHz" in text
    assert "'metal'" in text
    assert "'air'" in text
    assert "Drude" in text
