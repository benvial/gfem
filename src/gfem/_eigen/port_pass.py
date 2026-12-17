r"""The wave ports' own derivative in an eigenmode gradient.

The eigenvalue condition holds the wave port term
:math:`P(k) = \gamma_0(k) M_T + U C(k) U^\mathsf{T}`, which reads the port
mode and so the materials and laws of the regions on the port face. The
eigenmode rule's pairs differentiate the 3D operator at the fixed term; this
pass adds :math:`\operatorname{Re}\,\operatorname{tr}\,L^\mathsf{T}
(\partial P/\partial p) R` for each pair :math:`(L, R)` the rule folded
(a cluster's :math:`(-(c/s)\,\bar c\,Y,\ X G^{-1})`, a mode-field output's
:math:`(2\lambda, x)`), at the complex eigenvalue :math:`k`.

It runs the driven port pass's pieces (`gfem._engine.port_pass`) with every
cotangent of the S matrix, :math:`\gamma` and the impedance set to zero, so
that only the Robin and modal-correction terms of the pairing remain. The
port's modes at the complex :math:`k` are the held term's, polished on the
full pencil (`gfem._engine.port_term.PortTerm.exact_modes`). They are used
unnormalized: :math:`W` and :math:`\gamma_0` do not change when a mode is
rescaled by a complex factor, so there is no normalization pullback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.constants

from gfem._engine.port_mode_adjoint import pencil_cotangent
from gfem._engine.port_mode_sensitivity import (
    SectionCotangents,
    SectionKernel,
    section_inputs,
)
from gfem._engine.port_pass import FaceForms, add_laws, pullback_row
from gfem._engine.port_rows import ModeValues, RowInputs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gfem._engine.port_term import PortTerm
    from gfem._engine.sensitivity import Integrated

__all__ = ["PortColumns", "eigen_port_pass"]

#: One pair ``(k, left, right)`` on the solve space: the eigenvalue's
#: wavenumber per file unit, and the columns :math:`L`, :math:`R`.
PortColumns = tuple[complex, np.ndarray, np.ndarray]


def eigen_port_pass(
    model,
    terms: Sequence[PortTerm],
    columns: Sequence[PortColumns],
    *,
    explicit: bool,
) -> tuple[list[Integrated], dict[tuple, float]]:
    r"""The port term's design derivative for the folded pairs.

    Args:
        model: The model.
        terms: The held wave port terms to differentiate.
        columns: The pairs ``(k, L, R)``: ``L`` and ``R`` are ``(ndof, w)``
            (or ``(ndof,)``) columns of the eigen solve space.
        explicit: Whether permeabilities are wanted (the :math:`\nu`
            cotangents of the coupling and Robin forms).

    Returns:
        The owner integrals (`Integrated`), and the law-parameter, sheet-fill
        and impedance cotangents by input kind.
    """
    items: list[Integrated] = []
    kinds: dict[tuple, float] = {}
    n_tets = len(model.mesh.volume_elements)
    # the pairs of one wavenumber (a cluster's omega and its mode-field
    # outputs' pairs share it) are one pairing with stacked columns: the
    # modes, the forms and the pullback are built once per wavenumber
    by_k: dict[complex, list[tuple[np.ndarray, np.ndarray]]] = {}
    for wavenumber, l_cols, r_cols in columns:
        by_k.setdefault(complex(wavenumber), []).append(
            (
                np.asarray(l_cols).reshape(len(l_cols), -1),
                np.asarray(r_cols).reshape(len(r_cols), -1),
            )
        )
    for term in terms:
        space = term.modes
        section = space.section
        n_modes = len(term.ports)
        kernel = SectionKernel(space, 1.0)
        # the cotangents of every wavenumber, summed: one set of owner
        # integrals per term, not one dense integral per pair
        total = SectionCotangents.zeros(section)
        for k, pairs in by_k.items():
            left = np.hstack([p[0] for p in pairs])
            right = np.hstack([p[1] for p in pairs])
            # pairing sign of the driven pass: the adjoint trace is -T^T L
            adjoint = -term.trace.gather(left, space.n_t)
            solution = term.trace.gather(right, space.n_t)
            # read-only: the backward never enriches the held term's basis
            value = term.at(k, enrich=False)
            a, b = space.pencil.at(k)  # ty: ignore[invalid-argument-type]
            tangential = np.asarray(space.free) < space.n_t
            field = np.zeros((len(space.free), n_modes), complex)
            gamma = np.zeros(n_modes, complex)
            exact = term.exact_modes(k, (a, b))
            for m, (x, _, g, _) in enumerate(exact):
                field[:, m] = np.where(tangential, x / g, x)
                gamma[m] = g
            omega = k * scipy.constants.c / section.scale
            forms = FaceForms.of(space, lead=value.lead, excited=[-1] * n_modes).at(
                omega
            )
            row = RowInputs(
                omega=omega,
                adjoint=adjoint,
                solution=solution,
                weights=np.zeros((n_modes, left.shape[1]), complex),
                gamma=np.zeros(n_modes, complex),
                impedance=np.zeros(n_modes, complex),
            )
            modes = ModeValues(
                field,
                gamma,
                np.full(n_modes, complex(np.nan, np.nan)),
                np.ones(n_modes),
            )
            bars = pullback_row(forms, modes, row, explicit=explicit)
            triples = []
            for m, (x, lam, g, factor) in enumerate(exact):
                bar = bars.field[:, m]
                x_bar = np.where(tangential, bar / g, bar)
                g_bar = bars.gamma[m] - np.sum(np.where(tangential, bar * x / g**2, 0))
                q = pencil_cotangent(
                    a,
                    b,
                    lam,
                    x,
                    lam_bar=g_bar / (2 * g),
                    x_bar=x_bar,
                    factor=factor,
                    who=f"WavePort {term.ports[m].name!r}",
                )
                triples.append((q, x, lam))
            at_k = kernel.at(k)
            cot = at_k.cotangents(triples)
            if explicit:
                cot.add(at_k.explicit(bars.pairs))
            # a law's derivative is taken at this wavenumber's frequency
            add_laws(kinds, section, cot, omega)
            total.add(cot)
        item, found = section_inputs(model, section, total, n_tets)
        items.append(item)
        for kind, v in found.items():
            kinds[kind] = kinds.get(kind, 0.0) + v
    return items, kinds
