"""The port plan of a split model under `jax.grad`, `jax.jit` and lumped ports.

The plan ranks the wave ports' modes from values (a traced leaf is read through
`jax.lax.stop_gradient`), but it keeps only discrete data: the ports of the
sectors and the borrowed leads are the traced model's own objects with their
rank substituted, so that a traced port value still reaches the solve.
Everything checked here is an identity or a refusal: no tolerance.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import Tracer
from symmetry_cases import (
    F,
    line_eigen_mesh,
    line_eigen_model,
    plate_mesh,
    split_plate_model,
)

import gfem
from gfem import _split
from gfem._engine import wave_ports
from gfem._sweep import port_mode

OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")


@pytest.fixture(scope="module")
def ghost(tmp_path_factory):
    """The x-split plate whose end ports are cut: a sector borrows their leads."""
    path = tmp_path_factory.mktemp("plan") / "half.msh"
    return split_plate_model(
        plate_mesh(path, half_x=True, side=True), (BOTH_X,), side=True
    )


def _with_offset(model, offset):
    first, *rest = model.ports
    return model.replace(ports=[dataclasses.replace(first, offset=offset), *rest])


def test_the_plan_of_a_traced_model_holds_the_traced_ports_with_their_rank(ghost):
    checked = []

    def loss(scale):
        # the checks run inside the trace: a tracer must not outlive it
        model = _with_offset(ghost, scale * 1e-7)
        plan = _split.plan_ports(model, gfem.Driven(F[:1]), options=OPTIONS)
        traced = model.ports[0].offset
        assert isinstance(traced, Tracer)
        held = [p for ports in plan.ports.values() for p in ports if p.name == "p1"]
        for port in held:
            # the offset leaf is the traced model's own, the mode is the rank
            assert port.offset is traced
            assert port.mode == plan.home["p1"][1]
        leads = [lead for borrowed in plan.leads.values() for _, lead, _ in borrowed]
        for lead in leads:
            source = next(p for p in model.ports if p.name == lead.name)
            if isinstance(source.offset, Tracer):
                assert lead.offset is source.offset  # not a host copy's value
            else:
                assert lead.offset == source.offset
            assert lead.mode == plan.home[lead.name][1]
        checked.append((len(held), len(leads)))
        return scale

    jax.grad(loss)(jnp.asarray(1.0))
    held, leads = checked[0]
    assert held >= 1  # the plan keeps p1 in a sector
    assert leads >= 1  # and the sector without the leads borrows one


def test_a_staged_port_section_input_is_refused_before_any_port_solve(
    ghost, monkeypatch
):
    def fail(*_args, **_kwargs):
        raise AssertionError("a port eigensolve ran")

    monkeypatch.setattr(port_mode, "lowest_modes", fail)
    monkeypatch.setattr(wave_ports, "_with_ghost", fail)

    def staged(frequency):
        return _split.plan_ports(
            ghost, gfem.Driven(jnp.reshape(frequency, (1,))), options=OPTIONS
        )

    with pytest.raises(NotImplementedError) as error:
        jax.jit(staged)(F[0])
    message = str(error.value)
    for word in ("jax.jit", "jax.vmap", "stop_gradient", "wall"):
        assert word in message


def test_a_staged_value_no_port_section_reads_is_not_refused(ghost):
    # the frequency is concrete, a design off the port faces is staged
    def staged(scale):
        field = gfem.MaterialField.uniform("block", ghost.materials["block"])
        eps = scale * jnp.asarray(field.eps_r)
        model = ghost.with_material("block", dataclasses.replace(field, eps_r=eps))
        plan = _split.plan_ports(model, gfem.Driven(F[:1]), options=OPTIONS)
        return jnp.asarray(float(len(plan.leads)))

    assert float(jax.jit(staged)(jnp.asarray(1.0))) == 2.0


def test_a_lumped_only_split_reads_no_frequency(tmp_path):
    mesh = line_eigen_mesh(tmp_path / "half.msh", ends=True, half=True)
    planes = (gfem.SymmetryPlane("y", "both", position=1e-3),)
    model = line_eigen_model(mesh, planes, impedance=100.0)

    class NoFrequency:
        polarization = None

        @property
        def frequency(self):
            raise AssertionError("the frequency was read")

    plan = _split.plan_ports(model, NoFrequency(), options=OPTIONS)
    assert plan.leads == dict.fromkeys(plan.leads, ())
    assert set(plan.home) == {"p1", "p2"}
    assert np.all([isinstance(p, gfem.LumpedPort) for p in model.ports])
