"""The p-multigrid on periodic, Bloch and Floquet models."""

import math

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import periodic_cases as pc
import pytest
from preconditioners import count_iterations

import gfem
from gfem._engine import driven
from gfem._engine.domain import hcurl_space
from gfem._engine.mesh import to_ngsolve
from gfem._engine.system_operator import _in_the_operator
from gfem._linalg import pmg, pmg_estimate

# GMRES stops at the relative preconditioned residual tau; the port functional
# is then off by kappa_eff * tau * |S| with |S| <= 1 and kappa_eff ~ 1 (worst
# measured 0.9 tau). 10 tau leaves an 11-fold margin for round-off of the
# factorizations, which differ between MKL, UMFPACK and Accelerate.
TOL = 10 * gfem.SolverOptions().tolerance


OBLIQUE = pc.G_OBLIQUE


def _options(solver, order=2):
    return gfem.SolverOptions(order=order, linear_solver=solver, threads=1)


def _pmg_vs_direct(model, problem, order=2):
    """S of ``pmg_gmres`` and of ``direct``, and the GMRES iterations of the former."""
    ref = gfem.solve(model, problem, options=_options("direct", order))
    out = gfem.solve(model, problem, options=_options("pmg_gmres", order))
    return np.asarray(out.s.values), np.asarray(ref.s.values), out.sweep.iterations


# -- slice 1: the direct set on the identified topology ----------------------


def _case(name, tmp_path):
    if name == "c1":
        return pc.c1(pc.c1_mesh(tmp_path, (8, 1, 1)))
    if name == "c2":
        return pc.c2(pc.c2_mesh(tmp_path, (2, 2, 1)))
    if name == "c4":
        return pc.c4(pc.c4_mesh(tmp_path, (2, 2, 2)))
    return pc.f1(pc.f1_mesh(tmp_path))


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("name", ["c1", "c2", "c4", "f1"])
def test_the_direct_set_counts_the_identified_space(name, order, tmp_path):
    model = _case(name, tmp_path)
    built = to_ngsolve(model.mesh, model._periodic)
    # no Dirichlet DOFs: the count is the built set's size
    space = hcurl_space(model, built, order, periodic=True)
    pairs = tuple((p.first_nodes, p.second_nodes) for p in model._periodic)
    nodes = np.asarray(model.mesh.nodes)
    tets = model.mesh.tetrahedra[built.cell_order]

    count = pmg.direct_set_count(nodes, tets, order, None, pairs)
    plain = pmg.direct_set_count(nodes, tets, order)
    # the size check inside direct_set raises unless the identified DOF count is ndof
    built_set = pmg.direct_set(
        space, nodes, tets, np.arange(len(tets)), None, pairs=pairs
    )

    assert built_set.dofs.NumSet() == count.direct
    # Whitney DOFs are the periodic order-0 space's, and come first
    order0 = ngs.Compress(
        ngs.Periodic(ngs.HCurl(built.mesh, order=0, type1=True, complex=True))
    )
    assert count.whitney == order0.ndof
    assert all(built_set.dofs[i] for i in range(count.whitney))
    assert count.whitney < plain.whitney
    assert count.direct < plain.direct


# -- slice 2: merged seam stars ----------------------------------------------


def test_the_stars_of_identified_vertices_are_one_block(tmp_path):
    model = pc.c1(pc.c1_mesh(tmp_path, (8, 1, 1)))
    built = to_ngsolve(model.mesh, model._periodic)
    space = hcurl_space(model, built, 2, periodic=True)
    free = np.ones(space.ndof, dtype=bool)
    pairs = tuple((p.first_nodes, p.second_nodes) for p in model._periodic)

    apart = pmg.vertex_stars(space, free)
    merged = pmg.vertex_stars(space, free, pairs)

    nv = built.mesh.nv
    classes = len(set(pmg._tie_labels(nv, pairs)))
    assert len(apart) == nv
    assert len(merged) == classes < nv
    # the union of the stars is unchanged
    assert {d for b in apart for d in b} == {d for b in merged for d in b}


# G has two pairs: with half stars at its seams the V-cycle takes 24-28
# iterations per column, merged 2-12, against 7-15 with walls instead of pairs.
@pytest.mark.filterwarnings(OBLIQUE)
def test_a_cell_with_two_pairs_iterates_as_with_walls(tmp_path, monkeypatch):
    base = pc.g(pc.g_mesh(tmp_path))
    walls = base.replace(
        boundaries=[b for b in base.boundaries if not isinstance(b, gfem.Periodic)]
    )
    problem = gfem.Driven(list(pc.G_FREQUENCIES))
    its = count_iterations(monkeypatch)

    its.clear()
    s, ref, _ = _pmg_vs_direct(base, problem)
    pairs = list(its)
    its.clear()
    gfem.solve(walls, problem, options=_options("pmg_gmres"))
    # a seam smoothed whole costs no more than two extra iterations over walls
    assert max(pairs) <= max(its) + 2
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)


# -- slice 3: the general (Bloch) operator -----------------------------------


def test_a_general_operator_has_dense_blocks_and_no_symmetric_copy(
    tmp_path, monkeypatch
):
    model = pc.c1(pc.c1_mesh(tmp_path, (8, 2, 2)))
    problem = gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K)
    built = []
    init = pmg.VCycle.__init__

    def spy(self, form, symmetric, blocks, *args, **kwargs):
        init(self, form, symmetric, blocks, *args, **kwargs)
        sizes = np.array([len(b) for b in blocks], dtype=np.int64)
        built.append((symmetric, self._band, 16 * int((sizes**2).sum())))

    monkeypatch.setattr(pmg.VCycle, "__init__", spy)
    gfem.solve(model, problem, options=_options("pmg_gmres"))
    ((symmetric, band, dense),) = built
    assert symmetric is None
    assert band == dense  # 16 sum n_b^2, complex entries


@pytest.mark.parametrize("order", [2, 3])
def test_bloch_matches_direct_and_iterates_as_the_plain_cell(
    order, tmp_path, monkeypatch
):
    cells = {2: (24, 3, 2), 3: (16, 2, 2)}[order]
    model = pc.c1(pc.c1_mesh(tmp_path, cells))
    its = count_iterations(monkeypatch)

    plain = gfem.Driven(pc.C1_FREQUENCY)
    its.clear()
    _pmg_vs_direct(model, plain, order)
    plain_its = list(its)
    its.clear()
    bloch = gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K)
    s, ref, _ = _pmg_vs_direct(model, bloch, order)
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)
    assert abs(max(its) - max(plain_its)) <= 1


def test_the_direct_level_of_a_general_operator_is_never_sparse_cholesky(
    tmp_path, monkeypatch
):
    model = pc.c1(pc.c1_mesh(tmp_path, (8, 1, 1)))
    problem = gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K)
    used = []
    inverse = ngs.BaseMatrix.Inverse

    def spy(self, *args, **kwargs):
        used.append(kwargs.get("inverse"))
        return inverse(self, *args, **kwargs)

    monkeypatch.setattr(pmg, "pardiso_inverse", lambda *_, **__: None)
    monkeypatch.setattr(ngs.BaseMatrix, "Inverse", spy, raising=False)
    gfem.solve(model, problem, options=_options("pmg_gmres"))
    assert "umfpack" in used
    assert "sparsecholesky" not in used


# -- slice 4: the refusals are lifted, and auto may pick pmg ------------------


def test_a_periodic_model_solves_on_pmg(tmp_path):
    model = pc.c1(pc.c1_mesh(tmp_path, (16, 1, 1)))
    s, ref, _ = _pmg_vs_direct(model, gfem.Driven(pc.C1_FREQUENCY))
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)


def test_a_bloch_model_solves_on_pmg(tmp_path):
    model = pc.c1(pc.c1_mesh(tmp_path, (16, 1, 1)))
    problem = gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K)
    s, ref, _ = _pmg_vs_direct(model, problem)
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)


def test_a_floquet_model_solves_on_pmg(tmp_path):
    model = pc.f1(pc.f1_mesh(tmp_path))
    problem = gfem.Driven(pc.F1_FREQUENCY, excite=["R_TE", "R_TM"])
    s, ref, _ = _pmg_vs_direct(model, problem)
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)


def test_a_general_estimate_is_one_and_a_half_c_p_and_two_c_d():
    kw = {"direct": 3000, "whitney": 1000, "order": 2, "in_flight": 1}
    plain = pmg_estimate(10_000, **kw)
    general = pmg_estimate(10_000, general=True, **kw)
    cp, cd = 8 * 2**10, 48 * 2**10
    assert plain == cp * 10_000 + cd * 2000
    assert general == (cp * 3 // 2) * 10_000 + 2 * cd * 2000


@pytest.mark.parametrize("bloch", [False, True])
def test_auto_picks_pmg_for_a_periodic_model_past_the_budget(
    bloch, tmp_path, monkeypatch
):
    model = pc.c1(pc.c1_mesh(tmp_path, (16, 1, 1)))
    problem = gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K if bloch else None)
    monkeypatch.setattr(driven, "default_retain_memory", lambda: 1)
    rule = driven.DrivenRule(model, problem, gfem.SolverOptions(threads=1))
    assert rule.linear.kind == "pmg_gmres"


# -- slice 5: Floquet terms inside the Krylov operator ------------------------


def _term(*, infinite=None, row_scaled=True):
    return type("T", (), {"infinite": infinite, "row_scaled": row_scaled})()


def _base(kind):
    return type("B", (), {"kind": kind, "takes_update": True})()


def test_pmg_takes_row_scaled_floquet_terms_but_not_infinite_ones():
    assert _in_the_operator(_base("pmg_gmres"), _term())
    assert not _in_the_operator(_base("bddc_gmres"), _term())
    assert _in_the_operator(_base("bddc_gmres"), _term(row_scaled=False))
    assert not _in_the_operator(_base("pmg_gmres"), _term(infinite=np.array([True])))


@pytest.mark.parametrize("oblique", [False, True], ids=["normal", "oblique"])
def test_floquet_ports_enter_the_krylov_operator_of_pmg(oblique, tmp_path, monkeypatch):
    model = pc.f1(pc.f1_mesh(tmp_path))
    f = pc.F1_FREQUENCY
    k = (
        model.bloch_wave_vector(
            "z_max", f, theta=math.radians(40.0), phi=math.radians(30.0)
        )
        if oblique
        else None
    )
    problem = gfem.Driven([f], excite=["R_TE", "R_TM"], wave_vector=k)
    its = count_iterations(monkeypatch)
    s, ref, _ = _pmg_vs_direct(model, problem)
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)
    # two excitation columns on pmg; Woodbury would add one per port row
    # (22 or 26 columns on this cell)
    assert len(its) == 2


@pytest.mark.filterwarnings("ignore::gfem.UnrequestedOrderWarning")
def test_floquet_orders_of_a_grating_oblique_match_direct(tmp_path, monkeypatch):
    model = pc.f2(pc.f2_mesh(tmp_path, (4, 2, 2, 2, 2)))
    f = pc.F1_FREQUENCY
    k = model.bloch_wave_vector("z_max", f, theta=math.radians(20.0), phi=0.0)
    problem = gfem.Driven([f], excite=["R0,0_TE", "R0,0_TM"], wave_vector=k)
    its = count_iterations(monkeypatch)
    s, ref, _ = _pmg_vs_direct(model, problem)
    np.testing.assert_allclose(s, ref, rtol=0, atol=TOL)
    assert len(its) == 2


# -- slice 6: gradients ------------------------------------------------------


@pytest.mark.parametrize("bloch", [False, True], ids=["periodic", "bloch"])
@pytest.mark.filterwarnings(OBLIQUE)
def test_gradients_through_pmg_match_direct(bloch, tmp_path):
    jax.config.update("jax_enable_x64", True)
    mesh = pc.g_mesh(tmp_path)
    n = len(mesh.elements("core")) + len(mesh.elements("sub"))
    eps0 = jnp.asarray(np.random.default_rng(3).uniform(2.0, 5.0, n) * (1 - 0.02j))
    weights = jnp.array([1.0, 2.0])
    problem = gfem.Driven(
        list(pc.G_FREQUENCIES), wave_vector=pc.G_K if bloch else None, excite=["p1"]
    )

    def grad(solver):
        def objective(e):
            s = gfem.solve(
                pc.g(mesh, eps_r=e), problem, options=_options(solver)
            ).s.values
            return jnp.sum(jnp.abs(s[..., 0]) ** 2 * weights[:, None])

        value, vjp = jax.vjp(objective, eps0)
        return float(value), np.asarray(vjp(jnp.ones_like(value))[0])

    (v_d, g_d), (v_p, g_p) = grad("direct"), grad("pmg_gmres")
    # gradient and value inherit the solve error tau through one forward and one
    # adjoint solve; measured 5.5e-8 relative, so 10 tau bounds them
    assert abs(v_p - v_d) <= TOL * abs(v_d)
    assert np.abs(g_p - g_d).max() <= TOL * np.abs(g_d).max()


# -- across ranks: the rank-0 direct level of a general operator ---------------


def test_the_rank_0_direct_level_of_a_general_operator_is_an_lu(monkeypatch):
    from gfem._linalg import pmg_ranks

    monkeypatch.setattr(pmg_ranks, "pardiso_inverse", lambda *_, **__: None)
    symmetric = pmg_ranks.master_inverse("complex_symmetric", is_complex=True)
    assert symmetric == "masterinverse"
    assert pmg_ranks.master_inverse("general", is_complex=True) == "umfpack"
