"""Temperature laws: values, slopes, tables, construction refusals, identity.

Expected values are hand-written literals of the documented formulas (plain
Python floats), never the law's own code path.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gfem

TL = gfem.TemperatureLaw
EPS = np.finfo(float).eps

# A closed form runs at most ~6 floating-point operations (subtract, scale,
# add, divide or pow, multiply), each correct to eps/2 relative, and jax's
# pow adds at most 1 ulp: two evaluations of one formula that differ in the
# order of operations (the closed slope against the derivative jax.grad
# builds from the same primitives) agree to 8 eps relative.
RTOL = 8 * EPS

T_GRID = np.array([250.0, 300.0, 345.5, 400.0, 812.0])


def _linear():
    return TL.linear(2.0, 1e-3, reference_temperature=300.0)


def _reciprocal():
    return TL.reciprocal_linear(2.3e6, 3.9e-3, reference_temperature=300.0)


def _power():
    return TL.power(148.0, -1.3, reference_temperature=300.0)


def _table():
    return TL.table([200.0, 300.0, 400.0, 600.0], [1.0, 2.0, 5.0, 6.0])


CLOSED = [
    # (law, value at T, hand literal as a function of T)
    (_linear, lambda t: 2.0 * (1.0 + 1e-3 * (t - 300.0))),
    (_reciprocal, lambda t: 2.3e6 / (1.0 + 3.9e-3 * (t - 300.0))),
    (_power, lambda t: 148.0 * (t / 300.0) ** -1.3),
]


@pytest.mark.parametrize(("make", "hand"), CLOSED)
def test_a_closed_form_gives_its_documented_value(make, hand):
    law = make()
    np.testing.assert_allclose(np.asarray(law(T_GRID)), hand(T_GRID), rtol=RTOL)
    np.testing.assert_allclose(law._evaluate(T_GRID, xp=np), hand(T_GRID), rtol=RTOL)
    # at the reference temperature every closed form returns its value
    assert float(law(300.0)) == pytest.approx(float(hand(300.0)), rel=RTOL)


@pytest.mark.parametrize("make", [_linear, _reciprocal, _power, _table])
def test_the_slope_is_the_derivative_of_the_value(make):
    law = make()
    t = np.array([250.0, 345.5, 501.0, 812.0])  # off the table's knots
    ad = jax.vmap(jax.grad(lambda x: law._evaluate(x, xp=jnp)))(jnp.asarray(t))
    np.testing.assert_allclose(law._slope(t, xp=np), np.asarray(ad), rtol=RTOL, atol=0)


def test_the_slope_is_a_closed_form_not_a_difference():
    # d/dT of v0 (T / T0)^a is a v0 (T / T0)^a / T; literal at T = 400
    expected = -1.3 * 148.0 * (400.0 / 300.0) ** -1.3 / 400.0
    assert float(_power()._slope(np.float64(400.0), xp=np)) == pytest.approx(
        expected, rel=RTOL
    )
    assert float(_linear()._slope(np.float64(400.0), xp=np)) == pytest.approx(2e-3)
    # reciprocal: -v0 alpha / (1 + alpha (T - T0))^2
    want = -2.3e6 * 3.9e-3 / (1.0 + 3.9e-3 * 100.0) ** 2
    assert float(_reciprocal()._slope(np.float64(400.0), xp=np)) == pytest.approx(
        want, rel=RTOL
    )


def test_a_table_interpolates_inside_and_holds_its_ends_outside():
    law = _table()
    # interior: linear between points (literals)
    np.testing.assert_allclose(
        np.asarray(law(jnp.array([250.0, 350.0, 500.0]))), [1.5, 3.5, 5.5], rtol=RTOL
    )
    # at the knots, exactly the table
    np.testing.assert_array_equal(
        np.asarray(law(jnp.array([200.0, 300.0, 400.0, 600.0]))), [1, 2, 5, 6]
    )
    # outside: the end values
    np.testing.assert_array_equal(np.asarray(law(jnp.array([50.0, 900.0]))), [1.0, 6.0])


def test_a_table_slope_is_the_segment_right_of_a_knot_and_zero_outside():
    law = _table()
    t = np.array([100.0, 200.0, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0, 700.0])
    # segments: 0.01 (200-300), 0.03 (300-400), 0.005 (400-600)
    want = [0.0, 0.01, 0.01, 0.03, 0.03, 0.005, 0.005, 0.0, 0.0]
    np.testing.assert_allclose(law._slope(t, xp=np), want, rtol=RTOL, atol=0)


def test_a_table_value_leaf_is_differentiable():
    def f(values):
        return TL.table([200.0, 300.0], values)(250.0)

    g = jax.grad(f)(jnp.array([1.0, 3.0]))
    np.testing.assert_allclose(np.asarray(g), [0.5, 0.5], rtol=RTOL)


@pytest.mark.parametrize("make", [_linear, _reciprocal, _power, _table])
def test_the_law_runs_under_jit(make):
    law = make()
    t = jnp.asarray(T_GRID)
    # jit and eager run the same primitives, but XLA may fuse them: not bitwise
    np.testing.assert_allclose(
        np.asarray(jax.jit(law)(t)), np.asarray(law(t)), rtol=RTOL
    )


def test_a_law_passed_as_an_argument_to_jit_and_grad_has_its_parameters_as_leaves():
    law = _power()
    f = jax.jit(lambda law, t: law(t))
    assert float(f(law, 400.0)) == pytest.approx(float(law(400.0)), rel=RTOL)
    grads = jax.grad(lambda law: law(400.0))(law)
    # dv/dv0 = (T/T0)^a, dv/da = v ln(T/T0), dv/dT0 = -a v / T0
    r = 400.0 / 300.0
    assert float(grads.value) == pytest.approx(r**-1.3, rel=RTOL)
    assert float(grads.exponent) == pytest.approx(
        148.0 * r**-1.3 * np.log(r), rel=4 * RTOL
    )
    assert float(grads.reference_temperature) == pytest.approx(
        1.3 * 148.0 * r**-1.3 / 300.0, rel=4 * RTOL
    )
    assert grads.coefficient is None


def test_the_singular_temperature_of_the_linear_forms():
    # T_z = T0 - 1 / alpha: v = 0 (linear) or infinite (reciprocal)
    assert _linear()._singular_temperature == pytest.approx(300.0 - 1000.0)
    assert _reciprocal()._singular_temperature == pytest.approx(300.0 - 1.0 / 3.9e-3)
    flat = TL.linear(2.0, 0.0, reference_temperature=300.0)
    assert flat._singular_temperature is None
    assert _power()._singular_temperature is None
    assert _table()._singular_temperature is None


@pytest.mark.parametrize(
    ("build", "needle"),
    [
        (lambda: TL.linear(0.0, 1e-3, reference_temperature=300.0), "value"),
        (lambda: TL.linear(-1.0, 1e-3, reference_temperature=300.0), "value"),
        (lambda: TL.power(1.0, -1.3, reference_temperature=0.0), "reference_temp"),
        (lambda: TL.power(1.0, -1.3, reference_temperature=-5.0), "reference_temp"),
        (lambda: TL.power(1.0, np.inf, reference_temperature=300.0), "exponent"),
        (lambda: TL.linear(1.0, np.nan, reference_temperature=300.0), "coefficient"),
        (lambda: TL.linear(np.nan, 0.0, reference_temperature=300.0), "value"),
        (lambda: TL.linear("a", 0.0, reference_temperature=300.0), "value"),
        (lambda: TL.table([300.0], [1.0]), "at least 2"),
        (lambda: TL.table([300.0, 300.0], [1.0, 2.0]), "strictly increasing"),
        (lambda: TL.table([400.0, 300.0], [1.0, 2.0]), "strictly increasing"),
        (lambda: TL.table([0.0, 300.0], [1.0, 2.0]), "> 0"),
        (lambda: TL.table([200.0, 300.0], [1.0, 0.0]), "> 0"),
        (lambda: TL.table([200.0, 300.0], [1.0, -2.0]), "> 0"),
        (lambda: TL.table([200.0, 300.0], [1.0, 2.0, 3.0]), "entries"),
        (lambda: TL(form="bogus"), "unknown form"),
        (lambda: TL(form="power", value=1.0), "required"),
    ],
)
def test_a_bad_law_is_refused_at_construction(build, needle):
    with pytest.raises(ValueError, match=needle):
        build()


def test_the_parameters_are_keyword_only_where_documented():
    with pytest.raises(TypeError):
        TL.power(148.0, -1.3, 300.0)  # ty: ignore[too-many-positional-arguments]


def test_repr_names_the_form_and_the_values():
    assert repr(_power()) == (
        "TemperatureLaw.power(148.0, exponent=-1.3, reference_temperature=300.0)"
    )
    assert repr(_linear()).startswith("TemperatureLaw.linear(2.0, coefficient=0.001")
    assert repr(_table()) == (
        "TemperatureLaw.table(temperatures=(200.0, 300.0, 400.0, 600.0), "
        "values=(1.0, 2.0, 5.0, 6.0))"
    )


def test_equality_and_hash_follow_the_parameters():
    assert _power() == TL.power(148.0, -1.3, reference_temperature=300.0)
    assert hash(_power()) == hash(TL.power(148.0, -1.3, reference_temperature=300.0))
    assert _power() != TL.power(148.0, -1.2, reference_temperature=300.0)
    assert _power() != TL.linear(148.0, -1.3, reference_temperature=300.0)
    assert _table() == _table()
    assert hash(_table()) == hash(_table())
    assert _table() != TL.table([200.0, 300.0, 400.0, 600.0], [1.0, 2.0, 5.0, 7.0])
    assert _table() != TL.table([200.0, 300.0, 400.0, 601.0], [1.0, 2.0, 5.0, 6.0])
    assert _power() != 148.0
    assert len({_power(), _power(), _linear()}) == 2


def test_a_law_is_a_frozen_pytree_with_named_leaves():
    law = _power()
    paths = [
        jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(law)[0]
    ]
    assert paths == [".value", ".exponent", ".reference_temperature"]
    leaves, treedef = jax.tree_util.tree_flatten(_table())
    assert len(leaves) == 1
    assert jax.tree_util.tree_unflatten(treedef, leaves) == _table()
    with pytest.raises(AttributeError):
        law.value = 1.0  # ty: ignore[invalid-assignment]
