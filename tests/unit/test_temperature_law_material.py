"""A `Material` takes a temperature law on its two conductivities only."""

import dataclasses

import jax
import numpy as np
import pytest

import gfem

TL = gfem.TemperatureLaw


def _k():
    return TL.power(148.0, -1.3, reference_temperature=300.0)


def _sigma():
    return TL.reciprocal_linear(2.3e6, 1e-3, reference_temperature=300.0)


def test_both_conductivities_take_a_law():
    material = gfem.Material(
        eps_r=12.0, thermal_conductivity=_k(), conductivity=_sigma()
    )
    assert material.thermal_conductivity == _k()
    assert material.conductivity == _sigma()
    assert float(material.thermal_conductivity(400.0)) == pytest.approx(
        148.0 * (4.0 / 3.0) ** -1.3, rel=1e-14
    )
    assert gfem.Material(thermal_conductivity=_k()).conductivity == 0.0
    assert gfem.Material(conductivity=_sigma()).thermal_conductivity is None


def test_a_law_beside_the_other_properties_and_a_permittivity_law():
    ds = gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9)
    material = gfem.Material(eps_r=ds, thermal_conductivity=_k(), mass_density=2300.0)
    assert material.eps_r == ds
    assert material.mass_density == 2300.0
    anisotropic = gfem.Material(
        eps_r=(2.0, 2.0, 3.0), thermal_conductivity=_k(), axes=np.eye(3).tolist()
    )
    assert anisotropic.eps_r == (2.0, 2.0, 3.0)


@pytest.mark.parametrize(
    "prop",
    [
        "eps_r",
        "mu_r",
        "tan_delta",
        "mass_density",
        "specific_heat",
        "thermo_optic_coefficient",
        "nonlinear_index",
        "two_photon_absorption",
        "intrinsic_carrier_density",
        "electron_lifetime",
        "mechanical_quality_factor",
    ],
)
def test_another_property_refuses_a_temperature_law(prop):
    with pytest.raises(ValueError, match=rf"{prop} cannot be a gfem.TemperatureLaw"):
        gfem.Material(**{prop: _k()})


def test_the_refusal_of_eps_r_names_the_permittivity_law():
    with pytest.raises(ValueError, match=r"gfem\.PermittivityLaw"):
        gfem.Material(eps_r=_k())
    with pytest.raises(ValueError, match="TemperatureLaw"):
        gfem.Material(eps_r=(1.0, 1.0, _k()))


@pytest.mark.parametrize("prop", ["conductivity", "thermal_conductivity"])
def test_a_law_in_a_tuple_or_matrix_is_refused(prop):
    with pytest.raises(ValueError, match=rf"{prop} holds a gfem.TemperatureLaw"):
        gfem.Material(**{prop: (_k(), 1.0, 1.0)})
    with pytest.raises(ValueError, match=rf"{prop} holds a gfem.TemperatureLaw"):
        gfem.Material(**{prop: [[_k(), 0, 0], [0, 1.0, 0], [0, 0, 1.0]]})


def test_a_law_with_per_axis_conductivity_beside_it_is_refused():
    # the law is scalar: another property's principal values stay a separate
    # matter, but a law inside the principal values is refused
    with pytest.raises(ValueError, match="scalar and isotropic"):
        gfem.Material(conductivity=(_sigma(), 1.0, 1.0), axes=np.eye(3).tolist())


@pytest.mark.parametrize("prop", ["conductivity", "thermal_conductivity"])
def test_a_material_field_refuses_a_temperature_law(prop):
    with pytest.raises(TypeError, match="TemperatureLaw"):
        gfem.MaterialField(**{prop: _k()})


@pytest.mark.parametrize("prop", ["conductivity", "thermal_conductivity"])
def test_a_permittivity_law_on_a_conductivity_names_the_right_constructor(prop):
    drude = gfem.PermittivityLaw.drude(-5.0, frequency=1e14)
    with pytest.raises(ValueError, match=r"gfem\.TemperatureLaw"):
        gfem.Material(**{prop: drude})


def test_leaf_paths_name_the_property_then_the_parameter():
    material = gfem.Material(thermal_conductivity=_k(), conductivity=_sigma())
    model = {"heater": material}
    paths = [
        jax.tree_util.keystr(p)
        for p, _ in jax.tree_util.tree_flatten_with_path(model)[0]
    ]
    assert paths == [
        "['heater'].thermal_conductivity.value",
        "['heater'].thermal_conductivity.exponent",
        "['heater'].thermal_conductivity.reference_temperature",
        "['heater'].conductivity.value",
        "['heater'].conductivity.coefficient",
        "['heater'].conductivity.reference_temperature",
    ]
    table = gfem.Material(
        conductivity=TL.table([200.0, 400.0], [1.0, 2.0]),
    )
    ((path, leaf),) = jax.tree_util.tree_flatten_with_path(table)[0]
    assert jax.tree_util.keystr(path) == ".conductivity.values"
    np.testing.assert_array_equal(leaf, [1.0, 2.0])


def test_a_material_with_laws_round_trips_through_flatten_and_map():
    material = gfem.Material(
        eps_r=3.0, thermal_conductivity=_k(), conductivity=_sigma(), name="heater"
    )
    leaves, treedef = jax.tree_util.tree_flatten(material)
    assert jax.tree_util.tree_unflatten(treedef, leaves) == material
    doubled = jax.tree_util.tree_map(lambda x: 2 * x, material)
    assert doubled.thermal_conductivity.value == 296.0
    assert doubled.eps_r == 3.0
    assert doubled.name == "heater"


def test_a_law_parameter_is_a_gradient_input():
    def f(material):
        return material.thermal_conductivity(400.0)

    grads = jax.grad(f)(gfem.Material(thermal_conductivity=_k()))
    assert float(grads.thermal_conductivity.value) == pytest.approx(
        (4.0 / 3.0) ** -1.3, rel=1e-14
    )


def test_a_constant_material_keeps_its_exact_leaves_and_aux():
    plain = gfem.Material(eps_r=3.9, thermal_conductivity=1.4)
    from gfem import _materials

    assert jax.tree_util.tree_leaves(plain) == []
    # aux of a constant material is (False, *fields), as before temperature laws

    _, flat_aux = _materials._flatten_material_with_keys(plain)
    assert flat_aux[0] is False
    assert flat_aux[1:] == tuple(getattr(plain, n) for n in _materials._MATERIAL_FIELDS)


def test_a_permittivity_law_material_keeps_its_exact_children_and_aux():
    from gfem import _materials

    law = gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9)
    material = gfem.Material(eps_r=law)
    kids, aux = _materials._flatten_material_with_keys(material)
    assert [k.name for k, _ in kids] == ["eps_r"]
    assert aux[0] is True
    assert aux[1:] == tuple(getattr(material, n) for n in _materials._MATERIAL_STATICS)
    both = gfem.Material(eps_r=law, thermal_conductivity=_k())
    kids2, aux2 = _materials._flatten_material_with_keys(both)
    assert [k.name for k, _ in kids2] == ["eps_r", "thermal_conductivity"]
    assert aux2[0] == "temperature"
    assert aux2[1] == ("thermal_conductivity",)
    # the inner aux is the permittivity-law material's, with the field None
    assert aux2[2][0] is True


def test_replace_keeps_and_revalidates_a_law():
    material = gfem.Material(thermal_conductivity=_k(), name="a")
    assert dataclasses.replace(material, name="b").thermal_conductivity == _k()
    with pytest.raises(ValueError, match="mass_density cannot be"):
        dataclasses.replace(material, mass_density=_k())
