"""Every reader of a law-valued property refuses it, naming region and property."""

import jax
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._adjoint.solve_vjp import _describe, input_kind
from gfem._engine import sensitivity
from gfem._engine.coefficients import element_tensors, element_values, principal_values
from gfem._engine.input_kinds import input_family, input_role
from gfem._engine.thermal import check_properties

TL = gfem.TemperatureLaw
L, W, T = 4.0, 1.0, 0.2  # bar, um
SIGMA = TL.reciprocal_linear(2e6, 1e-3, reference_temperature=300.0)
K = TL.power(28.0, -1.3, reference_temperature=300.0)
OXIDE = gfem.Material(eps_r=3.9, thermal_conductivity=1.4)
LAWS = gfem.Material(eps_r=3.9, conductivity=SIGMA, thermal_conductivity=K)
DIRECT = gfem.SolverOptions(order=1, linear_solver="direct")


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """A bar in an oxide box: contacts "end_a", "end_b", a "floor" sink."""
    edges = (
        np.linspace(0.0, L, 5),
        np.array([-1.0, 0.0, W, 2.0]),
        np.array([0.0, T, 0.6]),
    )
    tol = 1e-9

    def volume(c):
        return "bar" if c[2] < T and 0 < c[1] < W else "oxide"

    def surface(c):
        in_bar = c[2] < T and 0 < c[1] < W
        if abs(c[0]) < tol and in_bar:
            return "end_a"
        if abs(c[0] - L) < tol and in_bar:
            return "end_b"
        return "floor" if abs(c[2]) < tol and not in_bar else ""

    path = tmp_path_factory.mktemp("laws") / "bar.msh"
    return gfem.Mesh.from_gmsh(
        sm.write_msh22(path, sm.structured(edges, volume, surface))
    )


def _model(mesh, bar, **kwargs):
    return gfem.Model(
        mesh,
        materials={"bar": bar, "oxide": OXIDE},
        boundaries=[gfem.FixedTemperature("floor", temperature=300.0)],
        **kwargs,
    )


@pytest.fixture(scope="module")
def both(mesh):
    return _model(mesh, LAWS)


@pytest.fixture(scope="module")
def k_only(mesh):
    return _model(mesh, gfem.Material(eps_r=3.9, thermal_conductivity=K))


@pytest.fixture(scope="module")
def sigma_only(mesh):
    return _model(
        mesh, gfem.Material(eps_r=3.9, conductivity=SIGMA, thermal_conductivity=28.0)
    )


# --- the coefficient readers ------------------------------------------------------


@pytest.mark.parametrize("prop", ["conductivity", "thermal_conductivity"])
def test_element_values_and_tensors_name_the_region_and_property(both, prop):
    for reader in (element_values, element_tensors, principal_values):
        with pytest.raises(NotImplementedError) as err:
            reader(both, prop)
        assert "region 'bar'" in str(err.value)
        assert prop in str(err.value)
        assert "TemperatureLaw" in str(err.value)


def test_the_placeholder_is_separate_from_the_permittivity_one(both):
    values = element_values(both, "thermal_conductivity", temperature_law=-7.0)
    bar = both.mesh.elements("bar")
    oxide = both.mesh.elements("oxide")
    assert (values[bar] == -7.0).all()
    assert (values[oxide] == 1.4).all()
    # law= is the permittivity placeholder: a conductivity law still refuses
    with pytest.raises(NotImplementedError, match="region 'bar'"):
        element_values(both, "thermal_conductivity", law=1.0)
    # and the placeholder never reaches the other property's readers
    with pytest.raises(NotImplementedError, match="conductivity"):
        element_tensors(both, "conductivity")


def test_a_property_without_a_law_is_read_beside_one(both):
    np.testing.assert_array_equal(
        element_values(both, "eps_r"), np.full(len(both.mesh.volume_elements), 3.9)
    )


def test_check_properties_counts_a_law_as_present(both, k_only):
    active = np.ones(len(both.mesh.volume_elements), bool)
    check_properties(both, active, ("thermal_conductivity",))
    check_properties(k_only, active, ("thermal_conductivity",))
    bare = _model(both.mesh, gfem.Material(eps_r=3.9))
    with pytest.raises(gfem.MissingMaterialPropertyError):
        check_properties(bare, active, ("thermal_conductivity",))


# --- the solve gate ---------------------------------------------------------------


def test_dc_conduction_refuses_a_conductivity_law_and_names_electro_thermal(both):
    problem = gfem.DCConduction({"a": "end_a"}, "end_b")
    with pytest.raises(NotImplementedError) as err:
        gfem.solve(both, problem, options=DIRECT)
    message = str(err.value)
    assert "DCConduction solve" in message
    assert "region 'bar'" in message
    assert "conductivity" in message
    assert "ElectroThermal" in message


def test_dc_conduction_ignores_a_thermal_conductivity_law(k_only):
    # DC conduction never reads k
    problem = gfem.DCConduction({"a": "end_a"}, "end_b")
    with pytest.raises(ValueError, match="no volume conducts"):
        gfem.solve(k_only, problem, options=DIRECT)


def test_transient_thermal_refuses_a_thermal_conductivity_law(k_only):
    problem = gfem.TransientThermal(
        gfem.HeatSource.uniform("bar", power=1e-3), duration=1e-6, steps=2
    )
    with pytest.raises(NotImplementedError) as err:
        gfem.solve(k_only, problem, options=DIRECT)
    assert "TransientThermal solve" in str(err.value)
    assert "region 'bar'" in str(err.value)
    assert "thermal_conductivity" in str(err.value)
    assert "SteadyThermal" in str(err.value)


def test_steady_thermal_solves_a_conductivity_law_by_newton(k_only):
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power=1e-3))
    result = gfem.solve(k_only, problem, options=DIRECT)
    assert float(result.power) > 0
    assert float(np.asarray(result.rise.coefficients).max()) > 0


def test_steady_thermal_never_reads_a_conductivity_law(sigma_only):
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power=1e-3))
    result = gfem.solve(sigma_only, problem, options=DIRECT)
    assert float(result.power) > 0


@pytest.mark.parametrize(
    "problem",
    [
        gfem.Electrostatic({"a": "end_a", "b": "end_b"}),
        gfem.Driven(frequency=[1e9]),
        gfem.Eigenmode(target=1e9),
        gfem.PortMode(port="p", frequency=1e9),
    ],
    ids=lambda p: type(p).__name__,
)
def test_an_electromagnetic_solve_refuses_a_conductivity_law(both, problem):
    with pytest.raises(NotImplementedError) as err:
        gfem.solve(both, problem, options=DIRECT)
    message = str(err.value)
    assert f"{type(problem).__name__} solve" in message
    assert "region 'bar'" in message
    assert "conductivity" in message
    assert "excluded" in message


def test_a_thermal_conductivity_law_does_not_stop_an_electromagnetic_solve(k_only):
    # em never reads k: the solve runs (this Driven has nothing to excite, a
    # different refusal, and not the law's)
    with pytest.raises(ValueError, match="no ports"):
        gfem.solve(k_only, gfem.Driven(frequency=[1e9]), options=DIRECT)


def test_a_conductivity_law_heater_excluded_from_em_stays_in_an_em_solve(mesh):
    model = _model(mesh, LAWS, excluded={"em": ("bar",)})
    result = gfem.solve(model, gfem.Electrostatic({"floor": "floor"}), options=DIRECT)
    assert result is not None
    # the thermal side of the same model solves its k law by Newton, the
    # sigma law staying unread
    thermal = gfem.solve(
        model, gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power=1e-3))
    )
    assert float(np.asarray(thermal.rise.coefficients).max()) > 0


def test_a_conductivity_law_heater_excluded_from_em_leaves_an_eigenmode_solve_intact(
    mesh,
):
    law = _model(mesh, LAWS, excluded={"em": ("bar",)})
    # the law's value at its reference temperature, as a constant
    constant = _model(
        mesh,
        gfem.Material(eps_r=3.9, conductivity=2e6, thermal_conductivity=K),
        excluded={"em": ("bar",)},
    )
    problem = gfem.Eigenmode(target=3e10, n_modes=2)
    a = gfem.solve(law, problem, options=DIRECT)
    b = gfem.solve(constant, problem, options=DIRECT)
    # the excluded bar is never read, so both solves run the same operations;
    # separate direct solves agree to ~1e-12 relative (1e-10 leaves margin)
    np.testing.assert_allclose(
        np.asarray(a.frequency), np.asarray(b.frequency), rtol=1e-10, atol=0.0
    )


def test_a_conductivity_law_inside_the_em_domain_still_refuses_an_eigenmode_solve(mesh):
    with pytest.raises(NotImplementedError, match="region 'bar'"):
        gfem.solve(_model(mesh, LAWS), gfem.Eigenmode(target=3e10), options=DIRECT)


def test_a_conductivity_law_region_outside_the_dc_domain_is_not_refused(mesh):
    model = _model(mesh, LAWS, excluded={"dc_conduction": ("bar",)})
    problem = gfem.DCConduction({"a": "end_a"}, "end_b")
    # the law's region is outside the DC domain: the gate lets the solve reach
    # the rule, which fails on its own terms (the terminal is in the excluded bar)
    with pytest.raises(ValueError, match="does not border the DC conduction"):
        gfem.solve(model, problem, options=DIRECT)


# --- the entries that read a model without a solve ---------------------------------


def _entries(model):
    return {
        "thermo_optic_shift": lambda: gfem.thermo_optic_shift(model, None, port="p"),
        "electro_optic_shift": lambda: gfem.electro_optic_shift(model, None, port="p"),
        "acousto_optic_shift": lambda: gfem.acousto_optic_shift(model, None, port="p"),
        "optomechanical_overlap": lambda: gfem.optomechanical_overlap(
            model, None, port="p", frequency=1e9
        ),
        "optomechanical_coupling": lambda: gfem.optomechanical_coupling(
            model, None, port="p", frequency=1e9
        ),
        "optical_force": lambda: gfem.optical_force(None, "bar", model=model),
        "electric_energy": lambda: gfem.electric_energy(None, model=model),
        "electromagnetic_heating": lambda: gfem.electromagnetic_heating(
            None, model=model, frequency=1e9
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "thermo_optic_shift",
        "electro_optic_shift",
        "acousto_optic_shift",
        "optomechanical_overlap",
        "optomechanical_coupling",
        "optical_force",
        "electric_energy",
        "electromagnetic_heating",
    ],
)
def test_a_public_entry_that_reads_conductivities_refuses_a_law(both, name):
    with pytest.raises(NotImplementedError) as err:
        _entries(both)[name]()
    message = str(err.value)
    assert f"gfem.{name}" in message
    assert "region 'bar'" in message
    assert "conductivity" in message


def test_those_entries_let_an_excluded_heater_pass_the_law_check(mesh):
    model = _model(mesh, LAWS, excluded={"em": ("bar",)})
    messages = []
    for call in _entries(model).values():
        try:
            call()
        except Exception as err:  # noqa: BLE001
            # the dummy arguments fail later, on their own terms
            messages.append(str(err))
    assert messages
    assert not any("TemperatureLaw" in m for m in messages)


# --- input kinds ------------------------------------------------------------------


def test_the_leaf_of_a_law_is_a_temperature_law_kind():
    model = {"materials": {"heater": gfem.Material(conductivity=SIGMA)}}
    ((path, _),) = jax.tree_util.tree_flatten_with_path(model)[0][:1]
    kind = input_kind(path, "model")
    assert kind == ("temperature_law", "heater", "conductivity", "value")
    assert _describe(kind) == "model.materials['heater'].conductivity.value"
    assert input_family(kind) == "temperature_law"


def test_every_parameter_of_a_table_and_a_power_law_has_a_kind():
    table = gfem.Material(thermal_conductivity=TL.table([200.0, 400.0], [1.0, 2.0]))
    power = gfem.Material(thermal_conductivity=K)
    kinds = {
        input_kind(path, "model")[3]
        for m in (table, power)
        for path, _ in jax.tree_util.tree_flatten_with_path({"materials": {"r": m}})[0]
    }
    assert kinds == {"values", "value", "exponent", "reference_temperature"}
    kind = ("temperature_law", "r", "thermal_conductivity", "exponent")
    assert _describe(kind) == "model.materials['r'].thermal_conductivity.exponent"


def test_a_law_input_is_read_iff_the_rule_reads_its_property():
    k_kind = ("temperature_law", "r", "thermal_conductivity", "value")
    s_kind = ("temperature_law", "r", "conductivity", "value")
    thermal = sensitivity.PROPERTIES["steady_thermal"]
    both = sensitivity.PROPERTIES["electro_thermal"]
    assert both == {"thermal_conductivity", "conductivity"}
    assert input_role(k_kind, unread=frozenset(), properties=thermal) == "read"
    assert input_role(s_kind, unread=frozenset(), properties=thermal) == "unread"
    assert input_role(s_kind, unread=frozenset(), properties=both) == "read"
    assert input_role(k_kind, unread=frozenset({"temperature_law"})) == "unread"


def test_the_contracted_forms_and_the_unsupported_message():
    kind = ("temperature_law", "r", "conductivity", "coefficient")
    for form in ("steady_thermal", "electro_thermal"):
        assert sensitivity.rule_contracted(form, kind)
        assert sensitivity.unsupported(form, kind) is None
    for form in ("driven", "dc_conduction", "transient_thermal", "electrostatic"):
        assert not sensitivity.rule_contracted(form, kind)
        message = sensitivity.unsupported(form, kind)
        assert message is not None
        assert "differentiate in SteadyThermal and ElectroThermal only" in message
    # other families are unchanged
    assert sensitivity.unsupported("steady_thermal", ("material", "r", "mu_r"))


def test_a_law_leaf_is_not_the_permittivity_law_family():
    material = gfem.Material(
        eps_r=gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9),
        conductivity=SIGMA,
    )
    paths = jax.tree_util.tree_flatten_with_path({"materials": {"r": material}})[0]
    families = {input_family(input_kind(p, "model")) for p, _ in paths}
    assert families == {"law", "temperature_law"}


# --- readers inside the electromagnetic setup -------------------------------------


def test_a_background_stack_refuses_a_conductivity_law():
    from gfem._background import lossless

    with pytest.raises(NotImplementedError, match=r"background layer.*conductivity"):
        lossless(gfem.Material(conductivity=SIGMA))
    assert lossless(gfem.Material(eps_r=2.0))


def test_a_model_with_symmetry_planes_refuses_a_conductivity_law(mesh):
    plane = gfem.SymmetryPlane(axis="y", wall="PMC", position=-1e-6)
    with pytest.raises(NotImplementedError, match=r"region 'bar'.*conductivity"):
        _model(mesh, LAWS, symmetry_planes=[plane])
