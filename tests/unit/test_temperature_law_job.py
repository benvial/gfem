"""Temperature laws in job files and in the solve cache key."""

import json
from pathlib import Path

import pytest
import structured_meshes as sm

import gfem
from gfem import _codec
from gfem._solve_cache import solve_key

TL = gfem.TemperatureLaw
K = TL.power(148.0, -1.3, reference_temperature=300.0)
SIGMA = TL.reciprocal_linear(2.3e6, 1e-3, reference_temperature=300.0)
TABLE = TL.table([200.0, 300.0, 400.0], [1.0, 2.0, 5.0])


def _round_trip(value):
    enc = _codec.Encoder(_codec.Context(Path()))
    doc = json.loads(json.dumps(enc.encode(value), allow_nan=False))
    assert enc.arrays == {}  # a law is small: no sidecar array
    return doc, _codec.Decoder(_codec.Context(Path()), enc.arrays).decode(doc)


@pytest.mark.parametrize(
    "law", [K, SIGMA, TABLE, TL.linear(3.0, -2e-3, reference_temperature=290.0)]
)
def test_a_law_round_trips_with_only_its_forms_parameters(law):
    doc, back = _round_trip(law)
    assert doc["$type"] == "TemperatureLaw"
    assert back == law
    assert type(back) is TL
    # no key for a parameter the form does not use
    assert None not in doc.values()


def test_the_record_of_a_power_law_is_its_form_and_three_numbers():
    doc, _ = _round_trip(K)
    assert doc == {
        "$type": "TemperatureLaw",
        "form": "power",
        "value": 148.0,
        "exponent": -1.3,
        "reference_temperature": 300.0,
    }


def test_a_material_with_one_and_two_laws_round_trips():
    one = gfem.Material(eps_r=12.0, thermal_conductivity=K, name="si")
    two = gfem.Material(eps_r=5.0, thermal_conductivity=TABLE, conductivity=SIGMA)
    for material in (one, two):
        _, back = _round_trip(material)
        assert back == material
    doc, _ = _round_trip(two)
    assert doc["thermal_conductivity"]["$type"] == "TemperatureLaw"
    assert doc["conductivity"]["$type"] == "TemperatureLaw"


def test_a_material_beside_a_permittivity_law_round_trips():
    ds = gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9)
    material = gfem.Material(eps_r=ds, thermal_conductivity=K, conductivity=SIGMA)
    _, back = _round_trip(material)
    assert back == material
    assert back.eps_r == ds


def test_the_codec_schema_is_unchanged():
    assert _codec.SCHEMA_VERSION == 2


@pytest.fixture
def model(tmp_path):
    layers = (("heater", 0.5), ("oxide", 0.25))
    path = sm.write_msh22(tmp_path / "stack.msh", sm.plate(4.0, 3.0, layers, (1, 1, 1)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={
            "heater": gfem.Material(eps_r=5.0, thermal_conductivity=K),
            "oxide": gfem.Material(eps_r=3.9, thermal_conductivity=1.4),
        },
        boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)],
    )


PROBLEM = gfem.SteadyThermal(gfem.HeatSource.uniform("heater", power=1e-3))
OPTIONS = gfem.SolverOptions(order=1)


def _key(model):
    return solve_key(model, PROBLEM, OPTIONS)[0]


def test_a_job_with_laws_round_trips(tmp_path, model):
    job = gfem.Job(model, PROBLEM)
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.model.materials["heater"] == model.materials["heater"]
    assert back.model.materials["heater"].thermal_conductivity == K
    assert _key(back.model) == _key(model)


@pytest.mark.parametrize(
    "other",
    [
        TL.power(148.0, -1.2, reference_temperature=300.0),
        TL.power(149.0, -1.3, reference_temperature=300.0),
        TL.power(148.0, -1.3, reference_temperature=301.0),
        TL.linear(148.0, -1.3, reference_temperature=300.0),
        TABLE,
    ],
)
def test_the_solve_key_differs_when_a_law_parameter_differs(model, other):
    changed = model.with_material(
        "heater", gfem.Material(eps_r=5.0, thermal_conductivity=other)
    )
    assert _key(changed) != _key(model)


def test_the_solve_key_is_stable_for_an_equal_law(model):
    same = model.with_material(
        "heater",
        gfem.Material(
            eps_r=5.0,
            thermal_conductivity=TL.power(148.0, -1.3, reference_temperature=300.0),
        ),
    )
    assert _key(same) == _key(model)


def test_a_table_value_and_a_table_temperature_are_in_the_key(model):
    def with_table(temperatures, values):
        return model.with_material(
            "heater",
            gfem.Material(
                eps_r=5.0, thermal_conductivity=TL.table(temperatures, values)
            ),
        )

    base = with_table([200.0, 400.0], [1.0, 2.0])
    assert _key(with_table([200.0, 400.0], [1.0, 2.5])) != _key(base)
    assert _key(with_table([200.0, 410.0], [1.0, 2.0])) != _key(base)
