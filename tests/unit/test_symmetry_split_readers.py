"""Every public reader of a field or a driven result is classified for split results.

A split model keeps a `gfem.SplitField` per column, and a reader that is given
one must either read it part by part or refuse it: never read one part as the
device's field. The public functions that take a `Field`, a `RecoveredField` or
a `DrivenResult` are found by their signatures, so that a reader added later
fails here until it is classified. The behaviour of each row is checked on
solved split results in ``tests/verification/test_symmetry_split_fields.py``.
"""

import importlib
import inspect
import pkgutil
import re

import pytest

import gfem
import gfem.plot

#: A parameter annotated with one of the field-reading types, alone or in a union
#: (`Field | SplitField`, `Sequence[DrivenResult]`). Word boundaries keep
#: `MaterialField`, `SplitField` and `RecoveredFields` out.
_READS = re.compile(r"(?<!\w)(Field|RecoveredField|DrivenResult)(?!\w)")

#: A parameter named for the thing it reads, whatever its annotation: ``Any``
#: hides the type (`gfem.error_estimate`, `gfem.joule_heating`).
_READ_NAMES = frozenset({"result", "field"})

SUPPORTED = "supported"  # read part by part: equal to the full device
REFUSED = "refused"  # raises NotImplementedError, TypeError or AttributeError
UNREACHABLE = "unreachable"  # the split result cannot reach it: an earlier refusal
SCATTERING = "scattering"  # reads the scattering matrix only, never a field

#: The classification of every public function that takes a field or a result.
TABLE = {
    "gfem.power_flow": SUPPORTED,
    "gfem.dissipated_power": SUPPORTED,
    "gfem.electric_energy": SUPPORTED,
    "gfem.region_mean": SUPPORTED,
    "gfem.element_mean": SUPPORTED,
    "gfem.purcell_factor": SUPPORTED,
    "gfem.sample": SUPPORTED,
    "gfem.plot.field": SUPPORTED,
    "gfem.plot.arrows": SUPPORTED,
    "gfem.plot.field3d": SUPPORTED,
    "gfem.plot.arrows3d": SUPPORTED,
    "gfem.optical_force": SUPPORTED,
    "gfem.far_field": SUPPORTED,
    # the admission check stops a model with a split plane before any field is read
    "gfem.error_estimate": REFUSED,
    "gfem.electromagnetic_heating": REFUSED,
    # a DC conduction problem refuses every symmetry plane when it is solved, so
    # no split result of it exists
    "gfem.joule_heating": UNREACHABLE,
    # the model's split plane stops each of these before any field is read
    "gfem.multipoles": REFUSED,
    "gfem.current_moments": REFUSED,
    "gfem.beam_coupling": REFUSED,
    # no incident column on a split result; Floquet ports are refused on a split
    "gfem.cross_sections": UNREACHABLE,
    "gfem.diffraction.efficiencies": UNREACHABLE,
    "gfem.diffraction.effective_medium": UNREACHABLE,
    "gfem.diffraction.jones": UNREACHABLE,
    "gfem.diffraction.power_balance": UNREACHABLE,
    # a thermal or electrostatic field is never a split one
    "gfem.thermo_optic_shift": UNREACHABLE,
    "gfem.route_phase": UNREACHABLE,
    "gfem.electro_optic_shift": UNREACHABLE,
    "gfem.heat_flow": UNREACHABLE,
    "gfem.heat_flow_per_length": UNREACHABLE,
    # a sampled aperture grid: it carries no mesh field and no symmetry plane
    "gfem.diffraction.propagate": UNREACHABLE,
    "gfem.cascade": SCATTERING,
}


def _annotation(parameter):
    """The annotation of a parameter as text, whether it was kept a string or not."""
    note = parameter.annotation
    if note is inspect.Parameter.empty:
        return ""
    return note if isinstance(note, str) else str(note)


def _readers():
    """Public names of the functions that take a field or a result.

    A function is named once, at the first public module that exports it
    (``gfem``, then ``gfem.plot``, then the submodules).
    """
    modules = [gfem, gfem.plot]
    modules += [
        importlib.import_module(f"gfem.{info.name}")
        for info in pkgutil.iter_modules(gfem.__path__)
        if not info.name.startswith("_")
    ]
    found, seen = set(), set()
    for module in modules:
        for name in getattr(module, "__all__", ()):
            function = getattr(module, name, None)
            if not inspect.isfunction(function) or function in seen:
                continue
            parameters = inspect.signature(function).parameters.values()
            if any(
                p.name in _READ_NAMES or _READS.search(_annotation(p))
                for p in parameters
            ):
                seen.add(function)
                found.add(f"{module.__name__}.{name}")
    return found


def test_every_public_reader_of_a_field_or_a_result_is_classified():
    found = _readers()
    assert found == set(TABLE), (
        f"unclassified: {sorted(found - set(TABLE))}; "
        f"no longer a reader: {sorted(set(TABLE) - found)}"
    )


@pytest.mark.parametrize("kind", [SUPPORTED, REFUSED, UNREACHABLE, SCATTERING])
def test_every_kind_has_a_row(kind):
    assert kind in TABLE.values()


def test_readers_with_an_untyped_result_are_found():
    # an ``Any`` annotation hides the type, so the parameter name finds them
    assert {
        "gfem.error_estimate",
        "gfem.electromagnetic_heating",
        "gfem.joule_heating",
    } <= _readers()
