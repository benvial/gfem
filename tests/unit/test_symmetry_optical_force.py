"""The parity rule of the force and torque on declared symmetry planes."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import gfem
from gfem import _split
from gfem._engine.optical_force import parity_scales


def _model(*axes):
    planes = tuple(gfem.SymmetryPlane(a, "PEC") for a in axes)
    return SimpleNamespace(symmetry_planes=planes)


@pytest.mark.parametrize(
    ("axes", "force", "torque"),
    [
        ((), [1, 1, 1], [1, 1, 1]),
        (("y",), [2, 0, 2], [0, 2, 0]),
        (("x", "z"), [0, 4, 0], [0, 0, 0]),
        (("x", "y", "z"), [0, 0, 0], [0, 0, 0]),
    ],
)
def test_the_scales_follow_the_planes_normals(axes, force, torque):
    f, t = parity_scales(_model(*axes))
    np.testing.assert_array_equal(f, force)
    np.testing.assert_array_equal(t, torque)


def test_a_sector_model_counts_its_fixed_planes_only():
    split = gfem.SymmetryPlane("x", "both")
    fixed = gfem.SymmetryPlane("y", "PEC")
    # a sector model keeps the planes as declared, with a wall on the split one
    sector = SimpleNamespace(
        symmetry_planes=(gfem.SymmetryPlane("x", "PMC"), fixed), _split=(split, fixed)
    )
    f, t = parity_scales(sector)
    np.testing.assert_array_equal(f, [2, 0, 2])
    np.testing.assert_array_equal(t, [0, 2, 0])
    only = SimpleNamespace(
        symmetry_planes=(gfem.SymmetryPlane("x", "PEC"),), _split=(split,)
    )
    f, t = parity_scales(only)
    np.testing.assert_array_equal(f, [1, 1, 1])
    np.testing.assert_array_equal(t, [1, 1, 1])


def test_the_force_of_a_2d_split_model_is_refused_by_its_planes():
    # a 2D field that is no plain Field (a split one) of a model with planes is
    # refused by the planes before the type and the split checks read it
    field = SimpleNamespace(mesh=SimpleNamespace(dim=2))
    model = SimpleNamespace(symmetry_planes=(gfem.SymmetryPlane("x", "both"),))
    with pytest.raises(NotImplementedError, match=r"optical_force.*symmetry planes"):
        gfem.optical_force(field, "core", model=model)


@dataclasses.dataclass(frozen=True)
class _Part:
    """The attributes of a `Field` that `image_fields` reads."""

    coefficients: np.ndarray
    _point_sources: tuple = ()
    _symmetry_planes: tuple = ()


def _wall(axis, wall, position=0.0):
    return (gfem.SymmetryPlane(axis, wall, position=position), None)


def test_image_fields_combine_the_parts_with_the_signs_of_the_reflections():
    model = SimpleNamespace(symmetry_planes=(gfem.SymmetryPlane("x", "both"),))
    even = _Part(np.array([1.0, 2.0]), (("a", (0.0, 0.0, 1.0)),), (_wall("x", "PMC"),))
    odd = _Part(np.array([0.5, 4.0]), (("b", (1.0, 0.0, 0.0)),), (_wall("x", "PEC"),))
    ((h0, same), (h1, mirrored)) = _split.image_fields(_Split((even, odd)), model)
    assert (h0, h1) == ((), (0,))
    np.testing.assert_array_equal(same.coefficients, [1.5, 6.0])
    np.testing.assert_array_equal(mirrored.coefficients, [0.5, -2.0])
    # the union by name of the parts' point sources
    assert [n for n, _ in mirrored._point_sources] == ["a", "b"]


class _Split(gfem.SplitField):
    """A `SplitField` of stand-in parts, which skips the mesh checks."""

    def __init__(self, parts):
        object.__setattr__(self, "parts", tuple(parts))


def test_image_fields_of_a_model_without_split_plane_is_the_field_itself():
    field = _Part(np.array([1.0]), (), ())
    model = SimpleNamespace(symmetry_planes=(gfem.SymmetryPlane("y", "PEC"),))
    ((h, same),) = _split.image_fields(field, model)
    assert h == ()
    assert same is field


def test_image_fields_refuse_a_part_whose_walls_are_not_the_models():
    model = SimpleNamespace(symmetry_planes=(gfem.SymmetryPlane("x", "both"),))
    elsewhere = _Part(np.array([1.0]), (), (_wall("x", "PMC", position=0.3),))
    with pytest.raises(ValueError, match="not solved on this model"):
        _split.image_fields(_Split((elsewhere,)), model)
