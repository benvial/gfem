r"""The flux recovery's layer: stretched weights, the cut, the cache key.

A unit cube of air in a layer on all six sides (`pml_cases.box`, 2 cells per
um, thickness 0.5 um): nothing is solved.
"""

import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem._engine import estimate
from gfem._pml import layer_tetrahedra, stretch

AIR = gfem.Material()


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = pc.box(tmp_path_factory.mktemp("layer") / "b.msh", pc.SIDES, cells=2)
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _faces_between_layer_and_air(model) -> int:
    """Faces shared by a layer tetrahedron and a physical one, from the tetrahedra."""
    tets = np.sort(np.asarray(model.mesh.tetrahedra), axis=1)
    in_layer = layer_tetrahedra(model.mesh, model.pml)
    owners: dict[tuple, list[bool]] = {}
    for tet, layer in zip(tets, in_layer, strict=True):
        for drop in range(4):
            face = tuple(np.delete(tet, drop))
            owners.setdefault(face, []).append(bool(layer))
    return sum(len(o) == 2 and o[0] != o[1] for o in owners.values())


def test_the_cut_runs_along_the_faces_between_the_layer_and_the_physical_region(model):
    st = stretch(model, [pc.F0])
    cut = estimate.FluxRecovery(model, 2, cracks=True, stretch=st, layer_cut=True)
    uncut = estimate.FluxRecovery(model, 2, cracks=True, stretch=st)
    # 6 faces of the unit cube, 2 x 2 squares each, 2 triangles per square
    assert len(cut._cracks) == _faces_between_layer_and_air(model) == 48
    assert len(uncut._cracks) == 0


def test_the_layer_weights_are_the_moduli_of_the_stretched_tensors(model):
    st = stretch(model, [pc.F0])
    rec = estimate.FluxRecovery(model, 2, cracks=True, stretch=st)
    side = next(s for s in st.layers.sides if s.label == "-x")
    depth = 0.4  # um, inside the layer cell, 0.8 of its thickness
    sigma = st.stretch_maximum(side) * (depth / (side.thickness * 1e6)) ** 2
    mod = np.sqrt(1 + sigma**2)
    scale = rec.built.scale
    point = rec.built.mesh(-depth * 1e-6 / scale, 0.5e-6 / scale, 0.5e-6 / scale)
    # |Lambda| = (1 / |s_x|, |s_x|, |s_x|) along a face normal to x: the curl
    # term's weight |nu'|^-1 = |Lambda| |mu|; the energy weight its inverse
    # and the flux weight the inverse of the permittivity's modulus
    expected = np.diag([1 / mod, mod, mod])
    np.testing.assert_allclose(np.reshape(rec.mu(point), (3, 3)), expected, rtol=1e-12)
    np.testing.assert_allclose(
        np.reshape(rec.mu_inverse(point), (3, 3)), np.linalg.inv(expected), rtol=1e-12
    )
    flux, mass = rec.layer_weights(rec.eps_inverse, rec.eps)
    np.testing.assert_allclose(np.reshape(mass(point), (3, 3)), expected, rtol=1e-12)
    np.testing.assert_allclose(
        np.reshape(flux(point), (3, 3)), np.linalg.inv(expected), rtol=1e-12
    )


def test_the_physical_region_keeps_its_background_weights(model):
    st = stretch(model, [pc.F0])
    rec = estimate.FluxRecovery(model, 2, cracks=True, stretch=st)
    scale = rec.built.scale
    point = rec.built.mesh(0.5e-6 / scale, 0.5e-6 / scale, 0.5e-6 / scale)
    np.testing.assert_allclose(np.reshape(rec.mu(point), (3, 3)), np.eye(3), rtol=1e-12)


def test_the_recovery_cache_keys_the_stretch_and_the_cut(model):
    cache = estimate.RecoveryCache()
    a = stretch(model, [pc.F0])
    again = stretch(model, [pc.F0])
    other = stretch(model, [2 * pc.F0])
    first = cache.recovery(model, 2, cracks=True, stretch=a)
    assert cache.recovery(model, 2, cracks=True, stretch=again) is first
    assert cache.recovery(model, 2, cracks=True, stretch=other) is not first
    assert cache.recovery(model, 2, cracks=True, stretch=a, layer_cut=True) is not first
    assert cache.recovery(model, 2, cracks=True) is not first
