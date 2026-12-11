# Split symmetry planes

A fixed wall (`"PEC"` or `"PMC"`) on a {term}`symmetry plane` keeps one parity
of the drive ({doc}`cross-sections`). Declare
`symmetry_planes=gfem.SymmetryPlane("y", "both")` in {py:obj}`gfem.Model`
instead and the device is split: the drive may break the symmetry, and every
output is the full device's. gfem solves each parity sector on the cut mesh and
adds them.

## Cost and scope

With $m$ split planes there are $2^m$ solves, each on $1/2^m$ of the volume.
Only {py:obj}`gfem.Driven` takes a split plane, in 3D and 2D, uniform and
adaptive. {py:obj}`gfem.Eigenmode` and {py:obj}`gfem.PortMode` refuse it.

Sources are dipoles, {py:obj}`gfem.LineCurrent` and
{py:obj}`gfem.SurfaceCurrent`, each projected on the sectors. An incident
field or a {py:obj}`gfem.PolarizationSource` is refused.

The results are S, the port waves, `emitted_power`, `port_modes`, `offsets`
and, with `keep_fields`, the fields (below). {py:obj}`gfem.error_estimate` and
{py:obj}`gfem.refine_mesh` refuse a split model.

## Fields

`result.e_field(f, "p1")` and `h_field` return a {py:obj}`gfem.SplitField`: the
field on the meshed half as a sum of one {py:obj}`gfem.Field` per parity
sector. No sector's field is the device's alone, so the parts are not summed
into one field of the mesh. `parts` holds them in sector order, with the
drive's weight on each sector already multiplied in. Reading goes through the
sum:

```python
field = result.e_field(f, "p1")  # a SplitField
parts = field.parts  # one Field per sector, weight included
value = field.at([x, y, z])  # full device's E, either half, V/m
```

`at`, {py:obj}`gfem.sample`, `to_vtu`, `to_meshio` and `to_pyvista` give the
full device's field, with the parts unfolded across the planes (the exports
unfold by default). `recovered()` gives a recovered field of the sum, and the
2D {py:obj}`gfem.plot.field` draws it. An adaptive sweep keeps the fields in
full.

## Measurements

The readers below take a split result and give the full device's value, each
computed part by part and added:

- `power_flow`, `dissipated_power`, `electric_energy`, `region_mean`;
- `element_mean`, over the meshed elements, the images entering through
  `parts`;
- {py:obj}`gfem.purcell_factor`;
- {py:obj}`gfem.optical_force`, the force and torque on a body, which sum the
  body and its images;
- {py:obj}`gfem.far_field`, whose amplitude is summed over the parts, and the
  outputs derived from it.

## Gradients

Under {py:obj}`jax.grad` a split solve differentiates the frequency, the node
coordinates and the material and port inputs. A sector that borrows a wave-port
lead refuses, per input, the frequency, the node coordinates and the inputs on
the cut port's face: the error names the surface and the remedies. A traced
frequency works otherwise. Under `jax.jit` a traced frequency or port-face
input with a cut wave port is refused.

## Ports

A wave port or a lumped port that a split plane cuts is solved per sector, and
{py:obj}`gfem.PortModeResult` (``walls``) gives the wall of each plane that cuts it.

A port the plane does not cut has a mirror copy on the other side. gfem adds
it as an *image port*, named `"<port>~<axes>"`: `"out~x"` for a port `out`
mirrored by $x$, `"out~xz"` by $x$ and $z$. S has a row and column for it,
each copy carries 1 W on its own face, and `excite` accepts the name.
{py:obj}`gfem.NetworkParameters.renamed` renames it:

```python
s = result.s.renamed({"out~x": "out_m"})
```

A port you name like an image is refused. So is an image of a port with
`kept_modes`. In 2D the image keeps the port's $+z$ arrow, for $E_z$ and $H_z$
alike.

## Agreement with the full device

Split and full models agree to $10^{-15}$ to $4 \times 10^{-14}$ at a relative
tolerance of $10^{-8}$, on a plate with a dipole, on wave and lumped ports cut
by one and two planes, on a T splitter with images, and on a 2D slab. The kept
fields, the readers, the optical force, the far field and the gradients agree
with the full device in the same cases, to the round-off of the sum and the
finite-difference step ({doc}`../verification`).
