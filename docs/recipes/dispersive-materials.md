# Dispersive materials

Give a region Drude, Lorentz, Debye or Djordjevic-Sarkar terms, sweep a band
and differentiate. A
{term}`dispersive material` is a {py:obj}`gfem.Material` whose `eps_r` is a
{term}`permittivity law`.

## Write a law

A law is a high-frequency permittivity `eps_inf` plus one or more {term}`dispersion terms <dispersion term>`. Frequencies are in Hz:

```python
import numpy as np

import gfem

# a gold-like Drude metal: plasma frequency 2.183e15 Hz (9.03 eV / h)
gold = gfem.Material(
    eps_r=gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Drude(plasma_frequency=2.183e15, damping=1.28e13)],
    ),
    name="gold",
)

# a polar crystal: one lossy Lorentz resonance at 12 THz
crystal = gfem.Material(
    eps_r=gfem.PermittivityLaw(
        eps_inf=2.5,
        terms=[gfem.Lorentz(delta_eps=4.0, resonance_frequency=12e12, damping=0.1e12)],
    )
)

# water-like relaxation, and an FR-4 datasheet value: 4.3 and tan δ = 0.02 at 1 GHz
water = gfem.Material(
    eps_r=gfem.PermittivityLaw(
        eps_inf=5.2, terms=[gfem.Debye(delta_eps=73.0, relaxation_frequency=19e9)]
    )
)
fr4 = gfem.Material(
    eps_r=gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9)
)
# the same law written out: eps_inf about 3.92 and one wideband term
written = gfem.PermittivityLaw(
    eps_inf=3.92,
    terms=[
        gfem.DjordjevicSarkar(delta_eps=1.135, low_frequency=1e3, high_frequency=1e12)
    ],
)

# a law is callable: the complex relative permittivity at f, Hz
f = np.linspace(1e9, 20e9, 200)
eps = fr4.eps_r(f)  # complex, Im eps <= 0
static = crystal.eps_r(0.0)  # the static permittivity, eps_inf + delta_eps
```

- **The terms** ({py:obj}`gfem.Drude`, {py:obj}`gfem.Lorentz`,
  {py:obj}`gfem.Debye`, {py:obj}`gfem.DjordjevicSarkar`) take positive
  strengths and frequencies: a gain medium is a constant permittivity.
- **A datasheet.**
  {py:obj}`PermittivityLaw.djordjevic_sarkar <gfem.PermittivityLaw.djordjevic_sarkar>`
  fits one term to a permittivity and loss tangent.
- **A metal at one frequency.**
  {py:obj}`PermittivityLaw.drude <gfem.PermittivityLaw.drude>` equals `eps` at
  `f`, then follows a Drude metal; tabulated $n, k$ give
  $\varepsilon = (n - ik)^2$.
- **A published fit.** Papers use $e^{-i\omega t}$, gfem
  $e^{+i\omega t}$: read `−i γ` as `+i γ` ({py:obj}`gfem.conventions`); eV give
  $f = E / h$, a relaxation time $f = 1 / (2\pi \tau)$.
- **Loss.** `conductivity` adds to a law; a nonzero `tan_delta` raises.
- **A crystal** ({doc}`anisotropic-materials`): three laws along `axes`. One
  law with `axes`, or a tensor `mu_r` or `conductivity`, raises.

## Take a law from cited data

A nitride guide in oxide, with gold electrodes. Each
{term}`library material` in {py:mod}`gfem.materials` is a plain
{py:obj}`gfem.Material` from one cited source:

```python
from scipy.constants import c

from gfem import materials

core = materials.silicon_nitride()
cladding = materials.silica()
electrode = materials.gold()
oxide_1550 = materials.silica(frequency=c / 1.55e-6)  # a constant, at 1.55 µm
```

- **The fitted range.** A solve outside a law's {term}`fitted range` warns
  `gfem.FittedRangeWarning`.
- **No static values.** Silicon nitride's law gives $\varepsilon_r(0) = 265$:
  use a constant from your process.
- **A constant at one frequency.** `frequency=` gives
  $\mathrm{Re}\,\varepsilon_r$ there, with no fitted range.
- **Lithium niobate.** {py:obj}`gfem.materials.lithium_niobate`
  ({doc}`electro-optic-phase`).
- **Your data.** {doc}`fit-measured-data`.

## A board over a wide band

A microstrip filter on FR-4, swept from 1 to 20 GHz adaptively.
`microstrip.msh` holds the substrate, a design region and a lumped port at each
end:

```python
import jax
import jax.numpy as jnp

mesh = gfem.Mesh.from_gmsh("microstrip.msh", length_unit="mm")
model = gfem.Model(
    mesh,
    materials={"substrate": fr4, "design": gfem.Material(eps_r=1.0)},
    boundaries=[gfem.PEC("ground"), gfem.PEC("trace"), gfem.Absorbing("outer")],
    ports=[gfem.LumpedPort("p1", "port1", "+z"), gfem.LumpedPort("p2", "port2", "+z")],
)
grid = np.linspace(1e9, 20e9, 300)
first = gfem.solve(model, gfem.Driven(frequency=grid, sweep="adaptive"))
problem = gfem.Driven(
    frequency=grid, sweep="adaptive", samples=first.sweep.sampled_frequencies
)


def passband_loss(eps):
    """Mean |S21|^2 deficit over the band, for a permittivity per design element."""
    m = model.with_material("design", gfem.MaterialField(eps_r=eps))
    s = gfem.solve(m, problem).s
    return jnp.mean(1 - jnp.abs(s["p2", "p1"]) ** 2)


n = len(mesh.elements("design"))
value, grad = jax.value_and_grad(passband_loss)(jnp.full(n, 2.0))
```

- The adaptive sweep needs no setting for a law or blend
  ({doc}`adaptive-sweep-gradient`); a weakly damped resonance, as in a library or fitted metal law, costs
  samples.
- A grid frequency on a lossless resonance raises `ValueError`.

## Metals in a topology optimization

To place a metal by gradients, blend it with a dielectric through
{term}`index interpolation`:

```python
density = jnp.asarray(start)  # one value per design element, 0 or 1 (a binary start)
cladding = gfem.Material(eps_r=1.444**2)
field = gfem.MaterialField.interpolate(density, cladding, gold, scheme="index")
blended = model.with_material("design", field)
```

- **Why the index.** A linear blend crosses
  $\operatorname{Re} \varepsilon \approx -2 \varepsilon_d$, a lossless plasmonic
  resonance; `scheme="index"` makes a grey element absorb.
- **Start from a binary design**: at 0.5 the gradient vanishes.
- **Driven problem and port mode.** A blend with a law end takes the sweeps
  and {py:obj}`gfem.PortMode` ($\operatorname{Re} \varepsilon > 0$, Ez on a
  line). Other problems and `Absorbing` faces raise.

{doc}`../tutorials/metal-bend` optimizes a gold bend this way.

## Plasmonic wave ports

A wave port or {py:obj}`gfem.PortMode` through a metal solves its plasmon,
bound where the metal's $\operatorname{Re} \varepsilon$ is below minus its
neighbour's.

- **Mode.** Mode 1 is the slowest bound mode; a thin film's long-range mode is
  `mode=2`.
- **Port data.** Put the voltage path across the dielectric gap, the polarity
  point on the dielectric side.
- **Walls.** Keep absorbing walls and layers off the metal.
- **Mesh.** Resolve the decay length.
- **Slow mode.** `gfem.SlowPortModeWarning`: a corner, edge or gap mode slower
  than the geometric estimate; check the mesh resolves it.
- **Overlaps.** Three-wave and photon-pair overlaps hold while attenuation
  $\alpha \ll \beta$; Kerr or Raman on the metal raises.

## Which problems take a law

| Problem | Takes a law | Refuses, with the remedy |
| --- | --- | --- |
| {py:obj}`gfem.Driven` | both sweeps, metals included | `Absorbing` face on a law region where $\operatorname{Re} \varepsilon \le 0$: move it into a dielectric |
| {py:obj}`gfem.Eigenmode` | modes nearest the target | target in the {term}`unresolved band`: move or refine; a mode with non-positive {term}`energy permittivity`: use `gfem.Conductor`; `Absorbing` face beside a law: add a dielectric layer |
| {py:obj}`gfem.PortMode`, wave ports | a {term}`dispersive cross-section`, a law blend with $\operatorname{Re} \varepsilon > 0$, or a {term}`plasmonic cross-section` | a sign change in the band: split it; a metal-only section: add a dielectric; an unbound plasmon near the resonance: drop those frequencies; an absorbing edge or layer on the metal: use a PEC wall; a bend or magnetic neighbour: use a straight guide, $\mu_r = 1$; an Ez line port: use Hz |
| {py:obj}`gfem.Electrostatic` | the {term}`static permittivity` `law(0)` | a Drude law has none: use a `PEC` terminal |

{py:obj}`gfem.interface_participation` raises on a side in a law region
({doc}`measurements`).

## Gradients

Design inputs differentiate on a model with a law: a
{py:obj}`gfem.MaterialField` elsewhere, mesh nodes, sheet fills, lumped values,
and the law's own numbers. Build the law inside the differentiated function and
scale each frequency by a reference:

```python
f_ref = 12e12  # Hz


def loss(x):
    law = gfem.PermittivityLaw(
        eps_inf=2.5,
        terms=[
            gfem.Lorentz(
                delta_eps=x[0], resonance_frequency=f_ref * x[1], damping=0.1e12
            )
        ],
    )
    m = model.with_material("substrate", gfem.Material(eps_r=law))
    s = gfem.solve(m, gfem.Driven(frequency=grid)).s
    return jnp.mean(jnp.abs(s["p1", "p1"]) ** 2)


grad = jax.grad(loss)(jnp.array([4.0, 1.0]))  # by the strength and by f0 / f_ref
```

- A frequency derivative is per hertz, about 1e-11 against order-one
  strengths: scale by `f_ref`.
- Driven S, kept fields, eigenfrequency and Q differentiate by the law, on both
  sweeps.

What raises ({doc}`../capabilities` lists all):

- An eigenmode's participations, `q_port` and field by a law's numbers raise
  `gfem.NonDifferentiableError`, as does a law built inside the function and
  passed to `interpolate`: differentiate the eigenfrequency or Q.

## Check your results

- **Against a constant material.** Where $\operatorname{Re} \varepsilon > 0$, a
  law region solves at one frequency as a constant of the law's value:

  ```python
  f0 = 5e9
  eps = complex(fr4.eps_r(f0))
  constant = gfem.Material(
      eps_r=eps.real, tan_delta=-eps.imag / eps.real, conductivity=fr4.conductivity
  )
  check = model.with_material("substrate", constant)
  # S of `check` at f0 equals S of `model` at f0 to the solver tolerance
  ```

- **Where the power goes.** With no damping, $1 - |S_{11}|^2 - |S_{21}|^2$ is
  the absorbed power.

How gfem itself is checked: {doc}`../verification`.

## Limits

- **Permeability.** {doc}`dispersive-permeability`: `mu_r` takes a permeability law, not this one.
- **Measured n and k.** Fit them with {py:obj}`gfem.fit_permittivity`
  ({doc}`fit-measured-data`); outside the {term}`fitted range` a solve warns.
- **Eigenmodes near an accumulation point.** Modes crowd at a law's
  resonance and where $\varepsilon_1 = -\varepsilon_2$ across a surface. Near
  one the solve warns `gfem.ModeCrowdWarning`, or stops after 100 restarts with
  `gfem.EigenmodeConvergenceError`, as it may where a lossy region's
  {term}`modal overlap` exceeds 10. Move the target or use a
  `gfem.Driven` sweep ({ref}`why <modes-of-a-dispersive-model>`).
- **The skin depth** is tens of nanometres at optical frequencies.
- **A law may fill a perfectly matched layer** ({doc}`perfectly-matched-layer`): its stretch stays tuned to the reference frequency, so a layer in index $n$ reflects $R_0^{\,nf/f_\text{ref}}$.

## Next

{doc}`../tutorials/metal-bend`, {py:obj}`gfem.PermittivityLaw`,
{doc}`fit-measured-data`, {py:mod}`gfem.materials`,
{doc}`../capabilities`, {doc}`s-parameter-gradient`,
{doc}`eigenmode-gradient`, {doc}`frequency-sweep`.
