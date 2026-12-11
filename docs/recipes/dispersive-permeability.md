# Dispersive permeability

A magnetic resonance, as in a split-ring medium or a ferrite, is a
{term}`permeability law`: a {py:obj}`gfem.PermeabilityLaw` as the scalar
`mu_r` of a `Material`, beside any `eps_r`. It takes the same terms as a
permittivity law, with `delta_eps` the strength in the permeability. The
board of {doc}`dispersive-materials` gets a magnetic substrate with a
Lorentz resonance at 10 GHz, and the sweep stays below it:

```python
ring = gfem.Material(
    eps_r=2.0,
    mu_r=gfem.PermeabilityLaw(
        mu_inf=1.0,
        terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10e9, damping=0.5e9)],
    ),
)
magnetic = model.with_material("substrate", ring)
below = np.linspace(1e9, 8e9, 15)
s = gfem.solve(magnetic, gfem.Driven(frequency=below)).s
mu = ring.mu_r(below)  # complex, Im mu <= 0, the value each frequency sees
```

- **What runs.** 3D {py:obj}`gfem.Driven` solves (lumped ports, wave ports,
  sources, incident fields, a perfectly matched layer, `Absorbing` faces of
  order 1 and 2, both sweeps), 3D {py:obj}`gfem.Eigenmode` solves (frequency,
  Q, mode energy with the magnetic dispersion term, participation, wave ports)
  and {py:obj}`gfem.PortMode` solves ({ref}`below <mu-port-modes>`).
  `jax.grad` reaches the law's numbers through driven outputs, port modes and
  the eigenfrequency and Q, and the mesh nodes through driven outputs, port
  modes and eigenmode outputs.
- **Loss.** Under $e^{+i\omega t}$ a lossy law has $\mathrm{Im}\,\mu_r < 0$.
- **Where $\mu_r$ is zero.** A frequency where $|\mu_r|$ is at round-off of zero
  raises `ValueError`; above the resonance $\mathrm{Re}\,\mu_r$ changes sign
  and the medium is evanescent. A pole, $\mu_r=0$ or $\mathrm{Re}\,\mu_r\le0$
  in a port cross-section, or behind an `Absorbing` face, raises `ValueError`
  too.
- **What raises, naming the region.** A 2D model, a Floquet face, an
  eigenmode `Absorbing` face on the region, a second-order port absorbing edge
  beside the region, a region with both a permittivity and a permeability law
  beside an absorbing boundary, a split-symmetry wave port on a law section,
  estimators and refinement, Kerr, the first-order shifts, a Purcell dipole in
  the region, a background layer, a `MaterialField` or blend, and a
  permeability law per axis. A permittivity law as `mu_r`, or a permeability
  law as `eps_r`, raises `TypeError`.
- An eigenmode's field outputs and ratios (`e_fields`, participations,
  `q_port`) differentiate by the other regions' materials, the mesh nodes and
  lumped values: their mode energy carries the magnetic term. By a law's
  numbers, or on a periodic model, they raise
  ({py:obj}`gfem.NonDifferentiableError`); the frequency and Q differentiate
  by the law.

(mu-port-modes)=

## Port modes and wave ports

A {py:obj}`gfem.PortMode` on a guide whose face holds the law solves the 2D
cross-section problem with $\mu_r(\omega)$ read at each frequency, so
$n_\mathrm{eff}(\omega)$ follows the dispersion of the medium. The call is
the one of {doc}`waveguide-dispersion`, `gfem.PortMode("p1", frequency)`, on
a model whose `Material` carries the law.

A wave port on such a face runs in a {py:obj}`gfem.Driven` and in a
{py:obj}`gfem.Eigenmode` solve: the port's boundary term uses the mode at
each frequency, and the eigenmode solve sees the frequency dependence of the
term. A driven `Absorbing` face on the region runs at order 1 and 2, and so
does the order-1 absorbing edge of a port section beside a law.

Gradients follow the same paths as for a permittivity law:

- by the law's parameters, the mesh nodes and the $\varepsilon_r$ of a
  neighbouring region, through port modes and driven wave ports, including an
  absorbing edge beside a law;
- the traced characteristic impedance by the $\varepsilon_r$ of a neighbour on
  every path, and $Z_{PV}$ by the law's own parameters. Traced $Z_{PI}$ and
  $Z_{VI}$ by the law's own parameters raise
  {py:obj}`gfem.NonDifferentiableError`; read the mode's $Z_{PV}$ instead;
- the eigenfrequency and Q, and the eigen `q_port`, by the $\varepsilon_r$
  and the nodes of regions off a law port face. The law's own parameters at
  the face raise.

## Next

{doc}`dispersive-materials`, {py:obj}`gfem.PermeabilityLaw`,
{py:obj}`gfem.conventions`, {doc}`../capabilities`.
