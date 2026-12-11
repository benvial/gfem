# Large driven models

A photonic device several wavelengths across, a guide inside a
{term}`perfectly matched layer`, or a circuit on a fine mesh can need more
memory than the direct solver's factorization allows. An iterative solver
trades that memory for iterations. This page picks one and checks it.

## Solve with the p-multigrid solver

```python
import gfem

options = gfem.SolverOptions(linear_solver="pmg_gmres")
result = gfem.solve(model, problem, options=options)
result.sweep.iterations  # Krylov iterations per excited port, per frequency
```

The model and problem are those of {doc}`solve-a-device`. The S, fields and
gradients come back as from any other solver.

The solver splits the field in two. It solves one part exactly: the
{term}`direct set`. That part holds the lowest-order (Whitney) unknown of every
mesh edge, which carries the long-range propagation and the static fields,
and every unknown of a cell in a perfectly matched layer or of a
{term}`poor cell`: a tetrahedron with $L_\mathrm{max} > 10\, h_\mathrm{min}$,
where $h_\mathrm{min} = 3V / S_\mathrm{max}$ ($V$ its volume, $S_\mathrm{max}$
its largest face area), as in a thin film meshed one cell across. The
higher-order rest it smooths patch by patch, around
each mesh vertex. Together these make the {term}`p-multigrid`, and GMRES runs
on it. `tolerance` bounds the preconditioned residual, as for
`"bddc_gmres"`: it is not the error of S (see {py:obj}`gfem.SolverOptions`).

## When the direct solver does not fit

The default `linear_solver="auto"` leaves `"direct"` when its estimate, about
48 KiB per unknown, passes half the memory the process may use, and says so on
the `"gfem.solver"` logger. Two iterative solvers take over:

- **`"pmg_gmres"`** for a driven problem in 3D at order 1 to 4, in one
  process, periodic pairs, Bloch wave vectors and Floquet ports included, and
  across MPI ranks, one periodic pair and a Bloch wave vector included, when
  you name it.
- **`"bddc_gmres"`** across MPI ranks when you leave `"auto"`, and for
  electrostatic, thermal and DC conduction problems.

Pick `"pmg_gmres"` for a model several wavelengths across. Its iteration count
stays near 10 as the model grows, where `"bddc_gmres"`'s grows with the size
in wavelengths.

## Across MPI ranks

`"pmg_gmres"` runs across MPI ranks when you set it; `"auto"` still picks
`"bddc_gmres"` there (or `"direct"` with a perfectly matched layer). The mesh
gives rank 0 no cells, so `N` ranks hold `N - 1` parts. The V-cycle is the one
of a single process, and the iteration count stays within 2 of it at order 2
and within 3 at order 3. The rank interface and one layer of cells on each side
of it are solved exactly, so the direct set grows with the number of parts,
and shrinks as a share of the unknowns as each part grows. Its direct level
runs on MUMPS across ranks with the MPI PETSc stack, and on rank 0 without it;
S and the iterations do not depend on the route. A model with one periodic
pair runs across ranks too, with or without a Bloch wave vector: where the
parts cut the pair's axis, the seam joins two ranks and its unknowns are solved
exactly with the rank interface. Floquet ports do not run across ranks on any
solver.

## How much memory it needs

`"auto"` estimates the p-multigrid's memory as

$$M \approx c_p N + c_d \,(D - W),$$

where:

- $N$ is the number of unknowns;
- $D$ is the size of the direct set and $W$ the number of mesh edges, so
  $D - W$ counts the higher-order unknowns solved exactly;
- $c_p \approx 8$ KiB at order 2, 16 KiB at order 3 and 32 KiB at order 4
  ($2^{p+1}$ KiB);
- $c_d \approx 48$ KiB, the direct solver's figure per unknown.

The estimate is multiplied by `frequency_workers`.

On a mesh without a layer or poor cells, the direct set is about a fifth of
the unknowns at order 2, and the solver needs about a quarter of the direct
solver's memory. In a model with a perfectly matched layer, the layer's
unknowns are on the direct set: when the layer holds most of the unknowns,
the memory approaches the direct solver's. `"auto"` picks `"pmg_gmres"` when
this estimate fits the memory the process may use.

## Read what the solver built

Turn on the solver logger:

```python
import logging

logging.basicConfig()
logging.getLogger("gfem.solver").setLevel(logging.INFO)
```

Each build of the p-multigrid logs one record, such as

```text
p-multigrid at 193414 GHz: 1,250,312 of 6,570,104 DOFs on the direct set (19.0 %; PML DOF share 0.0 %, 0 poor cells)
```

The direct-set share is the fraction of the unknowns solved exactly. Above
about 40 % the solver's memory nears the direct solver's: the record's PML
share and poor-cell count tell which one is responsible. When `"auto"`
chooses the solver, one more record gives the direct solver's estimate, its
budget and the p-multigrid's estimate.

## Check your results

- **A tighter tolerance.** Solve again with `tolerance=1e-8` and compare the
  quantity you read (S, or B or power flow at low frequency), not only S.
  A change well below what you need says the default was enough.
- **Against the direct solver on a shorter model.** Cut the guide to a length
  that `linear_solver="direct"` solves, solve it with both, and compare S.
- **Iterations per port.** `result.sweep.iterations` stays near 10. A count in
  the dozens, or a {py:obj}`gfem.LinearSolverConvergenceError`, points to the
  mesh: check it for layers of thin cells. Otherwise use
  `linear_solver="direct"` if it fits, or a looser tolerance.
- **Iterations follow the mesh, not the order.** They depend on how many cells
  span a wavelength in the material: about 9 at 4.5 cells per wavelength, 11 at
  3, 15 at 2.2, 25 at 1.8 and 35 to 40 at 1.5, at every order. When they
  climb, refine the mesh; raising the order does not help.

How gfem itself is checked: {doc}`../verification`.

## Limits

- **Orders 1 to 4**: order 5 and above raise when {py:obj}`gfem.SolverOptions`
  is built, because there its factors take as much memory as the direct
  solver's and their setup is slower. At order 1 the solver is the direct solver
  plus a few GMRES steps, and `"auto"` never picks it there.
- **MPI ranks**: `"auto"` picks `"bddc_gmres"` across ranks; name `"pmg_gmres"`
  to run it there, on periodic and Bloch models too.
- **A Bloch wave vector costs memory**: its smoother holds dense block inverses
  and its direct level is an LU, so `"auto"` weighs 1.5 times the per-unknown
  bytes and twice the direct-set bytes.
- **No GPU and no 2D model.**
- **Driven problems only**: eigenmode, electrostatic, thermal and DC
  conduction problems raise and name their own default.
- **The gauge costs memory**: with `gauge="tree_cotree"`, and with
  `gauge="auto"` below the cutoff, the {term}`tree-cotree gauge` runs on the
  p-multigrid and keeps S, the field and gradients within the tolerance of the
  gauged direct solve down to $k_0 h_\mathrm{min} = 10^{-8}$, where the
  ungauged V-cycle loses the field. The gauge space's operator and the smoother's
  copy double the per-unknown bytes (`"auto"` weighs twice as much), and
  an `"auto"` gauge runs ungauged, and says so in the log, where only the
  ungauged solve fits. One process; `"bddc_gmres"`, periodic pairs, Bloch wave
  vectors, Floquet ports and MPI ranks are not gauged.
- **Optimization loops**: each design builds the solver again, starting its
  iterations from the previous design's solution.
- **Reuse across a sweep**: a reused BDDC or p-multigrid preconditioner is set
  up again before a step an octave from the frequency it was set up at, and
  when a reused step costs as much as the mean per step since the setup.
- **Small models**: on a model of a few hundred thousand unknowns the direct
  solver is faster; keep `"auto"`.

## Next

- {doc}`perfectly-matched-layer` for the layer the solver takes on its direct
  set.
- {doc}`distributed-solve` for `"bddc_gmres"` across MPI ranks.
- {doc}`../project/scaling` for times and memory on one node.
- {doc}`../capabilities` for every solver at a glance.
