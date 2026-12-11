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
mesh edge, and every unknown of a cell in a perfectly matched layer or of a
{term}`poor cell`, such as a thin film meshed one cell across. It
smooths the higher-order rest around each mesh vertex.
Together these make the {term}`p-multigrid`, and GMRES runs on it.
`tolerance` bounds the preconditioned residual, as for `"bddc_gmres"`: it is
not the error of S (see {py:obj}`gfem.SolverOptions`).

## When the direct solver does not fit

The default `linear_solver="auto"` leaves `"direct"` when its estimate, about
48 KiB per unknown, passes half the memory the process may use, and says so on
the `"gfem.solver"` logger. Two iterative solvers take over:

- **`"pmg_gmres"`** for a 3D driven problem at order 1 to 4, periodic, Bloch
  and Floquet models included.
- **`"bddc_gmres"`** across MPI ranks when you leave `"auto"`, and for
  electrostatic, thermal and DC conduction problems.

Pick `"pmg_gmres"` for a model several wavelengths across. Its iteration count
stays near 10 as the model grows, where `"bddc_gmres"`'s grows with the size
in wavelengths.

## Across MPI ranks

Name `"pmg_gmres"` to run it across MPI ranks; `"auto"` keeps `"bddc_gmres"`
there. Rank 0 holds no cells, so `N` ranks hold `N - 1` parts. The rank
interface and one layer of cells around it join the direct set, so the
iteration count stays within 2 or 3 of one process's. The direct level runs on MUMPS with the MPI PETSc stack and on rank 0
without it, with the same S. Periodic and Bloch models run too; Floquet ports
run across ranks on no solver.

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

Without a layer or poor cells, the direct set is about a fifth of the
unknowns at order 2, and the solver needs about a quarter of the direct
solver's memory. A perfectly matched layer's unknowns are on the direct set,
so a model that is mostly layer nears the direct solver's memory.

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

Above about 40 % on the direct set the memory nears the direct solver's; the
PML share and poor-cell count say why. When `"auto"` chooses the solver, one
more record gives both estimates and the budget.

## Check your results

- **A tighter tolerance.** Solve again with `tolerance=1e-8` and compare the
  quantity you read (S, or B or power flow at low frequency), not only S.
- **Against the direct solver on a shorter model.** Cut the guide to a length
  that `linear_solver="direct"` solves, solve it with both, and compare S.
- **Iterations per port.** `result.sweep.iterations` stays near 10. A count in
  the dozens, or a {py:obj}`gfem.LinearSolverConvergenceError`, points to the
  mesh: check it for layers of thin cells. Otherwise use
  `linear_solver="direct"` if it fits, or a looser tolerance.
- **Iterations follow the mesh, not the order**: about 9 at 4.5 cells per
  material wavelength, 15 at 2.2 and 35 to 40 at 1.5, at every order. When
  they climb, refine the mesh.

How gfem itself is checked: {doc}`../verification`.

## Limits

- **Orders 1 to 4**: order 5 and above raise, as the factors then cost the
  direct solver's memory. At order 1 the solver is its direct level plus a few
  GMRES steps, and `"auto"` never picks it there.
- **A Bloch wave vector costs memory**: `"auto"` weighs 1.5 times the per-unknown bytes and twice the
  direct-set bytes.
- **The gauge costs memory**: with `gauge="tree_cotree"`, or `"auto"` below
  the cutoff, the {term}`tree-cotree gauge` runs on the p-multigrid and keeps
  the gauged direct solve's digits down to $k_0 h_\mathrm{min} = 10^{-8}$.
  `"auto"` weighs twice the per-unknown bytes, and an `"auto"` gauge runs
  ungauged, and logs it, where only that fits. One process only; periodic,
  Bloch and Floquet models are not gauged.
- **No GPU and no 2D model.**
- **Driven problems only**: eigenmode, electrostatic, thermal and DC
  conduction problems raise and name their own default.
- **Optimization loops**: each design builds the solver again, starting its
  iterations from the previous design's solution.
- **Reuse across a sweep**: the preconditioner is rebuilt an octave from its
  setup frequency, or when a reused step costs the mean step since setup.
- **Small models**: below a few hundred thousand unknowns the direct solver is
  faster; keep `"auto"`.

## Next

- {doc}`perfectly-matched-layer` for the layer the solver takes on its direct
  set.
- {doc}`distributed-solve` for `"bddc_gmres"` across MPI ranks.
- {doc}`../project/scaling` for times and memory on one node.
- {doc}`../capabilities` for every solver at a glance.
