# Flux-limited diffusion solver

This directory is the implicit grey flux-limited diffusion (FLD) radiation solver used by `QuokkaSimulation` when
`RadSystem_Traits<problem_t>::use_fld` is true (see `src/radiation/fld_coupling.hpp`). It is 3-D only and is built as
the static library `fld_solver`.

## Optional AMReX features

Three AMReX features are used when the AMReX in use has them, and are detected at compile time. Without them the code
takes a slower path with the same results:

- `SpMatrix::updateValues` (new values for a matrix that is already split into local and remote parts): otherwise the
  matrix is split again from the new values (`CompositeABecOperator.cpp`).
- `MLMG::applyCycles` (one V-cycle without residual norms): otherwise `MLMG::solve` with one fixed iteration and zero
  tolerances (`CompositePreconditioner.cpp`).
- `Gpu::StreamOrderedRegion` (AMReX PR #6296) around each FLD step: otherwise AMReX's default stream synchronization
  (`src/radiation/fld_coupling.hpp`).

## Contents

- `RadiationMaterial.H`, `RadiationMaterialImpl.H`: the coupled radiation energy and gas temperature backward-Euler step
  over an AMR hierarchy (nonlinear elimination of the temperature, Newton-Krylov on the radiation energy), with the
  Levermore-Pomraning flux limiter, the O(v/c) terms, Marshak (Robin), Neumann, and periodic boundaries.
- `NewtonKrylovSolver.H`: the Newton-Krylov iteration.
- `CompositeGridTopology`, `CompositeABecOperator`: the composite (all-level) cell-centred diffusion operator
  `a A - b div(B grad)` assembled as one sparse matrix, with conservative coarse/fine fluxes.
- `MLABecLapAMG`, `CompositePreconditioner`: GMRES on that matrix, preconditioned with AMReX's algebraic multigrid
  (`AlgMG`) or one geometric `MLMG` V-cycle.
- `DiffusionHierarchy`, `FLDFieldOps`, `HostStaging`, `ABecCoefficients.H`, `Opacity.H`, `SolverSummary.H`: the AMR
  hierarchy, field utilities, and solver options and diagnostics.
