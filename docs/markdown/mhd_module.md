# Magnetohydrodynamics Module

> **Warning: Beta feature**
>
> The MHD module has not yet been exercised in a published science application with Quokka and should currently be treated as **beta**.
>

The magnetohydrodynamics (MHD) module augments Quokka's Euler solver with
magnetic fields while keeping the discrete divergence of \\(\vec{B}\\) exactly
zero. It is built on the same method-of-lines framework described in
[Equations](equations.md), but introduces face- and edge-centred fields to
support constrained transport.

## Finite-volume discretization

- Cell-centred conserved variables (\\(\rho\\), \\(\rho\vec{v}\\), \\(E_{\text{gas}}\\) and
  optional scalars) live in the same `MultiFab` as the hydrodynamics module.
  Magnetic fluxes \\(B_1\\), \\(B_2\\), \\(B_3\\) are stored on face-centred `MultiFab`s so
  that each component is collocated with its normal face area.
- Edge-centred electromotive forces (EMFs) are defined on a third staggered grid
  and assembled on demand. This staggered arrangement lets the induction update
  follow Stokes' theorem exactly, ensuring \\(\nabla \cdot \vec{B}=0\\) to machine
  precision on uniform grids.
- Source terms (cooling, gravity, etc.) act on the cell-centred state. Since only
  ideal MHD is supported, there are no source terms in the magnetic induction
  equation.

## Reconstruction and Riemann solves

Each sweep through `computeHydroFluxes` performs the following steps for every
coordinate direction:

1. Convert conserved variables (plus face-centred magnetic fluxes) to primitive
   variables with `HydroSystem::ConservedToPrimitive`.
2. Build shock-flattening coefficients that detect strong compression and
   locally limit the reconstruction stencil to maintain monotonicity.
3. Reconstruct left/right interface states using the requested order:
   donor-cell (1), piecewise linear with a minmod limiter (2), PPM (3) or
   extrema-preserving PPM (5, the default). The transverse magnetic components
   are reconstructed alongside the fluid primitives so that the Riemann solver
   sees a consistent state.
4. Solve the one-dimensional Riemann problem with the HLLD solver. The normal
   magnetic field is taken directly from the face-centred data so that the
   solution respects the jump condition \\(B_n^- = B_n^+\\). The solver returns both
   fluxes for the conserved state and a face-centred velocity that is reused by
   particle advection and, optionally, by the EMF calculation.

If the high-order solve produces negative densities, the code marks the
affected cells and later recomputes their update with a first-order upwind flux
(see *Fallbacks* below). Negative pressures are corrected separately by the
dual-energy synchronisation step.

## Edge-centred electromotive forces

`MHDSystem::ComputeEMF` constructs either cell-centered or edge-centred EMFs \\(\mathcal{E} = -\vec{v}\times\vec{B}\\) by
combining face-centred magnetic fields with one of the three schemes selected by
`emf_computinging_scheme`: 

- `FelkerStone2018` – reconstructed velocities from cell-centered states to edges.
- `Balsara2025a` – average of face-centered magnetic fields with cell-centered velocities, with subsequent EMF calculation at cell-center then reconstructed EMF to edges
- `Quokka2026` - face-centered velocity returned by the Riemann solver reconstructed to edges 

The stencil used in this reconstruction is controlled by `emf_reconstruction_order`
with the same order options as the flux reconstruction. After reconstruction,
Quokka averages the four quadrant-centred EMFs surrounding each edge using one of
two formulas selected by `emf_averaging_scheme`:

- `LondrilloDelZanna2004` – the Londrillo & Del Zanna (2004) upwind constrained-transport
  formula, which weights the quadrants using characteristic MHD signal speeds.
- `Balsara2025b` - EMF averaging with a dissapative term from wavespeeds and magnetic field jumps 

During the LondrilloDelZanna2004 average, the code leverages the fast magnetosonic speeds
computed at interfaces during the Riemann solve so that the EMF averaging is properly upwinded
without requiring a full state reconstruction and eigenvalue computation.

## Constrained-transport update

Once EMFs are available, `MHDSystem::SolveInductionEqn` updates the face-centred
magnetic fluxes using the area-integrated form of Faraday's law. For a face with
normal direction \\(w_0\\) and transverse directions \\(w_1\\), \\(w_2\\) the update reads

<script type="math/tex; mode=display">
B_{w_0}^{n+1} = B_{w_0}^n + \frac{\Delta t}{\Delta A_{w_0}}
\left[ \mathcal{E}_{w_2}(i+\tfrac{1}{2},j+1,k) - \mathcal{E}_{w_2}(i+\tfrac{1}{2},j,k)
     - \mathcal{E}_{w_1}(i+1,j+\tfrac{1}{2},k) + \mathcal{E}_{w_1}(i,j+\tfrac{1}{2},k) \right].
</script>

Because the EMFs on opposite edges are equal and opposite, the discrete
divergence, computed as a finite difference of the face-centred fluxes, remains
unchanged by the update.

## Time integration

The MHD module uses the same second-order strong stability preserving Runge–Kutta
(SSPRK2) integrator that advances the hydrodynamics:

1. **Predictor stage:** Evaluate numerical fluxes (and EMFs) from the state at
   \\(t^n\\) and form a provisional update using `HydroSystem::PredictStep`.
2. **Corrector stage:** Recompute fluxes/EMFs from the predictor state, average
   them with the first-stage fluxes, and apply `HydroSystem::PredictStep` a
   second time to obtain \\(U^{n+1}\\).

Strang-split source terms (chemistry, cooling, gravity) advance by half steps
before and after the hydrodynamic RK stages. Radiation transport advances in a
separate, fully operator-split solve after the hydrodynamic update.

## Fallbacks and positivity control

- Cells flagged during reconstruction because the high-order state produced a
  negative density are re-updated with a first-order local Lax–Friedrichs flux
  and EMFs reconstructed with donor-cell stencils. This "first-order flux
  correction" preserves robustness while keeping the divergence constraint. (The
  dual-energy sync step is responsible for repairing negative pressures.)
- Density and temperature floors are enforced after every RK stage.
- When the dual-energy formalism is enabled, the auxiliary internal energy is
  synchronised with the magnetized total energy to avoid large truncation errors
  in the internal energy in high Mach number regions.

## Boris correction

In strongly magnetised, low-density gas the Alfvén speed can exceed the flow speeds by orders of magnitude and then sets the time step. The Boris correction adds an extra inertia \\(\rho\_A = B^2/c\_B^2\\) to the gas, which caps the Alfvén and fast speeds near a reduced speed of light \\(c\_B\\) and so allows a longer step. Quokka uses the time-weighted form of @He_2026_boris (submitted to the Open Journal of Astrophysics): during a step, \\(\rho\_A\\) is a frozen cell-centred coefficient, the conserved variables are \\(\rho\\), \\((\rho+\rho\_A)\mathbf{u}\\), \\(E+\tfrac{1}{2}\rho\_A u^2\\) and \\(\mathbf{B}\\), and the fluxes are those of ideal MHD. This system is hyperbolic for every state, also when the gas moves.

Set `mhd.boris_correction` to choose how \\(\rho\_A\\) is set. With \\(\mu\_A = 1+\rho\_A/\rho\\) and the floor speed \\(c\_{\rm floor} = \max(c\_{B,0}, k\_u |\mathbf{u}|)\\):

- `none` (default): ideal MHD.
- `global`: the classical correction, \\(\mu\_A = 1 + v\_A^2/c\_{\rm floor}^2\\) in every cell.
- `adaptive`: each cell gets the least inertia with which it is stable at the current time step, and never more than the global correction. A cell whose ideal signal speed fits the budget \\(S\_\ast = \beta C \Delta x\_{\min}/\Delta t\\) of the step stays in ideal MHD. Only the cells that limit the step are corrected, so the global time step comes with much smaller errors.
- `rempel`: \\(\mu\_A = \sqrt{1+(v\_A/c\_{\rm floor})^4}\\) in every cell, an isotropic form of the sharpened global correction of @Rempel_2017, for comparison.

At a face between two cells, each side of the Riemann problem uses the \\(\rho\_A\\) of its own cell: the local Lax–Friedrichs solver becomes a two-inertia HLL solver, and the HLLD solver a two-inertia HLLD solver. Faces where both cells have \\(\rho\_A = 0\\) use the unchanged HLLD solver. In the `adaptive` and `rempel` modes, \\(\rho\_A\\) fits the density of the cell, so it is too small where the reconstruction takes a dense cell down to the density of a tenuous neighbour at the face. If the signal speed of such a reconstructed state exceeds \\(1.1 C \Delta x\_{\min}/\Delta t\\), the limit at which a step is rejected, that side of the face uses the state of its cell instead (first-order reconstruction). On AMR hierarchies, the coarse state is converted to the Boris variables around the reflux.

Momentum sources act on \\((\rho+\rho\_A)\mathbf{u}\\), the momentum that the fluxes update. The extra inertia of a step is chosen from the state at its start, before the first Strang half-step, and is used by both half-steps, the hydrodynamic update and the gravity kick. A kick by the acceleration \\(\mathbf{g}\\) over \\(\Delta t\\) then gives \\(\mathbf{u}' = \mathbf{u} + \rho\mathbf{g}\Delta t/(\rho+\rho\_A) = \mathbf{u} + \mathbf{g}\Delta t/\mu\_A\\), the same factor \\(1/\mu\_A\\) by which the pressure gradient and the Lorentz force accelerate the cell, so a corrected cell keeps its hydrostatic balance. The total energy changes by the change of the kinetic energy \\(\tfrac{1}{2}\rho u^2\\), and the internal energy is unchanged. This holds for self-gravity and for every Strang-split source (user sources, turbulence driving): each acts on the physical state as without the correction, and its momentum change \\(\delta\mathbf{m}\\) is then taken as an impulse on \\((\rho+\rho\_A)\mathbf{u}\\), \\(\mathbf{u}' = [(\rho\_0+\rho\_A)\mathbf{u}\_0 + \delta\mathbf{m}]/(\rho+\rho\_A)\\), with \\(\rho\_0\\) and \\(\mathbf{u}\_0\\) the state before the source and \\(\rho\\) the density after it. This is exact for a force that does not depend on the velocity (gravity, turbulence driving). For a velocity-dependent source, such as a damping \\(\dot{\mathbf{u}} = -k\mathbf{u}\\), it is only first-order accurate in time even at constant \\(\rho\_A\\): rescaling the exact half-step gives the factor \\(1+(e^{-kh}-1)/\mu\_A\\) instead of \\(e^{-kh/\mu\_A}\\). With `turbulence.remove_mean_flow`, the mean acceleration that is removed is weighted by \\(\rho/\mu\_A\\), the weight of the impulse the gas gets, so the driving adds no net gas momentum. In a Jeans wave along the field this gives \\(\omega^2 = (c\_s^2k^2 - 4\pi G\rho\_0)/\mu\_A\\), with the Jeans length of ideal MHD. Cells with \\(\rho\_A = 0\\) are updated exactly as without the correction. The tests `MHDBorisAtmosphere` (a stratified atmosphere under gravity) and `MHDBorisJeans`, `MHDBorisJeansGrowing` (self-gravity) check this.

Choose \\(c\_{B,0}\\) above the flow and sound speeds that drive the dynamics. The time step then follows from \\(c\_{B,0}\\) instead of from the largest Alfvén speed. The test problem `MHDBoris` (`inputs/MHDBoris*.toml`) runs linear waves and an Alfvén pulse with each mode.

Limitations: the adaptive mode has been tested on a single level only; the global mode also on two levels with a static refined region. The correction supports MHD with self-gravity and Strang-split sources; it cannot be used with radiation, photoionization or dust, since the radiation force and the gas-dust drag on a gas with extra inertia are not part of the method. Momentum changes made outside the Strang-split sources and the gravity kick (in `computeAfterLevelAdvance`, or by particle feedback) act on \\(\rho\mathbf{u}\\) without the extra inertia.

## Runtime controls

The following input parameters tune the MHD discretization and are documented in
more detail in [Runtime parameters](parameters.md):

- `reconstruction_order` – spatial order for hydro flux reconstruction (default
  3 = PPM).
- `emf_reconstruction_order` – spatial order for the EMF reconstruction
  (default 5 = extrema-preserving PPM).
- `emf_compute_scheme` – choose `FelkerStone2018`, `Balsara2025a`, or `Quokka2026` for computing the emf either at cell-center or at the edge (default `FelkerStone2018`).
- `emf_averaging_scheme` – choose `LondrilloDelZanna2004` or `Balsara2025b` for edge averaging
  (default `LondrilloDelZanna2004`).
- `artificial_viscosity_k` – optional scalar viscosity coefficient that adds a
  diffusive flux to the momentum equations and can damp post-shock oscillations.
- `quokka.bc` – (required) choose `periodic` or `reflecting` for the boundary conditions. For reflecting boundaries, we use `amrex::BCType::reflect_even` for all magnetic field components. Support for properly reflecting magnetic field boundaries will be added in the future.

## Derived output fields

Every MHD problem can write the current density \\(\mathbf{j} = \nabla \times \mathbf{b}\\) to plotfiles. List the components you want in `derived_vars`:

```toml
derived_vars = ["x-CurrentDensity", "y-CurrentDensity", "z-CurrentDensity"]
```

Each component is computed on the cell edges it is aligned with, from differences of the face-centred magnetic field, and then averaged over the four edges bounding each cell. This mirrors how the face-centred magnetic field is averaged onto cell centres for output. As for all derived fields, coarse cells covered by a finer level hold the average of the fine values.

These fields need ghost cells of the face-centred magnetic field, which plotfiles and in-situ diagnostics provide.
