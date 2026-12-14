# Runtime parameters

This document lists all of the runtime parameters in Quokka that are set using the AMReX ParmParse object. Users can set these via the input file or by using command-line arguments.

## General

These parameters are read in the `AMRSimulation<problem_t>::readParameters()` function in `src/simulation.hpp` or `src/main.cpp`.

| Parameter Name              | Type          | Default           | Description                                                                                                                                                                           |
|-----------------------------|---------------|-------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| max_timesteps               | Integer       | `INT_MAX`         | The maximum number of time steps for the simulation.                                                                                                                                  |
| cfl                         | Float         | `0.3`             | Sets the CFL number for the simulation.                                                                                                                                               |
| amr_interpolation_method    | Integer       | `1`               | Selects the method used to interpolate from coarse to fine AMR levels. 0: piecewise constant, 1: linear. Except for debugging, this should not be changed.                            |
| stop_time                   | Float         | `1.0`             | The simulation time at which to stop evolving the simulation.                                                                                                                         |
| plotfile_interval           | Integer       | `-1` (Disabled)   | The number of coarse timesteps between plotfile outputs.                                                                                                                              |
| plottime_interval           | Float         | `-1.0` (Disabled) | The time interval (in simulated time) between plotfile outputs.                                                                                                                       |
| skip_initial_plotfile       | Boolean (0/1) | `0` (False)       | Skip writing the initial plotfile at t=0.                                                                                                                                             |
| statistics_interval         | Integer       | `-1` (Disabled)   | The number of coarse timesteps between statistics outputs.                                                                                                                            |
| checkpoint_interval         | Integer       | `-1` (Disabled)   | The number of coarse timesteps between checkpoint outputs.                                                                                                                            |
| checkpointtime_interval     | Float         | `-1.0` (Disabled) | The time interval (in simulated time) between checkpoint outputs.                                                                                                                     |
| do_reflux                   | Boolean (0/1) | `1` (Enabled)     | This turns on refluxing at coarse-fine boundaries (1) or turns it off (0). Except for debugging, this should always be on when AMR is used.                                           |
| do_tracers                  | Boolean (0/1) | `0` (Disabled)    | This turns on tracer particles. They are initialized one-per-cell and they follow the fluid velocity.                                                                                 |
| suppress_output             | Boolean (0/1) | `0` (Disabled)    | If set to 1, this disables output to stdout while the simulation is running.                                                                                                          |
| derived_vars                | String list   | Empty             | A list of the names of derived variables that should be included in plotfile outputs. Every hydro problem can list `gas_pressure`, the thermal pressure computed with the equation of state the simulation runs with. |
| regrid_interval             | Integer       | `2`               | The number of timesteps between AMR regridding.                                                                                                                                       |
| density_floor               | Float         | `0.0`             | The minimum density value allowed in the simulation. Enforced through EnforceLimits. Required (must be positive) for problems in CGS units with hydro enabled; the code aborts otherwise. |
| density_floor_expr          | String        | Empty             | Optional AMReX parser expression for a spatially varying density floor. Variables: x, y, z, base_density_floor. When set, this overrides the constant floor.                          |
| heating_rate_external       | String        | Empty             | Optional AMReX parser expression for external heating rate per H atom (erg/s/H). Variables: `x`, `y`, `z`, `time`, `dt`. Evaluated at cell centres, so the rate may vary in both space and time. Effective when cooling is enabled. |
| debug_density_floor_plot    | Boolean (0/1) | `0` (Disabled)    | If set to 1, adds a derived field `density_floor_dbg` to plotfiles to visualize the spatially varying density floor.                                                                  |
| temperature_floor           | Float         | `2.7` (CGS), `0.0` (otherwise) | The minimum temperature allowed in the simulation, in kelvin for the `CGS` unit system and in code units for the `CONSTANTS` and `CUSTOM` unit systems. Enforced through EnforceLimits. The default is 2.7 K (the CMB temperature) when `Physics_Traits<problem_t>::unit_system` is `UnitSystem::CGS`, where the value is unambiguously in kelvin. It defaults to 0 for `CONSTANTS` and `CUSTOM`, because there a literal value is in code units rather than kelvin: `CONSTANTS` fixes the physical constants without defining a temperature scale, and `CUSTOM` rescales temperature by `Physics_Traits::unit_temperature`. Problems in those unit systems should set this explicitly if they need a floor. Idealized, dimensionless test problems should declare `UnitSystem::CONSTANTS` rather than relying on a CGS default. |
| max_walltime                | String        | `0` (Unlimited)   | The maximum walltime for the simulation in the format DD:HH:SS (days/hours/seconds). After 90% of this walltime elapses, the simulation will automatically stop and exit.             |
| dt_cutoff                   | Float         | `0.0` (Disabled)  | Timestep drop detector threshold. If the timestep drops below dt_cutoff * current_time, the simulation aborts with an error message. This helps detect numerical instabilities early. |
| constant_dt                 | Float         | `0.0` (Disabled)  | Optional constant timestep. If set, forces the timestamp to be this value.                                                                                                            |
| initial_dt                  | Float         | Unlimited         | Optional initial timestep.                                                                                                                                                            |
| max_dt                      | Float         | Unlimited         | Optional maximum timestep.                                                                                                                                                            |
| init_shrink                 | Float         | `1.0`             | Factor to shrink the initial timestep by.                                                                                                                                             |
| show_performance_hints      | Boolean (0/1) | `1` (Enabled)     | If set to 1, prints performance hints.                                                                                                                                                |
| signal_speed_abort          | Float         | `-1.0` (Disabled) | If value > 0 and the max signal speed exceeds this value, the simulation aborts.                                                                                                      |
| particle_speed_abort        | Float         | `-1.0` (Disabled) | If value > 0 and the max particle speed exceeds this value, the simulation aborts.                                                                                                    |
| sfh_interval                | Integer       | `-1` (Disabled)   | Interval for updating/writing star formation history.                                                                                                                                 |
| sfh_time_interval           | Float         | `-1.0` (Disabled) | Time interval for updating/writing star formation history.                                                                                                                            |
| particle_cfl                | Float         | `0.5`             | Sets the CFL number for particle advection. This is independent of the hydro CFL number.                                                                                              |
| plotfile_prefix             | String        | `"plt"`           | The prefix for plotfile output filenames.                                                                                                                                             |
| checkpoint_prefix           | String        | `"chk"`           | The prefix for checkpoint output filenames.                                                                                                                                           |
| statistics_file             | String        | `"history.txt"`   | The prefix for the statistics output file.                                                                                                                                            |
| do_subcycle                 | Boolean (0/1) | `1` (Enabled)     | This turns on subcycling at coarse-fine boundaries (1) or turns it off (0).                                                                                                           |
| poisson_supercycle_interval | Integer       | `1`               | The number of coarse timesteps between Poisson supercycle operations.                                                                                                                 |
| poisson_reltol              | Float         | `1.0e-5`          | Relative tolerance for the Poisson solver convergence.                                                                                                                                |
| poisson_abstol              | Float         | `1.0e-5`          | Absolute tolerance for the Poisson solver convergence (scaled by minimum RHS value).                                                                                                  |
| print_cycle_timing          | Boolean (0/1) | `0` (Disabled)    | If set to 1, prints per-cycle timing information.                                                                                                                                     |
| restartfile                 | String        | Empty             | The path to a checkpoint file from which to restart the simulation.                                                                                                                   |
| amr.plot_nfiles             | Integer       | `-1` (Auto)       | Maximum number of binary files per multifab for plotfiles. Controls parallel I/O chunking.                                                                                            |
| amr.checkpoint_nfiles       | Integer       | `-1` (Auto)       | Maximum number of binary files per multifab for checkpoints. Controls parallel I/O chunking.                                                                                          |
| quokka.bc                   | String list   | **Required**      | Boundary conditions for the domain faces. Must be a list of 3 strings (e.g., `periodic periodic reflecting`). Overrides `geometry.is_periodic`.                                       |

## Hydrodynamics

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`.

| Parameter Name                         | Type          | Default        | Description                                                                                                                                                                    |
|----------------------------------------|---------------|----------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| hydro.low_level_debugging_output       | Boolean (0/1) | `0` (Disabled) | If set to 1, turns on low-level debugging output for each RK stage. Warning: this writes an enormous volume of data to disk! This should only be used for debugging.           |
| hydro.rk_integrator_order              | Integer       | `2` (RK2-SSP)  | Determines the order of the RK integrator used. Can be set to 1 (Forward Euler) or 2 (RK2-SSP, also known as Heun's method). This should only be changed for debugging.        |
| hydro.reconstruction_order             | Integer       | `3` (PPM)      | Determines the order of spatial reconstruction algorithm used. Can be set to 1 (piecewise constant), 2 (piecewise linear; PLM), or 3 (piecewise parabolic; PPM).               |
| hydro.plm_limiter                      | String        | `"sweby"`      | Selects the slope limiter for PLM reconstruction. Options: `minmod`, `sweby`, or `mc`. Only used when `hydro.reconstruction_order = 2`.                                        |
| hydro.use_dual_energy                  | Boolean (0/1) | `1` (Enabled)  | If set to 1, the code evolves an auxiliary internal energy variable in order to correctly evolve high-mach flows. This should only be disabled (0) for debugging.              |
| hydro.abort_on_fofc_failure            | Boolean (0/1) | `1` (Enabled)  | If set to 1, the code aborts when first-order flux correction fails to yield a physical state (positive density and pressure). This should only be disabled (0) for debugging. |
| hydro.artificial_viscosity_coefficient | Float         | `0.0`          | This is the linear artificial viscosity coefficient used in the artificial viscosity term added to the flux. This is the same parameter as defined in the original PPM paper.  |
| network.small_x                        | Float         | `1e-30`        | Mass-scalar floor: a negative mass scalar is reset to this fraction of the density. In a problem with chemistry or photochemistry the network reads it, and its default depends on the network (`1e-100` for `primordial_chem`). |

## Radiation

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`.

| Parameter Name                       | Type          | Default           | Description                                                                                                                                                      |
|--------------------------------------|---------------|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| radiation.reconstruction_order       | Integer       | `3` (PPM)         | Determines the order of spatial reconstruction algorithm used. Can be set to 1 (piecewise constant), 2 (piecewise linear; PLM), or 3 (piecewise parabolic; PPM). |
| radiation.cfl                        | Float         | `0.3`             | Sets the CFL number for the radiation advance. This is independent of the hydro CFL number.                                                                      |
| radiation.dust_gas_interaction_coeff | Float         | `2.5e-34`         | Coefficient for dust-gas interaction in radiation calculations.                                                                                                  |
| radiation.print_iteration_counts     | Boolean (0/1) | `0` (Disabled)    | If set to 1, prints radiation iteration counts for debugging.                                                                                                    |
| radiation.iteration_tolerance        | Float         | `1e-11`           | Tolerance for the Newton-Raphson iteration residuals.                                                                                                            |
| radiation.iteration_tolerance_rel    | Float         | `-1.0` (Disabled) | Tolerance for the relative change between two consecutive Newton-Raphson iterations.                                                                             |

## MHD

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`.

| Parameter Name               | Type          | Default                   | Description                                                                                                                                                                                                       |
|------------------------------|---------------|---------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| mhd.emf_compute_scheme       | String        | `"FelkerStone2018"`       | Determines the method used to compute the EMF at edges. Can be set to `FelkerStone2018`, `Balsara2025a`, or `Quokka2026`.                                                                                          |
| mhd.emf_averaging_scheme     | String        | `"LondrilloDelZanna2004"` | Determines the method used to average EMF at edges. Can be set to `LondrilloDelZanna2004` or `Balsara2025b`.                                                                                                         |
| mhd.emf_reconstruction_order | Integer       | `5` (xPPM)                | Determines the order of spatial reconstruction algorithm used for EMF computation. Can be set to 1 (piecewise constant), 2 (piecewise linear; PLM), 3 (piecewise parabolic; PPM), or 5 (extrema-preserving xPPM). |
| mhd.plm_limiter              | String        | `"sweby"`                 | Selects the slope limiter for PLM reconstruction in EMF calculations. Options: `minmod`, `sweby`, or `mc`. Only used when `mhd.emf_reconstruction_order = 2`.                                                     |
| mhd.project_initial_b_field  | Boolean (0/1) | `0` (Disabled)            | If set to 1, projects the initial magnetic field to be divergence-free.                                                                                                                                           |
| mhd.update_initial_b_energy  | Boolean (0/1) | `1` (Enabled)             | If set to 1, updates the initial magnetic energy after projection.                                                                                                                                                |

## Optically-thin radiative cooling

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`.

| Parameter Name                       | Type          | Default                                        | Description                                                                                                                                                                                                           |
|--------------------------------------|---------------|------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| cooling.enabled                      | Boolean (0/1) | `1` (Enabled)                                  | Only takes effect when the problem sets `EOSBackend = EOSTabulated<P>` (i.e. `quokka::EOS<P>::is_tabulated`). If set to 0, disables the cooling integrator (`applyCooling`) while the tabulated EOS still uses the table to compute temperature — useful for testing. Has no effect otherwise: for non-tabulated EOS backends, the cooling integrator never runs regardless of this value. |
| cooling.read_tables_even_if_disabled | Boolean (0/1) | `0` (Disabled)                                 | If set to 1, reads the cooling tables even if the problem does not use the `EOSTabulated` backend. Not needed for problems that set `EOSBackend = EOSTabulated<P>`. |
| cooling.hdf5_data_file               | String        | **Required** if `EOSTabulated` backend is used | The path to the cooling tables in HDF5 format. We recommend using `extern/cooling/CloudyData_UVB=HM2012_resampled.h5` for ISM at solar metallicity.                                                                   |

## Thermal conduction

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`. The conductivity model and geometry are compile-time `Physics_Traits` settings; see [Thermal Conduction](conduction_module.md).

| Parameter Name                    | Type          | Default        | Description                                                                                                                                                              |
|-----------------------------------|---------------|----------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| conduction.enabled                | Boolean (0/1) | `0` (Disabled) | Enables thermal conduction. Requires `Physics_Traits::conduction_model` other than `none`.                                                                               |
| conduction.conduction_cfl         | Float         | `0.2`          | CFL number for the explicit conduction timestep, \\(\Delta t = C \Delta x^2 / D\\).                                                                                           |
| conduction.flux_limiter_phi       | Float         | `1.0`          | \\(\phi\\) in the saturation flux \\(q\_{\rm sat} = f\_{\rm sat} \phi \rho c\_s^3\\).                                                                                       |
| conduction.saturation_factor      | Float         | `5.0`          | \\(f\_{\rm sat}\\) in the saturation flux (Cowie & McKee 1977).                                                                                                          |
| conduction.conductivity_prefactor | Float         | **Required** for isotropic `constant`/`spitzer` | \\(\kappa\_0\\) (erg cm\\(^{-1}\\) s\\(^{-1}\\) K\\(^{-1}\\); K\\(^{-7/2}\\) for `spitzer`). Not allowed with the anisotropic geometry or `problem_defined`.      |
| conduction.kappaPar               | Float         | **Required** for anisotropic `constant`/`spitzer` | Parallel \\(\kappa\_0\\), same units as `conductivity_prefactor`. Not allowed with the isotropic geometry or `problem_defined`.                             |
| conduction.kappaPerp              | Float         | `0.0`          | Perpendicular \\(\kappa\_0\\), same units as `kappaPar`; must be \\(\le\\) `kappaPar`. Anisotropic geometry only.                                                     |
| conduction.aniso_flux_limiter     | String        | `mc`           | Limiter for the transverse (cross) terms of the anisotropic flux: `mc` (monotonized central) or `minmod`. Anisotropic geometry only.                                        |

## Chemistry

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`. A problem with chemistry (`Microphysics_Traits<problem_t>::chemistry`) always runs it, as a Strang-split source term.

| Parameter Name                | Type          | Default                 | Description                                                                                                                                     |
|-------------------------------|---------------|-------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| chemistry.max_density_allowed | Float         | `1.0e300`               | Maximum density value for which chemistry calculations are accurate. Chemistry is not performed for cells with densities above this threshold.  |
| chemistry.min_density_allowed | Float         | Smallest positive Value | Minimum density value for which chemistry calculations are performed. Chemistry is not performed for cells with densities below this threshold. |

## Integrator (Rosenbrock)

These parameters control the Rosenbrock integrator of the chemistry and photochemistry burns (`src/microphysics/burner.hpp`, on the generic solver in `src/math/rosenbrock/`). They are read from the `integrator` prefix by `quokka::microphysics::IntegratorParams::Read()`, once per run. See also `docs/markdown/photoionization.md`.

The integrator's switches are compile-time fields of `Microphysics_Traits<problem_t>` (`src/microphysics/microphysics_traits.hpp`), the Rosenbrock method (`Tableau`, ROS2S by default), `analytic_jacobian`, `numerical_jacobian_fallback`, `pivoting`, `call_eos_in_rhs`, `integrate_energy`, `max_temp` and `ode_max_dt`.

### Tolerance parameters

| Parameter Name | Type | Default | Description |
|---|---|---|---|
| `integrator.atol_spec` | Float | `1.e-3` | Absolute tolerance for species number densities (cm⁻³). |
| `integrator.rtol_spec` | Float | `1.e-2` | Relative tolerance for species number densities. |
| `integrator.atol_enuc` | Float | `1.e+8` | Absolute tolerance for internal energy (erg g⁻¹). |
| `integrator.rtol_enuc` | Float | `1.e-2` | Relative tolerance for internal energy. |
| `integrator.atol_rad_num` | Float | `1.e-3` | Absolute tolerance for radiation number density (cm⁻³). |
| `integrator.rtol_rad_num` | Float | `1.e-2` | Relative tolerance for radiation number density. |
| `integrator.species_failure_tolerance` | Float | `1e-3` | A burn fails if a species number density ends below minus this value (cm⁻³). |
| `integrator.radiation_failure_tolerance` | Float | `1e-3` | A burn fails if a chemical-band photon number density ends below minus this value (cm⁻³). |

### Other integrator parameters

| Parameter Name | Type | Default | Description |
|---|---|---|---|
| `integrator.ode_max_steps` | Integer | `150000` | Maximum number of internal steps per burn. |
| `integrator.burner_verbose` | Boolean (0/1) | `0` | If 1, print diagnostic output after each burn (CPU builds only). |
| `integrator.SMALL_X_SAFE` | Float | `1.e-30` | Floor of the species, the photon number densities and the thermal-band energies before each right-hand side. |
| `integrator.X_reject_buffer` | Float | `1.0` | A step is rejected if it changes a species above `X_reject_buffer * atol_spec` by more than a factor of 4 either way. Set to `1e100` to disable. |

## Dust

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`, except for optional Kwok stopping-time grain parameters that are read by problem setups that opt into `quokka::dust::readDustGrainParams`.

| Parameter Name                     | Type          | Default        | Description                                                                                                                                       |
|------------------------------------|---------------|----------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| dust.enable_coefficient_iteration  | Boolean (0/1) | `0` (Disabled) | If set to 1, iterates state-dependent stopping-time and charge coefficients at both GIRK stages.                                                  |
| dust.picard_alpha_rtol             | Float         | `1e-6`         | Relative convergence tolerance for the reciprocal stopping time \\(\alpha=1/t_{\mathrm{s}}\\) at each GIRK stage. Must be positive.              |
| dust.picard_charge_atol            | Float         | `1e-12`        | Absolute convergence tolerance for \\(\xi\\) at each GIRK stage; used only when the magnetic field is nonzero. Must be positive.                |
| dust.picard_charge_rtol            | Float         | `1e-6`         | Relative convergence tolerance for \\(\xi\\), scaled by its value from the current Picard iterate. Must be positive.                             |
| dust.picard_max_iterations         | Integer       | `20`           | Maximum number of coefficient iterations per dust source update. Must be a positive integer. A nonconverged cell emits a warning and uses the final iterate. |
| dust.omega_drag_heating            | Float         | `1.0`          | Controls the fraction of aerodynamic drag dissipation deposited as gas internal energy in the dust source update.                              |
| dust.omega_gyro_residual           | Float         | `0.0`          | Controls deposition of the gyrofrequency-dependent part of the discrete RK energy residual in `computeDustDragAndLorentz`.                       |
| dust.resolved_rk_scheme            | String        | `GL4`          | Selects the GIRK coefficients in resolved branch used by the dust source update. Supported values are `TP2025`, `GL4`, and `Midpoint`. At present this only affects `DustSources::computeDustDragAndLorentz`; `DustSources::computeDustDrag` is not affected. |
| dust.print_iteration_counts        | Boolean (0/1) | `0` (Disabled) | If set to 1, prints dust drag or dust drag-plus-Lorentz iteration counts for debugging.                                                          |
| dust.density_floor                 | Float         | `0.0`          | The minimum dust density value allowed in the simulation. Enforced through EnforceLimits.                                                        |
| dust.grain_radius                  | Float or list | Problem default | Optional dust grain radius values used by problem setups that call the Kwok stopping-time helper. Must contain one value per dust group.         |
| dust.grain_density                 | Float or list | Problem default | Optional dust grain material density values used by problem setups that call the Kwok stopping-time helper. Must contain one value per dust group. |

### GSD numerical controls

These parameters apply when `Physics_Traits<problem_t>::is_dust_gsd_enabled` is true. They are read during simulation setup by `QuokkaSimulation::readParmParse` and `DustGsdSources::ReadEvolutionParameters`. For the method and limitations, see [Grain-size evolution](dust_module.md#grain-size-evolution).

| Parameter Name | Type | Default | Description |
| --- | --- | --- | --- |
| `dust.gsd.collisions_enabled` | Boolean | `false` | Enable coagulation and shattering. Requires `is_hydro_enabled = true`. |
| `dust.gsd.reconstruction_order` | Integer | `2` | Dust spatial reconstruction: `1` for donor-cell, `2` for PLM. Independent of the gas reconstruction order. |
| `dust.gsd.integrator` | String | `ssprk2` | Local collision integrator: `ssprk2` or `euler`. |
| `dust.gsd.safety_factor` | Float | `0.1` | Fraction of each bin's parent-mass removal timescale used to limit collision substeps; must be in `(0, 1]`. |
| `dust.gsd.max_step` | Float | Largest finite `amrex::Real` | Upper limit on collision substep duration, in code time units; must be finite and positive. |
| `dust.gsd.max_substeps` | Integer | `10000` | Maximum number of accepted substeps per material in a local collision update; must be positive. |
| `dust.gsd.max_retries` | Integer | `20` | Maximum number of retries for a collision substep; must be non-negative. |
| `dust.gsd.print_counters` | Boolean | `false` | Print collision substep and retry counters. |

Currently, GSD supports only `amr.max_level = 0` and `dust.density_floor = 0`. `hydro.abort_on_fofc_failure` must remain enabled so a failed flux correction rejects the trial step. Positive dust floors are a possible future extension; see [Current GSD limitations](dust_module.md#current-limitations).

### GSD material parameters

For each material, replace `{s}` below with its zero-based index: `material0`, `material1`, etc. `quokka::dust::readGsdMaterialParams` reads these parameters during setup. Required parameters must be supplied even when collisions are disabled. Dimensional values use the problem's code units.

| Parameter Name | Type | Default | Description |
| --- | --- | --- | --- |
| `dust.gsd.material{s}.label` | String | `material{s}` | Display label; does not select a material physics model. |
| `dust.gsd.material{s}.bin_edges` | List of floats | Required | Grain radii, in length units. Must be finite, positive, strictly increasing, and contain one more entry than the material's bin count. |
| `dust.gsd.material{s}.rho_gr` | Float | Required | Solid grain material density, in mass per volume; finite and positive. |
| `dust.gsd.material{s}.v_coag` | Float | Required | Constant coagulation threshold, in velocity units; finite and non-negative. The effective threshold is `min(v_coag, v_shat)`. |
| `dust.gsd.material{s}.v_shat` | Float | Required | Constant shattering threshold, in velocity units; finite and non-negative. |
| `dust.gsd.material{s}.specific_disruption_energy` | Float | Required | Specific disruption energy used to calculate the ejected fragment mass, in energy per mass (velocity squared); finite and positive. |
| `dust.gsd.material{s}.unresolved_speed` | Float | `0` | Unresolved relative RMS collision speed, in velocity units; finite and non-negative. Added in quadrature to the resolved relative speed. |

Coagulation requires a speed strictly below the effective coagulation threshold; shattering requires a speed strictly above `v_shat`. Otherwise the collision does not change grain sizes.

## Particles

These parameters are read in the `particleParmParse()` function in `src/particles/particle_types.hpp` and `readParmParse()` in `src/simulation.hpp`.

| Parameter Name                                | Type          | Default                                                                                                       | Description                                                                                                                                                    |
|-----------------------------------------------|---------------|---------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| particles.disable_SN_feedback                 | Boolean (0/1) | `0`                                                                                                           | If set to 1, disables SN feedback when a particle evolves from SNProgenitor to SNRemnant.                                                                      |
| particles.sink_particle_use_uniform_kernel    | Boolean (0/1) | `0` (Disabled)                                                                                                | If set to 1, uses uniform accretion kernel in a (7 dx)^3 box for sink particles.                                                                               |
| particles.sink_max_alfven_speed               | Float         | `-1.0` (Disabled)                                                                                             | Maximum post-accretion Alfvén speed in cm/s. A negative value disables the limiter; zero is invalid.                                                         |
| particles.SN_scheme                           | String        | `SN_thermal_or_thermal_momentum`                                                                              | Scheme for SN feedback. Options: SN_thermal_only, SN_thermal_or_thermal_momentum, SN_thermal_kinetic_or_thermal_momentum, SN_pure_kinetic_or_thermal_momentum. |
| particles.SN_p_term_Msunkmps                  | Float         | `2.8e5`                                                                                                       | Terminal momentum of the supernova remnant in units of \\(M_\odot\,\mathrm{km\,s}^{-1}\\). The shell-formation mass \\(M_\mathrm{sf}\\) is scaled as \\((p/p_\mathrm{canonical})^2\\) so that the kinetic energy \\(p^2/(2M_\mathrm{sf})\\) is preserved. |
| particles.SN_p_term_exponent                  | Float         | `-0.17`                                                                                                       | Exponent \\(\alpha_p\\) of the ambient-density scaling of the supernova terminal momentum, \\(p_{\mathrm{snr}} = p_{\mathrm{snr},0} \, n_\mathrm{H}^{\alpha_p}\\).                                     |
| particles.eps_ff                              | Float         | `0.01`                                                                                                        | Star formation efficiency parameter.                                                                                                                           |
| particles.verbose                             | Boolean (0/1) | `0`                                                                                                           | Verbosity level for particle operations. Higher values provide more detailed output.                                                                           |
| particles.param1                              | Float         | `-1.0`                                                                                                        | Placeholder parameter for particles (used in gravity_3d.cpp tests).                                                                                            |
| particles.param2                              | Float         | `-1.0`                                                                                                        | Placeholder parameter for particles (used in gravity_3d.cpp tests).                                                                                            |
| particles.disable_particle_drift              | Boolean (0/1) | `0`                                                                                                           | If set to 1, disables particle drift.                                                                                                                          |
| particles.stellar_velocity_limit              | Float         | `1.0e8`                                                                                                       | Maximum velocity limit for stellar particles in cm/s. The code will abort if stellar velocity exceeds this limit.                                              |
| particles.reproducibility_roundoff_redundancy | Integer       | `20`                                                                                                          | Number of bits to remove from the significand for reproducibility.                                                                                             |
| particles.use_luminosity_table                | Boolean (0/1) | `1` (Enabled)                                                                                                 | If set to 1, uses a luminosity table for particles.                                                                                                            |
| particles.rad_table                           | String        | **Required** if `particles.use_luminosity_table=1` and `Physics_Traits<problem_t>::is_radiation_enabled=true` | Path to the radiation luminosity table.                                                                                                                        |
| particles.rad_table_output_spacing            | Integer       | `0` (fast_log)                                                                                                | Deprecated name for `particles.rad_table_output_transform`.                                                                                                    |
| particles.rad_table_output_transform          | String        | `fast_log`                                                                                                    | Transform used to interpolate the luminosity table outputs: `linear`, `log`, or `fast_log`. A table containing zeros requires `linear`.                         |
| particles.split_particles_on_restart_refine   | Boolean (0/1) | `1` (Enabled)                                                                                                 | Whether to split particles when restarting with refinement.                                                                                                    |
| particles.min_mass_individual_stars           | Float         | `9.0`                                                                                                         | Minimum initial mass in solar masses above which stars are sampled individually from the IMF. Stars below it are lumped into the LowMassComposite particle, which neither explodes nor radiates. Must lie in `[1, 120)`. The IMF mass fraction and mean stellar mass above the threshold are recomputed from the Chabrier IMF whenever this changes. Lowering it is expensive: the number of individual star particles per unit stellar mass goes as \\(f\_\star(m)/\langle m\rangle\_{>m}\\), which is \\(0.0096\ M\_\odot^{-1}\\) at \\(9\ M\_\odot\\) but \\(0.0435\ M\_\odot^{-1}\\) at \\(3\ M\_\odot\\), a factor of 4.5. Stars below the lowest mass of the luminosity table (2.1 \\(M\_\odot\\) for the default grid of `scripts/python/slug_luminosity_table_for_quokka.py`) are assigned zero luminosity, and the code prints a warning at startup if the threshold is below that mass.                                              |

## Turbulence

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`. Details about the turbulence driving implementation can be found [here](https://github.com/chfeder/turbulence_generator).

| Parameter Name               | Type          | Default                                | Description                                                                                                                           |
|------------------------------|---------------|----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| turbulence.enabled           | Boolean (0/1) | `0` (Disabled)                         | If set to 1, enables turbulence driving using [chfeder's turbulence driving module](https://github.com/chfeder/turbulence_generator). |
| turbulence.remove_mean_flow  | Boolean (0/1) | `0` (Disabled)                         | If set to 1, subtracts the mass-weighted mean of the forcing's own momentum injection each step, preventing density-weighted driving from injecting a net bulk flow. Pre-existing bulk motion (from initial conditions, gravity, feedback) is left untouched. |
| turbulence.length            | Float         | **Required** if `turbulence.enabled=1` | Length of turbulent driving box. Can have 1 value or a comma separated list for each component.                                       |
| turbulence.target_vdisp      | Float         | **Required** if `turbulence.enabled=1` | Target turbulent velocity dispersion.                                                                                                 |
| turbulence.ampl_factor       | Float         | **Required** if `turbulence.enabled=1` | Amplitude adjust factor for forcing field. Can have 1 value or a comma separated list for each component.                             |
| turbulence.ampl_auto_adjust  | Boolean (0/1) | `0` (Disabled)                         | If set to 1, enables automatic amplitude adjustment.                                                                                  |
| turbulence.k_driv            | Float         | **Required** if `turbulence.enabled=1` | Characteristic driving scale in units of \\(2\pi/length\\). This sets the autocorrelation timescale via tau = (length/target_vdisp)/k_driv. |
| turbulence.k_min             | Float         | **Required** if `turbulence.enabled=1` | Minimum driving wavenumber in units of \\(2\pi/length\\).                                                                                 |
| turbulence.k_max             | Float         | **Required** if `turbulence.enabled=1` | Maximum driving wavenumber in units of \\(2\pi/length\\).                                                                                 |
| turbulence.sol_weight        | Float         | **Required** if `turbulence.enabled=1` | Solenoidal weight. Can be 0.0 (compressive driving), 1.0 (solenoidal driving) or 0.5 (natural mixture).                               |
| turbulence.spect_form        | Integer       | **Required** if `turbulence.enabled=1` | Spectral form of the driving amplitude. Can be 0 (band, rectangle, constant), 1 (paraboloid) or 2 (power law).                        |
| turbulence.power_law_exp     | Float         | **Required** if `turbulence.spect_form=2` | If spect_form = 2, this sets the spectral power-law exponent (e.g., -5/3: Kolmogorov; -2: Burgers).                                   |
| turbulence.angles_exp        | Float         | **Required** if `turbulence.spect_form=2` | If spect_form = 2, this sets the number of modes (angles) in k-shell such that it increases as \\(k^angles_exp\\).                        |
| turbulence.stop_time         | Float         | **Optional** if `turbulence.enabled=1` | Time at which to stop turbulence driving. Default is max, i.e. never stop.                                                                                              |
| turbulence.random_seed       | Integer       | **Required** if `turbulence.enabled=1` | Random number seed for driving sequence.                                                                                              |
| turbulence.nsteps_per_t_turb | Integer       | **Required** if `turbulence.enabled=1` | Number of turbulence driving pattern updates per turnover time.                                                                       |

## Photoelectric Heating

These parameters are read in the `QuokkaSimulation<problem_t>::readParmParse()` function in `src/QuokkaSimulation.hpp`.

| Parameter Name                   | Type          | Default                                                                                   | Description                                                                                     |
|----------------------------------|---------------|-------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| use_sfh_based_pe_heating         | Boolean (0/1) | `0` (Disabled)                                                                            | If set to 1, enables photoelectric heating based on star formation history.                     |
| sfh_to_pe_heating_table          | String        | **Required** if `use_sfh_based_pe_heating = 1` | Path to the table converting star formation history to photoelectric heating.                   |
| sf_area_kpc2                     | Float         | **Required** if `use_sfh_based_pe_heating = 1` and `const_sfr_Msun_per_year_per_kpc2 < 0` | Area of the star formation region in kpc^2.                                                     |
| const_sfr_Msun_per_year_per_kpc2 | Float         | `-1.0`                                                                                    | Constant star formation rate in Msun/year/kpc^2. If non-negative, overrides the simulation SFR. |

## Photochemistry cooling for galaxy simulations

These parameters apply to problems whose network is `quokka::networks::ThermophotochemistryISM` (`src/networks/thermophotochemistry_ism/ism_network.hpp`, atomic gas) or `quokka::networks::ThermophotochemistryISMMolecular` (`src/networks/thermophotochemistry_ism_molecular/ism_network.hpp`, with H\\(\_2\\) and CO). See [ISM cooling and heating](ism_cooling.md). `G0_external` is parsed in `AMRSimulation<problem_t>::readParameters()` and checked in `QuokkaSimulation<problem_t>::readISMCoolingParameters()`, which also reads `ism_cooling.grackle_nT_table`. The `network.*` parameters are read by the network's `Params::Read()`.

| Parameter Name                             | Type          | Default      | Description                                                                                                                                                                                                  |
|--------------------------------------------|---------------|--------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| G0_external                                | String        | **Required** | AMReX parser expression for the far-UV field \\(G\_0\\) in Habing units. Variables: `x`, `y`, `z`, `time`, `dt`. Evaluated at cell centres. Negative values are clamped to 0. Aborts at startup if empty. Put any background value into the expression. |
| ism_cooling.grackle_nT_table               | String        | **Required** | Path to the Grackle \\((n\_{\rm H}, T)\\) table, e.g. `extern/cooling/CloudyData_UVB=HM2012_shielded_nT_Z1.h5`. Aborts at startup if empty.                                                                 |
| ism_cooling.hot_gas_table                  | String        | **Required** | Path to the resampled \\((\rho, e\_{\rm int})\\) cooling table of hot cells, without photoelectric heating, e.g. `extern/cooling/CloudyData_UVB=HM2012_shielded_resampled_noPE.h5`. Aborts at startup if empty, if the table includes photoelectric heating, or if its hydrogen mass fraction differs from that of `grackle_nT_table`. |
| network.ism_metallicity                    | Float         | `1.0`        | Uniform metallicity \\(Z' = Z/Z\_\odot\\). Must equal the metallicity of the table, otherwise the code aborts at startup.                                                                                  |
| network.cr_ionization_rate_HI              | Float         | `1.78e-18`   | Cosmic-ray ionization rate of H I (\\(\mathrm{s}^{-1}\\)).                                                                                                                                                   |
| network.dust_kappa                         | Float         | `0.0`        | Gray dust opacity to ionizing radiation (\\(\mathrm{cm}^2\ \mathrm{g}^{-1}\\)), in cold and hot cells; 0 turns the dust absorption off.                                                                         |
| network.cmb_temperature                    | Float         | `2.725`      | CMB temperature (K). The ISM cooling terms of cold cells are reduced by their value at this temperature, and hot cells do not cool below it; 0 turns the CMB floor off. |
| network.shielding_length_max               | Float         | `3.086e20`   | Molecular network only: largest shielding length \\(L\_{\max}\\) (cm) of the H\\(\_2\\) and CO estimate.                                                                                                          |
| network.molecular_temperature              | Float         | `3000`       | Molecular network only: \\(T\_{\rm mol}\\) (K) of the warm-gas taper \\(1/[1+(T/T\_{\rm mol})^8]\\) of the H\\(\_2\\) fraction.                                                                                     |
| network.energy_switch                      | Integer (0/1) | `1`          | If 0, the energy equation is off in the burn, and the hot-cell step leaves the internal energy unchanged.                                                                                                    |
| network.lya_cooling_switch                 | Integer (0/1) | `1`          | Ly\\(\alpha\\) cooling.                                                                                                                                                                                      |
| network.nebular_cooling_switch             | Integer (0/1) | `1`          | Nebular metal-line cooling.                                                                                                                                                                                  |
| network.fine_structure_cooling_switch      | Integer (0/1) | `1`          | C II and O I fine-structure cooling.                                                                                                                                                                         |
| network.grain_recombination_cooling_switch | Integer (0/1) | `1`          | Grain-recombination cooling.                                                                                                                                                                                 |
| network.pe_heating_switch                  | Integer (0/1) | `1`          | Photoelectric heating, in cold and hot cells.                                                                                                                                                                |
| network.cr_heating_switch                  | Integer (0/1) | `1`          | Cosmic-ray heating. It is zero in hot cells, which have no neutral hydrogen.                                                                                                                                 |

The remaining `network.*` switches (`recombination_switch`, `recombination_temperature_dependent`, `collisional_ionization_switch`, `photoheating_switch`, `recombination_cooling_switch`, `ion_ff_cooling_switch`) are as in the other photochemistry networks; see `Params` in the network's `network.hpp`, which jaff generates with the defaults of `[network.parameters]` in `src/networks/thermophotochemistry_ism_config/jaffgen.toml` (atomic) or `jaffgen_molecular.toml` (molecular).
