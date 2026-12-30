# State Variable Component Indices

Quokka stores all cell-centred (cc) conserved quantities in a single `MultiFab` and all face-centred (fc) quantities in a separate per-dimension `MultiFab` array. The component layout within these arrays is controlled by `Physics_Traits`, `Physics_NumVars`, and `Physics_Indices`.

## Configuration structs

### `Physics_NumVars`

Defined in `src/physics_numVars.hpp`. Holds hard-coded variable counts per module.


| Constant              | Value                                 | Meaning                                                                                             |
| --------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `numHydroVars`        | 6                                     | Conserved hydro variables: density, 3 momenta, total energy, internal energy                        |
| `numRadVarsPerGroup`  | 4                                     | Radiation variables per photon group: energy density, 3 flux components                             |
| `numMHDVars_per_dim`  | 1                                     | Face-centred MHD variables per spatial dimension (the magnetic field component normal to that face) |
| `numMHDVars_tot`      | `AMREX_SPACEDIM * numMHDVars_per_dim` | Total face-centred MHD variables across all dimensions                                              |


The number of dust variables depends on whether GSD is enabled, so it is defined by `Physics_Indices<problem_t>::numDustVarsPerGroup`: four without GSD and five with GSD.

### `Physics_Traits<problem_t>`

Defined in `src/physics_info.hpp`. User-specialized per problem to enable/disable physics modules and set group counts.


| Field                                                                           | Meaning                                                                             |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `is_hydro_enabled`                                                              | Advect the gas with the hydro solver. When `false`, the gas state is still allocated and Strang-split sources still act on it, but it is not advected (see below) |
| `is_radiation_enabled`                                                          | Enable radiation transport                                                          |
| `is_dust_enabled`                                                               | Enable dust dynamics                                                                |
| `is_dust_gsd_enabled` | Enable grain-size evolution; requires dust dynamics |
| `is_mhd_enabled`                                                                | Enable MHD (face-centred magnetic fields)                                           |
| `is_self_gravity_enabled`                                                       | Enable self-gravity                                                                 |
| `numMassScalars`                                                                | Number of mass scalars (advected proportional to density)                           |
| `numPassiveScalars`                                                             | Total number of passive scalars (must be >= `numMassScalars`)                       |
| `nGroups`                                                                       | Number of radiation photon groups                                                   |
| `nDustGroups`                                                                   | Number of dust groups                                                               |

## Physics module compatibility matrix

The table below summarizes the current compatibility status for the built-in physics modules documented in Quokka.

- `✅` means the combination is supported and exercised by at least one in-tree problem or test case.
- `❌` means the combination is explicitly unsupported.
- `⚠️` means the combination appears intended to work, but no in-tree test problem currently exercises it.
- A blank cell means the compatibility is currently unknown.

Here, `Dust` refers to the dedicated dust dynamics module enabled with `Physics_Traits<problem_t>::is_dust_enabled`. It is distinct from the thermal dust coupling used in several radiation test problems.

This matrix covers hydro, MHD, radiation, cooling, chemistry, particles, and the dedicated dust module. It does not include self-gravity.

| Module | Hydro | MHD | Radiation | Cooling | Photoionization | Chemistry | Particles | Dust |
| ------ |:-----:|:---:|:---------:|:-------:|:---------------:|:---------:|:---------:|:----:|
| Hydro | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| MHD | - | - | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ⚠️ |
| Radiation | - | - | - | ⚠️ | ✅ | | ✅ | |
| Cooling | - | - | - | - | ❌ | ⚠️ | ✅ | |
| Photoionization | - | - | - | - | - | | ⚠️ | |
| Chemistry | - | - | - | - | - | - | | |
| Particles | - | - | - | - | - | - | - | |
| Dust | - | - | - | - | - | - | - | - |

Notes:

- `Hydro + MHD` is tested by the MHD problem suite, including `AlfvenWave*`, `BrioWuShockTube`, `MHDBlast`, `MHDQuirk`, and `OrszagTang`.
- `Hydro + radiation` is tested by the radiation-hydrodynamics problems such as `RadhydroPulse*`, `RadhydroShock*`, `RadhydroShell`, `RadTube`, and `RadhydroBB`.
- `Hydro + cooling` is tested by `ResampledCoolingTest`, `ShockCloud`, `RandomBlast`, and `SN`.
- `Hydro + chemistry` is tested by `PrimordialChem` and `PopIII`.
- `MHD + radiation` is tested by `RadhydroPulseMGconst` (Problem 3: `MGproblemMHD`, a multigroup advecting radiation pulse with a constant background magnetic field). The combination is 3D-only because MHD requires `AMREX_SPACEDIM == 3`.
- `MHD + cooling` is exercised by the `SN` problem with `is_mhd_enabled = true` and `cooling.enabled = 1`.
- `Hydro + photoionization` is tested by `DTypeFront_JAFF` and `DTypeFront_1D`.
- `Radiation + photoionization` is tested by `DTypeFront_JAFF` and `StromgrenSphere` — photoionization requires `is_radiation_enabled = true`.
- `Cooling + photoionization` is explicitly forbidden: both modules compute H thermochemistry (photoheating, recombination cooling, collisional ionization cooling), so enabling both simultaneously double-counts those rates. Quokka aborts at startup if a problem with photochemistry (`Microphysics_Traits<P>::photochemistry`) sets `cooling.enabled = 1`. See `docs/markdown/photoionization.md §4.1`.
- `Hydro + particles` is exercised by problems such as `BinaryOrbitCIC`, `ParticleSink*`, `ParticleSF`, `ParticleRadiation`, `RandomBlast`, and `SN`.
- `MHD + particles` is exercised by `DiskGalaxy`, `ParticleAccretion`, `ParticleCreation`, `ParticleSink`, and `ParticleSinkFormation`.
- `Radiation + particles` is exercised by `ParticleRadiation` and `GravRadParticle3D`.
- `Cooling + particles` is exercised by `ParticleSF`, `TallBoxSf`, `RandomBlast`, and `DiskGalaxy` through their input files.
- `Hydro + dust` is exercised by the dust dynamics problems `DustAdvection*`, `DustDamping`, `DustDampingIteration`, `DustSoundwave`, and `DustyShock`.
- `MHD + dust` is exercised by charged-dust and dust-MHD problems including `DustDampedGyromotion`, `DustDampingAndDriftMHD`, `DustDampingMHDZeroB`, `DustLorentzShock`, `DustMagnetizedRDI`, `DustyAlfvenWave`, and `DustyOrszagTang`.
- `is_hydro_enabled = false` switches off advection only. The gas state is always allocated, and each step still applies the first Strang-split half-step (dust drag and the optional Lorentz force, cooling, chemistry, turbulence driving, conduction and `addStrangSplitSources()`), copies the state old→new in place of the RK2 update, and applies the second Strang-split half-step. Hydro floors, self-gravity (both the gas density in the Poisson source and the gravitational kick on the gas) and radiation coupling act on the gas as usual. The hydro CFL condition and tracer-particle advection are skipped, so if no other enabled module (radiation, particles) constrains the timestep, `constant_dt` or `max_dt` must be set in the input file; otherwise Quokka aborts with `No enabled physics module constrains the timestep!`.


## Cell-centred state vector layout

All cell-centred conserved variables are packed into a single `MultiFab` (`state_new_cc_`). The total number of components is `Physics_Indices<problem_t>::nvarTotal_cc`.

### `Physics_Indices<problem_t>`

Defined in `src/physics_info.hpp`. Computes starting indices and total component counts.


| Constant            | Definition                                                             | Meaning                                                                      |
| ------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `nvarTotal_cc`      | (see below)                                                            | Total number of cell-centred components in the state vector                  |
| `hydroFirstIndex`   | 0                                                                      | Starting index of hydro variables                                            |
| `pscalarFirstIndex` | `numHydroVars` (= 6)                                                   | Starting index of passive scalars                                            |
| `dustFirstIndex`    | `pscalarFirstIndex + numPassiveScalars`                                | Starting index of dust variables                                             |
| `radFirstIndex`     | `dustFirstIndex + numDustVarsPerGroup * nDustGroups * is_dust_enabled` | Starting index of radiation variables                                        |
| `nvarPerDim_fc`     | `numMHDVars_per_dim * is_mhd_enabled`                                  | Number of face-centred variables per dimension                               |
| `nvarTotal_fc`      | `AMREX_SPACEDIM * nvarPerDim_fc`                                       | Total face-centred variables                                                 |
| `mhdFirstIndex`     | 0                                                                      | Starting index of MHD variables within each face-centred `MultiFab`          |


**`nvarTotal_cc` calculation:**

`nvarTotal_cc = numHydroVars + numPassiveScalars + numDustVarsPerGroup * nDustGroups * is_dust_enabled + numRadVarsPerGroup * nGroups * is_radiation_enabled`.

The hydro variables are always allocated, independent of `is_hydro_enabled` (which only controls advection), so passive scalars and dust always have a gas state to live in.

## Cell-centred component map

The cell-centred state vector is laid out contiguously as:

```
Index:  0                          6               6+Nps           dustFirstIndex        radFirstIndex
        |--- Hydro (6) ------------|-- Scalars -----|--- Dust ------|- Radiation ---------|
```

### Hydro block (6 variables, starting at `hydroFirstIndex = 0`)

Defined by `HydroSystem<problem_t>::consVarIndex`:


| Index | Name                   | Quantity                                          |
| ----- | ---------------------- | ------------------------------------------------- |
| 0     | `density_index`        | Gas mass density                                  |
| 1     | `x1Momentum_index`     | x-momentum                                        |
| 2     | `x2Momentum_index`     | y-momentum                                        |
| 3     | `x3Momentum_index`     | z-momentum                                        |
| 4     | `energy_index`         | Total energy density                              |
| 5     | `internalEnergy_index` | Auxiliary internal energy (dual energy formalism) |


### Passive scalar block (`numPassiveScalars` variables, starting at `pscalarFirstIndex = 6`)

| Index            | Name            | Quantity                                       |
|------------------|-----------------|------------------------------------------------|
| 6 .. 6+Nms-1     | `scalar0_index` | Mass scalars (partial densities; sum must equal total density; renormalized if not) |
| 6+Nms .. 6+Nps-1 |                 | Ordinary passive scalars (arbitrary quantities; no constraints) |

**Explanation**:  
Here, `Nms = numMassScalars` and `Nps = numPassiveScalars`.  
- The first `numMassScalars` entries in the passive scalar block correspond to *mass scalars*. Mass scalars represent partial densities whose sum should equal the total density at each cell, and they will be renormalized if this condition is not met.  
- Any remaining entries (`Nps - Nms`) are *ordinary passive scalars*, which store arbitrary advected quantities and are not required to satisfy any normalization constraint.  
- If `numMassScalars = 0`, then all components in the passive scalar block are ordinary passive scalars.

#### Passive tracers and the gas density floor

When the density floor raises a positive gas density, Quokka scales each passive scalar by the same factor to preserve its fraction.
If the added gas carries none of a tracer, keep the tracer density fixed instead. Its fraction then decreases as the gas density rises.

For example, to dilute tracers 3 and 4, specialize the following trait in your problem.

```cpp
template <> struct DensityFloorTracers<MyProblem> {
	static constexpr int begin = 3;
	static constexpr int end = 5;
};
```

The half-open range `[begin, end)` uses offsets from `scalar0_index`. The default range `[0, 0)` selects no tracers.
A nonempty range must satisfy `numMassScalars <= begin < end <= numPassiveScalars` so it excludes mass scalars.
If the floor raises a nonpositive gas density, the density correction clears all passive scalars regardless of this setting.

### Dust block (`numDustVarsPerGroup * nDustGroups` variables, starting at `dustFirstIndex`)

Only present when `is_dust_enabled = true`. `Physics_Indices<problem_t>::numDustVarsPerGroup` is 4 without GSD and 5 with GSD. Each GSD group is a grain-size bin. For each dust group `g` (0-indexed):


| Offset within group | Name                   | Quantity        |
| ------------------- | ---------------------- | --------------- |
| 0                   | `dustDensity_index`    | Dust density    |
| 1                   | `x1DustMomentum_index` | Dust x-momentum |
| 2                   | `x2DustMomentum_index` | Dust y-momentum |
| 3                   | `x3DustMomentum_index` | Dust z-momentum |
| 4 | `dustNumberDensity_index` | Grain number density (GSD only) |


Variables for group `g` start at `dustFirstIndex + g * numDustVarsPerGroup`. The named dust indices refer to the first group; add `g * numDustVarsPerGroup` to access group `g`. The number-density index is used only when GSD is enabled.

### Radiation block (`numRadVarsPerGroup * nGroups` variables, starting at `radFirstIndex`)

Only present when `is_radiation_enabled = true`. For each photon group `g` (0-indexed):


| Offset within group | Name              | Quantity                    |
| ------------------- | ----------------- | --------------------------- |
| 0                   | `radEnergy_index` | Radiation energy density    |
| 1                   | `x1RadFlux_index` | Radiation flux, x-component |
| 2                   | `x2RadFlux_index` | Radiation flux, y-component |
| 3                   | `x3RadFlux_index` | Radiation flux, z-component |


Variables for group `g` start at `radFirstIndex + g * numRadVarsPerGroup`.

Note: `RadSystem` defines `nstartHyperbolic_ = radFirstIndex` and `nvarHyperbolic_ = numRadVarsPerGroup * nGroups`. Its internal `nvar_` includes all preceding variables: `nvar_ = nstartHyperbolic_ + nvarHyperbolic_` (equal to `nvarTotal_cc`).

## Face-centred state vector layout

Face-centred variables are stored in a `std::array<MultiFab, AMREX_SPACEDIM>` (`state_new_fc_`), one `MultiFab` per spatial dimension. Each contains `nvarPerDim_fc` components.

### MHD block (1 variable per dimension, starting at `mhdFirstIndex = 0`)

Only present when `is_mhd_enabled = true`. Defined by `MHDSystem<problem_t>::varIndex_perDim`:


| Index (per dim) | Name           | Quantity                                            |
| --------------- | -------------- | --------------------------------------------------- |
| 0               | `bfield_index` | Normal component of the magnetic field on that face |


The face-centred storage follows the Constrained Transport (CT) convention: `state_new_fc_[0]` stores Bx on x-faces, `state_new_fc_[1]` stores By on y-faces, and `state_new_fc_[2]` stores Bz on z-faces (in 3D).

## Per-system variable counts

Each physics system class also defines its own `nvar_` for internal use:


| Class         | `nvar_`                                                                                  | Meaning                                                               |
| ------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `HydroSystem` | `numHydroVars + numPassiveScalars + numDustVarsPerGroup * nDustGroups * is_dust_enabled` | All cc variables managed by the hydro solver (hydro + scalars + dust) |
| `RadSystem`   | `radFirstIndex + numRadVarsPerGroup * nGroups`                                           | All cc variables up to and including radiation (= `nvarTotal_cc`)     |
| `MHDSystem`   | `nvar_per_dim_` = 1 per dimension, `nvar_tot_` = `AMREX_SPACEDIM` total                  | Face-centred magnetic field components                                |


## Example: typical hydro + radiation problem

For a problem with `numMassScalars = 1`, `numPassiveScalars = 2` (1 mass scalar + 1 additional passive scalar), `is_dust_enabled = false`, `nGroups = 2`, `is_radiation_enabled = true`:

```
Cell-centred layout (16 components total):
  [0]  density
  [1]  x1Momentum
  [2]  x2Momentum
  [3]  x3Momentum
  [4]  energy
  [5]  internalEnergy
  [6]  scalar0 (mass scalar)
  [7]  scalar1 (passive scalar)
  [8]  radEnergy (group 0)
  [9]  x1RadFlux (group 0)
  [10] x2RadFlux (group 0)
  [11] x3RadFlux (group 0)
  [12] radEnergy (group 1)
  [13] x1RadFlux (group 1)
  [14] x2RadFlux (group 1)
  [15] x3RadFlux (group 1)
```
