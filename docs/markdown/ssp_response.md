# SSP response tables

> **Warning: Beta feature**
>
> The SSP response table is a numerical building block. It provides no production stellar-evolution response and
> has not been used in a published science application with Quokka.

`src/particles/ssp_response_table.hpp` stores the cumulative continuous return of a simple stellar population (SSP)
per unit SSP birth mass, on nodes in age \\(a\\) [s] and metallicity \\(Z\\) (mass fraction):

- \\(F_\mathrm{mass}(a, Z)\\): total returned gas mass per unit birth mass, in \\([0, 1]\\);
- \\(F_i(a, Z)\\): ejected mass of tracked isotope \\(i\\) per unit birth mass (total ejecta, not net yield).

The mass an SSP particle of birth mass \\(M_\mathrm{birth}\\) returns over the age interval \\((a_0, a_1]\\) is
\\(M_\mathrm{birth}\,[F(a_1, Z) - F(a_0, Z)]\\).

## Interpolation and increments

Values are interpolated linearly in age within an age segment, then linearly in \\(Z\\) between the two bracketing
\\(Z\\) nodes; both brackets are found by bisection, so the nodes may be irregular. The increment over an interval is
evaluated as the integral of the per-segment slopes (`View::massIncrement`, `View::isoIncrement`), not as the
difference of two cumulative values, so it keeps a relative accuracy of a few machine epsilons for short intervals.
Queries outside the closed age and \\(Z\\) range are errors that the caller must reject before changing any state:
there is no extrapolation and no clamping, and a table with one \\(Z\\) node accepts only that exact metallicity.

`quokka::DataTable` is not used because it interpolates on uniform linear or logarithmic grids and returns point
values, while a response is tabulated on irregular age nodes and its users need stable interval increments.

## Validation

`validate()` returns a description of the first violation, and `DeviceTable` ends the run with it. It rejects:

- fewer than two age nodes or no metallicity node, and tables of the wrong size;
- age nodes that are not finite, negative or not strictly increasing, and \\(Z\\) nodes outside \\([0, 1)\\) or not
  strictly increasing;
- an isotope listed twice;
- \\(F_\mathrm{mass}\\) outside \\([0, 1]\\), negative or non-finite isotope values, and curves that decrease in age;
- isotope values whose sum exceeds \\(F_\mathrm{mass}\\) at a node, or whose increments exceed the mass increment
  between two age nodes (relative tolerance \\(10^{-12}\\) for decimal input rounding).

## Device view

`DeviceTable` owns device copies of a validated table and a host copy. `view()` returns a trivially copyable `View`
for device kernels; `hostView()` evaluates the host copy. A view is valid while its `DeviceTable` exists and is not
uploaded again. `hash()` identifies a table by its names and the exact bit patterns of its values.

## Tests

`SSPResponse_*` check tables against independent oracles written in the test: values at and between
irregular nodes, the bisection against a reference scan, short and node-crossing increments, every validation
error (including non-finite and huge finite values with floating-point traps enabled), the device view evaluated in
an AMReX kernel and copied back, and the rejection of an invalid table on every rank or on one rank only. Each
runs on one and two MPI ranks. The additional floating-point trap cases require host support. On native Linux
AArch64 builds, CMake omits those cases only if the host rejects enabling the traps and reports none enabled.
The tests use no grid, so they are registered in every dimension, including the 1D builds that run the CI tests.
A rejection test passes only if the run ends through the intended `amrex::Abort` and does not crash:

```bash
./scripts/bash/quokka build -d 1d SSPResponse
./scripts/bash/quokka run -d 1d --filter '^SSPResponse' -j 4
```

## Fixed stellar disk and AGB return (beta)

The K16 table reader and the single-SSP increment in `quokka::ssp_response` are independent of source positions.
The source catalogue, AGB ledger, mesh transfer and release schedule in `quokka::fixed_disk` use fixed positions.

The 3D test problems use a separate, non-gravitating catalogue. Existing simulation drivers do not read these settings.

- Set `old_stars.enabled = 1` and provide a nonnegative `seed`, `surface_density_Msun_pc2`
  (present-day mass of the full vertical column per unit area) and `particle_mass_Msun`
  (target present-day source mass) under `old_stars`. The optional `midplane_z` is in cm and defaults to zero.
- For a single population, specify `age` in seconds or as a time expression, `metallicity` as a mass
  fraction, `scale_height_pc` and `surviving_fraction` (current mass divided by birth mass).
  See `inputs/SSPAGBReturn.toml`.
- For multiple populations, replace those four fields with the arrays in `inputs/SSPAGBDeposition.toml`.
  Set `old_stars.cohorts.n` to 1 through 64 and supply strictly increasing, nonnegative IDs.
  The positive `current_mass_weight` values sum to one. Given formed masses and survival fractions,
  multiply each formed mass by its surviving fraction before normalizing the weights.

Each group samples the part of its vertical profile inside the box. Apply the spatial cut only once.
A small remainder gets its own source. The replicated checkpoint catalogue holds up to 100,000 sources.
The AGB ledger uses the birth mass and initial age of each group to compute interval returns.
The tests specify the tracked isotope order in `old_agb.isotopes` and use synthetic inventories.
On restart the catalogue, response, isotope order, prior losses and elapsed time must agree.

```bash
./scripts/bash/quokka build -d 3d FixedStellarDisk SSPAGBReturn
./scripts/bash/quokka run -d 3d --filter '^(FixedStellarDisk|SSPAGBReturn)' -j 2
```

## AGB deposition on a test mesh (beta)

`SSPAGBDeposition` checks a single level of cell-centred, double-precision gas in CGS units.
The integer domain starts at zero. Use cubic cells, at least five per axis, periodic x and y,
and periodic or open z. The test does not advance hydrodynamics or enable MHD.
The existing chemical feedback Wendland C2 kernel has a two-cell radius. The transfer allocates
two ghost layers on its scratch mesh and updates only valid cells of the caller's gas state.

For each age group, the transfer rounds the mass contributions to a common unit before summing
across ranks. The parent loses the full realized mass. With open z boundaries the checkpoint
reports the part of the kernel above and below the box separately from the mass added to the grid.
This records where ejecta were injected. Measuring subsequent outflow requires a separate flux budget.
The test layout stores total, SNII, WR, AGB and old AGB isotope blocks, followed by an old AGB
mass tracer. The AGB and old AGB fields overlap by design. Do not sum them to obtain total metals.

The caller supplies wind velocity in cm/s and specific internal energy in erg/g. The test sums
absolute density addition errors against the in-box mass increment with a relative tolerance of
`1e-9`. Only an unresolved increment can wait for a later step. The caller sets the maximum extra
wait in seconds from the first rejection and must check for a successful final settlement. Zero
disables deferral. Restart requires both the transfer and schedule records when using this option.

Running `SSPAGBDeposition` with its default input checks two age groups. The single-group tests use
`inputs/SSPAGBReturn.toml` for both the source ledger and the mesh transfer.

The default tests use synthetic data. To run the additional K16 tests, point the CMake variable
`QUOKKA_FIXED_AGB_K16_TABLE` at the absolute path of the external `K16_Z014_v2` extract.
The tests pass it as `old_agb.table`. The file format and digest are in `src/particles/ssp_agb_k16.hpp`.
No yield data are bundled or downloaded. The optional reader uses total ejecta at Z = 0.014 from
Karakas & Lugaro (2016), a Kroupa IMF normalized to the full birth mass from 0.1 to 100 solar masses,
and returns material at the tabulated lifetime. Its age domain is 0.300 to 12.185 Gyr. Select two
isotopes for this test layout. An unrecognized table or isotope fails validation.

```bash
./scripts/bash/quokka build -d 3d SSPAGBDeposition
./scripts/bash/quokka run -d 3d --filter '^SSPAGBDeposition' -j 2
```
