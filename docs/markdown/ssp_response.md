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
