# Photoionization Module

> **Warning: Beta feature**
>
> The photoionization module has not yet been exercised in a published science application with Quokka and should currently be treated as **beta**.
>

**Reference:** Aubert & Teyssier (2008), "A radiative transfer scheme for cosmological
reionization based on a local Eddington tensor" (ATON paper, arXiv:0709.1544)

## 1. Governing Equations

### 1.1 M1 Radiative Transfer for Ionizing Photons

Taking the first two moments of the radiative transfer equation gives conservation laws
for the ionizing photon number density \\(N\_\gamma\\) and flux density \\(\mathbf{F}\_\gamma\\):

<script type="math/tex; mode=display">
\frac{\partial N_\gamma}{\partial t} + \nabla \cdot \mathbf{F}_\gamma =
- n_{\rm H^0} c \sigma_\gamma N_\gamma
+ n_e n_{\rm H^+} (\alpha_A - \alpha_B)
+ \dot{N}^*_\gamma,
</script>

<script type="math/tex; mode=display">
\frac{\partial \mathbf{F}_\gamma}{\partial t} + c^2 \nabla \cdot \mathsf{P}_\gamma =
- n_{\rm H^0} c \sigma_\gamma \mathbf{F}_\gamma.
</script>

| Symbol | Definition |
|--------|------------|
| \\(N\_\gamma\\) | Ionizing photon number density (\\(\mathrm{cm}^{-3}\\)) |
| \\(\mathbf{F}\_\gamma\\) | Ionizing photon number flux density (\\(\mathrm{cm}^{-2}\ \mathrm{s}^{-1}\\)) |
| \\(\mathsf{P}\_\gamma\\) | Radiation pressure tensor (\\(= \mathsf{D}\,F\_\gamma\\), \\(\mathrm{cm}^{-3}\\)) |
| \\(n\_{\rm H^0}\\) | Neutral hydrogen number density |
| \\(n\_{\rm H^+} = n\_e\\) | Ionized hydrogen / electron number density |
| \\(\sigma\_\gamma\\) | Frequency-averaged photoionization cross-section |
| \\(\alpha\_A, \alpha\_B\\) | Case A / B recombination coefficients (\\(\mathrm{cm}^{3}\ \mathrm{s}^{-1}\\)) |
| \\(\beta\\) | Collisional ionization rate coefficient (\\(\mathrm{cm}^{3}\ \mathrm{s}^{-1}\\)) |
| \\(\dot{N}^*\_\gamma\\) | Stellar ionizing photon emission rate (\\(\mathrm{cm}^{-3}\ \mathrm{s}^{-1}\\)) |

The source term \\(n\_e n\_{\rm H^+}(\alpha\_A - \alpha\_B)\\) represents diffuse recombination
radiation — photons re-emitted when H recombines directly to the ground state (case A
minus case B correction).

### 1.2 Hydrogen Thermochemistry

The neutral hydrogen fraction evolves as:

<script type="math/tex; mode=display">
\frac{D n_{\rm H^0}}{Dt} = \alpha_A n_e n_{\rm H^+} - \beta n_e n_{\rm H^0} - \Gamma_{\gamma {\rm H}^0} n_{\rm H^0},
</script>

with \\(n\_{\rm H^+} = n\_e\\) (charge conservation), \\(n\_{\rm H^+} + n\_{\rm H^0} = n\_{\rm H}\\)
(nuclei conservation), and the photoionization rate \\(\Gamma\_{\gamma {\rm H}^0} = c \sigma\_\gamma N\_\gamma\\).

The gas thermal energy evolves as:

<script type="math/tex; mode=display">
\rho \frac{D}{Dt}\!\left(\frac{e}{\rho}\right) = \mathcal{H}_{\rm photo} - \mathcal{L},
</script>

where \\(\mathcal{H}\_{\rm photo} = n\_{\rm H^0} c \sigma\_\gamma \epsilon\_\gamma N\_\gamma\\) is
the photoheating rate and \\(\epsilon\_\gamma = h(\bar{\nu} - \nu\_{{\rm H}^0})\\) is the mean
excess photon energy above the ionization threshold (29.65 eV for a \\(10^5\\) K blackbody).
For heating and cooling that are not directly due to hydrogen photoionization, we
reimplement the optically thin prescription of [@Krumholz2007], which proceeds as
follows. In molecular gas, the approximate cooling and heating functions of [@Koyama2002]
are used. In partially ionized gas, the cooling rate is computed following
[@Osterbrock1989], which includes cooling by ion-electron collisions involving the first
and second ionized states of O, N, and Ne — the dominant coolants in H II regions at
solar metallicity. A future PR will extend the cooling model to use the RIGEL 
prescription [@Deng2024].

### 1.3 On-the-Spot Approximation (OTSA)

When a hydrogen ion recombines directly to the ground state (n = 1), the emitted
Lyman-continuum photon is immediately capable of re-ionizing a nearby neutral hydrogen
atom. The **on-the-spot approximation** assumes this photon is re-absorbed locally —
within the same resolution element — so recombinations to n = 1 have no net effect on
the ionization state.

Under OTSA, one replaces \\(\alpha\_A \to \alpha\_B\\) everywhere and drops the diffuse
recombination source term from the radiation equation:

<script type="math/tex; mode=display">
\frac{\partial N_\gamma}{\partial t} + \nabla \cdot \mathbf{F}_\gamma =
- n_{\rm H^0} c \sigma_\gamma N_\gamma + \dot{N}^*_\gamma,
</script>

<script type="math/tex; mode=display">
\frac{D n_{\rm H^0}}{Dt} = \alpha_B n_e n_{\rm H^+} - \beta n_e n_{\rm H^0} - \Gamma_{\gamma {\rm H}^0} n_{\rm H^0}.
</script>

OTSA is valid when the mean free path of a recombination photon is much smaller than
the size of the ionized region — a good approximation deep inside large HII regions.
It breaks down near ionization fronts and in low-density, nearly fully ionized gas.

Quokka currently uses OTSA. The full \\((\alpha\_A - \alpha\_B)\\) diffuse source term is
planned for a future phase.

## 2. Numerical Scheme

The update is decomposed into three sequential operators per timestep, following ATON:

```
1. Stellar source step     Particle injection -> radEnergySource
2. Transport step           Explicit RK stages: advanceRadiation*
3. Thermochemical step      Rosenbrock ODE integration over the coupled
                            photoionization network
```

### 2.1 Thermochemical Implicit Solve via a Rosenbrock Integrator

The stiffest part is the coupled, non-linear evolution of the photoionization network
in each cell. Quokka uses the **Rosenbrock** integrator,
a linearly implicit, variable-step stiff ODE integrator with an embedded error estimate
and an H211b step-size controller. Each problem chooses the Rosenbrock method with the
`Tableau` field of `Microphysics_Traits<problem_t>` (ROS2S by default; see
[Runtime parameters](parameters.md)).

The generic solver is in `src/math/rosenbrock/`. The burner in
`src/microphysics/burner.hpp` maps the cell state onto the solver. Each network is a
header, `src/networks/<name>/network.hpp`, that gives the right-hand side and its
analytic Jacobian. The temperature comes from the multi-gamma equation of state
`EOSMultigamma` in `src/hydro/EOS.hpp`.

Under OTSA, the integrator solves the following system over the implicit timestep \\(\Delta t\\):

<script type="math/tex; mode=display">
\begin{aligned}
\frac{d N_\gamma}{d t} &= - n_{\rm H^0} \hat{c} \sigma_\gamma N_\gamma + \dot{N}, \\[2pt]
\frac{d F_{\gamma,i}}{d t} &= - n_{\rm H^0} \hat{c} \sigma_\gamma F_{\gamma,i} \quad (i = x, y, z), \\[2pt]
\frac{d n_{\rm H^0}}{d t} &= \alpha_B n_e n_{\rm H^+} - \beta n_e n_{\rm H^0} - \hat{c} \sigma_\gamma N_\gamma n_{\rm H^0}, \\[2pt]
\frac{d n_{\rm H^+}}{d t} &= -\alpha_B n_e n_{\rm H^+} + \beta n_e n_{\rm H^0} + \hat{c} \sigma_\gamma N_\gamma n_{\rm H^0}, \\[2pt]
\frac{d n_e}{d t} &= -\alpha_B n_e n_{\rm H^+} + \beta n_e n_{\rm H^0} + \hat{c} \sigma_\gamma N_\gamma n_{\rm H^0}, \\[2pt]
\frac{d e}{d t} &= n_{\rm H^0} \hat{c} \sigma_\gamma \epsilon_\gamma N_\gamma - \text{[cooling terms]}.
\end{aligned}
</script>

where \\(\hat{c}\\) is the reduced speed of light. Only one directional flux component is
integrated (normalized to 1.0 before the burn); the other two are scaled proportionally
after the ODE solve. The state vector has 6 components for a single chemical band:
\\((n\_e, n\_{\rm H^0}, n\_{\rm H^+}, e, N\_\gamma, F\_\gamma)\\).

Note that \\(n\_{\rm H^+} = n\_{\rm H} - n\_{\rm H^0}\\) and \\(n\_e = n\_{\rm H^+}\\) by
construction. Although only one of \\(n\_{\rm H^0}\\) or \\(n\_{\rm H^+}\\) is an independent
variable, both are integrated for symmetry.

The flux ODE \\(dF\_\gamma/dt = -n\_{\rm H^0} \hat{c} \sigma\_\gamma F\_\gamma\\) is similar
to the absorption term in \\(N\_\gamma\\), but \\(N\_\gamma\\) has an additional isotropic source
term (stellar emission \\(\dot{N}\\)). Isotropic sources add photons uniformly in all
directions — they contribute to \\(N\_\gamma\\) but produce no net flux. Flux must be
integrated to track the attenuation of the directional radiation field across the
timestep.

## 3. Integrator Tolerances

### 3.1 Overview

The Rosenbrock integrator needs an absolute tolerance (`atol`) and a relative tolerance
(`rtol`) for each solution variable that enters its error norm: the species number
densities, the specific internal energy, and the photon number density of each chemical
band. These are hand-tuned for each problem and set in the input file (see § 3.2).

### 3.2 Input parameters

| Parameter                               | Description (default)                                             |
| --------------------------------------- | ----------------------------------------------------------------- |
| `integrator.atol_spec`                  | Absolute tolerance for chemical species (\\(\mathrm{cm}^{-3}\\); \\(10^{-3}\\)) |
| `integrator.atol_enuc`                  | Absolute tolerance for gas internal energy (\\(\mathrm{erg}\ \mathrm{g}^{-1}\\); \\(10^{8}\\)) |
| `integrator.atol_rad_num`               | Absolute tolerance for photon number density (\\(\mathrm{cm}^{-3}\\); \\(10^{-3}\\)) |
| `integrator.rtol_spec`                  | Relative tolerance for chemical species (\\(10^{-2}\\))           |
| `integrator.rtol_enuc`                  | Relative tolerance for gas internal energy (\\(10^{-2}\\))        |
| `integrator.rtol_rad_num`               | Relative tolerance for photon number density (\\(10^{-2}\\))      |
| `integrator.species_failure_tolerance`  | A burn fails if a species ends below \\(-\\)this (\\(\mathrm{cm}^{-3}\\); \\(10^{-3}\\); see § 3.7) |
| `integrator.radiation_failure_tolerance`| A burn fails if a photon number density ends below \\(-\\)this (\\(\mathrm{cm}^{-3}\\); \\(10^{-3}\\); see § 3.5) |
| `integrator.SMALL_X_SAFE`               | Floor of the species and photon number densities in every right-hand-side evaluation (\\(10^{-30}\\)) |
| `integrator.X_reject_buffer`            | A step that changes a species by more than a factor of 4 is rejected when the species exceeds `X_reject_buffer` \\(\times\\) `atol_spec` (1) |
| `integrator.ode_max_steps`              | Maximum number of integrator steps per burn (150000)              |

The network's own switches (for example `network.recombination_switch`) are read from
the `network.*` prefix; each network header lists them in its `Params` struct.

### 3.3 Why flux is excluded from convergence

The radiation flux \\(F\_\gamma\\) (normalized to 1.0 before the ODE) is integrated alongside the
other variables, but does not participate in the integrator's error norm or validity checks.

**Why flux is in the ODE.** The flux ODE is \\(dF/dt = -(\hat{c}\sigma)\,n\_{\rm H^0} F\\).
This is similar to the absorption term in \\(N\_\gamma\\), but \\(N\_\gamma\\) also has an
isotropic source term (stellar emission in OTSA, or \\(n\_e n\_{\rm H^+}(\alpha\_A - \alpha\_B)\\)
recombination radiation in case A). Since isotropic sources contribute photons uniformly
in all directions, they add to the photon number density but produce no net flux. Flux
must be integrated separately to track the attenuation of the directional radiation field.

**Why flux is excluded from convergence.** Flux is a passive scalar — its RHS depends
on \\(n\_{\rm H^0}\\) but flux does *not* appear in any other equation (species, energy, or
\\(N\_\gamma\\)). Convergence should be driven by the physically consequential quantities, not
by a diagnostic variable. In dark cells where flux goes to 0, demanding 1% accuracy on a
near-zero value wastes integrator steps with no physical benefit.

### 3.4 Physical constants

| Symbol  | Value                                   | Description                                                      |
| ------- | --------------------------------------- | ---------------------------------------------------------------- |
| `a_rad` | \\(7.5657 \times 10^{-15}\ \mathrm{erg}\ \mathrm{cm}^{-3}\ \mathrm{K}^{-4}\\) | Radiation constant (from `src/util/fundamental_constants.hpp`)   |
| `k_B`   | \\(1.380649 \times 10^{-16}\ \mathrm{erg}\ \mathrm{K}^{-1}\\)                 | Boltzmann constant                                               |
| `m_p`   | \\(1.67262192 \times 10^{-24}\ \mathrm{g}\\)                      | Proton mass                                                      |
| `c_v`   | \\(\frac{3}{2} k\_B / m\_p \sim 1.24 \times 10^{8}\ \mathrm{erg}\ \mathrm{g}^{-1}\ \mathrm{K}^{-1}\\) | Specific heat of monatomic hydrogen gas                           |

### 3.5 radiation_failure_tolerance

Negative photon number densities are handled in two places:

1. **Internal steps:** a stage or step whose photon number density is below
   `-atol_rad_num` is rejected and retried with a smaller step. Inside every
   right-hand-side evaluation the photon number density is also raised to at least
   `SMALL_X_SAFE`.
2. **Final state:** if the photon number density at the end of the burn is below
   `-radiation_failure_tolerance`, the burn is declared failed and the run aborts.

Set `radiation_failure_tolerance` at least equal to `atol_rad_num` (the photon
negligibility floor).

Physically, the amount of spurious ionization that can be produced by a negative photon
overshoot is at most `radiation_failure_tolerance` / \\(n\_{\rm H}\\). Whether this
matters depends on two regimes:

1. **Bright cells** (\\(N\_\gamma \gtrsim n\_{\rm H}\\)): the cell is fully ionized. A few
   percent error in photon count does not change the outcome.
2. **Dark cells** (\\(N\_\gamma \ll n\_{\rm H}\\)): the ratio is negligible as long as
   `radiation_failure_tolerance` \\(\ll n\_{\rm H}\\).

For low-density environments such as the CGM or IGM, where the ionized gas density can
be \\(\sim 10^{-4}\\)–\\(10^{-3}\ \mathrm{cm}^{-3}\\), the default value of this parameter may compete
with the physical ionization equilibrium — override it in the input file.

### 3.6 Erad_floor

`Erad_floor` is a compile-time `constexpr` in `RadSystem_Traits<problem_t>` that sets
the M1 hyperbolic solver floor — it prevents the radiation moment solver from
encountering zero energy density. It is **independent** of the integrator tolerances.

Define the equivalent floor temperature \\(T\_{\rm floor}\\) by \\(E\_{\rm rad, floor} \equiv a\_{\rm rad} T\_{\rm floor}^4\\).
The photon number density at the floor is \\(N\_{\gamma,{\rm floor}} = E\_{\rm rad, floor} / E\_{\rm photon}\\).

Dark cells (where \\(E\_{\rm rad} \approx E\_{\rm rad, floor}\\)) converge in one integrator step when
\\(\texttt{atol\_rad\_num} \gg N\_{\gamma,{\rm floor}}\\). A ratio of \\(\geq 10^4\\) is sufficient:

<script type="math/tex; mode=display">
\frac{\texttt{atol\_rad\_num}}{N_{\gamma,{\rm floor}}} \geq 10^4.
</script>

For typical `Erad_floor` values corresponding to \\(T\_{\rm floor} = 0.01\\)–\\(1\\) K, an
`atol_rad_num` on the order of \\(10^{-6}\\)–\\(10^{-2}\ \mathrm{cm}^{-3}\\) satisfies this constraint.

### 3.7 species_failure_tolerance

Negative species number densities are handled in two places:

1. **Internal steps:** a stage or step with a species below `-atol_spec` is rejected
   and retried with a smaller step. Inside every right-hand-side evaluation the species
   are also raised to at least `SMALL_X_SAFE`.
2. **Final state:** if a species at the end of the burn is below
   `-species_failure_tolerance`, the burn is declared failed and the run aborts.

Set `integrator.species_failure_tolerance` at least equal to `atol_spec` (the species
negligibility floor).

### 3.8 Burn failures

A burn fails when the integrator stops with an error, or when it finishes but the final
state fails the checks of § 3.5 and § 3.7. The integrator's status is one of

| Status                 | Meaning                                                                    |
| ---------------------- | -------------------------------------------------------------------------- |
| `Success`              | The burn reached the end of the timestep                                   |
| `DtUnderflow`          | The step size fell below the roundoff of the time                          |
| `TooManySteps`         | The burn took more than `integrator.ode_max_steps` steps                   |
| `LUDecompositionError` | The matrix of a step is singular                                           |
| `JacobianNotFinite`    | The analytic Jacobian has a non-finite entry, and the problem's `Microphysics_Traits` does not set `numerical_jacobian_fallback` |

In CPU builds, a failed burn prints a report for its cell: the status (with `Success`, a
note that a check on the final state failed), the cell indices `(i, j, k)`, the
simulation time, the timestep, the starting temperature, species and, with
photochemistry, photon numbers and thermal-band energies, followed by the state at the
end of the burn. GPU builds print no report. A failed photochemistry burn then aborts the
run; a failed chemistry burn makes Quokka retry the hydro update with more, smaller
substeps.

## 4. Compatibility

### 4.1 Incompatibility with resampled cooling

Setting `cooling.enabled = 1` in a problem with photochemistry is a **fatal error**:
Quokka will abort at startup. A problem has photochemistry when its
`Microphysics_Traits<P>::photochemistry` is true, and then it always runs it.

The resampled Cloudy cooling table (`cooling.cooling_table_type = "resampled"`)
encodes the full H/He thermochemistry for an optically thin gas in a UV background,
including:

- photoheating by the UV background,
- recombination cooling,
- collisional ionization and excitation cooling.

The photoionization module computes the same processes from first principles using
the M1 radiation field and the hydrogen chemistry network (§ 1). Enabling both
simultaneously would double-count every one of these rates, producing physically
incorrect temperatures and ionization fractions.

**Correct setup:** set `cooling.enabled = 0` (it defaults to 1, and matters only with the `EOSTabulated` backend). The photoionization chemistry network handles all heating and cooling
internally.

## 5. Cooling and heating for galaxy simulations

Two networks generated by jaff add a cooling and heating model for galaxy and star-forming cloud simulations. `thermophotochemistry_ism` treats the gas as atomic: hot gas, H II regions, and the warm and cold neutral medium. `thermophotochemistry_ism_molecular` adds the local H\\(\_2\\) and CO estimate and their cooling, for H\\(\_2\\)- and CO-dominated gas up to \\(n\_{\rm H}=10^5\ \mathrm{cm}^{-3}\\). It is described on its own page, [ISM cooling and heating](ism_cooling.md).
