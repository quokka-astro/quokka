# Dust Module

> **Warning: Beta feature**
>
> The dedicated dust dynamics module has not yet been exercised in a published science application with Quokka and should currently be treated as **beta**.
>

This module implements dust transport and dust-gas source terms. When dust is enabled without MHD, the source term is aerodynamic drag. When both dust and MHD are enabled, Quokka integrates aerodynamic drag together with the charged-dust Lorentz force.

Quokka also implements a two-moment [grain-size distribution (GSD)](#grain-size-evolution) scheme with coagulation and shattering. The equations below omit grain-size collision terms.

## Equations for Gas-Dust-MHD System

<script type="math/tex; mode=display">
\begin{align}
\frac{\partial \rho_{\mathrm{g}}}{\partial t} 
    + \nabla \cdot (\rho_{\mathrm{g}} \mathbf{v}_{\mathrm{g}}) 
    &= 0, \\
\frac{\partial (\rho_{\mathrm{g}} \mathbf{v}_{\mathrm{g}})}{\partial t}
    + \nabla \cdot (\rho_{\mathrm{g}} \mathbf{v}_{\mathrm{g}} \otimes \mathbf{v}_{\mathrm{g}} 
        + (P_{\mathrm{g}} + \tfrac{1}{2} B^2) \mathbf{I}
        - \mathbf{B} \otimes \mathbf{B})
    &= \sum_{n=1}^{N} \rho_{\mathrm{d},n} 
        \frac{\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}}{t_{\mathrm{s},n}}
        - \sum_{n=1}^{N} \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
        \left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}
        + \rho_{\mathrm{g}} \mathbf{a}_{\mathrm{ext},\mathrm{g}}, \\
\frac{\partial E_{\mathrm{g}}}{\partial t}
    + \nabla \cdot \left[
        (E_{\mathrm{g}} + P_{\mathrm{g}} + \tfrac{1}{2} B^2) \mathbf{v}_{\mathrm{g}}
        - (\mathbf{v}_{\mathrm{g}} \cdot \mathbf{B}) \mathbf{B}\right]
    &= \sum_{n=1}^{N} \rho_{\mathrm{d},n}
        \frac{\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}}{t_{\mathrm{s},n}}
        \cdot \mathbf{v}_{\mathrm{g}}
        - \sum_{n=1}^{N} \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
        \left[\left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}\right]
        \cdot \mathbf{v}_{\mathrm{g}}
        + \rho_{\mathrm{g}} \mathbf{a}_{\mathrm{ext},\mathrm{g}} \cdot \mathbf{v}_{\mathrm{g}}
        + \omega_{\rm drag} \sum_{n=1}^{N} \rho_{\mathrm{d},n}
        \frac{\left|\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right|^{2}}{t_{\mathrm{s},n}}, \\
\frac{\partial \mathbf{B}}{\partial t}
    - \nabla \times (\mathbf{v}_{\mathrm{g}} \times \mathbf{B})
    &= 0, \\
\frac{\partial \rho_{\mathrm{d},n}}{\partial t}
    + \nabla \cdot (\rho_{\mathrm{d},n} \mathbf{v}_{\mathrm{d},n})
    &= 0, \\
\frac{\partial (\rho_{\mathrm{d},n} \mathbf{v}_{\mathrm{d},n})}{\partial t}
    + \nabla \cdot (\rho_{\mathrm{d},n} 
        \mathbf{v}_{\mathrm{d},n} \otimes \mathbf{v}_{\mathrm{d},n})
    &= \rho_{\mathrm{d},n} 
        \frac{\mathbf{v}_{\mathrm{g}} - \mathbf{v}_{\mathrm{d},n}}{t_{\mathrm{s},n}}
        + \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
        \left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}
        + \rho_{\mathrm{d},n} \mathbf{a}_{\mathrm{ext},\mathrm{d},n},
\end{align}
</script>

where

-   \\(\rho_{\mathrm{g}}\\) is the gas density,
-   \\(\mathbf{v}_{\mathrm{g}}\\) is the gas velocity,
-   \\(P_{\mathrm{g}}\\) is the gas pressure,
-   \\(\mathbf{I}\\) is the identity tensor,
-   \\(\mathbf{B}\\) is the magnetic field,
-   \\(E_{\mathrm{g}}\\) is the gas total energy density, including magnetic energy when MHD is enabled,
-   \\(\rho_{\mathrm{d},n}\\) is the dust mass density for dust species \\(n\\) (\\(n \in [1, N]\\)),
-   \\(\mathbf{v}_{\mathrm{d},n}\\) is the dust velocity for dust species \\(n\\),
-   \\(t_{\mathrm{s},n}\\) is the aerodynamic stopping time for dust species \\(n\\),
-   \\(\Omega_{\mathrm{L},n}=q_n|\vec{B}|/(m_n c)\\) is the signed angular gyrofrequency for dust species \\(n\\), where \\(q_n\\) is its signed Heaviside–Lorentz charge, \\(m_n\\) is its grain mass, and \\(c\\) is the speed of light,
-   \\(\hat{\mathbf{b}}\\) is the unit vector along the magnetic field,
-   \\(\mathbf{a}_{\mathrm{ext},\mathrm{g}}\\) is the external acceleration applied to the gas,
-   \\(\mathbf{a}_{\mathrm{ext},\mathrm{d},n}\\) is the external acceleration applied to dust species \\(n\\),
-   \\(\omega_{\rm drag}\\) is the fraction of dust-drag dissipation deposited into the gas.

The Lorentz work term in the gas total-energy equation accounts for energy exchanged with the dust. The Lorentz force transfers kinetic energy between gas and dust but does not heat the combined gas-dust system, because the gas-side and dust-side work terms for each species sum to zero:

<script type="math/tex; mode=display">
\begin{aligned}
&- \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
   \left[\left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}\right]
   \cdot \mathbf{v}_{\mathrm{g}}
 + \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
   \left[\left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}\right]
   \cdot \mathbf{v}_{\mathrm{d},n} \\
&= \rho_{\mathrm{d},n} \Omega_{\mathrm{L},n}
   \left[\left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right) \times \hat{\mathbf{b}}\right]
   \cdot \left(\mathbf{v}_{\mathrm{d},n} - \mathbf{v}_{\mathrm{g}}\right)
 = 0 .
\end{aligned}
</script>

### Dimensionless dust charge-to-mass ratio

The equations above use dimensional Heaviside–Lorentz variables. In ideal MHD,

<script type="math/tex; mode=display">
\mathbf{E}=-\frac{\mathbf{v}_{\mathrm{g}}}{c}\times\mathbf{B},
\qquad
\mathbf{a}_{\mathrm{L},n}
=\frac{q_n}{m_n c}
\left(\mathbf{v}_{\mathrm{d},n}-\mathbf{v}_{\mathrm{g}}\right)\times\mathbf{B}.
</script>

For code units defined by \\(L_0\\), \\(M_0\\), and \\(\tau_0\\), let
\\(\rho_0=M_0/L_0^3\\) and
\\(B_0=\sqrt{\rho_0}L_0/\tau_0\\), so that
\\(\widetilde{\mathbf{B}}=\mathbf{B}/B_0\\). The dust source integrator takes

<script type="math/tex; mode=display">
\xi_n=\frac{q_nL_0\sqrt{\rho_0}}{m_n c},
\qquad
\widetilde{\Omega}_{\mathrm{L},n}
=\xi_n|\widetilde{\mathbf{B}}|.
</script>

Here \\(\xi_n\\) is signed and dimensionless. For every unit system, a
charged-dust problem supplies this dimensionless quantity directly through
`DustSources::ComputeDustDimensionlessChargeToMassRatio`. The conversion uses
\\(L_0=1\\,\mathrm{cm}\\), \\(M_0=1\\,\mathrm{g}\\), and
\\(\tau_0=1\\,\mathrm{s}\\) for `UnitSystem::CGS`, the base units in
`Physics_Traits` for `UnitSystem::CUSTOM`, or the normalization chosen by the
problem for `UnitSystem::CONSTANTS`.

## Variable Storage

The dust cell-centred conserved variables (\\(\rho_{\mathrm{d}}\\), \\(\rho_{\mathrm{d}}\mathbf{v}_{\mathrm{d}}\\)) are stored in MultiFab. With GSD enabled, each dust group also stores the grain number density; see [State Variable Component Indices](components.md).

## Reconstruction and Riemann Solver

Without GSD, dust reconstruction uses the same method as gas. With GSD, dust uses donor-cell or piecewise-linear reconstruction (PLM), independently of the gas reconstruction method. In PLM, mass and number density slopes are limited together to keep the reconstructed mean grain mass within the bin bounds; velocity slopes are limited separately.

In one dimension along the x-direction, given the left/right states \\(W_{\mathrm{d}}^{\mathrm{L}/\mathrm{R}}\\), one can provide the Riemann flux for conserved variables as follows. The density flux reads (Huang & Bai 2022):

<script type="math/tex; mode=display">
\begin{align*}
F_{x}^{\mathrm{a}}(\rho_{\mathrm{d}}) = 
\begin{cases}
\rho_{\mathrm{d}}^{\mathrm{L}} v_{\mathrm{d},x}^{\mathrm{L}} & \text{if } v_{\mathrm{d},x}^{\mathrm{L}} > 0, \, v_{\mathrm{d},x}^{\mathrm{R}} \ge 0, \\
\rho_{\mathrm{d}}^{\mathrm{R}} v_{\mathrm{d},x}^{\mathrm{R}} & \text{if } v_{\mathrm{d},x}^{\mathrm{L}} \le 0, \, v_{\mathrm{d},x}^{\mathrm{R}} < 0, \\
\rho_{\mathrm{d}}^{\mathrm{L}} v_{\mathrm{d},x}^{\mathrm{L}} + \rho_{\mathrm{d}}^{\mathrm{R}} v_{\mathrm{d},x}^{\mathrm{R}} & \text{if } v_{\mathrm{d},x}^{\mathrm{L}} > 0, \, v_{\mathrm{d},x}^{\mathrm{R}} < 0, \\
0 & \text{else}.
\end{cases}
\end{align*}
</script>

Similar expressions hold for the momentum flux and, with GSD, the grain number density flux.

This is implemented in `src/dust/dustRiemannSolver.hpp` and called in `DustSystem::ComputeDustFluxes` to compute the dust advection flux.

## Time Integrator

### Drag and Lorentz source update

For dust coupled to gas by drag and the Lorentz force, Quokka uses Strang splitting (CHC),

<script type="math/tex; mode=display">
\mathbf{u}^{n+1} = \mathcal{C}_{\Delta t/2} \mathcal{H}_{\Delta t} \mathcal{C}_{\Delta t/2} \mathbf{u}^n.
</script>

Here \\(\mathcal{H}\\) advances gas and dust transport, including MHD when enabled. In each \\(\mathcal{C}\\) half-step, `DustSources::computeDustSource` jointly integrates drag and the Lorentz force, including the back-reaction on the gas. The two-stage generalized implicit Runge–Kutta (GIRK) method conserves total gas and dust momentum to roundoff. It averages the face-centered magnetic field to the cell center. Without MHD, the same method integrates drag alone.

User-defined forces enter separately through `QuokkaSimulation::addStrangSplitSources`. Optional [grain-size collisions](#grain-size-collision-integration) surround the CHC update.

### Automatic scheme selection

With `dust.girk_scheme = "automatic"`, Quokka selects a tableau in each cell at the start of each \\(\mathcal{C}\\) substep of duration \\(\Delta t\_{\mathcal C}=\Delta t/2\\). Selection uses the **full level timestep** \\(\Delta t\\) and the coefficients at entry. The tableau stays fixed during coefficient iteration. The two half-steps may select different tableaux.

In code units, dust group \\(i\\) has stopping rate \\(\alpha\_i=1/t\_{\mathrm{s},i}\\), signed gyrofrequency \\(\Omega\_{\mathrm{L},i}=\xi\_i|\mathbf B|\\) and dust-to-gas mass ratio \\(\epsilon\_i=\rho\_{\mathrm{d},i}/\rho\_{\mathrm g}\\). The local timescales are

<script type="math/tex; mode=display">
r_i = \sqrt{\alpha_i^2+\Omega_{\mathrm{L},i}^2}, \qquad
\tau_{\rm fast} = \frac{1}{\max_i r_i + \sum_i \epsilon_i r_i}, \qquad
\tau_{\rm slow} = \frac{1}{\min_i r_i}.
</script>

Empty groups and groups with \\(r\_i=0\\) are excluded. If no groups remain, both timescales are infinite.

| Regime | Full timestep | Scheme |
|---|---|---|
| Resolved | \\(\Delta t < \tau\_{\rm fast}\\) | `GL4` |
| Mixed | \\(\tau\_{\rm fast} \leq \Delta t < \tau\_{\rm slow}\\) | `T2A1` |
| Stiff | \\(\Delta t \geq \tau\_{\rm slow}\\) | `T1A2` |

For each active group, let \\(\mathbf w\_i=\mathbf v\_{\mathrm{d},i}-\mathbf v\_{\mathrm g}\\). With the coefficients frozen at entry and the \\(z\\)-axis aligned with \\(\mathbf B\\), the transverse components \\(u\_{i,\pm}=w\_{i,x}\pm\mathrm{i}w\_{i,y}\\) satisfy

<script type="math/tex; mode=display">
\frac{\mathrm d\boldsymbol u_\pm}{\mathrm dt}
=\mathcal M_{\mathrm{rel},\pm}\boldsymbol u_\pm,\qquad
\mathcal M_{\mathrm{rel},\pm}=(I+\mathbf 1\boldsymbol\epsilon^{\mathsf T})D_\pm,
</script>

where \\(\boldsymbol u\_\pm\\) and \\(\boldsymbol\epsilon\\) collect the values of \\(u\_{i,\pm}\\) and \\(\epsilon\_i\\), and \\(\mathbf 1\\) is the vector of ones. The diagonal matrix \\(D\_\pm\\) has entries \\(d\_{i,\pm}=-\alpha\_i\mp\mathrm{i}\Omega\_{\mathrm{L},i}\\) with \\(|d\_{i,\pm}|=r\_i\\).

Each eigenvalue \\(\lambda\\) of \\(\mathcal M\_{\mathrm{rel},\pm}\\) satisfies \\(\operatorname{Re}(\lambda)\leq 0\\) and

<script type="math/tex; mode=display">
\min_i r_i \leq |\lambda| \leq \max_i r_i + \sum_i\epsilon_i r_i.
</script>

The upper bound follows from the maximum absolute row sum. For the lower bound, \\(\mathcal M\_{\mathrm{rel},\pm}\\) is similar to \\((I+\mathbf s\mathbf s^{\mathsf T})D\_\pm\\), where \\(s\_i=\sqrt{\epsilon\_i}\\). The first factor has minimum singular value at least one. The upper bound also applies to parallel drag modes since \\(\alpha\_i\leq r\_i\\).

For this linear source problem, `GL4` is fourth-order accurate. The second-order, L-stable `T2A1` damps fast modes in the mixed regime. The stability function of `T1A2` is

<script type="math/tex; mode=display">
R(z)=\frac{1-z}{1-2z+2z^2},\qquad z=\Delta t_{\mathcal C}\lambda.
</script>

For \\(\operatorname{Re}(z)\leq 0\\) and \\(|z|\geq 1/2\\), \\(|R(z)|\leq 1\\). At \\(\Delta t\geq\tau\_{\rm slow}\\), all active transverse modes satisfy

<script type="math/tex; mode=display">
|z|\geq\frac{\Delta t}{2}\min_i r_i\geq\frac12.
</script>

Parallel drag modes are stable for any timestep. Avoid fixing `T1A2` for resolved, weakly damped gyromotion. It amplifies purely oscillatory modes of angular frequency \\(\omega\\) when \\(0<|\Delta t\_{\mathcal C}\omega|<1/2\\).

Set `dust.girk_scheme` to a scheme name to use that tableau in every cell and substep. `TP25-R` and `Midpoint` are available only as fixed schemes. Scheme selection leaves the [dust CFL condition](#cfl-condition-for-dust) unchanged.

### Gas energy update

For an adiabatic gas, the change in gas total energy density over a source substep is

<script type="math/tex; mode=display">
\begin{aligned}
\Delta E_{\rm g}
={}&-\sum_i \Delta K_{\mathrm{d},i}\\
&-(1-\omega_{\rm drag})
\left(\Delta E_{\rm heat,RK}^{\rm drag}+\Delta E_{\rm res}^{\rm drag}\right)\\
&-(1-\omega_\Omega)\Delta E_{\rm res}^{\Omega}.
\end{aligned}
</script>

Here \\(\Delta K\_{\mathrm{d},i}\\) is the change in kinetic energy density of dust group \\(i\\). The Runge–Kutta (RK) quadrature of the drag heating rate gives \\(\Delta E\_{\rm heat,RK}^{\rm drag}\\). The RK residual is the difference between the discrete loss of gas and dust kinetic energy and this quadrature.

- `dust.omega_drag` weights the drag heating quadrature and the drag-only part of the residual.
- `dust.omega_Omega` weights the remaining residual \\(\Delta E\_{\rm res}^{\Omega}\\), including mixed drag–Lorentz terms.

Both weights default to unity, so the local update conserves gas total energy plus dust kinetic energy. Other weights can change this energy budget. For an isothermal gas, only the gas kinetic energy change enters the total energy update and the auxiliary internal energy stays fixed.

Stage energies use the corresponding stage weights, except at the first stage of `T2A1`. This stage has \\(c\_1=0\\) and retains the entry internal energy and sound speed while using the computed stage momenta.

For an adiabatic gas, Quokka recovers the internal energy density as \\(U\_{\rm g}=E\_{\rm g}-K\_{\rm g}-B^2/2\\), where \\(K\_{\rm g}\\) is the gas kinetic energy density. With `hydro.use_dual_energy = 1`, Quokka applies the hydro reliability criterion at each reconstruction. If \\(E\_{\rm g}>0\\) and \\(U\_{\rm g}\\) is finite with \\(U\_{\rm g}\leq 10^{-3}E\_{\rm g}\\), Quokka uses the stored auxiliary internal energy at entry and

<script type="math/tex; mode=display">
U_{\rm g}^-+\Delta E_{\rm g}-\Delta K_{\rm g}
</script>

at subsequent stages and at the end of the substep, where \\(U\_{\rm g}^-\\) is the internal energy selected at entry. The final selected value becomes the new auxiliary internal energy. With dual energy disabled, Quokka uses the recovered internal energy directly and increments the auxiliary value by \\(\Delta E\_{\rm g}-\Delta K\_{\rm g}\\).

For an adiabatic gas, internal energy must be finite throughout and positive at entry, at the end of the substep and whenever used to recompute coefficients.

The continuous Lorentz force does no dissipative work on the relative motion. A conservative discrete update can still convert unresolved gyromotion into gas heat. Splitting strong external forces from drag can also introduce heating errors even when the terminal drift is accurate.

### Optional coefficient iteration

By default both stages use the coefficients at the start of the source substep. Set `dust.enable_coefficient_iteration = true` for state-dependent drag or charge. Quokka then recomputes the coefficients from each stage's momenta and gas thermal state.

Following Walker & Ni (2011), Quokka uses depth-one Anderson acceleration (AA(1)) to combine information from the current and previous iterations. The iteration uses logarithmic coordinates for positive stopping rates and linear coordinates for signed charge-to-mass ratios.

At iteration \\(k\\), the vector \\(\boldsymbol{x}\_k\\) contains the current coefficients in these coordinates. To evaluate \\(g(\boldsymbol{x}\_k)\\), Quokka solves the GIRK stage equations with the current coefficients, recomputes the physical coefficients from the stage states (subscript \\(\mathrm{eval}\\)), and transforms them back to the same coordinates.

For stage \\(a\\) and nonempty dust group \\(i\\), when the current and recomputed stopping rates are both positive, the coefficient and residual blocks are

<script type="math/tex; mode=display">
\begin{aligned}
(\boldsymbol{x}_k)_{a,i} &=
\begin{pmatrix}
\ln\alpha_{a,i}^{(k)}\\
\xi_{a,i}^{(k)}
\end{pmatrix},
\qquad
[g(\boldsymbol{x}_k)]_{a,i} =
\begin{pmatrix}
\ln\alpha_{a,i,\mathrm{eval}}^{(k)}\\
\xi_{a,i,\mathrm{eval}}^{(k)}
\end{pmatrix},\\
(\boldsymbol{r}_k)_{a,i} &=
\begin{pmatrix}
\ln\alpha_{a,i,\mathrm{eval}}^{(k)}-\ln\alpha_{a,i}^{(k)}\\
\xi_{a,i,\mathrm{eval}}^{(k)}-\xi_{a,i}^{(k)}
\end{pmatrix}.
\end{aligned}
</script>

If both stopping rates are zero, their residual component is zero and no logarithm is evaluated. When the iteration history is valid and \\(\lVert\Delta\boldsymbol{r}\_k\rVert\_2 > 0\\), AA(1) uses a single \\(\beta\_k\\) for both stages and all nonempty dust groups in the cell.

<script type="math/tex; mode=display">
\begin{aligned}
\boldsymbol{r}_k &= g(\boldsymbol{x}_k)-\boldsymbol{x}_k,
\qquad \Delta\boldsymbol{r}_k = \boldsymbol{r}_k-\boldsymbol{r}_{k-1},\\
\beta_k &= \frac{\boldsymbol{r}_k^{\mathrm T}\Delta\boldsymbol{r}_k}
{\lVert\Delta\boldsymbol{r}_k\rVert_2^2},\\
\boldsymbol{x}_{k+1} &= g(\boldsymbol{x}_k)
-\beta_k\left[g(\boldsymbol{x}_k)-g(\boldsymbol{x}_{k-1})\right].
\end{aligned}
</script>

Quokka rejects the entire AA(1) extrapolation if the candidate coefficients at either stage of any nonempty group satisfy

<script type="math/tex; mode=display">
\Delta t_{\mathcal C}\max\!\left(\alpha_{a,i},|\Omega_{\mathrm{L},a,i}|\right)
> \frac{1}{4}M_{\rm fp}^{1/4},
</script>

where \\(M\_{\rm fp}\\) is the largest finite floating-point value. The fourth root accounts for fourth powers of the dimensionless coupling in the stage solve. The factor of four provides a safety margin for the RK coefficients and combined drag and Lorentz terms.

When acceleration is unavailable, Quokka uses the ordinary fixed-point update for both stages and all groups. A switch between zero and positive stopping rates, an invalid extrapolation or a violation of the bound above resets the Anderson history.

Before extrapolation, Quokka checks convergence in physical coordinates for each stage and nonempty group. Omitting the stage, group and iteration indices, the criteria are

<script type="math/tex; mode=display">
\begin{aligned}
|\alpha_{\rm eval}-\alpha| &\leq \epsilon_\alpha \alpha,\\
|\xi_{\rm eval}-\xi| &\leq \epsilon_{\xi,\rm abs}+\epsilon_{\xi,\rm rel}|\xi|.
\end{aligned}
</script>

The [iteration tolerances](parameters.md#dust) are relative for \\(\alpha\\) and both absolute and relative for \\(\xi\\). Quokka aborts on an invalid physical state or coefficient, or if any cell remains unconverged at the iteration limit. Failed cells retain their input state.

To diagnose convergence problems, check the callbacks and try a smaller timestep. For successful updates, `dust.print_iteration_counts = true` reports the mean and maximum iteration counts and the number of cells that converged on the last allowed iteration.

### Grain-size collision integration

With grain-size collisions enabled, two collision half-steps are added to the dust-related operator splitting:

<script type="math/tex; mode=display">
\mathbf{u}^{n+1} = \mathcal{G}_{\Delta t/2}\mathcal{C}_{\Delta t/2}\mathcal{H}_{\Delta t}\mathcal{C}_{\Delta t/2}\mathcal{G}_{\Delta t/2}\mathbf{u}^{n}.
</script>

Here \\(\mathcal{G}\\) updates grain number, dust mass, momentum, and (for a non-isothermal EOS) gas energy due to coagulation and shattering. Drag properties are prepared from the current grain-size distribution before each \\(\mathcal{C}\\) update. The transport operator \\(\mathcal{H}\\) also advects grain number density.

Collisions are integrated locally with subcycling, using SSPRK2 by default or forward Euler.

The collision substep is limited by

<script type="math/tex; mode=display">
h\le C_{\rm safe}\min_{k:L_{M,k}>0}\frac{\rho_k}{L_{M,k}},
</script>

where \\(C_{\rm safe}\\) is the safety factor and \\(L_{M,k}\\) is the gross mass removal rate per unit volume from bin \\(k\\), before adding collision products:

<script type="math/tex; mode=display">
L_{M,k}=\sum_{i\leq j}\mathcal{R}_{ij}
\left(m_i\delta_{ki}+m_j\delta_{kj}\right).
</script>

The collision event rate \\(\mathcal{R}_{ij}\\) is defined under [Collision events and bin updates](#collision-events-and-bin-updates). Invalid trial states are retried with shorter substeps and do not contribute to cumulative budgets.

### User-defined dust stopping time and charge

Specialize the following `DustSources` callbacks as needed. Each takes a `DustCoefficientState const &` and returns one value per dust group. Both default to zero.

- `ComputeReciprocalStoppingTime` returns the finite, nonnegative stopping rate \\(\alpha\_i\\) in inverse code time units.
- `ComputeDustDimensionlessChargeToMassRatio` returns the finite, signed [dimensionless charge-to-mass ratio](#dimensionless-dust-charge-to-mass-ratio) \\(\xi\_i\\). Quokka skips this callback when the magnetic field is zero.

The state contains gas and dust densities, relative speeds, the gas sound speed and, with GSD, effective drag radii and grain material densities. Use `AMREX_GPU_HOST_DEVICE` for both callbacks. Handle empty groups safely even though Quokka ignores their return values. See `src/problems/DustDampedGyromotion` for constant and state-dependent charge examples.

`DustSources::ComputeReciprocalStoppingTimeKwok` returns the inverse of the Kwok (1975) stopping time with an optional supersonic correction. Problem setups that use this helper must provide the dust grain radius \\(a\\) and material density \\(\rho\_{\mathrm{gr}}\\) for each dust group. These values can be read from the optional runtime parameters `dust.grain_radius` and `dust.grain_density` by calling `quokka::dust::readDustGrainParams`. The stopping time of dust \\(t\_{\mathrm{s}}\\) is given by:

<script type="math/tex; mode=display">
t_{\mathrm{s}} = \frac{\sqrt{\pi \gamma}}{2\sqrt{2}} \frac{a \rho_{\mathrm{gr}}}{\rho_{\mathrm{g}} c_{\mathrm{s}}} \times 
\begin{cases}
\left( 1 + \dfrac{9\pi\gamma}{128} \left| \dfrac{\mathbf{v}_{\mathrm{d}} - \mathbf{v}_{\mathrm{g}}}{c_{\mathrm{s}}} \right|^2 \right)^{-1/2}, & \text{if supersonic correction is enabled,} \\[1.5em]
1, & \text{if supersonic correction is disabled.}
\end{cases}
</script>

When \\(\gamma=1\\), this expression reduces exactly to the isothermal \\(t_{\mathrm{s}}\\). An example using this helper can be found in `src/problems/DustDampingIteration`.

With GSD, the Kwok stopping time can be evaluated by replacing \\(a\\) in the formula above with the effective grain radius

<script type="math/tex; mode=display">
a_{\rm drag,i}=\frac{M_{3,i}}{M_{2,i}},\qquad M_{q,i}=\int_{a_i}^{a_{i+1}} a^q f_i(a)\,da.
</script>

To use spectrum-averaged Kwok drag, call `DustSources::ComputeReciprocalStoppingTimeKwokGsd` in the problem-specific stopping-time callback. GSD does not change the chosen stopping-time law automatically.

## CFL Condition for Dust

For the dust-gas coupled system with \\(N\\) dust species, the CFL condition depends on whether MHD is enabled. Without MHD, we use

<script type="math/tex; mode=display">
\Delta t_{\mathrm{CFL}} = C_{\mathrm{CFL}} \cdot \min_{\mathrm{cells}} \left( \frac{\Delta x_{\min}}{\max\left( |\mathbf{v}_{\mathrm{g}}| + c_{\mathrm{s}}, \max_{n=1}^{N} \left[|\mathbf{v}_{\mathrm{d},n}| + c_{\mathrm{s}}\right] \right)} \right).
</script>

When MHD is enabled, the sound speed is replaced by the maximum fast-magnetosonic speed over the coordinate directions, \\(c_{\mathrm{f,max}}\\):

<script type="math/tex; mode=display">
\Delta t_{\mathrm{CFL}} = C_{\mathrm{CFL}} \cdot \min_{\mathrm{cells}} \left( \frac{\Delta x_{\min}}{\max\left( |\mathbf{v}_{\mathrm{g}}| + c_{\mathrm{f,max}}, \max_{n=1}^{N} \left[|\mathbf{v}_{\mathrm{d},n}| + c_{\mathrm{f,max}}\right] \right)} \right).
</script>

## Grain-size evolution

### Grain-size representation

Each material has a fixed grain-radius grid and solid density \\(\rho\_{\rm gr}\\). Bin \\(i\\) stores grain number density \\(N\_i\\), mass density \\(\rho\_i\\), and momentum density \\(\mathbf{p}\_i=\rho\_i\mathbf{u}\_i\\), with an independent bulk velocity \\(\mathbf{u}\_i\\).

In the absence of grain-size collisions, the grain number density obeys

<script type="math/tex; mode=display">
\frac{\partial N_i}{\partial t}+\nabla\cdot(N_i\mathbf u_i)=0.
</script>

The grain-size distribution within a bin is generally represented by a power law:

<script type="math/tex; mode=display">
f_i(a)=C_i a^{-\beta_i},\qquad a_i\leq a<a_{i+1},\qquad
m(a)=A a^3,\qquad A=\frac{4\pi}{3}\rho_{\rm gr}.
</script>

The normalization and slope are determined by the two stored moments:

<script type="math/tex; mode=display">
I_q(\beta_i)=\int_{a_i}^{a_{i+1}}a^{q-\beta_i}\,da,
\qquad N_i=C_i I_0(\beta_i),\qquad \rho_i=A C_i I_3(\beta_i),
</script>

Following the power-law approach of [Sumpter & Van Loo (2020)](https://arxiv.org/abs/2003.10792), Quokka solves \\(\rho\_i/N\_i=A I\_3(\beta\_i)/I\_0(\beta\_i)\\) for \\(\beta\_i\\) using a bounded scalar solve, then sets \\(C\_i=N\_i/I\_0(\beta\_i)\\). Empty bins are allowed. A single-radius spectrum is used when the mean grain mass reaches or approaches either bin mass bound:

<script type="math/tex; mode=display">
f_i(a)=N_i\delta(a-a_{\rm eff,i}),\qquad
a_{\rm eff,i}=\left(\frac{\rho_i}{A N_i}\right)^{1/3}.
</script>

Here \\(\delta\\) is the Dirac delta, with endpoint spectra assigned to their original bins. Roundoff-level excursions outside the mass bounds are clamped to the boundary.

### Coagulation and shattering

Collisions are evaluated between occupied bins of the same material, using representative grain masses \\(m\_i=\rho\_i/N\_i\\) and bulk velocities \\(\mathbf{u}\_i=\mathbf{p}\_i/\rho\_i\\).

#### Relative collision speeds

The collision speed is

<script type="math/tex; mode=display">
v_{ij}^2=|\mathbf{u}_i-\mathbf{u}_j|^2+v_{\rm unresolved}^2.
</script>

Here `unresolved_speed` specifies a non-negative, constant unresolved relative RMS speed for each material (zero by default). Same-bin collisions require a nonzero unresolved speed.

An environment-dependent unresolved velocity model and Brownian motion are planned:

<script type="math/tex; mode=display">
v_{ij}^2=v_{{\rm resolved},ij}^2+v_{{\rm unresolved},ij}^2+v_{{\rm Brownian},ij}^2.
</script>

This quadrature form is motivated by [Bate, Hutchison & Elsender (2026), Eq. (50)](https://arxiv.org/html/2512.06409v1#S2.SS5).

Each material specifies constant thresholds `v_coag` and `v_shat`:

- \\(v\_{ij}<\min(v\_{\rm coag},v\_{\rm shat})\\): coagulation.
- \\(v\_{ij}>v\_{\rm shat}\\): shattering.
- Otherwise: no size-changing collision.

#### Collision events and bin updates

The number-weighted geometric cross section and event rate are

<script type="math/tex; mode=display">
\begin{aligned}
\langle\sigma_{ij}\rangle
 &=\pi\left(\langle a^2\rangle_i+2\langle a\rangle_i\langle a\rangle_j+\langle a^2\rangle_j\right),
 &\langle a^q\rangle_i&=\frac{1}{N_i}\int_{a_i}^{a_{i+1}}a^q f_i(a)\,da,\\
\mathcal{R}_{ij}&=\frac{N_iN_j}{1+\delta_{ij}}\langle\sigma_{ij}\rangle v_{ij},
 &i&\leq j.
\end{aligned}
</script>

Here \\(\mathcal{R}\_{ij}\\) is the collision event rate per unit volume per unit time and \\(\delta\_{ij}\\) is the Kronecker delta. The factor of \\(1/2\\) avoids double counting grain pairs in same-bin collisions, with two parent grains consumed per event. The rate is zero if neither collision threshold is satisfied.

Let \\(B^N\_{k,ij}\\), \\(B^M\_{k,ij}\\), and \\(\mathbf{B}^P\_{k,ij}\\) denote the number, mass, and momentum deposited in bin \\(k\\) per collision event. The collision source terms are

<script type="math/tex; mode=display">
\begin{aligned}
\dot N_k &= \sum_{i\leq j}\mathcal R_{ij}
 \left(B^N_{k,ij}-\delta_{ki}-\delta_{kj}\right),\\
\dot\rho_k &= \sum_{i\leq j}\mathcal R_{ij}
 \left(B^M_{k,ij}-m_i\delta_{ki}-m_j\delta_{kj}\right),\\
\dot{\mathbf p}_k &= \sum_{i\leq j}\mathcal R_{ij}
 \left(\mathbf B^P_{k,ij}-m_i\mathbf u_i\delta_{ki}-m_j\mathbf u_j\delta_{kj}\right).
\end{aligned}
</script>

#### Coagulation products

Two grains merge into a single grain with mass, velocity, and radius

<script type="math/tex; mode=display">
m_c=m_i+m_j,\qquad
\mathbf u_c=\frac{m_i\mathbf u_i+m_j\mathbf u_j}{m_c},\qquad
a_c=(m_c/A)^{1/3}.
</script>

If \\(\chi\_k(a)\\) is one when radius \\(a\\) belongs to bin \\(k\\), and zero otherwise, the product contributions are

<script type="math/tex; mode=display">
B^N_{k,ij}=\chi_k(a_c),\qquad
B^M_{k,ij}=m_c\chi_k(a_c),\qquad
\mathbf B^P_{k,ij}=m_c\mathbf u_c\chi_k(a_c).
</script>

Internal radius edges belong to the bin on the right; the final upper edge belongs to the last bin.

#### Shattering products

Each of the two parents contributes fragments and a surviving remnant. For parent \\(p\\), the ejected mass is determined by

<script type="math/tex; mode=display">
E_{\rm imp}=\frac12\frac{m_i m_j}{m_i+m_j}v_{ij}^2,\qquad
\phi_p=\frac{E_{\rm imp}}{m_p Q_D^*},\qquad
m_{{\rm ej},p}=\frac{\phi_p}{1+\phi_p}m_p,\qquad
m_{{\rm rem},p}=m_p-m_{{\rm ej},p}.
</script>

Here \\(Q\_D^*\\) is the specific disruption energy. Following [Choban et al. (2026), §3.6.1](https://arxiv.org/html/2603.08504v1#S3.SS6.SSS1), the fragment number spectrum per parent per event is \\(F\_p(a)=C\_p a^{-3.3}\\), normalized by \\(\int m(a)F\_p(a)\,da=m\_{{\rm ej},p}\\). The maximum fragment mass is \\(0.02m\_{{\rm ej},p}\\), and the minimum fragment radius is 0.01 times the maximum radius.

For each parent, fragments and the remnant inherit \\(\mathbf u\_p\\). With \\(a\_{{\rm rem},p}=(m\_{{\rm rem},p}/A)^{1/3}\\), their contributions are

<script type="math/tex; mode=display">
\begin{aligned}
b^N_{k,p}&=\int_{\text{bin }k}F_p(a)\,da+\chi_k(a_{{\rm rem},p}),\\
b^M_{k,p}&=\int_{\text{bin }k}m(a)F_p(a)\,da+m_{{\rm rem},p}\chi_k(a_{{\rm rem},p}),\\
B^N_{k,ij}&=b^N_{k,i}+b^N_{k,j},\qquad
B^M_{k,ij}=b^M_{k,i}+b^M_{k,j},\\
\mathbf B^P_{k,ij}&=\mathbf u_i b^M_{k,i}+\mathbf u_j b^M_{k,j}.
\end{aligned}
</script>

The integrals are restricted to the overlap of bin \\(k\\) with the fragment spectrum; zero-mass remnants are omitted.

#### Conservation and energy treatment

Coagulation and shattering conserve dust mass and momentum when out-of-range products are included. Resolved dust kinetic energy dissipated by collisions is deposited as gas heat for a non-isothermal EOS and removed for an isothermal EOS. The unresolved collision speed is not associated with an evolved kinetic-energy reservoir.

### Current limitations

- **Dust evolution processes:** accretion, sputtering, supernova dust destruction, stellar dust production, and astration are not yet implemented in GSD.
- **Open size boundaries:** products outside the radius grid are removed from the active dust population. Their number, mass, momentum, and kinetic energy are recorded in cumulative budgets; they are neither transported further nor returned to the gas.
- **Collision physics:** thresholds are constant for each material; the fragment prescription is fixed. Cross-material collisions and Coulomb corrections are not included.
- **Collision timesteps:** the per-bin removal limit can be restrictive. A cell-wide mass-transfer timescale ([Choban et al. (2026), Appendix D](https://arxiv.org/html/2603.08504v1#A4)) is a possible alternative.
- **Collision cost:** for \\(N\\) bins per material, there are \\(O(N^2)\\) parent pairs; shattering can scale as \\(O(N^3)\\) because fragments from each pair may populate all bins. Grouping contributions to fully covered bins is a possible optimization.
- **AMR and dust floors:** GSD currently requires `amr.max_level = 0` and `dust.density_floor = 0`.

### Enabling GSD and examples

To enable GSD, set `is_dust_enabled` and `is_dust_gsd_enabled` in `Physics_Traits`, set `nDustGroups` to the total number of bins, and specialize `DustGsdTraits` with `nMaterials` and `binsPerMaterial`.

Enable collisions with `dust.gsd.collisions_enabled = true` and specify the material properties in `dust.gsd.material0`, `dust.gsd.material1`, etc. See [Runtime parameters](parameters.md#gsd-numerical-controls) for the available controls, defaults, and units.

Checkpoints store the GSD state, material configuration, and cumulative budgets. Restart requires compatible state layouts, grain-size grids, and material densities; changes to material labels or collision parameters trigger warnings.

Example problems:

- **DustGsdUnit:** independent moment integrals, collision conservation, and constant-kernel coagulation time convergence.
- **DustGsdAdvection:** spatial transport, empty bins, and PLM convergence against an analytic translated profile.
- **DustGsdEvolution:** two-material collision evolution, drag coupling, conservation budgets, and checkpoint continuation.

See `src/problems/` and `inputs/DustGsd*.toml`. The collision parameters are chosen for numerical tests, not calibrated material models.

## Runtime Controls

The following input parameters tune the dust module and are documented in more detail in [Runtime parameters](parameters.md):

- `dust.girk_scheme` – selects the GIRK tableau automatically or fixes it for all source updates.
- `dust.enable_coefficient_iteration` – enables iteration for state-dependent stopping rates and charges.
- `dust.coefficient_iteration_alpha_rtol` – relative convergence tolerance for the reciprocal stopping time.
- `dust.coefficient_iteration_charge_atol` – absolute convergence tolerance for the dimensionless charge-to-mass ratio.
- `dust.coefficient_iteration_charge_rtol` – relative convergence tolerance for the dimensionless charge-to-mass ratio.
- `dust.coefficient_iteration_limit` – maximum number of iterations per cell per source half-step.
- `dust.omega_drag` – weights RK drag heating and the drag-only energy residual.
- `dust.omega_Omega` – weights the remaining energy residual, including drag–Lorentz cross terms.
- `dust.print_iteration_counts` – prints dust source iteration statistics.
- `dust.density_floor` - the minimum dust density value allowed in the simulation.
- `dust.grain_radius` - optional dust grain radius values for problem setups that use the Kwok stopping-time helper.
- `dust.grain_density` - optional dust grain material density values for problem setups that use the Kwok stopping-time helper.

GSD controls (see also the full [numerical](parameters.md#gsd-numerical-controls) and [material](parameters.md#gsd-material-parameters) parameter tables):

- `dust.gsd.collisions_enabled` – enables coagulation and shattering.
- `dust.gsd.reconstruction_order` – selects donor-cell (`1`) or PLM (`2`) spatial reconstruction for GSD.
- `dust.gsd.integrator` – selects the local collision integrator, `ssprk2` or `euler`.
- `dust.gsd.safety_factor` – limits the fraction of parent-bin mass removed in a collision substep.
- `dust.gsd.max_step` – sets an upper limit on the collision substep duration.
- `dust.gsd.max_substeps` – limits accepted substeps in a local collision update.
- `dust.gsd.max_retries` – limits retries of a collision substep.
- `dust.gsd.print_counters` – prints collision substep and retry counts.
- `dust.gsd.material{s}.label` – sets the material's display label.
- `dust.gsd.material{s}.bin_edges` – specifies the material's grain-radius bin edges.
- `dust.gsd.material{s}.rho_gr` – specifies the solid grain material density.
- `dust.gsd.material{s}.v_coag` – sets the constant coagulation speed threshold, capped at `v_shat`.
- `dust.gsd.material{s}.v_shat` – sets the constant shattering speed threshold.
- `dust.gsd.material{s}.specific_disruption_energy` – sets the energy per mass controlling fragment ejection.
- `dust.gsd.material{s}.unresolved_speed` – sets the unresolved relative RMS collision speed.

Replace `{s}` with the zero-based material index, for example `dust.gsd.material0.bin_edges`.
