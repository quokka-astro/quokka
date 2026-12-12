<!-- The sections on molecules (5, 6.6, 6.7), the CMB floor (6.10) and ThermophotochemistryISMDustyHandwritten describe PR #2502, which is merged into PR #2460 before review. -->

# ISM cooling and heating

This page describes the cooling and heating model of the hydrogen photochemistry network `thermophotochemistry_ism_handwritten`. It is built for simulations of galaxies and of star-forming clouds with one ionizing (LyC) radiation band and a parser-defined FUV field \\(G\_0\\). It covers gas from the CMB temperature to \\(10^9\\) K and densities up to \\(n\_{\rm H}=10^5\ \mathrm{cm}^{-3}\\): hot supernova-heated gas, H II regions, the warm and cold neutral medium, and H\\(\_2\\)- and CO-dominated gas.

The model follows RIGEL [@Deng2024] and the photochemistry and cooling model of TIGRESS-NCR, J.-G. Kim et al. (2023, ApJS 264, 10) [@Kim2023] ("NCR" below; not the TIGRESS-NCR I simulation paper), with rate fits from [@Gong2017], [@Wolfire2003] and [@Weingartner2001]. The C\\(^+\\), O I, CO and H\\(\_2\\) rates are ported from M. Gong's Athena++ chemistry code (`src/chemistry/utils/thermo.cpp`, BSD-3).

All rates are volumetric, in \\(\mathrm{erg}\ \mathrm{cm}^{-3}\ \mathrm{s}^{-1}\\); cooling \\(\Lambda\\) and heating \\(\Gamma\\) are both positive numbers. Number densities always come from the species, \\(n\_{\rm H}=n\_{\rm H^0}+n\_{\rm H^+}\\), never from \\(\rho/m\_{\rm H}\\). \\(Z'=Z/Z\_\odot\\) is the metallicity, uniform in a run.

## 1. Using the module

A problem selects the network through its microphysics traits:

```cpp
template <> struct Microphysics_Traits<MyProblem> : DefaultMicrophysicsTraits {
	using Network = quokka::networks::ThermophotochemistryISMHandwritten;
	static constexpr bool photochemistry = true;
};
```

| Network | Radiation groups | Use |
|---|---|---|
| `ThermophotochemistryISMHandwritten` | 1 LyC band | galaxy simulations; dust absorbs LyC photons and the energy is lost |
| `ThermophotochemistryISMHandwrittenNoFlux` | 1 LyC band | as above, without the flux attenuation factor |
| `ThermophotochemistryISMDustyHandwritten` | 1 LyC band + 1 thermal (IR) group | star formation in clouds; dust-absorbed LyC energy heats the dust, with `ISM_Traits::enable_dust_gas_thermal_coupling_model = true` |

Two inputs are required, and the code aborts at startup, naming the parameter, if either is missing: `G0_external` (the FUV field) and `ism_cooling.grackle_nT_table` (the hot-gas table). All parameters are listed in Sect. 9.

## 2. Two regimes

At the start of every hydro step, on each level, every cell with \\(\rho\ge\\) `photochemistry.min_density_allowed` is labelled **hot** if its temperature is at least \\(T\_{\rm th}=2\times10^4\\) K, and **cold** otherwise. The label is fixed for the whole hydro step.

- **Cold cells** run the photochemistry burn in every radiation substep: hydrogen ionization and recombination, the LyC photons, and the cooling and heating terms of Sects. 3–6, integrated implicitly with the Rosenbrock integrator.
- **Hot cells** are made fully ionized and cooled once per hydro step with a tabulated rate (Sect. 7). They skip the burn in every substep.

## 3. Species, equation of state and the LyC band

The network has three species, H, H\\(^+\\) and e\\(^-\\), each an ideal gas with \\(\gamma=5/3\\). The equation of state (`EOSMultigamma`) is

<script type="math/tex; mode=display">
e = \frac{k_B T}{\rho_{\rm sp}}\sum_i \frac{n_i}{\gamma_i-1}, \qquad \rho_{\rm sp}=\sum_i n_i m_i .
</script>

Helium is not in the network or the equation of state, and every rate uses \\(y\_{\rm He}=n\_{\rm He}/n\_{\rm H}=0\\). H\\(\_2\\) and CO are not species either: their abundances are local equilibrium estimates (Sect. 5), and the equation of state stays atomic.

The LyC band covers 13.6–26 eV with a flat photon-number spectrum, so the mean photon energy is

<script type="math/tex; mode=display">
\langle h\nu\rangle = \frac{E_{\rm lo}E_{\rm hi}\ln(E_{\rm hi}/E_{\rm lo})}{E_{\rm hi}-E_{\rm lo}} = 18.48\ {\rm eV},
</script>

and the photoionization cross-section is \\(\sigma\_\gamma=3.24\times10^{-18}\ \mathrm{cm}^2\\).

## 4. Chemistry and photons in cold cells

<script type="math/tex; mode=display">
\frac{dn_{\rm H^+}}{dt}=\frac{dn_e}{dt}=-\frac{dn_{\rm H^0}}{dt}=\hat c\,\sigma_\gamma n_{\rm H^0}N_\gamma + k_{\rm ci}\,n_e n_{\rm H^0}-\alpha_B\, n_e n_{\rm H^+},
</script>

<script type="math/tex; mode=display">
\frac{dN_\gamma}{dt}=-\hat c\left(\sigma_\gamma n_{\rm H^0}+\kappa_d\rho\right)N_\gamma ,
</script>

with the reduced speed of light \\(\hat c\\), the LyC photon number density \\(N\_\gamma\\), the case-B recombination coefficient \\(\alpha\_B=2.63\times10^{-13}(T/10^4\ \mathrm{K})^{-0.7}\ \mathrm{cm}^3\ \mathrm{s}^{-1}\\), the collisional ionization rate \\(k\_{\rm ci}=5.84\times10^{-11}\sqrt{T}\exp(-13.6\ \mathrm{eV}/k\_BT)\ \mathrm{cm}^3\ \mathrm{s}^{-1}\\) [@Krumholz2007], and the dust opacity \\(\kappa\_d\\) = `network.dust_kappa`. The flux is attenuated by the same factor as \\(N\_\gamma\\), and the gas receives the momentum of the absorbed photons. Cosmic rays do not ionize hydrogen in the network; they enter only the heating and the electron density for the rates.

The specific internal energy changes by

<script type="math/tex; mode=display">
\rho\frac{de}{dt} = \Gamma_{\rm ph} - \Lambda_{\rm rec} - \Lambda_{\rm ff} - \Lambda_{\rm ci} + \Gamma_{\rm PE} + \Gamma_{\rm CR} - \sum_k\left[\Lambda_k(T)-\Lambda_k(T_{\rm CMB})\right],
</script>

where the sum runs over the ISM cooling terms of Sect. 6, and:

| Term | Rate | Source |
|---|---|---|
| Photoheating \\(\Gamma\_{\rm ph}\\) | \\((\langle h\nu\rangle-13.6\ \mathrm{eV})\\,\hat c\sigma\_\gamma n\_{\rm H^0}N\_\gamma\\), 4.88 eV per ionization | |
| Recombination cooling \\(\Lambda\_{\rm rec}\\) | \\(6.1\times10^{-10}\\,k\_BT\\,T^{-0.89}\\,n\_en\_{\rm H^+}\\) for \\(T\ge100\\) K | [@Krumholz2007] |
| Free–free \\(\Lambda\_{\rm ff}\\) | \\(1.86\times10^{-27}\sqrt{T}\\,n\_en\_{\rm H^+}\\) | Frazer & Heitsch (2019), without their metal term |
| Collisional ionization \\(\Lambda\_{\rm ci}\\) | \\(13.6\ \mathrm{eV}\times k\_{\rm ci}\\,n\_en\_{\rm H^0}\\) | |

These four terms use the network electrons \\(n\_e\\); the ISM terms use the electron density \\(n\_e^{\max}\\) of Sect. 6.9.

## 5. Molecular hydrogen and CO

H\\(\_2\\) and CO are estimated from the local density, temperature and FUV field, as if in equilibrium.

**Shielding column.** \\(N\_{\rm H}=n\_{\rm H}L\\) with

<script type="math/tex; mode=display">
L=\min(L_J, L_{\max}),\qquad L_J=\sqrt{\frac{\pi c_s^2}{G\rho}},\qquad c_s^2=\frac{k_BT_J\,(n_{\rm H^0}+2n_{\rm H^+})}{\rho},\qquad T_J=\min(T, 40\ {\rm K}).
</script>

Capping the temperature at 40 K [@SafranekShrader2017] keeps warm gas from getting a larger column than cold gas at the same density.

**H\\(\_2\\) fraction.** The fraction of neutral hydrogen in H\\(\_2\\), \\(f\_{\rm H\_2}=2n\_{\rm H\_2}/n\_{\rm H^0}\\), follows the analytic model of [@Krumholz2009; @McKee2010], applied with the local column as in [@Hopkins2018]:

<script type="math/tex; mode=display">
f_{\rm H_2}=w(T)\times\begin{cases}1-\dfrac{3}{4}\dfrac{s}{1+0.25s}, & s<2\\[4pt] 0, & s\ge2\end{cases},\qquad s=\frac{\ln(1+0.6\chi+0.01\chi^2)}{0.6\,\tau_c},\qquad \chi=71\,\frac{G_0'}{n_{\rm H}},\qquad \tau_c=\sigma_d N_{\rm H},
</script>

with \\(\sigma\_d=10^{-21}Z'\ \mathrm{cm}^2\\), \\(G\_0'\\) the FUV field in the units of [@McKee2010], and the warm-gas taper \\(w(T)=1/[1+(T/T\_{\rm mol})^8]\\), \\(T\_{\rm mol}\\) = `network.molecular_temperature`. Then \\(n\_{\rm HI}=(1-f\_{\rm H\_2})n\_{\rm H^0}\\) and \\(n\_{\rm H\_2}=f\_{\rm H\_2}n\_{\rm H^0}/2\\). Hot cells have no H\\(\_2\\).

**CO fraction** (NCR Eqs. 25–26):

<script type="math/tex; mode=display">
x_{\rm CO}=\frac{n_{\rm CO}}{n_{\rm H}}=x_{\rm C,tot}Z'\,\frac{f_{\rm H_2}\,n_{\rm H^0}/n_{\rm H}}{1+(n_{\rm CO,crit}/n_{\rm H})^2},\qquad n_{\rm CO,crit}=\left(4\times10^3Z'\xi_{\rm cr,16}^{-2}\right)^{\chi_{\rm CO}^{1/3}}\left(\frac{50\,\xi_{\rm cr,16}}{Z'^{1.4}}\right)\ {\rm cm^{-3}},
</script>

with \\(\chi\_{\rm CO}=G\_0'e^{-\tau\_c}\\) and \\(\xi\_{\rm cr,16}=\zeta\_{\rm HI}/10^{-16}\ \mathrm{s}^{-1}\\), limited to NCR's fit range \\([0.1, 10]\\) in this formula only.

**Carbon and oxygen.** Carbon is either C\\(^+\\) or CO: \\(n\_{\rm C^+}=x\_{\rm C,tot}Z'n\_{\rm H}-n\_{\rm CO}\\), with \\(x\_{\rm C,tot}=1.6\times10^{-4}\\). Neutral oxygen follows neutral hydrogen: \\(n\_{\rm O}=\max(x\_{\rm O,tot}Z'n\_{\rm H^0}-n\_{\rm CO}, 0)\\), with \\(x\_{\rm O,tot}=3.2\times10^{-4}\\). There is no neutral carbon (C I).

`network.molecular_cooling_switch = 0` turns Sect. 5 off: then \\(f\_{\rm H\_2}=x\_{\rm CO}=0\\), all carbon is C\\(^+\\), and the CO and H\\(\_2\\) cooling of Sects. 6.6–6.7 are zero.

## 6. Cooling and heating terms in cold cells

Every rate below is a function of \\((T, n\_e^{\max}, n\_{\rm H^0}, n\_{\rm H^+})\\) with analytic derivatives, which the implicit integrator uses.

### 6.1 Ly\\(\alpha\\) (NCR Eq. 42)

<script type="math/tex; mode=display">
\Lambda_{\rm Ly\alpha}=10.2\ {\rm eV}\;n_{\rm HI}n_e\,k_{12},\qquad k_{12}=5.31\times10^{-8}\,\frac{T_4^{0.15}}{1+(T_4/5)^{0.65}}\,e^{-11.84/T_4}\ {\rm cm^3\,s^{-1}},\qquad T_4=T/10^4\ {\rm K}.
</script>

### 6.2 Nebular metal lines (NCR Eq. 47)

<script type="math/tex; mode=display">
\Lambda_{\rm neb}=3.68\times10^{-23}\,Z'\,n_en_{\rm H^+}\,\frac{e^{-3.86/T_4}f_{\rm neb}(T)}{T_4^{1/2}\left(1+0.12\,n_{e,2}^{\,0.38-0.12\ln T_4}\right)},\qquad \log_{10}f_{\rm neb}=\sum_{i=0}^{6}a_i(\ln T_4)^i,
</script>

with \\(n\_{e,2}=n\_e/10^2\ \mathrm{cm}^{-3}\\) and \\(a\_i=\\{0.692, -0.586, 0.816, -0.505, 0.118, 7.66\times10^{-3}, -5.08\times10^{-3}\\}\\).

### 6.3 C\\(^+\\) 158 µm

A two-level atom:

<script type="math/tex; mode=display">
\Lambda_{\rm C^+}=n_{\rm C^+}A_{10}E_{10}\,\frac{q_{01}}{q_{01}+q_{10}+A_{10}},\qquad q_{10}=k_{10}^en_e+k_{10}^{\rm HI}n_{\rm HI}+k_{10}^{\rm H_2}n_{\rm H_2},\qquad q_{01}=2\,q_{10}\,e^{-E_{10}/k_BT},
</script>

with \\(A\_{10}=2.3\times10^{-6}\ \mathrm{s}^{-1}\\), \\(E\_{10}=1.26\times10^{-14}\\) erg, and (in \\(\mathrm{cm}^3\ \mathrm{s}^{-1}\\), \\(T\_2=T/100\\) K)

| Partner | Rate coefficient | Source |
|---|---|---|
| e\\(^-\\) | \\(4.53\times10^{-8}\sqrt{10^4/T}\\) | [@Draine2011] Eq. 17.16 |
| H I | \\(7.58\times10^{-10}\\,T\_2^{\\,0.1281+0.0087\ln T\_2}\\) | [@Draine2011] Eq. 17.17 |
| H\\(\_2\\), \\(T<500\\) K | \\(\big[0.75(5.33+0.11T\_2)+0.25(4.43+0.33T\_2)\big]\times10^{-10}\\) | [@WiesenfeldGoldsmith2014] |
| H\\(\_2\\), \\(T\ge500\\) K | \\(\big[0.75\times3.748+0.25\times3.890\big]\times10^{-10}\\,T^{0.07}\\) | [@GloverJappsen2007] |

(ortho:para H\\(\_2\\) = 3:1).

### 6.4 O I 63 and 146 µm

A three-level atom with statistical weights 5, 3, 1:

<script type="math/tex; mode=display">
\Lambda_{\rm O}=n_{\rm O}\,\frac{a_1A_{10}E_{10}+a_2(A_{20}E_{20}+A_{21}E_{21})}{a_0+a_1+a_2},
</script>

<script type="math/tex; mode=display">
a_0=R_{10}R_{20}+R_{10}R_{21}+q_{12}R_{20},\quad a_1=q_{01}R_{20}+q_{01}R_{21}+R_{21}q_{02},\quad a_2=q_{02}R_{10}+q_{02}q_{12}+q_{12}q_{01},\quad R_{ij}=q_{ij}+A_{ij},
</script>

with \\(A\_{10}=8.910\times10^{-5}\\), \\(A\_{20}=1.340\times10^{-10}\\), \\(A\_{21}=1.750\times10^{-5}\ \mathrm{s}^{-1}\\), \\(E\_{10}=3.144\times10^{-14}\\), \\(E\_{20}=4.509\times10^{-14}\\), \\(E\_{21}=1.365\times10^{-14}\\) erg, upward rates \\(q\_{01}=\tfrac35q\_{10}e^{-E\_{10}/k\_BT}\\), \\(q\_{02}=\tfrac15q\_{20}e^{-E\_{20}/k\_BT}\\), \\(q\_{12}=\tfrac13q\_{21}e^{-E\_{21}/k\_BT}\\), and downward rates \\(q\_{ij}=k\_{ij}^{\rm HI}n\_{\rm HI}+k\_{ij}^{\rm H\_2}n\_{\rm H\_2}+k\_{ij}^en\_e\\):

| | H I [@Draine2011] | e\\(^-\\) [@Bell1998] | H\\(\_2\\), para | H\\(\_2\\), ortho |
|---|---|---|---|---|
| \\(k\_{10}\\) | \\(3.57\times10^{-10}T\_2^{\\,0.419-0.003\ln T\_2}\\) | \\(5.12\times10^{-10}T^{-0.075}\\) | \\(1.49\times10^{-10}T\_2^{\\,0.369-0.026\ln T\_2}\\) | \\(1.37\times10^{-10}T\_2^{\\,0.395-0.005\ln T\_2}\\) |
| \\(k\_{20}\\) | \\(3.19\times10^{-10}T\_2^{\\,0.369-0.006\ln T\_2}\\) | \\(4.86\times10^{-10}T^{-0.026}\\) | \\(2.37\times10^{-10}T\_2^{\\,0.255+0.016\ln T\_2}\\) | \\(2.23\times10^{-10}T\_2^{\\,0.284+0.035\ln T\_2}\\) |
| \\(k\_{21}\\) | \\(4.34\times10^{-10}T\_2^{\\,0.755-0.160\ln T\_2}\\) | \\(1.08\times10^{-14}T^{0.926}\\) | \\(2.10\times10^{-12}T\_2^{\\,1.117+0.070\ln T\_2}\\) | \\(3.00\times10^{-12}T\_2^{\\,0.792+0.188\ln T\_2}\\) |

The H\\(\_2\\) rate is \\(0.25k^p+0.75k^o\\). The H\\(\_2\\) coefficients include the errata to [@Draine2011] and the level order \\({}^3P\_2, {}^3P\_1, {}^3P\_0\\) of increasing energy, as corrected in the TIGRESS-NCR cooling code (2025).

### 6.5 Grain-recombination cooling (NCR Sect. 4.6.3; [@Weingartner2001] Eq. 45)

<script type="math/tex; mode=display">
\Lambda_{\rm gr}=10^{-28}Z'\,n_en_{\rm H}\,T^{\,D_0+D_1/\ln x}\exp\left[D_2+(D_3-D_4\ln x)\ln x\right],\qquad x=\frac{G_0\sqrt{T}}{n_e}+50,
</script>

with \\(D\_0=0.4535\\), \\(D\_1=2.234\\), \\(D\_2=-6.266\\), \\(D\_3=1.442\\), \\(D\_4=0.05089\\) and \\(G\_0\\) in Habing units.

### 6.6 CO rotational lines [@Omukai2010]

<script type="math/tex; mode=display">
\Lambda_{\rm CO}=n_{\rm CO}\,n_{\rm eff}\,f_T\left[\frac{1}{L_0}+\frac{n_{\rm eff}}{L_{\rm LTE}}+\frac{1}{L_0}\left(\frac{n_{\rm eff}}{n_{1/2}}\right)^{\alpha}\left(1-\frac{n_{1/2}L_0}{L_{\rm LTE}}\right)\right]^{-1},
</script>

<script type="math/tex; mode=display">
n_{\rm eff}=n_{\rm H_2}+1.75\,T^{1/4}n_{\rm HI}+680.1\,T^{-1/4}n_e,\qquad f_T=\left(1-e^{-T/{\rm K}}\right)^{1000},
</script>

with \\(T\\) limited to 2000 K. \\(L\_0(T)\\), \\(L\_{\rm LTE}\\), \\(n\_{1/2}\\) and \\(\alpha\\) are interpolated in the tables of [@Omukai2010] (11 temperatures from 10 to 2000 K, 11 columns), as functions of \\(T\\) and of the large-velocity-gradient column \\(\log\_{10}(N\_{\rm CO,eff}/\mathrm{cm^{-2}\\,(km\\,s^{-1})^{-1}})\\), with

<script type="math/tex; mode=display">
N_{\rm CO,eff}=\frac{n_{\rm CO}}{|dv/dr|},\qquad |dv/dr|=c_s/L,
</script>

\\(c\_s\\) and \\(L\\) as in Sect. 5. Outside the tables, values are extrapolated linearly.

### 6.7 H\\(\_2\\) ro-vibrational lines [@GloverAbel2008]

<script type="math/tex; mode=display">
\Lambda_{\rm H_2}=n_{\rm H_2}\,\frac{\Gamma_{\rm LTE}}{1+\Gamma_{\rm LTE}/\Gamma_{n\to0}},\qquad \Gamma_{n\to0}=\sum_{c}\Lambda_c(T)\,n_c,\quad c\in\{{\rm HI},{\rm H_2},{\rm H^+},e\},
</script>

with the low-density rates \\(\Lambda\_c(T)\\) of [@GloverAbel2008] (Table 8, ortho:para = 3:1) and the H\\(\_2\\)–e and H\\(\_2\\)–H\\(^+\\) rates of [@Glover2015]. The LTE limit is that of [@HollenbachMcKee1979], with \\(T\_3=T/10^3\\) K:

<script type="math/tex; mode=display">
\Gamma_{\rm LTE}=\frac{9.5\times10^{-22}T_3^{3.76}}{1+0.12T_3^{2.1}}e^{-(0.13/T_3)^3}+3\times10^{-24}e^{-0.51/T_3}+6.7\times10^{-19}e^{-5.86/T_3}+1.6\times10^{-18}e^{-11.7/T_3}\ \ {\rm erg\,s^{-1}}.
</script>

\\(T\\) is limited to 6000 K. Below 10 K, where the fits end, the rate is the 10 K rate times \\(\exp[-510\ {\rm K}\\,(1/T-1/10\ {\rm K})]\\) (the Boltzmann factor of the lowest rotational line).

### 6.8 Photoelectric and cosmic-ray heating

Photoelectric heating (RIGEL Eqs. A.8–A.9, after [@Wolfire2003]):

<script type="math/tex; mode=display">
\Gamma_{\rm PE}=1.3\times10^{-24}\,(0.68Z')\,G_0\,\epsilon\,n_{\rm H},\qquad \epsilon=\frac{0.0487}{1+0.004\psi^{0.73}}+\frac{0.0365\,(\tilde T/10^4)^{0.7}}{1+2\times10^{-4}\psi},\qquad \psi=\frac{G_0\sqrt{\tilde T}}{0.5\,n_e},
</script>

with \\(\tilde T=\min(T,10^4\ \mathrm{K})\\) and \\(G\_0\\) in Habing units, not attenuated. Cosmic-ray heating (RIGEL Eq. A.10):

<script type="math/tex; mode=display">
\Gamma_{\rm CR}=E_{\rm CR}\,\zeta_{\rm HI}\,n_{\rm H^0},\qquad E_{\rm CR}=10\ {\rm eV}.
</script>

### 6.9 Electron density for the rates

<script type="math/tex; mode=display">
n_e^{\max}=\max\left(n_{\rm H^+},\ x_{e,\rm CIE}(n_{\rm H},T)\,n_{\rm H},\ n_{\rm C^+},\ \sqrt{\zeta_{\rm HI}n_{\rm H}/\alpha_B}\right):
</script>

the network electrons, the collisional-ionization-equilibrium electrons of the hot-gas table (Sect. 7), the electrons from C\\(^+\\), and a cosmic-ray ionization floor.

### 6.10 CMB floor

Every ISM cooling term (Sects. 6.1–6.7) enters as \\(\Lambda\_k(T)-\Lambda\_k(T\_{\rm CMB})\\), evaluated at the same densities, with \\(T\_{\rm CMB}\\) = `network.cmb_temperature` (default 2.725 K, [@Fixsen2009]). The lines are then in balance with the CMB at \\(T=T\_{\rm CMB}\\), and no gas cools below it. `network.cmb_temperature = 0` turns the floor off.

## 7. Hot cells

**The hot-gas table.** `extern/cooling/CloudyData_UVB=HM2012_shielded_nT_Z1.h5` holds, on Grackle's \\((n\_{\rm H}, T)\\) grid [@Smith2017] (Cloudy, with the UV background of [@HaardtMadau2012] and self-shielding),

<script type="math/tex; mode=display">
\Lambda_{\rm net}(n_{\rm H},T)=(\Lambda_{\rm prim}-\Gamma_{\rm prim})+Z'(\Lambda_{\rm metal}-\Gamma_{\rm metal}),\qquad x_{e,\rm CIE}=\frac{1}{X\mu}-(1+y),
</script>

with Grackle's hydrogen mass fraction \\(X=0.716\\), \\(y=(1-X)/(4X)\\) and the tabulated mean molecular weight \\(\mu\\). It covers \\(10^{-10}\le n\_{\rm H}\le10^4\ \mathrm{cm}^{-3}\\) and \\(10\le T\le10^9\\) K; lookups are bilinear in the logarithms and are held at the table edge outside it. The table holds no photoelectric heating. Tables for other metallicities are made with `extern/cooling/make_grackle_nT_table.py`; the code aborts if `network.ism_metallicity` differs from the table's metallicity.

**The hot-cell step.** Once per hydro step, each hot cell is made fully ionized, keeping \\(n\_{\rm H}\\) and \\(E\_{\rm int}\\), and its internal energy is integrated at fixed density:

<script type="math/tex; mode=display">
\frac{dE_{\rm int}}{dt}=-n_{\rm H}^2\Lambda_{\rm net}(n_{\rm H},T)+\Gamma_{\rm PE},
</script>

with \\(T\\) from the equation of state, \\(\Gamma\_{\rm PE}\\) of Sect. 6.8 (cosmic-ray heating is zero without neutral hydrogen), and no net cooling at or below \\(\max(T\_{\rm floor}, T\_{\rm CMB})\\). The internal energy is then kept at or above the value at the temperature floor.

**Radiation in hot cells.** In every substep, hot cells skip the burn; their LyC photons and flux are attenuated by dust only, by \\(e^{-\hat c\kappa\_d\rho\Delta t}\\), and the gas receives the photon momentum.

## 8. Dust

Dust absorbs LyC photons with the opacity \\(\kappa\_d\\) = `network.dust_kappa` (0 turns this off), in cold and in hot cells.

- With `ThermophotochemistryISMHandwritten`, the absorbed energy leaves the simulation. Total energy is not conserved: the dust would re-emit it in the infrared, which is not followed.
- With `ThermophotochemistryISMDustyHandwritten`, the absorbed energy heats the dust, which exchanges energy with the gas and the thermal group through Quokka's dust–gas coupling model; this also provides the gas–grain collisional cooling. In hot cells the absorbed energy is still lost.

Gas–grain cooling is not part of the network: it matters only near \\(n\_{\rm H}\gtrsim10^5Z\_d'^{-1}\ \mathrm{cm}^{-3}\\) (NCR Eq. 45), and the coupling model provides it where it is used.

## 9. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `G0_external` | required | FUV field \\(G\_0\\) in Habing units, an AMReX parser expression of `x`, `y`, `z`, `time` and `dt`, evaluated at the cell centre |
| `ism_cooling.grackle_nT_table` | required | path of the hot-gas table |
| `network.ism_metallicity` | `1.0` | \\(Z'\\); must equal the table's metallicity |
| `network.cr_ionization_rate_HI` | `1.78e-18` | \\(\zeta\_{\rm HI}\\) (\\(\mathrm{s}^{-1}\\)) |
| `network.dust_kappa` | `0.0` | \\(\kappa\_d\\) for LyC photons (\\(\mathrm{cm}^2\ \mathrm{g}^{-1}\\)) |
| `network.cmb_temperature` | `2.725` | \\(T\_{\rm CMB}\\) (K); 0 turns the CMB floor off |
| `network.molecular_cooling_switch` | `1` | H\\(\_2\\) and CO estimate and cooling; 0 gives purely atomic gas with all carbon as C\\(^+\\) |
| `network.shielding_length_max` | `3.086e20` | \\(L\_{\max}\\) (cm), 100 pc |
| `network.molecular_temperature` | `3000` | \\(T\_{\rm mol}\\) of the warm-gas taper (K) |
| `network.lya_cooling_switch`, `nebular_cooling_switch`, `fine_structure_cooling_switch`, `grain_recombination_cooling_switch`, `pe_heating_switch`, `cr_heating_switch` | `1` | turn single ISM terms off |
| `network.energy_switch` | `1` | 0 freezes the internal energy (burn and hot-cell step) |
| `network.recombination_switch`, `recombination_temperature_dependent`, `collisional_ionization_switch`, `photoheating_switch`, `recombination_cooling_switch`, `ion_ff_cooling_switch` | `1` | as in the other photochemistry networks |
| `network.small_x` | `1e-30` | floor of the species and photons after a burn |

The `network.*` parameters are read once per run.

## 10. Verification

The tests are in `src/problems/ISMCoolingRates` (every rate and derivative against the Python reference `extern/cooling/ism_cooling_reference.py`, and the table lookup), `src/problems/ISMCoolingOneZone` (the Jacobian of the network against finite differences, startup checks, the equilibrium temperature against the integrated equations, the hot-cell step, a cell crossing \\(T\_{\rm th}\\), a dense hot cell without heating) and `src/problems/ISMCoolingSlab` (dust attenuation of a photon beam in a cold and a hot slab, and the photon momentum).

At \\(G\_0=1\\) and \\(Z'=1\\), without molecules, the temperature after 1 Gyr falls from 8200 K to 6600 K for \\(n\_{\rm H}\leq0.15\ \mathrm{cm}^{-3}\\), is about 560 K at \\(n\_{\rm H}=0.32\ \mathrm{cm}^{-3}\\), and falls from 72 K to 38 K between \\(n\_{\rm H}=10\\) and \\(100\ \mathrm{cm}^{-3}\\).

<!-- TODO (PR #2502): add the equilibrium curve to n_H = 1e5 with molecules and the CMB floor, and the dusty-network energy test result. -->

## 11. Limitations

- The equation of state is atomic and has no helium. In fully molecular gas it counts twice the real number of particles, so its temperature is half the true one (the pressure is unaffected while \\(\gamma=5/3\\), below about 100 K). The hot-gas table assumes hydrogen and helium.
- \\(G\_0\\) is not attenuated for photoelectric heating and grain recombination. At \\(G\_0=1\\) shielded gas therefore settles near 30–50 K rather than 10–20 K; runs that need cold cores should use a lower or spatially varying \\(G\_0\\).
- H\\(\_2\\) and CO take their equilibrium values at once; there is no formation time.
- With \\(G\_0=0\\), all cold gas is molecular at any density.
- The metallicity is uniform and must equal that of the hot-gas table.
- Hot, fully ionized cells get no cosmic-ray heating.
- With the dust–gas coupling model on, the coupling also acts in hot cells.
- No H\\(\_2\\) chemistry, no LW radiation, no neutral carbon.
