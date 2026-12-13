#!/usr/bin/env python3
"""Reference values of the heating and cooling of the two jaff-generated ISM networks, written independently of their .jfunc files.

Network::heating_cooling_rate of thermophotochemistry_ism (atomic gas) and of thermophotochemistry_ism_molecular (with the local H2 and CO
estimate of docs/markdown/ism_cooling.md Sect. 5) is the net rate [erg cm^-3 s^-1] of all heating and cooling not tied to a reaction:
the ISM terms on n_e^max, with the CMB floor, and recombination and free-free cooling on the network electrons. This file computes it with
numpy from the sources: the atomic rates of ism_cooling_reference.py (sympy), and the molecular ones ported from Athena++ (M. Gong,
src/chemistry/utils/thermo.cpp, BSD-3: CoolingCOR, CoolingH2, q10CII_) and TIGRESS-NCR (coolingOI with H2, get_xe_mol).

    python3 ism_network_reference.py [output_folder]

writes
  - ism_network_rates_reference.csv: heating_cooling_rate of both networks on a grid of states and parameters, with single-term rows
    (switches), for mode "rates" of ISMCoolingOneZone and ISMCoolingOneZoneMolecular;
  - ism_molecular_equilibrium_reference.csv: T(n_H) after 1 Gyr of the molecular network for n_H = 1e-2 ... 1e5 cm^-3, as
    ism_equilibrium_reference.csv for the atomic one (mode "equilibrium");
  - ism_cmb_equilibrium_reference_atomic.csv and ism_cmb_equilibrium_reference_molecular.csv: the same for each network with all heating
    off and T_CMB = 20 K, where the CMB floor sets T.

It also checks that the molecular network equals the atomic one where no molecules form (n_H <= 10 cm^-3 at G0 = 1), and that
ism_equilibrium_reference.csv (the atomic network without the CMB floor) is unchanged.

Requires numpy, scipy, sympy and h5py (e.g. ~/softwares/python-envs/base/bin/python).
"""

import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ism_cooling_reference as ref  # noqa: E402

K_B = ref.K_B
G_NEWTON = 6.67428e-8  # cm^3 g^-1 s^-2, C::Gconst of Quokka
M_H = 1.673773e-24  # g, the mass of the network's H (n_H m_H is the density of the gas)

# ---------------------------------------------------------------- parameters


@dataclass(frozen=True)
class Params:
    """The runtime parameters of the networks (jaffgen.toml defaults) and the cell's G0."""

    G0: float = 1.0
    Zp: float = 1.0
    zeta: float = 1.78e-18
    cmb: float = 2.725
    L_max: float = 3.086e20
    T_mol: float = 3000.0
    lya: float = 1.0
    neb: float = 1.0
    fs: float = 1.0
    grain: float = 1.0
    pe: float = 1.0
    cr: float = 1.0
    rec: float = 1.0
    ff: float = 1.0


SWITCHES = ("lya", "neb", "fs", "grain", "pe", "cr", "rec", "ff")

# ---------------------------------------------------------------- molecular state (ism_cooling.md Sect. 5)


@dataclass(frozen=True)
class Molecules:
    nHa: float  # atomic HI
    nH2: float
    nCO: float
    nCp: float
    nO: float
    F: float  # fraction of the H nuclei in H2
    dvdr: float  # |dv/dr| = c_s / L


def molecules(nH0, nHp, T, rho, p: Params) -> Molecules:
    nH = nH0 + nHp
    cs2 = K_B * min(T, 40.0) * (nH0 + 2.0 * nHp) / rho
    L = min(np.sqrt(np.pi * cs2 / (G_NEWTON * rho)), p.L_max)
    tauc = max(1.0e-21 * p.Zp * nH * L, 1.0e-300)
    # Krumholz, McKee and Tumlinson (2009), McKee and Krumholz (2010); G0 in Draine units = G0 (Habing) / 1.7
    chi = 71.0 * (p.G0 / 1.7) / max(nH, 1.0e-10)
    s = np.log(1.0 + 0.6 * chi + 0.01 * chi * chi) / (0.6 * tauc)
    f_kmt = 1.0 - 0.75 * s / (1.0 + 0.25 * s) if s < 2.0 else 0.0
    f = f_kmt / (1.0 + (T / p.T_mol) ** 8) if nH > 0.0 else 0.0
    # TIGRESS-NCR Eqs. 25-26
    xi = min(max(p.zeta / 1.0e-16, 0.1), 10.0)
    chi_co = (p.G0 / 1.7) * np.exp(-tauc)
    ncrit = (4.0e3 * p.Zp / xi**2) ** (chi_co ** (1.0 / 3.0)) * (50.0 * xi / p.Zp**1.4)
    nCO = ref.X_C_TOT * p.Zp * f * nH0 / (1.0 + (ncrit / max(nH, 1.0e-10)) ** 2)
    return Molecules(
        nHa=(1.0 - f) * nH0,
        nH2=0.5 * f * nH0,
        nCO=nCO,
        nCp=ref.X_C_TOT * p.Zp * nH - nCO,
        nO=max(ref.X_O_TOT * p.Zp * nH0 - nCO, 0.0),
        F=f * nH0 / max(nH, 1.0e-300),
        dvdr=np.sqrt(cs2) / L,
    )


def xe_molecular(nH, nHp, F, T, p: Params):
    """n_H x_e,mol: electrons from CR ionization of H2 (Draine 2011 Eq. 16.25 with the errata; TIGRESS-NCR get_xe_mol), x_e = n_H+ / n_H."""
    k1620 = k1622 = 1.0e-14 * p.Zp
    k1621 = 1.0e-9
    k1619 = 1.0e-7 * (T / 100.0) ** -0.5
    xe = nHp / max(nH, 1.0e-300)
    phi_s = (1.0 - xe / 1.2006) * 0.67 / (1.0 + xe / 0.05)
    x_S = 5.3e-6 * p.Zp
    A = k1619 * (1.0 + k1621 / k1622 * x_S)
    B = k1620 + k1621 * x_S
    return F * (np.sqrt(B * B * nH * nH + 4.0 * A * p.zeta * (1.0 + phi_s) * nH) - B * nH) / (2.0 * k1619)


def ne_max_atomic(tab, nH0, nHp, T, p: Params):
    nH = nH0 + nHp
    ab = ref.alpha_rec(T)[0]
    cands = [nHp, ref.grackle_xe(tab, nH, T) * nH, ref.X_C_TOT * p.Zp * nH, np.sqrt(p.zeta * nH / ab), 1.0e-30]
    return max(cands)


def ne_max_molecular(tab, nH0, nHp, T, m: Molecules, p: Params):
    nH = nH0 + nHp
    ab = ref.alpha_rec(T)[0]
    cr = np.sqrt(p.zeta * max(1.0 - m.F, 0.0) * nH / ab) + xe_molecular(nH, nHp, m.F, T, p)
    return max(nHp, ref.grackle_xe(tab, nH, T) * nH, m.nCp, cr, 1.0e-30)


# ---------------------------------------------------------------- molecular cooling

# CO: Omukai et al. (2010) tables, as Athena++ (L0 above 300 K from DESPOTIC); rows N_CO,eff, columns T
T_CO = np.array([10, 20, 30, 50, 80, 100, 300, 600, 1000, 1500, 2000], dtype=float)
N_CO = np.array([14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0])
L0_CO = np.array([24.77, 24.38, 24.21, 24.03, 23.89, 23.82, 23.34238089, 22.99832519, 22.75384686, 22.56640625, 22.43740866])
LLTE_CO = np.array(
    [
        [21.08, 20.35, 19.94, 19.45, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55],
        [21.09, 20.35, 19.95, 19.45, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55],
        [21.11, 20.37, 19.96, 19.46, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55],
        [21.18, 20.40, 19.98, 19.47, 19.02, 18.81, 17.82, 17.23, 16.87, 16.66, 16.55],
        [21.37, 20.51, 20.05, 19.52, 19.05, 18.83, 17.82, 17.23, 16.87, 16.66, 16.55],
        [21.67, 20.73, 20.23, 19.64, 19.13, 18.90, 17.85, 17.25, 16.88, 16.67, 16.56],
        [22.04, 21.05, 20.52, 19.87, 19.32, 19.06, 17.92, 17.28, 16.90, 16.69, 16.58],
        [22.44, 21.42, 20.86, 20.19, 19.60, 19.33, 18.08, 17.38, 16.97, 16.75, 16.63],
        [22.87, 21.82, 21.24, 20.55, 19.95, 19.66, 18.34, 17.59, 17.15, 16.91, 16.78],
        [23.30, 22.23, 21.65, 20.94, 20.32, 20.03, 18.67, 17.89, 17.48, 17.26, 17.12],
        [23.76, 22.66, 22.06, 21.35, 20.71, 20.42, 19.03, 18.26, 17.93, 17.74, 17.61],
    ]
)
NHALF_CO = np.array(
    [
        [3.29, 3.49, 3.67, 3.97, 4.30, 4.46, 5.17, 5.47, 5.53, 5.30, 4.70],
        [3.27, 3.48, 3.66, 3.96, 4.30, 4.45, 5.16, 5.47, 5.53, 5.30, 4.70],
        [3.22, 3.45, 3.64, 3.94, 4.29, 4.45, 5.16, 5.47, 5.53, 5.30, 4.70],
        [3.07, 3.34, 3.56, 3.89, 4.26, 4.42, 5.15, 5.46, 5.52, 5.30, 4.70],
        [2.72, 3.09, 3.35, 3.74, 4.16, 4.34, 5.13, 5.45, 5.51, 5.29, 4.68],
        [2.24, 2.65, 2.95, 3.42, 3.92, 4.14, 5.06, 5.41, 5.48, 5.26, 4.64],
        [1.74, 2.15, 2.47, 2.95, 3.49, 3.74, 4.86, 5.30, 5.39, 5.17, 4.53],
        [1.24, 1.65, 1.97, 2.45, 3.00, 3.25, 4.47, 5.02, 5.16, 4.94, 4.27],
        [0.742, 1.15, 1.47, 1.95, 2.50, 2.75, 3.98, 4.57, 4.73, 4.52, 3.84],
        [0.242, 0.652, 0.966, 1.45, 2.00, 2.25, 3.48, 4.07, 4.24, 4.03, 3.35],
        [-0.258, 0.152, 0.466, 0.95, 1.50, 1.75, 2.98, 3.57, 3.74, 3.53, 2.85],
    ]
)
ALPHA_CO = np.array(
    [
        [0.439, 0.409, 0.392, 0.370, 0.361, 0.357, 0.385, 0.437, 0.428, 0.354, 0.322],
        [0.436, 0.407, 0.391, 0.368, 0.359, 0.356, 0.385, 0.437, 0.427, 0.354, 0.322],
        [0.428, 0.401, 0.385, 0.364, 0.356, 0.352, 0.383, 0.436, 0.427, 0.352, 0.320],
        [0.416, 0.388, 0.373, 0.353, 0.347, 0.345, 0.380, 0.434, 0.425, 0.349, 0.316],
        [0.416, 0.378, 0.360, 0.338, 0.332, 0.330, 0.371, 0.429, 0.421, 0.341, 0.307],
        [0.450, 0.396, 0.367, 0.334, 0.322, 0.317, 0.355, 0.419, 0.414, 0.329, 0.292],
        [0.492, 0.435, 0.403, 0.362, 0.339, 0.329, 0.343, 0.406, 0.401, 0.317, 0.276],
        [0.529, 0.473, 0.441, 0.404, 0.381, 0.370, 0.362, 0.410, 0.392, 0.316, 0.272],
        [0.555, 0.503, 0.473, 0.440, 0.423, 0.414, 0.418, 0.446, 0.404, 0.335, 0.289],
        [0.582, 0.528, 0.499, 0.469, 0.457, 0.451, 0.470, 0.487, 0.432, 0.364, 0.310],
        [0.596, 0.546, 0.519, 0.492, 0.483, 0.479, 0.510, 0.516, 0.448, 0.372, 0.313],
    ]
)


def _cell(xs, x):
    """The table cell [xs[i], xs[i+1]] of x, i in [0, n-2]: the end cells outside the table (linear extrapolation)."""
    return int(np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2))


def co_cooling(nCO, nHa, nH2, ne, T, dvdr):
    """CO rotational cooling [erg cm^-3 s^-1] (Athena++ Thermo::CoolingCOR, times n_CO)."""
    Tc = min(T, 2000.0)
    facT = (1.0 - np.exp(-Tc)) ** 1.0e3
    logN = np.log10(nCO / max(dvdr, 1.0e-300) * 1.0e5 + 1.0e13)
    Troot4 = Tc**0.25
    neff = nH2 + 1.75 * Troot4 * nHa + 680.1 / Troot4 * ne
    i, j = _cell(T_CO, Tc), _cell(N_CO, logN)
    wT = (Tc - T_CO[i]) / (T_CO[i + 1] - T_CO[i])
    wN = (logN - N_CO[j]) / (N_CO[j + 1] - N_CO[j])

    def lerp2(f):
        lo = f[j, i] + (f[j, i + 1] - f[j, i]) * wT
        hi = f[j + 1, i] + (f[j + 1, i + 1] - f[j + 1, i]) * wT
        return lo + (hi - lo) * wN

    L0 = 10.0 ** -(L0_CO[i] + (L0_CO[i + 1] - L0_CO[i]) * wT)
    LLTE = 10.0 ** -lerp2(LLTE_CO)
    nhalf = 10.0 ** lerp2(NHALF_CO)
    alpha = lerp2(ALPHA_CO)
    inv_L = 1.0 / L0 + neff / LLTE + 1.0 / L0 * (neff / nhalf) ** alpha * (1.0 - nhalf * L0 / LLTE)
    return nCO * neff * facT / inv_L


def h2_cooling(nHa, nH2, nHp, ne, T):
    """H2 cooling [erg cm^-3 s^-1] (Athena++ Thermo::CoolingH2 times n_H2, He = 0); below 10 K the 10 K value times exp[-510 K (1/T - 1/10 K)].

    The H2-e term is extended below 100 K in the same way, because its fit diverges there (Athena++ uses it down to 10 K).
    """
    Tc = min(max(T, 10.0), 6000.0)
    lg = np.log10(Tc / 1.0e3)

    def poly(c):
        return 10.0 ** sum(ci * lg**k for k, ci in enumerate(c))

    if Tc < 100.0:
        LHI = poly((-16.818342, 37.383713, 58.145166, 48.656103, 20.159831, 3.8479610))
    elif Tc < 1000.0:
        LHI = poly((-24.311209, 3.5692468, -11.332860, -27.850082, -21.328264, -4.2519023))
    else:
        LHI = poly((-24.311209, 4.6450521, -3.7209846, 5.9369081, -5.5108049, 1.5538288))
    LH2 = poly((-23.962112, 2.09433740, -0.77151436, 0.43693353, -0.14913216, -0.033638326))
    LHp = poly((-22.089523, 1.5714711, 0.015391166, -0.23619985, -0.51002221, 0.32168730))
    # the H2-e fit diverges below ~30 K: below 100 K, its 100 K value times exp[-510 K (1/T - 1/100 K)]
    T_fit = max(Tc, 100.0)
    le = np.log10(T_fit / 1.0e3)
    if T_fit < 500.0:
        c_e = (-21.928796, 16.815730, 96.743155, 343.19180, 734.71651, 983.67576, 801.81247, 364.14446, 70.609154)
    else:
        c_e = (-22.921189, 1.6802758, 0.93310622, 4.0406627, -4.7274036, -8.8077017, 8.9167183, 6.4380698, -6.3701156)
    Le = 10.0 ** sum(ci * le**k for k, ci in enumerate(c_e)) * np.exp(-510.0 * (1.0 / Tc - 1.0 / T_fit))
    gamma_n0 = LHI * nHa + LH2 * nH2 + LHp * nHp + Le * ne
    T3 = Tc / 1.0e3
    gamma_lte = (
        9.5e-22 * T3**3.76 / (1.0 + 0.12 * T3**2.1) * np.exp(-((0.13 / T3) ** 3))
        + 3.0e-24 * np.exp(-0.51 / T3)
        + 6.7e-19 * np.exp(-5.86 / T3)
        + 1.6e-18 * np.exp(-11.7 / T3)
    )
    gamma = gamma_lte / (1.0 + gamma_lte / gamma_n0) if gamma_n0 > 1.0e-100 else 0.0
    below = np.exp(-510.0 * (1.0 / T - 0.1)) if T < 10.0 else 1.0
    return nH2 * gamma * below


def cii_cooling_molecular(nCp, nHa, nH2, ne, T):
    """C II 158 micron cooling [erg cm^-3 s^-1] with e, HI and H2 colliders (Athena++ q10CII_, CoolingCII)."""
    T2 = T / 100.0
    k10e = 4.53e-8 * np.sqrt(1.0e4 / T)
    k10HI = 7.58e-10 * T2 ** (0.1281 + 0.0087 * np.log(T2))
    if T < 500.0:
        k10o, k10p = (5.33 + 0.11 * T2) * 1.0e-10, (4.43 + 0.33 * T2) * 1.0e-10
    else:
        k10o, k10p = 3.74757785025e-10 * T**0.07, 3.88997286356e-10 * T**0.07
    q10 = k10e * ne + k10HI * nHa + (0.75 * k10o + 0.25 * k10p) * nH2
    q01 = (ref.G1_CII / ref.G0_CII) * q10 * np.exp(-ref.E10_CII / (K_B * T))
    return ref.cooling_2level(q01, q10, ref.A10_CII, ref.E10_CII, nCp)


def oi_cooling_molecular(nO, nHa, nH2, ne, T):
    """O I cooling [erg cm^-3 s^-1] with e, HI and H2 colliders (TIGRESS-NCR coolingOI, Draine 2011 with the errata)."""
    T2 = T / 100.0
    l = np.log(T2)
    k10 = 3.57e-10 * T2 ** (0.419 - 0.003 * l) * nHa + (0.25 * 1.49e-10 * T2 ** (0.369 - 0.026 * l) + 0.75 * 1.37e-10 * T2 ** (0.395 - 0.005 * l)) * nH2
    k20 = 3.19e-10 * T2 ** (0.369 - 0.006 * l) * nHa + (0.25 * 2.37e-10 * T2 ** (0.255 + 0.016 * l) + 0.75 * 2.23e-10 * T2 ** (0.284 + 0.035 * l)) * nH2
    k21 = 4.34e-10 * T2 ** (0.755 - 0.160 * l) * nHa + (0.25 * 2.10e-12 * T2 ** (1.117 + 0.070 * l) + 0.75 * 3.00e-12 * T2 ** (0.792 + 0.188 * l)) * nH2
    q10 = k10 + 5.12e-10 * T**-0.075 * ne
    q20 = k20 + 4.86e-10 * T**-0.026 * ne
    q21 = k21 + 1.08e-14 * T**0.926 * ne
    g = ref.G_OI
    q01 = (g[1] / g[0]) * q10 * np.exp(-ref.E10_OI / (K_B * T))
    q02 = (g[2] / g[0]) * q20 * np.exp(-ref.E20_OI / (K_B * T))
    q12 = (g[2] / g[1]) * q21 * np.exp(-ref.E21_OI / (K_B * T))
    return ref.cooling_3level(q01, q10, q02, q20, q12, q21, ref.A10_OI, ref.A20_OI, ref.A21_OI, ref.E10_OI, ref.E20_OI, ref.E21_OI, nO)


# ---------------------------------------------------------------- the networks' heating_cooling_rate


def _r(name, T, ne, nHI, nHp, p: Params):
    return ref.rate(name, T, ne, nHI, nHp, p.Zp, p.G0, p.zeta, 0.0)[0]


def atomic_cooling(nH0, nHp, ne, T, p: Params):
    return (
        p.lya * _r("Lya", T, ne, nH0, nHp, p)
        + p.neb * _r("Nebular", T, ne, nH0, nHp, p)
        + p.fs * (_r("CII", T, ne, nH0, nHp, p) + _r("OI", T, ne, nH0, nHp, p))
        + p.grain * _r("GrainRecombination", T, ne, nH0, nHp, p)
    )


def molecular_cooling(nH0, nHp, ne, T, m: Molecules, p: Params):
    return (
        p.lya * _r("Lya", T, ne, m.nHa, nHp, p)
        + p.neb * _r("Nebular", T, ne, m.nHa, nHp, p)
        + p.fs * (cii_cooling_molecular(m.nCp, m.nHa, m.nH2, ne, T) + oi_cooling_molecular(m.nO, m.nHa, m.nH2, ne, T))
        + p.grain * _r("GrainRecombination", T, ne, nH0, nHp, p)
        + co_cooling(m.nCO, m.nHa, m.nH2, ne, T, m.dvdr)
        + h2_cooling(m.nHa, m.nH2, nHp, ne, T)
    )


def heating_cooling_rate(tab, molecular, nH0, nHp, ne_net, T, rho, p: Params):
    """Network::heating_cooling_rate [erg cm^-3 s^-1] and the sum of the sizes of its terms (the scale of the comparison)."""
    nH0, nHp = max(nH0, 0.0), max(nHp, 0.0)
    T_cmb = max(p.cmb, 1.0)
    if molecular:
        m = molecules(nH0, nHp, T, rho, p)
        ne = ne_max_molecular(tab, nH0, nHp, T, m, p)
        cooling = molecular_cooling(nH0, nHp, ne, T, m, p)
        cmb = molecular_cooling(nH0, nHp, ne, T_cmb, m, p) if p.cmb > 0.0 else 0.0
    else:
        ne = ne_max_atomic(tab, nH0, nHp, T, p)
        cooling = atomic_cooling(nH0, nHp, ne, T, p)
        cmb = atomic_cooling(nH0, nHp, ne, T_cmb, p) if p.cmb > 0.0 else 0.0
    heating = p.pe * _r("PE", T, ne, nH0, nHp, p) + p.cr * _r("CR", T, ne, nH0, nHp, p)
    rec_ff = p.rec * ref.recombination_cooling_coeff(T) * ne_net * nHp + p.ff * 1.3 * 1.427e-27 * np.sqrt(T) * ne_net * nHp
    return heating - cooling + cmb - rec_ff, abs(heating) + abs(cooling) + abs(cmb) + abs(rec_ff)


# ---------------------------------------------------------------- rates grid (mode "rates")
RATES_COLUMNS = ["molecular", "nH", "T", "xHp", "rho", "G0", "Zp", "zeta", "cmb", "L_max", "T_mol", *SWITCHES, "value", "scale"]


def rates_rows(tab):
    out = []

    def add(molecular, nH, T, x, p: Params):
        rho = nH * M_H
        val, scale = heating_cooling_rate(tab, molecular, (1.0 - x) * nH, x * nH, x * nH, T, rho, p)
        out.append([molecular, nH, T, x, rho, p.G0, p.Zp, p.zeta, p.cmb, p.L_max, p.T_mol, *(getattr(p, s) for s in SWITCHES), val, scale])

    base = Params()
    for molecular in (0, 1):
        for nH in (1e-2, 1.0, 1e2, 1e3, 1e4, 1e5):
            for T in (4.0, 15.0, 50.0, 300.0, 2500.0, 8000.0):
                for x in (1e-4, 0.3):
                    for G0 in (0.0, 1.0, 10.0):
                        for cmb in (0.0, 2.725):
                            add(molecular, nH, T, x, replace(base, G0=G0, cmb=cmb))
        variations = (dict(Zp=0.3), dict(zeta=2.0e-16), dict(cmb=20.0), dict(L_max=3.086e18), dict(T_mol=1000.0))
        for v in variations:
            for nH in (1.0, 1e3, 1e5):
                for T in (15.0, 300.0, 2500.0):
                    add(molecular, nH, T, 1e-4, replace(base, **v))
        # single terms: one switch on, and none (the molecular network then keeps only CO and H2, which have no switch)
        off = replace(base, **{s: 0.0 for s in SWITCHES})
        for on in (*SWITCHES, None):
            p = off if on is None else replace(off, **{on: 1.0})
            for nH in (1.0, 1e3, 1e5):
                for T in (15.0, 300.0, 8000.0):
                    add(molecular, nH, T, 0.3 if on in ("neb", "rec", "ff") else 1e-4, p)
    return out


# ---------------------------------------------------------------- equilibrium (mode "equilibrium")
# As integrate_cell of ism_cooling_reference.py, with the network's heating_cooling_rate and collisional ionization cooling. The density of a cell
# is n_H m_H (the sum of its species masses), which sets the Jeans length of the molecular estimate.
EQ_NH_MOL = [10.0 ** (-2.0 + 7.0 * i / 28.0) for i in range(29)]  # 29 log-spaced values in [1e-2, 1e5]
CMB_T = 20.0  # K, T_CMB of the CMB runs (z ~ 6), high enough that the floor, not the heating, sets T
CMB_T0 = 300.0  # K, initial temperature of the CMB runs
CMB_NH = [1.0, 1e1, 1e2, 1e3, 1e4]
EQ_COLUMNS = ["nH", "T_end", "x_Hp_end", "ne_max", "branch", "T_steady", "x_Hp_steady", "n_roots"]


def integrate(tab, molecular, nH, p: Params, T0, x0, t_end):
    from scipy.integrate import solve_ivp

    rho = nH * M_H

    def rhs(t, y):
        x, tau = max(y[0], 0.0), y[1]
        T = tau / (1.0 + x)
        dx = nH * x * ((1.0 - x) * ref.k_coll_ion(T) - ref.alpha_rec(T)[0] * x)
        nHp, nH0 = x * nH, (1.0 - x) * nH
        net = heating_cooling_rate(tab, molecular, nH0, nHp, nHp, T, rho, p)[0] - ref.RYDBERG * nHp * nH0 * ref.k_coll_ion(T)
        return [dx, net / (1.5 * K_B * nH)]

    sol = solve_ivp(rhs, (0.0, t_end), [x0, T0 * (1.0 + x0)], method="Radau", rtol=1e-10, atol=[1e-30, 1e-8])
    assert sol.success, sol.message
    x, tau = max(sol.y[0, -1], 0.0), sol.y[1, -1]
    T = tau / (1.0 + x)
    T_min = min(sol.y[1, k] / (1.0 + max(sol.y[0, k], 0.0)) for k in range(sol.y.shape[1]))
    return T, x, T_min


def equilibrium_rows(tab, molecular, nHs, p: Params, T0):
    """Rows in the layout of ism_equilibrium_reference.csv; n_e^max, the branch and the steady state are not computed (0)."""
    rows_out = []
    for nH in nHs:
        T, x, T_min = integrate(tab, molecular, nH, p, T0, ref.EQ_X0, ref.EQ_T_END)
        rows_out.append([nH, T, x, 0.0, 0, 0.0, 0.0, 0])
        if p.cmb > 0.0:
            assert T_min >= p.cmb * (1.0 - 1e-6), f"n_H = {nH}: T reached {T_min} K < T_CMB = {p.cmb} K"
    return rows_out


def write(path, columns, rows_out):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows_out:
            w.writerow([repr(v) if isinstance(v, float) else v for v in (float(v) if isinstance(v, (float, np.floating)) else v for v in r)])
    print(f"wrote {len(rows_out)} rows to {path}")


class InMemoryTable:
    """The tab1 group of the Grackle table, read once: grackle_bilinear reads tab["data"] at every call."""

    def __init__(self, group):
        self.attrs = {k: group.attrs[k] for k in ("xlo", "xhi", "Nx")}
        self._data = group["data"][:]

    def __getitem__(self, key):
        assert key == "data"
        return self._data


def main():
    import h5py

    here = Path(__file__).parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else here
    with h5py.File(ref.GRACKLE_TABLE, "r") as fh:
        tab = InMemoryTable(fh["tab1"])
    if True:  # noqa: SIM108 (keeps the block below at its indentation)
        # the atomic network without the CMB floor is the network of ism_equilibrium_reference.csv
        atomic_rows = equilibrium_rows(tab, 0, ref.EQ_NH, Params(cmb=0.0), ref.EQ_T0)
        with open(here / "ism_equilibrium_reference.csv") as fh_ref:
            stored = [[float(v) for v in r[:3]] for r in list(csv.reader(fh_ref))[1:]]
        for got, want in zip(atomic_rows, stored, strict=True):
            assert abs(got[1] - want[1]) <= 1e-8 * want[1], f"atomic network at n_H = {got[0]}: T = {got[1]}, ism_equilibrium_reference.csv {want[1]}"
        print("the atomic network without the CMB floor reproduces ism_equilibrium_reference.csv")
        # where no molecules form, the molecular network is the atomic one
        for nH in (1e-2, 1e-1, 1.0, 10.0):
            for T in (30.0, 100.0, 1e3, 8e3):
                a = heating_cooling_rate(tab, 0, 0.999 * nH, 1e-3 * nH, 1e-3 * nH, T, nH * M_H, Params())
                b = heating_cooling_rate(tab, 1, 0.999 * nH, 1e-3 * nH, 1e-3 * nH, T, nH * M_H, Params())
                assert abs(a[0] - b[0]) <= 1e-3 * a[1], f"n_H = {nH}, T = {T}: atomic {a[0]}, molecular {b[0]}"
        print("the two networks agree to 1e-3 of the terms for n_H <= 10 cm^-3")
        write(out / "ism_network_rates_reference.csv", RATES_COLUMNS, rates_rows(tab))
        write(out / "ism_molecular_equilibrium_reference.csv", EQ_COLUMNS, equilibrium_rows(tab, 1, EQ_NH_MOL, Params(), ref.EQ_T0))
        no_heating = Params(cmb=CMB_T, pe=0.0, cr=0.0)
        for molecular, name in ((0, "atomic"), (1, "molecular")):
            write(out / f"ism_cmb_equilibrium_reference_{name}.csv", EQ_COLUMNS, equilibrium_rows(tab, molecular, CMB_NH, no_heating, CMB_T0))


if __name__ == "__main__":
    main()
