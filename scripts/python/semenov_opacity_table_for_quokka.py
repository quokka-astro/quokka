#!/usr/bin/env python3
"""Generate a Quokka opacity table (CSV) from the opacity model of Semenov et al. (2003).

Semenov, Henning, Helling, Ilgner & Sedlmayr (2003, A&A 410, 611) distribute their
Rosseland and Planck mean opacities as a Fortran 77 code, ``opacity.f``, with two gas
opacity tables, ``kR_h2001.dat`` and ``kP_h2001.dat``:

    https://www2.mpia-hd.mpg.de/~semenov/Opacities/opacities.html

This script does not compile or run that code. It reads the polynomial fit coefficients
of the chosen dust model from the text of ``opacity.f`` and the gas opacities from the
two tables, and evaluates the same algorithm as the routines ``cop``, ``gop``, ``bint``
and ``eint`` of ``opacity.f`` (version 1.0):

- below the evaporation temperature of the last dust component (about 1500 K), a
  5th-degree polynomial in temperature in each of five temperature regions, joined by a
  sine blend over the interval in which a dust component evaporates;
- above it, the gas opacity, interpolated linearly in temperature and in density.

The opacities are tabulated on a grid that is logarithmic in density and temperature
and written in the CSV format read by ``quokka::DataTable<2, 2>::CSVReader`` (see
docs/markdown/data_table.md). The first input is the gas density in g/cm^3, the second
is the temperature in K; the outputs are the Rosseland and the Planck mean opacity
(extinction) in cm^2 per gram of gas.

``--check`` compares the result with the sample output ``kR.out`` in the archive
(written by ``opacity.f`` for the input file ``opacity.inp``).

Usage:
    semenov_opacity_table_for_quokka.py semenov2003.csv --opacity-dir /path/to/opacity
    semenov_opacity_table_for_quokka.py semenov2003.csv --opacity-dir /path/to/opacity \
        --model nrm --topology c --shape a --n-rho 67 --n-T 661
    semenov_opacity_table_for_quokka.py --check --opacity-dir /path/to/opacity
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
import sys

# dust models in opacity.f: silicate type, grain topology, grain shape
MODELS = ("nrm", "ips", "irs")  # "normal", "iron-poor", "iron-rich" silicates
TOPOLOGIES = ("h", "c", "p")  # homogeneous, composite, porous composite
SHAPES = ("s", "a", "5")  # spheres, aggregates, 5-layered spheres

# validity range of the model: gop() returns zero for rho > 1e-7 g/cm^3 and T > 1e4 K
RHO_LO, RHO_HI = 1.0e-18, 1.0e-7
T_LO, T_HI = 5.0, 1.0e4


def f32(x: float) -> float:
    """Round to single precision, as for a Fortran REAL*4 literal stored in a REAL*8."""
    return struct.unpack("f", struct.pack("f", x))[0]


# --- data of subroutine cop -------------------------------------------------
# densities (g/cm^3) at which the evaporation temperatures are given
EVAP_RHO = [f32(x) for x in (1.0e-18, 1.0e-16, 1.0e-14, 1.0e-12, 1.0e-10, 1.0e-08, 1.0e-06, 1.0e-04)]
# evaporation temperatures (K) of water ice, metallic iron, orthopyroxene and olivine
EVAP_T = [
    [f32(x) for x in (109.0, 118.0, 129.0, 143.0, 159.0, 180.0, 207.0, 244.0)],
    [f32(x) for x in (835.0, 908.0, 994.0, 1100.0, 1230.0, 1395.0, 1612.0, 1908.0)],
    [f32(x) for x in (902.0, 980.0, 1049.0, 1129.0, 1222.0, 1331.0, 1462.0, 1621.0)],
    [f32(x) for x in (929.0, 997.0, 1076.0, 1168.0, 1277.0, 1408.0, 1570.0, 1774.0)],
]
# evaporation temperatures (K) of volatile organics, refractory organics and troilite
T_VOLATILE_ORGANICS, T_REFRACTORY_ORGANICS, T_TROILITE = 275.0, 425.0, 680.0
# half-widths (K) of the temperature intervals in which the opacity is blended
BLEND_DT = (5.0, 5.0, 15.0, 5.0, 100.0)

# --- data of subroutine gop -------------------------------------------------
# fmt: off
GAS_T = [f32(x) for x in (
    500.00, 521.86, 544.68, 568.50, 593.35, 619.30, 646.38, 674.64, 704.14, 734.93, 767.06, 800.60,
    835.61, 872.15, 910.28, 950.08, 991.63, 1034.99, 1080.24, 1127.47, 1176.77, 1228.23, 1281.93,
    1337.99, 1396.49, 1457.55, 1521.28, 1587.80, 1657.23, 1729.69, 1805.32, 1884.26, 1966.65,
    2052.64, 2142.39, 2236.07, 2333.84, 2435.89, 2542.40, 2653.56, 2769.59, 2890.69, 3017.09,
    3149.01, 3286.70, 3430.41, 3580.41, 3736.96, 3900.36, 4070.91, 4248.91, 4434.69, 4628.60,
    4830.98, 5042.22, 5262.69, 5492.80, 5732.98, 5983.65, 6245.29, 6518.36, 6803.38, 7100.86,
    7411.34, 7735.41, 8073.64, 8426.66, 8795.12, 9179.68, 9581.07, 10000.00)]
GAS_RHO = [f32(x) for x in (  # in decreasing order
    0.2364E-06, 0.1646E-06, 0.1147E-06, 0.7985E-07, 0.5560E-07, 0.3872E-07, 0.2697E-07, 0.1878E-07,
    0.1308E-07, 0.9107E-08, 0.6342E-08, 0.4417E-08, 0.3076E-08, 0.2142E-08, 0.1492E-08, 0.1039E-08,
    0.7234E-09, 0.5038E-09, 0.3508E-09, 0.2443E-09, 0.1701E-09, 0.1185E-09, 0.8252E-10, 0.5746E-10,
    0.4002E-10, 0.2787E-10, 0.1941E-10, 0.1352E-10, 0.9412E-11, 0.6554E-11, 0.4565E-11, 0.3179E-11,
    0.2214E-11, 0.1542E-11, 0.1074E-11, 0.7476E-12, 0.5206E-12, 0.3626E-12, 0.2525E-12, 0.1758E-12,
    0.1225E-12, 0.8528E-13, 0.5939E-13, 0.4136E-13, 0.2880E-13, 0.2006E-13, 0.1397E-13, 0.9727E-14,
    0.6774E-14, 0.4717E-14, 0.3285E-14, 0.2288E-14, 0.1593E-14, 0.1109E-14, 0.7726E-15, 0.5381E-15,
    0.3747E-15, 0.2609E-15, 0.1817E-15, 0.1265E-15, 0.8813E-16, 0.6137E-16, 0.4274E-16, 0.2976E-16,
    0.2073E-16, 0.1443E-16, 0.1005E-16, 0.7000E-17, 0.4875E-17, 0.3395E-17, 0.2364E-17)]
# fmt: on
N_GAS = 71


def read_dust_coefficients(opacity_f: str, model: str, topology: str, shape: str) -> tuple[list[list[float]], list[list[float]]]:
    """Read the fit coefficients of one dust model from the text of opacity.f.

    Returns (rosseland, planck); each is a list of five temperature regions holding the
    six polynomial coefficients c[0..5] of kappa = sum_n c[n] T^n.
    """
    name = f"{model}_{topology}_{shape}"
    with open(opacity_f, encoding="latin-1") as f:
        text = f.read()
    match = re.search(rf"^      SUBROUTINE {name}\(ross,eD\)(.*?)^      END\s*$", text, re.MULTILINE | re.DOTALL)
    if match is None:
        sys.exit(f"dust model '{name}' is not in {opacity_f} (not every topology/shape combination exists)")
    body = match.group(1)

    result = []
    for kind in ("eR", "eP"):
        # The DATA statement lists, for region i = 1..5, the elements (i,6), (i,5), ..., (i,1),
        # where element (i,1) multiplies T^5 and element (i,6) is the constant term.
        expected = "".join(f"{kind}({i},{j})," for i in range(1, 6) for j in range(6, 0, -1))[:-1]
        block = re.search(rf"DATA\s+({kind}\(1,6\).*?)/(.*?)/", body, re.DOTALL)
        if block is None:
            sys.exit(f"cannot find the {kind} coefficients of '{name}' in {opacity_f}")
        declared = re.sub(r"[\s&]", "", block.group(1))
        if declared != expected:
            sys.exit(f"unexpected order of the {kind} coefficients of '{name}' in {opacity_f}")
        values = [float(v.replace("D", "e")) for v in re.findall(r"[-+]?\d\.\d+D[-+]\d+", block.group(2))]
        if len(values) != 30:
            sys.exit(f"expected 30 {kind} coefficients for '{name}', found {len(values)}")
        result.append([values[6 * i : 6 * i + 6] for i in range(5)])
    return result[0], result[1]


def read_gas_table(path: str) -> list[list[float]]:
    """Read log10 of the gas opacity; element [i][j] is at GAS_RHO[i] and GAS_T[j]."""
    with open(path, encoding="latin-1") as f:
        f.readline()  # the first line is not part of the table
        values = [float(v) for v in f.read().split()]
    if len(values) != N_GAS * N_GAS:
        sys.exit(f"expected {N_GAS * N_GAS} values in {path}, found {len(values)}")
    return [values[N_GAS * i : N_GAS * (i + 1)] for i in range(N_GAS)]


def evaporation_temperature(rho: float, temps: list[float]) -> float:
    """Subroutine bint: linear in density between the two nearest densities of EVAP_RHO,
    and linearly extrapolated from the first or last pair outside them."""
    n = len(EVAP_RHO)
    if rho < EVAP_RHO[0]:
        i2 = 1
    elif rho > EVAP_RHO[-1]:
        i2 = n - 1
    else:
        i2 = next(i for i in range(1, n) if rho <= EVAP_RHO[i])
    i1 = i2 - 1
    return (temps[i2] - temps[i1]) / (EVAP_RHO[i2] - EVAP_RHO[i1]) * (rho - EVAP_RHO[i1]) + temps[i1]


def gas_opacity(gas: list[list[float]], rho: float, T: float) -> float:
    """Subroutines gop and eint: gas-dominated opacity; zero outside the range of the table."""
    if rho > 1.0e-7 or rho < 1.0e-19 or T < 500.0 or T > 10000.0:
        return 0.0
    # interval in temperature: GAS_T[jp] < T <= GAS_T[jp + 1]
    jp = next((j - 1 for j in range(N_GAS) if T <= GAS_T[j]), -1)
    if jp < 0:
        raise ValueError(f"T = {T} K is outside the gas opacity table")
    w = (T - GAS_T[jp]) / (GAS_T[jp + 1] - GAS_T[jp])
    col = [gas[i][jp] + (gas[i][jp + 1] - gas[i][jp]) * w for i in range(N_GAS)]
    # interval in density (decreasing order): GAS_RHO[ip] > rho >= GAS_RHO[ip + 1]
    ip = next((i - 1 for i in range(N_GAS) if rho >= GAS_RHO[i]), -1)
    if ip >= 0:
        log_kappa = col[ip] + (col[ip + 1] - col[ip]) / (GAS_RHO[ip + 1] - GAS_RHO[ip]) * (rho - GAS_RHO[ip])
    else:
        # below the lowest density: quadratic through the three lowest densities
        x, y = GAS_RHO, col
        n = N_GAS - 1
        a = ((y[n] - y[n - 1]) / (x[n] - x[n - 1]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])) / (x[n] - x[n - 2])
        b = (y[n] - y[n - 1]) / (x[n] - x[n - 1]) - a * (x[n] + x[n - 1])
        c = y[n] - a * x[n] * x[n] - b * x[n]
        log_kappa = a * rho * rho + b * rho + c
    return math.exp(log_kappa * math.log(10.0))


def polynomial(c: list[float], T: float) -> float:
    return ((((c[5] * T + c[4]) * T + c[3]) * T + c[2]) * T + c[1]) * T + c[0]


def opacity(dust: list[list[float]], gas: list[list[float]], rho: float, T: float) -> float:
    """Subroutine cop: mean opacity (cm^2 per gram of gas) at density rho (g/cm^3) and temperature T (K)."""
    if T < 1.0:
        return 0.0
    t_ice, t_iron, t_pyroxene, t_olivine = (evaporation_temperature(rho, temps) for temps in EVAP_T)
    t_silicates = min(max(t_iron, t_pyroxene), max(t_pyroxene, t_olivine))
    t_evap = (t_ice, T_VOLATILE_ORGANICS, T_REFRACTORY_ORGANICS, T_TROILITE, t_silicates)

    # temperature region: 0..4 are dust-dominated, 5 is gas-dominated
    region = 5
    if T <= t_evap[0] + BLEND_DT[0]:
        region = 0
    for i in range(1, 5):
        if t_evap[i - 1] + BLEND_DT[i - 1] < T <= t_evap[i] + BLEND_DT[i]:
            region = i
    if region == 5:
        return gas_opacity(gas, rho, T)

    if any(abs(T - t_evap[i]) <= BLEND_DT[i] for i in range(5)):
        # blend between the opacities on the two sides of an evaporation temperature
        t_left = t_evap[region] - BLEND_DT[region]
        t_right = t_evap[region] + BLEND_DT[region]
        k_left = polynomial(dust[region], t_left)
        k_right = gas_opacity(gas, rho, t_right) if region == 4 else polynomial(dust[region + 1], t_right)
        return 0.5 * (k_left + k_right) - 0.5 * (k_left - k_right) * math.sin(0.5 * math.pi / BLEND_DT[region] * (T - t_evap[region]))
    return polynomial(dust[region], T)


def log_grid(lo: float, hi: float, n: int) -> list[float]:
    """n points from lo to hi, uniform in the logarithm (the end points are exact)."""
    return [lo, *(lo * (hi / lo) ** (i / (n - 1)) for i in range(1, n - 1)), hi]


def check_against_sample(opacity_dir: str) -> None:
    """Compare with kR.out, the output of opacity.f for the input file opacity.inp."""
    with open(os.path.join(opacity_dir, "opacity.inp"), encoding="latin-1") as f:
        lines = [line.split("!")[0].strip() for line in f]
    model, topology, shape = lines[0], lines[1], lines[2]
    if lines[3] != ".true.":
        sys.exit("opacity.inp does not ask for the Rosseland mean, so kR.out cannot be checked")
    rho, n_T, t0, t1 = float(lines[4]), int(lines[5]), float(lines[6]), float(lines[7])

    rosseland, _ = read_dust_coefficients(os.path.join(opacity_dir, "opacity.f"), model, topology, shape)
    gas = read_gas_table(os.path.join(opacity_dir, "kR_h2001.dat"))
    with open(os.path.join(opacity_dir, "kR.out"), encoding="latin-1") as f:
        reference = [float(line.split()[1]) for line in f if re.match(r"\s*[\d.]+\s+[-+\d.E]+\s*$", line)]
    if len(reference) != n_T:
        sys.exit(f"expected {n_T} rows in kR.out, found {len(reference)}")

    # opacity.f steps the temperature by repeated multiplication
    step = math.exp(math.log(t1 / t0) / (n_T - 1))
    T = t0
    max_err = 0.0
    n_identical = 0
    for ref in reference:
        value = opacity(rosseland, gas, rho, T)
        max_err = max(max_err, abs(value / ref - 1.0))
        # kR.out has 6 significant digits
        n_identical += float(f"{value:.5e}") == ref
        T *= step
    print(f"model {model}_{topology}_{shape}, rho = {rho:g} g/cm^3, {n_T} temperatures from {t0:g} to {t1:g} K")
    print(f"{n_identical} of {n_T} values are identical to kR.out when rounded to its 6 significant digits")
    print(f"maximum relative difference from kR.out: {max_err:.2e}")
    if max_err > 1.0e-5:
        sys.exit("FAILED: the difference exceeds the precision of kR.out")
    print("PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", nargs="?", help="CSV file to write")
    parser.add_argument("--opacity-dir", required=True, help="directory with opacity.f, kR_h2001.dat and kP_h2001.dat")
    parser.add_argument("--model", choices=MODELS, default="nrm", help="silicate type (default: nrm)")
    parser.add_argument("--topology", choices=TOPOLOGIES, default="h", help="grain topology (default: h)")
    parser.add_argument("--shape", choices=SHAPES, default="s", help="grain shape (default: s)")
    parser.add_argument("--n-rho", type=int, default=67, help="number of densities (default: 67, 6 per decade)")
    parser.add_argument("--n-T", type=int, default=661, help="number of temperatures (default: 661, 200 per decade)")
    parser.add_argument("--check", action="store_true", help="compare with the sample output kR.out and exit")
    args = parser.parse_args()

    if args.check:
        check_against_sample(args.opacity_dir)
        return
    if args.output is None:
        parser.error("an output file is required unless --check is given")
    if args.n_rho < 2 or args.n_T < 2:
        parser.error("--n-rho and --n-T must be at least 2")

    rosseland, planck = read_dust_coefficients(os.path.join(args.opacity_dir, "opacity.f"), args.model, args.topology, args.shape)
    gas_rosseland = read_gas_table(os.path.join(args.opacity_dir, "kR_h2001.dat"))
    gas_planck = read_gas_table(os.path.join(args.opacity_dir, "kP_h2001.dat"))
    rho_grid = log_grid(RHO_LO, RHO_HI, args.n_rho)
    T_grid = log_grid(T_LO, T_HI, args.n_T)

    tables = []
    for dust, gas in ((rosseland, gas_rosseland), (planck, gas_planck)):
        tables.append([[opacity(dust, gas, rho, T) for rho in rho_grid] for T in T_grid])
    lowest = min(min(min(row) for row in table) for table in tables)
    if lowest <= 0.0:
        sys.exit(f"the table has a non-positive opacity ({lowest:g}); it cannot be interpolated in the logarithm")

    with open(args.output, "w", encoding="ascii") as f:
        f.write("2\n")
        f.write(f"{args.n_rho},{args.n_T}\n")
        f.write("2\n")
        f.write("density,temperature\n")
        f.write("kappa_rosseland,kappa_planck\n")
        f.write("g/cm^3,K\n")
        f.write("cm^2/g,cm^2/g\n")
        f.write(f"{RHO_LO:.1e},{T_LO:.1e}\n")
        f.write(f"{RHO_HI:.1e},{T_HI:.1e}\n")
        f.write("log,log\n")
        # for each output, one row per temperature with one column per density
        for table in tables:
            for row in table:
                f.write(",".join(f"{value:.6e}" for value in row) + "\n")
    print(f"wrote {args.output}: {args.n_rho} densities x {args.n_T} temperatures, model {args.model}_{args.topology}_{args.shape}")
    print(f"opacity range: {lowest:.3e} to {max(max(max(row) for row in table) for table in tables):.3e} cm^2/g")


if __name__ == "__main__":
    main()
