#!/usr/bin/env python3
"""Reproduce the Z=0.014 old-AGB extract from local Table 7 and SLUG2 files."""

import argparse
import hashlib
from pathlib import Path

# Stellar lifetimes in Myr at 1.0, 1.25, ..., 3.5 solar masses (Karakas 2014,
# with the 1.5 and 1.75 overshoot models from Karakas & Lugaro 2016, Table 1).
LIFETIMES = (12186, 5372, 2882, 1755, 1186, 1015, 770.2, 587.5, 453.6, 355.5, 282)
ALIASES = {"p": "h1", "d": "h2", "al-6": "al26", "al*6": "al26m", "kr-5": "kr85", "kr*5": "kr85m"}
# Preserve the audited subset. Excluded species remain in the total gas budget.
EXCLUDED = set("""
    n na22 na24 s35 ar37 ca45 ca47 sc46 fe55 fe59 co60 cu64 zn65 kr85 sr89
    y91 zr95 nb95 cd109 cs134 pm147 pm148 eu152 eu154 eu155 gd153 tm170
    tm171 ta183 w185 ir192 tl204
""".split())
SHA256 = "1a301f9e7c931cfeb8f8affa8627809a8bbede452f196ea984137cef2cb16e00"


def read_masses(table):
    masses = {}
    for model in table.read_text(encoding="ascii").split("# Initial mass = ")[1:]:
        header, totals = model.splitlines()[:2]
        mass, z, helium, mix, *_ = (float(x.split("=")[-1]) for x in header.split(","))
        key = (mass, mix)
        if z != 0.014 or helium != 0.28 or key in masses:
            raise ValueError(f"Unexpected or ambiguous Table 7 model at {key}")
        masses[key] = [float(x.split("=")[-1]) for x in totals.split(",")]
    return masses


def gross_ejecta(path):
    header, *rows = path.read_text(encoding="ascii").splitlines()
    column = header.split().index("mass(i)_lost")
    result = {}
    for fields in map(str.split, rows):
        if not fields:
            continue
        name = ALIASES.get(fields[0], fields[0])
        if name in result:
            raise ValueError(f"Duplicate {name} in {path}")
        if name not in EXCLUDED:
            result[name] = float(fields[column])
    return result


def prepare(directory, table):
    masses = read_masses(table)
    lines = []
    for i, lifetime in enumerate(LIFETIMES):
        mass = 1.0 + 0.25 * i
        mix = 0.0 if mass < 1.5 else (0.002 if mass <= 3 else 0.001)
        suffix = {0.0: "nopmz", 0.002: "pmz=2e-3", 0.001: "pmz=1e-3"}[mix]
        if mass in (1.5, 1.75):
            suffix += ".overshoot"
        yields = gross_ejecta(directory / f"m{mass:g}z014.{suffix}.dat")
        if not lines:
            names = list(yields)
            lines.append("K16_Z014_v2 mass_Msun lifetime_yr remnant_Msun returned_Msun " + " ".join(names))
        if list(yields) != names:
            raise ValueError(f"Inconsistent isotope order at {mass}")
        row = [mass, lifetime * 1e6, *masses[mass, mix], *yields.values()]
        lines.append(" ".join(map(str, row)))
    content = ("\n".join(lines) + "\n").encode("ascii")
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Unexpected K16 extract. Check the source files and model revision.")
    return content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z014models", type=Path)
    parser.add_argument("table7", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = prepare(args.z014models, args.table7)
    with args.output.open("xb") as stream:
        stream.write(data)
