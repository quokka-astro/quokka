#!/usr/bin/env python3

"""Convert gyromotion and heating data into amplitude, phase, and energy-error figures."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

_cache_root = Path(tempfile.gettempdir()) / "quokka-matplotlib-cache"
_mpl_config_dir = _cache_root / "mplconfig"
_xdg_cache_dir = _cache_root / "xdg-cache"
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
_xdg_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(_xdg_cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SINGLE_COLUMN_WIDTH = 3.4

_LATEX_AVAILABLE = shutil.which("latex") is not None

plt.rcParams.update({
    "font.size": 9.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.45,
    "legend.labelspacing": 0.25,
    "legend.borderaxespad": 0.25,
    "legend.columnspacing": 0.7,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.8,
    "lines.markerfacecolor": "none",
    "lines.markeredgewidth": 0.9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "axes.formatter.use_mathtext": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

if _LATEX_AVAILABLE:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "Latin Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
    })
else:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })


# Half-step stability functions for w_x + i w_y, with epsilon = 1.
SCHEMES = (
    ("GL4", "C1", "s", lambda z: (1 + z/2 + z**2/12) / (1 - z/2 + z**2/12)),
    ("TP25-R", "C4", "o", lambda z: (1 - z**2/6) / (1 - z + z**2/3)),
    ("Midpoint", "C2", "^", lambda z: (1 + z/2) / (1 - z/2)),
    ("T2A1", "C3", "D", lambda z: (1 - z/2) / (1 - 1.5*z + z**2)),
    ("T1A2", "C9", "v", lambda z: (1 - z) / (1 - 2*z + 2*z**2)),
)
W0 = 10.0
K0 = W0**2 / 4


def check_solution(data):
    """Check fixed tableaux and the automatic branches, including both thresholds."""
    z = -(data["alpha"] + 1j * data["omega"]) * data["dt"]
    selected = np.where(abs(z) < 0.5, "GL4", np.where(abs(z) < 1, "T2A1", "T1A2"))
    names = np.where(data["scheme"] == "automatic", selected, data["scheme"])
    for name, _, _, stability in SCHEMES:
        mask = names == name
        expected = W0 * stability(z[mask])**(2 * data["steps"][mask])
        np.testing.assert_allclose(data["wx"][mask] + 1j * data["wy"][mask], expected, atol=1.e-10, rtol=0)
    kinetic = (data["wx"]**2 + data["wy"]**2) / 4
    np.testing.assert_allclose(data["heat"] + kinetic - K0, data["delta_energy"], atol=1.e-10, rtol=0)


def plot_gyromotion(data, output_dir):
    fig, (amplitude, phase) = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_WIDTH, 4.7), sharex=True)
    fig.subplots_adjust(hspace=0.06)
    x = data["dt"] * data["omega"]
    measured = (data["wx"] + 1j * data["wy"]) / W0
    for name, color, marker, stability in SCHEMES:
        mask = (data["series"] == "gyro") & (data["scheme"] == name)
        amplitude.plot(x[mask], abs(np.log(abs(measured[mask]))), color=color, marker=marker, linestyle="none")

        lo, hi = {"T2A1": (0.5, 1), "T1A2": (1, 10)}.get(name, (0.01, 0.5))
        grid = np.geomspace(lo, hi, 600)
        exact = stability(-1j * grid)**2
        if name not in ("GL4", "Midpoint"):
            amplitude.plot(grid, abs(np.log(abs(exact))), "k--", zorder=1)
        if name == "T1A2":
            mask = (mask & (x == lo)) | (data["series"] == "phase")
            # Sample both sides of each phase zero at the same offset as the numerical sweep.
            angle = np.angle(exact * np.exp(2j * grid))
            offset = np.pi / 64
            zeros = 2 * np.pi * np.arange(3)
            right = np.interp(zeros + offset, np.unwrap(angle), grid)
            grid = np.unique(np.concatenate((grid[abs(angle) > offset], x[mask], right)))
            exact = stability(-1j * grid)**2
        phase.plot(grid, abs(np.angle(exact * np.exp(2j * grid))), "k--", zorder=1)
        phase.plot(x[mask], abs(np.angle(measured[mask] * np.exp(2j * x[mask]))), color=color, marker=marker, linestyle="none")
    amplitude.plot([0.01, 0.5], [0, 0], "k--", zorder=1)
    phase.set_xscale("log")
    for ax in (amplitude, phase):
        for boundary in (0.5, 1):
            ax.axvline(boundary, color="0.6", lw=0.7, ls=":", zorder=0)
    amplitude.set_yscale("symlog", linthresh=1.e-13)
    amplitude.set_yticks([0, 1.e-12, 1.e-9, 1.e-6, 1.e-3, 1, 10])
    amplitude.set_ylim(-5.e-14, 25)
    phase.set_yscale("log")
    phase.set_ylim(1.e-14, 20)
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", label=n) for n, c, m, _ in SCHEMES]
    handles.append(Line2D([], [], color="black", ls="--", label="analytic"))
    amplitude.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 0.055), fontsize=7.5, handlelength=1.4)
    amplitude.set_ylabel(r"$|\delta a|$")
    phase.set_ylabel(r"$|\delta\phi|$")
    phase.set_xlabel(r"$|\Omega_L|\Delta t$")
    fig.savefig(output_dir / "dust_gyromotion_diagnostics_panels.pdf")
    plt.close(fig)


def plot_energy(data, output_dir):
    # Fixed final time only. The separate stiff, single-step runs have different end times.
    runs = data[data["series"] == "energy"]
    fig, (heat, budget) = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_WIDTH, 4.8), sharex=True)
    fig.subplots_adjust(hspace=0.09)
    cases = (
        ("drag", "C2", runs["omega"] == 0),
        ("drag + Lorentz", "C1", (runs["omega"] > 0) & (runs["alpha"] > 0)),
        ("gyromotion", "C0", runs["alpha"] == 0),
    )
    weights = ((0, "o", "--"), (1, "^", "-"))
    for _, color, mask in cases:
        for weight, marker, style in weights:
            rows = runs[mask & (runs["weight"] == weight)]
            physical = -np.expm1(-4 * rows["alpha"] * rows["steps"] * rows["dt"])
            heat.plot(rows["dt"], abs(rows["heat"] / K0 - physical), color=color, ls=style, marker=marker)
            budget.plot(rows["dt"], abs(rows["delta_energy"]) / K0, color=color, ls=style, marker=marker)
    for ax in (heat, budget):
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.e-12)
        ax.set_yticks([0, 1.e-10, 1.e-7, 1.e-4, 1.e-1])
        ax.set_ylim(-3.e-13, 8)
    heat.set_ylabel(r"$|\Delta U_g-Q_{\rm phys}|/K_{\rm rel,0}$")
    budget.set_ylabel(r"$|\Delta E_{\rm tot}|/K_{\rm rel,0}$")
    budget.set_xlabel(r"$\Delta t$")
    heat.legend(handles=[Line2D([], [], color=c, label=n) for n, c, _ in cases], loc="upper left", fontsize=7.5)
    budget.legend(handles=[Line2D([], [], color="black", marker=m, ls=s, label=rf"$\omega_\Omega={w}$")
                           for w, m, s in weights], loc="upper left", fontsize=8)
    fig.savefig(output_dir / "dust_gyromotion_energy_error.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = np.genfromtxt(args.data_dir / "dust_gyromotion_diagnostics.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    check_solution(data)
    plot_gyromotion(data, args.output_dir)
    plot_energy(data, args.output_dir)


if __name__ == "__main__":
    main()
