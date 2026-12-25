#!/usr/bin/env python3

"""Plot uniform dust damping and terminal drift with the paper style."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

DOUBLE_COLUMN_WIDTH = 6.9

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


import numpy as np

SCHEMES = (
    ("GL4", "C1", "s"),
    ("TP25-R", "C4", "o"),
    ("T2A1", "C3", "D"),
    ("T1A2", "C9", "v"),
)
REGIMES = (
    ("resolved", 0.1, r"$\Delta t < t_{s,2} < t_{s,1}$"),
    ("mixed", 2.0, r"$t_{s,2} < \Delta t < t_{s,1}$"),
    ("stiff", 4.0, r"$t_{s,2} < t_{s,1} < \Delta t$"),
)


def speed(data, fluid):
    return np.sqrt(sum(data[f'v{fluid}_{d}']**2 for d in range(3)))


def make_figure(history, analytic, output_dir, forced):
    fig, axes = plt.subplots(4, 3, figsize=(DOUBLE_COLUMN_WIDTH, 5.6), sharex='col')
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.08, top=0.94, hspace=0.12, wspace=0.23)
    labels = ([r"$v_g$", r"$w_{1,y}/t_{s,1}$", r"$w_{2,z}/t_{s,2}$", r"$E_g$"] if forced else
              [r"$v_g$", r"$v_{d,1}$", r"$v_{d,2}$", r"$E_g$"])
    for ax, label in zip(axes[:, 0], labels):
        ax.set_ylabel(label)
    for col, (regime, end, ordering) in enumerate(REGIMES):
        axes[0, col].set_title(f"{regime} ({ordering})", fontsize=9.5, pad=6)
        case = f"{'drift' if forced else 'damping'}_{regime}"
        reference = analytic[(analytic["case"] == case) & (analytic["t"] <= end)]
        samples = history[(history["case"] == case) & (history["t"] <= end + 1.e-12)]
        curves = [(name, color, marker, samples[samples["scheme"] == name])
                  for name, color, marker in SCHEMES]
        ts = (samples['ts1'][0], samples['ts2'][0])
        for row, ax in enumerate(axes[:, col]):
            drift = forced and row in (1, 2)
            if drift:
                exact = reference['w1_y' if row == 1 else 'w2_z'] / ts[row - 1]
            else:
                exact = reference[('vg', 'vd1', 'vd2', 'gas_energy')[row]]
            ax.plot(reference['t'], exact, color='black', linestyle='--', linewidth=1.2,
                    label='analytic', zorder=4)
            for name, color, marker, data in curves:
                if drift:
                    values = (data[f'v{row}_{row}'] - data[f'v0_{row}']) / ts[row - 1]
                else:
                    values = data['gas_energy'] if row == 3 else speed(data, row)
                ax.plot(data['t'], values, color=color, marker=marker, linestyle='-',
                        markersize=3, clip_on=False, label=name, zorder=3)
            ax.tick_params(axis='both', labelsize=8, pad=2)
            if drift and col > 0:
                ax.set_yscale('symlog', linthresh=0.2, linscale=1.2)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(y=0.08)
        axes[-1, col].set_xlabel(r'$t$', labelpad=2)
        axes[-1, col].set_xlim(0, end)
        axes[-1, col].set_xticks([0, end / 2, end])
    if forced:
        axes[1, 1].set_yticks([-5, -1, -1/6, 0], labels=[r'$-5$', r'$-1$', r'$-1/6$', '0'])
        axes[1, 2].set_yticks([-10, -1, -1/6, 0, 1], labels=[r'$-10$', r'$-1$', r'$-1/6$', '0', '1'])
        axes[2, 1].set_yticks([-1e3, -10, 0, 1/6, 1], labels=[r'$-10^3$', r'$-10$', '0', r'$1/6$', '1'])
        axes[2, 2].set_yticks([-100, -10, 0, 1/6, 1], labels=[r'$-100$', r'$-10$', '0', r'$1/6$', '1'])
    else:
        axes[0, 0].set_ylim(top=1.08)
        axes[0, 0].legend(loc='upper center', ncol=3, fontsize=7.2, handlelength=1.4)
    fig.align_ylabels(axes[:, 0])
    output = output_dir / ('dust_terminal_drift.pdf' if forced else 'dust_drag_relaxation.pdf')
    fig.savefig(output, bbox_inches=fig.bbox_inches)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path.cwd())
    parser.add_argument('--output-dir', type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = np.genfromtxt(args.data_dir / "dust_damping_and_drift_mhd_history.csv",
                            delimiter=",", names=True, dtype=None, encoding="utf-8")
    analytic = np.genfromtxt(args.data_dir / "dust_damping_and_drift_mhd_reference.csv",
                             delimiter=",", names=True, dtype=None, encoding="utf-8")
    for forced in (False, True):
        print(make_figure(history, analytic, args.output_dir, forced))


if __name__ == '__main__':
    main()
