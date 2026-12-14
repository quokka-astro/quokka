#!/usr/bin/env python3

"""Plot uniform dust damping and terminal drift with the paper style."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
REGIMES = ("resolved", "mixed", "stiff")
MARKER_INTERVAL = 0.5


def speed(data, fluid):
    return np.sqrt(sum(data[f'v{fluid}_{d}']**2 for d in range(3)))


def make_figure(history, analytic, output_dir, forced):
    fig, axes = plt.subplots(3, 4, figsize=(DOUBLE_COLUMN_WIDTH, 4.3), sharex=True)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.10, top=0.93, hspace=0.08, wspace=0.30)
    titles = ([r"$v_g$", r"$w_{1,y}/t_{s,1}$", r"$w_{2,z}/t_{s,2}$", r"$E_g$"] if forced else
              [r"$v_g$", r"$v_{d,1}$", r"$v_{d,2}$", r"$E_g$"])
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, pad=5)
    for row, regime in enumerate(REGIMES):
        case = f"{'drift' if forced else 'damping'}_{regime}"
        reference = analytic[analytic["case"] == case]
        curves = [(name, color, marker, history[(history["case"] == case) & (history["scheme"] == name)])
                  for name, color, marker in SCHEMES]
        ts = (curves[0][3]['ts1'][0], curves[0][3]['ts2'][0])
        dt = curves[0][3]['dt'][0]
        ts2 = f"{ts[1]:g}" if regime == "resolved" else rf"{ts[1] * 1e6:g}\times10^{{-6}}"
        label = (rf"{regime}, $\Delta t={dt:g}$" "\n"
                 rf"$t_{{s,1}}={ts[0]:g},\ t_{{s,2}}={ts2}$")
        first = axes[row, 0]
        if forced:
            first.margins(y=0.18)
        first.text(0.05 if forced else 0.95, 0.95 if forced else 0.05, label, transform=first.transAxes,
                   fontsize=7, ha="left" if forced else "right", va="top" if forced else "bottom",
                   bbox={"boxstyle": "round,pad=0.2", "facecolor": "0.92", "edgecolor": "none"})
        for col, ax in enumerate(axes[row]):
            drift = forced and col in (1, 2)
            if drift:
                ref_key = 'w1_y' if col == 1 else 'w2_z'
                exact = reference[ref_key] / ts[col - 1]
            else:
                ref_key = ('vg', 'vd1', 'vd2', 'gas_energy')[col]
                exact = reference[ref_key]
            ax.plot(reference['t'], exact, color='black', linestyle='--', linewidth=1.2,
                    label='analytic', zorder=4)
            for name, color, marker, data in curves:
                if drift:
                    component = col
                    values = (data[f'v{col}_{component}'] - data[f'v0_{component}']) / ts[col - 1]
                else:
                    values = data['gas_energy'] if col == 3 else speed(data, col)
                # Lines retain every step; symbols sample a common physical interval, not the integration dt.
                stride = round(MARKER_INTERVAL / dt)
                ax.plot(data['t'], values, color=color, marker=marker, linestyle='-',
                        markevery=stride, markersize=3, label=name, zorder=3)
            ax.set_xlim(0, 4)
            ax.set_xticks([0, 2, 4])
            ax.tick_params(axis='both', labelsize=8, pad=2)
            ax.tick_params(axis='x', labelbottom=row == 2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if drift and max(abs(x) for x in ax.get_ylim()) > 2:
                ax.set_yscale('symlog', linthresh=0.2, linscale=1.2)
                ax.set_yticks([-1e5, -1e3, -10, -1/6, 1/6, 10, 1e3, 1e5],
                              labels=[r'$-10^5$', r'$-10^3$', r'$-10$', r'$-1/6$',
                                      r'$1/6$', r'$10$', r'$10^3$', r'$10^5$'])
                ax.autoscale(enable=True, axis='y')
            if row == 2:
                ax.set_xlabel(r'$t$', labelpad=2)
    if not forced:
        axes[0, 3].legend(loc='lower right', fontsize=7.2, handlelength=1.5)
    output = output_dir / ('dust_terminal_drift.pdf' if forced else 'dust_drag_relaxation.pdf')
    fig.savefig(output)
    plt.close(fig)
    return output


def drift_solution(dt, ts, scheme, steps=None):
    """CHC transverse drift from rest at full steps, or its fixed point."""
    a, b = 1 / ts
    rates, modes = np.linalg.eig([[2 * a, b], [a, 2 * b]])
    z = -0.5 * dt * (1 + 1j) * rates
    if scheme == "T2A1":
        r = (1 - z / 2) / (1 - 1.5 * z + z**2)
    else:
        r = (1 - z) / (1 - 2 * z + 2 * z**2)
    # In each mode W[n+1] = r^2 W[n] + dt r f, with f = (-1, -1) in species space.
    fp = dt * r / (1 - r**2) * np.linalg.solve(modes, -np.ones(2))
    if steps is None:
        return modes @ fp
    return (1 - r**(2 * np.arange(steps + 1)[:, None])) * fp @ modes.T


def make_convergence_figure(history, output_dir):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.4, 5.15))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.09, top=0.99, hspace=0.29)
    damping = history[history["case"] == "damping_resolved"]
    drift = history[history["case"] == "drift_stiff"]
    ts = np.array([drift["ts1"][0], drift["ts2"][0]])
    steady = -ts / (3 + 3j)
    small = np.unique(damping["dt"])
    large = np.unique(drift["dt"])
    theory_dt = np.geomspace(large[0], large[-1], 250)

    for scheme, color, marker in SCHEMES:
        errors = []
        for dt in small:
            data = damping[(damping["scheme"] == scheme) & (damping["dt"] == dt)][1:]
            # Velocities are positive and parallel to B. Exclude the initial state.
            errors.append(sum(np.mean(np.abs((data[f"v{i}_0"] - data[f"exact_v{i}_0"]) / data[f"exact_v{i}_0"]))
                              for i in range(3)))
        orders = np.diff(np.log(errors)) / np.diff(np.log(small))
        print(f"{scheme}: e_v = {np.array(errors)}, orders = {orders}")
        top.loglog(small, errors, color=color, marker=marker, label=scheme)
        if scheme not in ("T2A1", "T1A2"):
            continue
        measured = []
        for dt in large:
            data = drift[(drift["scheme"] == scheme) & (drift["dt"] == dt)]
            v = np.array([data[f"v{i}_1"] + 1j * data[f"v{i}_2"] for i in range(3)])
            w = (v[1:] - v[0]).T
            discrete = drift_solution(dt, ts, scheme, len(data) - 1)
            np.testing.assert_allclose(w, discrete, atol=1.e-12, rtol=0)
            fp = drift_solution(dt, ts, scheme)
            error = np.max(np.abs((w[-1] - steady) / steady))
            gap = np.max(np.abs((w[-1] - fp) / steady))
            print(f"{scheme}: dt = {dt:g}, terminal error = {error:.8e}, distance to fixed point = {gap:.3e}")
            if not gap < 0.01 * error:
                raise ValueError(f"{scheme} at dt={dt:g}: final drift is too far from the predicted fixed point")
            measured.append(error)
        predicted = [np.max(np.abs((drift_solution(dt, ts, scheme) - steady) / steady)) for dt in theory_dt]
        bottom.loglog(theory_dt, predicted, color="black", linestyle="--")
        bottom.loglog(large, measured, color=color, marker=marker, markerfacecolor="none", linestyle="none", label=scheme)

    top.set_xticks([2e-4, 5e-4, 1e-3, 2e-3, 5e-3],
                   labels=[r"$2\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$", r"$5\times10^{-3}$"])
    top.legend(loc="lower right", fontsize=8)
    markers, _ = bottom.get_legend_handles_labels()
    analytic = Line2D([], [], color="black", linestyle="--", label="analytic")
    bottom.legend(handles=[analytic, *markers], loc="lower left", fontsize=8, handlelength=1.4)
    for ax, ylabel, label in (
        (top, r"$e_v$", r"$t_{s,1}=0.2,\ t_{s,2}=0.02,\ |\Delta\boldsymbol{a}|=0$"),
        (bottom, r"$e_{w,\mathrm{terminal}}$", r"$t_{s,1}=0.2,\ t_{s,2}=2\times10^{-6},\ |\Delta\boldsymbol{a}|=1$"),
    ):
        ax.set_xlabel(r"$\Delta t$")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(top=ax.get_ylim()[1] * (30 if ax is top else 10))
        ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=8,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "0.92", "edgecolor": "none"})
    path = output_dir / "dust_damping_and_drift_mhd_convergence.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path.cwd())
    parser.add_argument('--output-dir', type=Path, default=Path.cwd())
    parser.add_argument('--convergence', action='store_true', help='Plot the independent timestep sweeps.')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.convergence:
        history = np.genfromtxt(args.data_dir / "dust_damping_and_drift_mhd_convergence.csv",
                                delimiter=",", names=True, dtype=None, encoding="utf-8")
        print(make_convergence_figure(history, args.output_dir))
        return
    history = np.genfromtxt(args.data_dir / "dust_damping_and_drift_mhd_history.csv",
                            delimiter=",", names=True, dtype=None, encoding="utf-8")
    analytic = np.genfromtxt(args.data_dir / "dust_damping_and_drift_mhd_reference.csv",
                             delimiter=",", names=True, dtype=None, encoding="utf-8")
    for forced in (False, True):
        print(make_figure(history, analytic, args.output_dir, forced))


if __name__ == '__main__':
    main()
