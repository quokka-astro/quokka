#!/usr/bin/env python3

"""Convert damped-gyromotion CSV histories into diagnostic figures."""

from __future__ import annotations

import argparse
import csv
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

DOUBLE_COLUMN_WIDTH = 6.9
SINGLE_COLUMN_WIDTH = 3.4
TRAJECTORY_TICK_SCALE = 0.7
TRAJECTORY_MARKER_SCALE = 0.65
TRAJECTORY_ANNOTATION_SIZE = 8.0
TRAJECTORY_TICK_PAD = 2.5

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


OUTPUT_FILE = "dust_damped_gyromotion_panels.pdf"
DYNAMIC_TRAJECTORIES_OUTPUT_FILE = "dust_dynamic_coefficient_trajectories.pdf"

SCHEMES = (
    ("GL4", "C1", "s"),
    ("TP25-R", "C4", "o"),
    ("Midpoint", "C2", "^"),
)

CASES = (
    ("pure_damping", r"$\Omega_{\rm L} t_{\rm s,0}=0$", r"$t/t_{s,0}$", 2.0),
    ("undamped_gyromotion", r"$\Omega_{\rm L} t_{\rm s,0}\to\infty$", r"$\Omega_{\rm L} t$", 10.0),
    ("damped_gyromotion", r"$\Omega_{\rm L} t_{\rm s,0}=5$", r"$t/t_{s,0}$", 2.0),
)

TREATMENTS = (
    ("Frozen", "C0", "o", 3),
    ("Picard", "C3", "^", 4),
)


def read_table(directory, kind):
    with (directory / f"dust_damped_gyromotion_{kind}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def column(rows, key):
    return [float(row[key]) for row in rows]


def legend_handles() -> list[Line2D]:
    handles = [Line2D([], [], color="black", linestyle="--", label="analytic")]
    handles.extend(
        Line2D([], [], color=color, marker=marker, markerfacecolor="none", linestyle="None", label=label)
        for label, color, marker in SCHEMES
    )
    return handles


def coefficient_treatment_legend_handles() -> tuple[Line2D, ...]:
    return tuple(
        Line2D([], [], color=color, marker=marker, markerfacecolor="none", linestyle="None", label="frozen" if label == "Frozen" else label)
        for label, color, marker, _ in TREATMENTS
    )


def make_figure(history, reference, output_dir) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.55), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.88, wspace=0.17)

    for ax, (case_tag, title, xlabel, xmax) in zip(axes, CASES):
        exact = [r for r in reference if r["case"] == case_tag]
        ax.plot(column(exact, "x_plot"), column(exact, "wx_norm"), "k--", zorder=2)
        for scheme, color, marker in SCHEMES:
            data = [r for r in history if r["case"] == case_tag and r["scheme"] == scheme]
            ax.plot(column(data, "x_plot"), column(data, "wx_norm"), color=color, marker=marker, linestyle="None", zorder=3)

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.0, xmax)

    axes[0].set_ylabel(r"$w_x/w_0$")
    axes[0].legend(handles=legend_handles(), loc="best")

    output_path = output_dir / OUTPUT_FILE
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def make_dynamic_trajectory_figure(history, reference, output_dir):
    fig, axes = plt.subplots(3, 2, figsize=(SINGLE_COLUMN_WIDTH, 5.35), sharex="row")
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.08, top=0.985, hspace=0.17, wspace=0.34)
    cases = (
        ("constant_charge", "GL4", r"$t_{\rm s}(W),\ \xi=1,\ |\Delta\boldsymbol{a}|=0$"),
        ("dynamic_charge", "GL4", r"$t_{\rm s}(W),\ \xi(W),\ |\Delta\boldsymbol{a}|=0$"),
        ("stiff", "T1A2", r"$t_{\rm s}(W),\ \xi=1,\ |\Delta\boldsymbol{a}|=10$"),
    )
    for row, (case, scheme, label) in enumerate(cases):
        reference_case = "damped_gyromotion" if case == "constant_charge" else case
        exact = [r for r in reference if r["case"] == reference_case]
        data = [r for r in history if r["case"] == case and r["scheme"] == scheme]
        for col, key in enumerate(("wx_norm", "xi" if case == "dynamic_charge" else "wy_norm")):
            ax = axes[row, col]
            ax.plot(column(exact, "x_plot"), column(exact, key), "k--", zorder=2)
            for treatment, color, marker, zorder in TREATMENTS:
                points = [r for r in data if r["treatment"] == treatment]
                ax.plot(column(points, "x_plot"), column(points, key), color=color, marker=marker,
                        markeredgewidth=TRAJECTORY_MARKER_SCALE * plt.rcParams["lines.markeredgewidth"],
                        markersize=TRAJECTORY_MARKER_SCALE * plt.rcParams["lines.markersize"],
                        linestyle="None", zorder=zorder)
            ax.set_xlim(0, float(exact[-1]["x_plot"]))
            ax.tick_params(labelsize=TRAJECTORY_TICK_SCALE * plt.rcParams["xtick.labelsize"],
                           pad=0, length=TRAJECTORY_TICK_SCALE * plt.rcParams["xtick.major.size"],
                           width=TRAJECTORY_TICK_SCALE * plt.rcParams["xtick.major.width"], labelbottom=True)
            ax.tick_params(axis="x", pad=TRAJECTORY_TICK_PAD)
            ax.set_xticks([0, 20, 40] if case == "stiff" else [0, 1, 2])
            ylabel = {"wx_norm": r"$w_x/w_0$", "wy_norm": r"$w_y/w_0$", "xi": r"$\xi$"}[key]
            ax.set_ylabel(ylabel, fontsize=TRAJECTORY_ANNOTATION_SIZE)
            ax.text(0.96, 0.65 if (row, col) == (2, 1) else 0.95, f"({chr(97 + 2 * row + col)})", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
        axes[row, 0].text(0.05, 0.95, label, transform=axes[row, 0].transAxes, va="top",
                          fontsize=7, bbox={"boxstyle": "round,pad=0.2", "facecolor": "0.92", "edgecolor": "none"})
    legend_style = dict(loc="upper left", bbox_to_anchor=(0.39, 0.69), fontsize=TRAJECTORY_ANNOTATION_SIZE)
    analytic = Line2D([], [], color="black", linestyle="--", label="analytic")
    axes[0, 0].legend(handles=[analytic, *coefficient_treatment_legend_handles()], **legend_style)
    axes[2, 0].set_yscale("log")
    axes[2, 1].set_yticks([-0.03, -0.02, -0.01, 0.0])
    axes[2, 1].yaxis.labelpad = 0
    axes[2, 0].legend(handles=[Line2D([], [], color="black", linestyle="--", label="reference")], **legend_style)
    for ax in axes[-1]:
        ax.set_xlabel(r"$t/t_{\rm s,0}$", fontsize=TRAJECTORY_ANNOTATION_SIZE)
    path = output_dir / DYNAMIC_TRAJECTORIES_OUTPUT_FILE
    fig.savefig(path)
    plt.close(fig)
    return path


def make_dynamic_error_figure(convergence, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_WIDTH, 5.15))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.09, top=0.99, hspace=0.29)
    for case, ax in (("damped_gyromotion", axes[0]), ("dynamic_charge", axes[0]), ("stiff", axes[1])):
        variable = case == "dynamic_charge"
        for treatment, color, marker, zorder in TREATMENTS:
            data = [r for r in convergence if r["case"] == case and r["treatment"] == treatment]
            ax.loglog(column(data, "dt_over_ts0"), column(data, "error"), color=color, marker=marker,
                      markerfacecolor=color if variable else "none", linestyle="--" if variable else "-", zorder=zorder)

    for ax, case, ylabel, label in (
        (axes[0], "damped_gyromotion", r"$e_w$", r"GL4, $|\Delta\boldsymbol{a}|=0$"),
        (axes[1], "stiff", r"$e_{w,\mathrm{terminal}}$", r"T1A2, $|\Delta\boldsymbol{a}|=10$"),
    ):
        ax.set_xlabel(r"$\Delta t/t_{\rm s,0}$")
        ax.set_ylabel(ylabel)
        ax.margins(y=0.05)
        ax.set_ylim(top=ax.get_ylim()[1] * 5)
        ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=8,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "0.92", "edgecolor": "none"})
        ticks = sorted({float(r["dt_over_ts0"]) for r in convergence if r["case"] == case})
        ax.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
        ax.set_xticks([], minor=True)
    treatments = axes[0].legend(handles=coefficient_treatment_legend_handles(), loc="center left")
    axes[0].add_artist(treatments)
    axes[0].legend(handles=[
        Line2D([], [], color="black", linestyle="-", label=r"$t_{\rm s}(W),\ \xi=1$"),
        Line2D([], [], color="black", linestyle="--", label=r"$t_{\rm s}(W),\ \xi(W)$"),
    ], loc="lower right")
    path = output_dir / "dust_dynamic_coefficient_errors.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd(), help="Directory containing the dust_damped_gyromotion CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Directory for the output PDF.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    history = read_table(data_dir, "history")
    reference = read_table(data_dir, "reference")
    outputs = (
        make_figure(history, reference, output_dir),
        make_dynamic_trajectory_figure(history, reference, output_dir),
        make_dynamic_error_figure(read_table(data_dir, "convergence"), output_dir),
    )
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
