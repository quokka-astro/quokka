#!/usr/bin/env python3
"""
plot_bphi_slicex_zmap.py

R-z maps of the signed toroidal field B_phi from the x = 0 slices (quokka.slice_x, DiagFramePlane normal to x),
averaged over the slices in each formation-time bin, in the layout of plot_bfield_zmap.py's zmap_bphi figure:

  <output>_<label>_slicex_zmap_bphi_<window>.png
  <output>_<label>_slicex_zmap_energy_<window>.png: E_tor = <B_phi^2>/8pi and E_pol = <B_R^2 + B_z^2>/8pi
  <output>_<label>_slicex_zmap_torpol_<window>.png: B_tor/B_pol = sqrt(E_tor/E_pol)

In the x = 0 plane R = |y| and B_phi = -B_x sign(y). Both sides of the axis (phi = +-90 deg) are put into the same
(R, z) bins, so each map is a two-azimuth average over the slices of the bin -- not the full azimuthal average of
plot_bfield_zmap.py (which needs 3D plotfiles); non-axisymmetric structure is not averaged out. Each bin is the
mean of B_phi over the slice pixels in it; the slice is read on a uniform grid at the coarsest level whose cells
are no larger than half the z bin. Quokka's B is Heaviside-Lorentz; it is shown in uG (x sqrt(4 pi) 1e6).

Per-slice sums are cached in <outdir>/<cache>, so reruns only read new slices.

Usage:
    python plot_bphi_slicex_zmap.py "~/Code/slices/slicex_9_plt*" --label 9 --outdir ~/Code/runs_analysis
"""

import argparse
import glob
import os
import re
import time

import numpy as np
import yt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm

SECONDS_PER_MYR = 3.15576e13
KPC = 3.085677581e21
PC = KPC / 1.0e3
T_ROT_MYR = 94.0
HL_TO_UG = np.sqrt(4.0 * np.pi) * 1.0e6


def is_complete(path, min_age_s=120.0):
    if not os.path.isfile(os.path.join(path, "Header")):
        return False
    newest = max(os.path.getmtime(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
    return time.time() - newest > min_age_s


def slice_sums(path, r_edges, z_edges):
    """Pixel count and sums of B_phi, B_phi^2/2 and (B_R^2 + B_z^2)/2 in (R, z) bins [4, nR, nz] for one x = 0 slice
    (B Heaviside-Lorentz, so B^2/2 is the energy density B_G^2/8pi in erg/cm^3)."""
    ds = yt.load(path, units_override={"length_unit": (1.0, "cm"), "time_unit": (1.0, "s"), "mass_unit": (1.0, "g")})
    # the plane's in-plane axes are the dataset's x (physical y) and y (physical z)
    lo, hi = ds.domain_left_edge.v, ds.domain_right_edge.v
    centre = 0.5 * (lo + hi)
    dz_bin = z_edges[1] - z_edges[0]
    level = ds.index.max_level
    for lev in range(ds.index.max_level + 1):
        if (hi[1] - lo[1]) / (ds.domain_dimensions[1] * 2**lev) <= 0.5 * dz_bin:
            level = lev
            break
    dx = (hi[:2] - lo[:2]) / (ds.domain_dimensions[:2] * 2**level)
    # read only |y| < R_max, |z| < z_max, snapped to the level's cells
    want_lo = centre[:2] - np.array([r_edges[-1], z_edges[-1]])
    want_hi = centre[:2] + np.array([r_edges[-1], z_edges[-1]])
    i0 = np.floor((want_lo - lo[:2]) / dx).astype(int)
    i1 = np.ceil((want_hi - lo[:2]) / dx).astype(int)
    left = np.array([lo[0] + i0[0] * dx[0], lo[1] + i0[1] * dx[1], lo[2]])
    dims = [int(i1[0] - i0[0]), int(i1[1] - i0[1]), 1]
    cg = ds.covering_grid(level, left, dims, fields=[("boxlib", f"{k}-BField") for k in "xyz"])
    Bx, By, Bz = (cg[("boxlib", f"{k}-BField")].v[:, :, 0] for k in "xyz")  # [n_y, n_z]
    y = left[0] + (np.arange(dims[0]) + 0.5) * dx[0] - centre[0]
    z = left[1] + (np.arange(dims[1]) + 0.5) * dx[1] - centre[1]
    Bphi = -Bx * np.sign(y)[:, None]
    R = np.broadcast_to(np.abs(y)[:, None], Bphi.shape)
    Z = np.broadcast_to(z[None, :], Bphi.shape)
    ok = (R < r_edges[-1]) & (np.abs(Z) < z_edges[-1])
    cnt, _, _ = np.histogram2d(R[ok], Z[ok], bins=[r_edges, z_edges])
    tot = [np.histogram2d(R[ok], Z[ok], bins=[r_edges, z_edges], weights=w[ok])[0]
           for w in (Bphi, 0.5 * Bphi**2, 0.5 * (By**2 + Bz**2))]  # B_R = B_y sign(y), so B_R^2 = B_y^2
    return float(ds.current_time.v), np.stack([cnt] + tot), level


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slices", help="Glob for the x slices, e.g. '~/Code/slices/slicex_9_plt*' (quote it)")
    parser.add_argument("--outdir", default=".", help="Directory for the figure and the cache")
    parser.add_argument("--label", default="", help="Run label for titles and filenames")
    parser.add_argument("-o", "--output", default="bfield_tor_pol", help="Output basename (default bfield_tor_pol)")
    parser.add_argument("--rmax-kpc", type=float, default=10.0)
    parser.add_argument("--zmax-kpc", type=float, default=1.0)
    parser.add_argument("--dr-pc", type=float, default=100.0)
    parser.add_argument("--dz-pc", type=float, default=20.0)
    parser.add_argument("--tbins-trot", default="1.0,1.2,1.4,1.6,1.8,2.0", help="Formation-time bin edges [t_rot]")
    parser.add_argument("--vmax-ug", type=float, default=None, help="Colour limit [uG] (default: 99th percentile of |B_phi|)")
    parser.add_argument("--linthresh-ug", type=float, default=None, help="Linear below this [uG] (default vmax / 1000)")
    parser.add_argument("--evmin", type=float, default=1e-18, help="Energy colour scale minimum [erg/cm^3]")
    parser.add_argument("--evmax", type=float, default=1e-12, help="Energy colour scale maximum [erg/cm^3]")
    parser.add_argument("--ratio-max", type=float, default=30.0, help="B_tor/B_pol colour range is 1/ratio_max to ratio_max")
    args = parser.parse_args()

    yt.set_log_level("error")
    r_edges = np.arange(0.0, args.rmax_kpc * KPC + 0.5 * args.dr_pc * PC, args.dr_pc * PC)
    z_edges = np.arange(-args.zmax_kpc * KPC, args.zmax_kpc * KPC + 0.5 * args.dz_pc * PC, args.dz_pc * PC)
    tbins = [float(t) for t in args.tbins_trot.split(",")]
    label = f"_{args.label}" if args.label else ""
    cache_dir = os.path.join(args.outdir, f"slicex_bfield_cache{label}_R{args.rmax_kpc:g}_z{args.zmax_kpc:g}_dR{args.dr_pc:g}_dz{args.dz_pc:g}")
    os.makedirs(cache_dir, exist_ok=True)

    paths = sorted(p for p in glob.glob(os.path.expanduser(args.slices)) if re.search(r"plt\d+$", p))
    for p in paths:
        cache = os.path.join(cache_dir, re.search(r"plt(\d+)$", p).group(1) + ".npz")
        if os.path.isfile(cache):
            continue
        if not is_complete(p):
            print(f"Skipping {p}: still being written")
            continue
        t, sums, level = slice_sums(p, r_edges, z_edges)
        np.savez(cache, time=t, sums=sums, level=level)
        print(f"  {os.path.basename(p)}: t = {t / SECONDS_PER_MYR:.1f} Myr (level {level})", flush=True)

    snaps = sorted([(float(s["time"]) / SECONDS_PER_MYR / T_ROT_MYR, s["sums"]) for s in
                    (np.load(f) for f in glob.glob(os.path.join(cache_dir, "*.npz")))], key=lambda ts: ts[0])
    snaps = [(t, s) for i, (t, s) in enumerate(snaps) if t > 0 and (i == 0 or t - snaps[i - 1][0] > 0.01 / T_ROT_MYR)]
    rows, erows = [], []
    for lo, hi in zip(tbins[:-1], tbins[1:]):
        members = [s for t, s in snaps if lo <= t < hi]
        if members:
            tot = np.sum(members, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = np.where(tot[0] > 0, tot[1] / tot[0], np.nan) * HL_TO_UG
            with np.errstate(invalid="ignore", divide="ignore"):
                et = np.where(tot[0] > 0, tot[2] / tot[0], np.nan)
                ep = np.where(tot[0] > 0, tot[3] / tot[0], np.nan)
            rows.append((lo, hi, len(members), b.T))
            erows.append((lo, hi, len(members), et.T, ep.T))
        else:
            rows.append((lo, hi, 0, None))
            erows.append((lo, hi, 0, None, None))
    filled = [b for (_, _, n, b) in rows if n > 0]
    if not filled:
        print(f"No slices in {tbins[0]:g}-{tbins[-1]:g} t_rot (have {snaps[0][0]:.2f}-{snaps[-1][0]:.2f} t_rot)" if snaps else "No slices")
        return
    vmax = args.vmax_ug or float(np.nanpercentile(np.abs(np.concatenate([b.ravel() for b in filled])), 99))
    linthresh = args.linthresh_ug or vmax / 1.0e3

    R_kpc, z_pc = r_edges / KPC, z_edges / PC
    Rc, zc = 0.5 * (R_kpc[1:] + R_kpc[:-1]), 0.5 * (z_pc[1:] + z_pc[:-1])
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.6")
    norm = SymLogNorm(linthresh=linthresh, linscale=0.5, vmin=-vmax, vmax=vmax, base=10)
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, 1, figsize=(11, 2.6 * nrows + 1.2), sharex=True, sharey=True, squeeze=False)
    for (lo, hi, n, b), ax in zip(rows, axes[:, 0]):
        if n == 0:
            ax.text(0.5, 0.5, "no slices", transform=ax.transAxes, ha="center", va="center", color="0.4", fontsize=12)
            ax.set_xlim(R_kpc[0], R_kpc[-1])
            ax.set_ylim(z_pc[0], z_pc[-1])
        else:
            ax.pcolormesh(R_kpc, z_pc, np.ma.masked_invalid(b), cmap=cmap, norm=norm, shading="flat")
            strong = np.where(np.abs(b) > 0.1 * linthresh, b, np.nan)  # skip nearly field-free bins
            if np.nanmin(strong) < 0 < np.nanmax(strong):
                ax.contour(Rc, zc, np.ma.masked_invalid(strong), levels=[0.0], colors="k", linewidths=0.6)
        ax.text(0.01, 0.95, rf"{lo:g}-{hi:g} $t_{{\rm rot}}$ ({n} slices)", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=2))
        ax.set_ylabel("z [pc]")
    axes[-1, 0].set_xlabel("R = |y| [kpc]")
    fig.suptitle(f"{args.label or 'run'}: toroidal field with sign from the x = 0 slices (both sides, phi = +-90 deg) by formation "
                 f"time, black: sign change\nmean over slice pixels, dR = {args.dr_pc:g} pc, dz = {args.dz_pc:g} pc; grey: no pixels",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.86, 1.0 - 0.5 / fig.get_figheight()))
    cax = fig.add_axes((0.88, 0.1, 0.035, 0.8))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label=rf"$B_\phi$ [$\mu$G] (red: $B_\phi > 0$, blue: $B_\phi < 0$; linear below {linthresh:.1g})")
    out = os.path.join(args.outdir, f"{args.output}{label}_slicex_zmap_bphi_trot{tbins[0]:g}-{tbins[-1]:g}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # energy maps: E_tor = <B_phi^2>/8pi (left), E_pol = <B_R^2 + B_z^2>/8pi (right), two-azimuth means over the bin's slices
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("0.6")
    norm = LogNorm(vmin=args.evmin, vmax=args.evmax)
    fig, axes = plt.subplots(nrows, 2, figsize=(17, 2.6 * nrows + 1.2), sharex=True, sharey=True, squeeze=False)
    for (lo, hi, n, et, ep), ax_row in zip(erows, axes):
        for ax, E, name in zip(ax_row, (et, ep), (r"$E_{\rm tor}$", r"$E_{\rm pol}$")):
            if n == 0:
                ax.text(0.5, 0.5, "no slices", transform=ax.transAxes, ha="center", va="center", color="0.4", fontsize=12)
                ax.set_xlim(R_kpc[0], R_kpc[-1])
                ax.set_ylim(z_pc[0], z_pc[-1])
            else:
                ax.pcolormesh(R_kpc, z_pc, np.ma.masked_invalid(E), cmap=cmap, norm=norm, shading="flat")
            ax.text(0.01, 0.95, rf"{name}, {lo:g}-{hi:g} $t_{{\rm rot}}$ ({n} slices)", transform=ax.transAxes, ha="left",
                    va="top", fontsize=9, bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=2))
        ax_row[0].set_ylabel("z [pc]")
    for ax in axes[-1]:
        ax.set_xlabel("R = |y| [kpc]")
    fig.suptitle(f"{args.label or 'run'}: toroidal (left) and poloidal (right) magnetic energy density from the x = 0 slices "
                 f"(both sides, phi = +-90 deg) by formation time\nmean over slice pixels, dR = {args.dr_pc:g} pc, "
                 f"dz = {args.dz_pc:g} pc; grey: no pixels", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 1.0 - 0.5 / fig.get_figheight()))
    cax = fig.add_axes((0.92, 0.1, 0.02, 0.8))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both",
                 label=r"magnetic energy density $\langle B^2\rangle/8\pi$ [erg cm$^{-3}$]")
    out = os.path.join(args.outdir, f"{args.output}{label}_slicex_zmap_energy_trot{tbins[0]:g}-{tbins[-1]:g}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # toroidal-to-poloidal ratio B_tor/B_pol = sqrt(E_tor/E_pol) (ratio of the bin means), log scale centred on 1
    cmap = plt.get_cmap("PuOr_r").copy()
    cmap.set_bad("0.6")
    norm = LogNorm(vmin=1.0 / args.ratio_max, vmax=args.ratio_max)
    fig, axes = plt.subplots(nrows, 1, figsize=(11, 2.6 * nrows + 1.2), sharex=True, sharey=True, squeeze=False)
    for (lo, hi, n, et, ep), ax in zip(erows, axes[:, 0]):
        if n == 0:
            ax.text(0.5, 0.5, "no slices", transform=ax.transAxes, ha="center", va="center", color="0.4", fontsize=12)
            ax.set_xlim(R_kpc[0], R_kpc[-1])
            ax.set_ylim(z_pc[0], z_pc[-1])
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                q = np.sqrt(et / ep)
            q = np.where(et + ep > args.evmin, q, np.nan)  # grey where there is almost no field
            ax.pcolormesh(R_kpc, z_pc, np.ma.masked_invalid(q), cmap=cmap, norm=norm, shading="flat")
            ax.contour(Rc, zc, np.ma.masked_invalid(q), levels=[1.0], colors="k", linewidths=0.5)
        ax.text(0.01, 0.95, rf"{lo:g}-{hi:g} $t_{{\rm rot}}$ ({n} slices)", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=2))
        ax.set_ylabel("z [pc]")
    axes[-1, 0].set_xlabel("R = |y| [kpc]")
    fig.suptitle(f"{args.label or 'run'}: $B_{{\\rm tor}}/B_{{\\rm pol}} = (E_{{\\rm tor}}/E_{{\\rm pol}})^{{1/2}}$ from the x = 0 slices "
                 f"by formation time, black: ratio = 1\ndR = {args.dr_pc:g} pc, dz = {args.dz_pc:g} pc; grey: no pixels or "
                 f"E_tor + E_pol < {args.evmin:g} erg/cm$^3$", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.86, 1.0 - 0.5 / fig.get_figheight()))
    cax = fig.add_axes((0.88, 0.1, 0.035, 0.8))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both",
                 label=r"$B_{\rm tor}/B_{\rm pol}$ (orange: toroidal dominates)")
    out = os.path.join(args.outdir, f"{args.output}{label}_slicex_zmap_torpol_trot{tbins[0]:g}-{tbins[-1]:g}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
