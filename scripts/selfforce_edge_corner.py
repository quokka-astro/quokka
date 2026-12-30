#!/usr/bin/env python3
"""Measure how far the planar self-force table fails at a coarse/fine edge and corner.

The table describes one planar interface, and the runtime adds the contributions of all the
interfaces it finds along the three axes.  This script compares that sum with the exact
self-force (one solve per position, mode "probe") for three refined regions:

    plane    x >= 0                  control: the residual is the noise floor
    edge     x, y >= 0               convex edge along z
    corner   x, y, z >= 0            convex corner at the origin

The domain is periodic, so the opposite interfaces of each region are 32 fine cells away.
Concave edges and corners need a refined region that is not a box and are not covered.

Every geometry is repeated with amr.max_grid_size = 32, 16 and 8, to check that the self-force
depends on the shape of the refined region and not on how it is split into boxes.

Offsets are in cells of the particle's own level; accelerations are quoted relative to
A_PHYS = G m / (8 h)^2, the mutual acceleration in the BinaryOrbitCIC tests.

Usage (from the repository root, after building BinaryOrbitCIC in build/3d):
    python3 scripts/selfforce_edge_corner.py [output.npz]
"""

import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfforce_kernel_gen as gen  # noqa: E402
from selfforce_probe import run_probe  # noqa: E402

A_PHYS = gen.G * gen.MASS / (8.0 * gen.HF) ** 2
HALF = gen.BOX / 2
MAX_GRID_SIZES = [32, 16, 8]
OFFSETS = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
TANGENTIAL = [0.5, 1.0, 1.3]  # offsets along the edge (and in the face); 1.3 is not a table node

# Lower corner of the refined box; the upper corner is always the upper domain corner.
BOX_LO = {
    "plane": (0.0, -HALF, -HALF),
    "edge": (0.0, 0.0, -HALF),
    "corner": (0.0, 0.0, 0.0),
}
N_NORMAL = {"plane": 1, "edge": 2, "corner": 3}


def positions(geom, side):
    """Offsets (N,3) in own-level cells.  Exchange symmetry between normals is used."""
    n = N_NORMAL[geom]
    vals = OFFSETS if side == "fine" else sorted([-v for v in OFFSETS] + OFFSETS)
    normals = [c for c in itertools.combinations_with_replacement(vals, n) if side == "fine" or min(c) < 0]
    if n == 3:
        return np.array(normals)
    tang = itertools.product(TANGENTIAL, repeat=3 - n)
    return np.array([c + t for c, t in itertools.product(normals, list(tang))])


def probe(geom, pos, max_grid_size, tag):
    lo = " ".join(f"{v:.17e}" for v in BOX_LO[geom])
    extra = gen.CALIB_BC + [
        f"problem.refine_box_lo={lo}",
        f"problem.refine_box_hi={HALF:.17e} {HALF:.17e} {HALF:.17e}",
        f"amr.max_grid_size={max_grid_size}",
    ]
    meta, exact = run_probe(pos, extra=extra, nproc=1, tag=tag)
    if meta["finest_level"] != 1:
        raise RuntimeError(f"{tag}: expected one refined level, got finest_level = {meta['finest_level']}")
    return exact, meta["kernel"]


def worst_by_distance(dist, err, force):
    """Print, for each distance, the worst residual and its size relative to the local force."""
    print(f'    {"distance":>8s} {"N":>4s} {"|residual|/a_phys":>18s} {"|residual|/|a_exact|":>21s}')
    for d in np.unique(dist):
        i = np.flatnonzero(dist == d)
        w = i[np.argmax(err[i])]
        print(f"    {d:8.2f} {len(i):4d} {err[w] / A_PHYS:18.3e} {err[w] / force[w]:21.3e}")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "selfforce_edge_corner.npz"

    jobs = {}
    offs = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for geom, side in itertools.product(BOX_LO, ("fine", "coarse")):
            offs[geom, side] = positions(geom, side)
            pos = offs[geom, side] * (gen.HF if side == "fine" else gen.HC)
            for mgs in MAX_GRID_SIZES:
                jobs[geom, side, mgs] = pool.submit(probe, geom, pos, mgs, f"ec_{geom}_{side}_{mgs}")
        # The edge residual at the corner positions, once per edge that meets at the corner.
        # The refined edge lies along z, so rotate each edge direction d onto z.
        cpos = offs["corner", "fine"] * gen.HF
        for d in range(3):
            perm = [(d + 1) % 3, (d + 2) % 3, d]
            jobs["rot", d] = pool.submit(probe, "edge", cpos[:, perm], 32, f"ec_rot_{d}")
        res = {k: j.result() for k, j in jobs.items()}

    save = {"a_phys": A_PHYS}
    for (geom, side), o in offs.items():
        exact, table = res[geom, side, 32]
        err = np.linalg.norm(exact - table, axis=1)
        force = np.linalg.norm(exact, axis=1)
        split = max(np.abs(res[geom, side, m][0] - exact).max() for m in MAX_GRID_SIZES[1:])
        save[f"{geom}_{side}_offset"] = o
        save[f"{geom}_{side}_exact"] = exact
        save[f"{geom}_{side}_table"] = table

        print(f"\n{geom}, {side} side: {len(o)} positions")
        print(f"  largest change with max_grid_size: {split / A_PHYS:.2e} a_phys")
        # Distance is the largest normal offset, so (d, d) is at distance d from an edge.
        print("  exact - sum of faces, worst case at each distance (largest normal offset):")
        worst_by_distance(np.abs(o[:, : N_NORMAL[geom]]).max(axis=1), err, force)
        if geom != "plane":
            print("  on the diagonal:")
            n = N_NORMAL[geom]
            diag = np.flatnonzero(np.all(o[:, :n] == o[:, :1], axis=1) & (n == 3 or o[:, 2] == 0.5))
            worst_by_distance(np.abs(o[diag, 0]), err[diag], force[diag])

    # What a corner table must hold once faces and edges are both accounted for.
    exact, table = res["corner", "fine", 32]
    left = exact - table
    for d in range(3):
        perm = [(d + 1) % 3, (d + 2) % 3, d]
        e, t = res["rot", d]
        left[:, perm] -= e - t
    save["corner_fine_minus_faces_and_edges"] = left
    o = offs["corner", "fine"]
    print("\ncorner, fine side: exact - faces - measured edge corrections:")
    worst_by_distance(o.max(axis=1), np.linalg.norm(left, axis=1), np.linalg.norm(exact, axis=1))

    np.savez(out, **save)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
