#!/usr/bin/env python3
"""Compare the run-time self-force lookup with the exact self-force at random positions.

The positions are not those of the calibration, and the lookup is the C++ one, evaluated by
gravity_self_force_mode = "probe".  Half of the offsets are drawn close to each face and half
over a wider range, so that positions close to one face and far from another are included.

Usage (from the repository root, after building BinaryOrbitCIC in build/3d):
    python3 scripts/selfforce_edge_corner_check.py [N]       N positions per case (default 400)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfforce_kernel_gen as gen  # noqa: E402
from selfforce_edge_corner_gen import HALF, solve  # noqa: E402

K_PHYS = {"fine": 1.0 / 64.0, "coarse": 4.0 / 64.0}  # A_PHYS = G m / (8 h_fine)^2 in units of G m / h^2


def refine_box(lo, hi):
    return ["problem.refine_box_lo=" + " ".join(f"{v:.17e}" for v in lo), "problem.refine_box_hi=" + " ".join(f"{v:.17e}" for v in hi)]


BIG = 2 * HALF
THIN = 8 * gen.HF
# name: (normals, refined box, other arguments, distance between opposite x faces in fine cells)
CASES = {
    "edge": (2, (0, 0, -HALF), (HALF,) * 3, []),
    "corner": (3, (0, 0, 0), (HALF,) * 3, []),
    "corner of an isolated box in a domain twice as large": (
        3,
        (0, 0, 0),
        (HALF,) * 3,
        [f"geometry.prob_lo={-BIG} {-BIG} {-BIG}", f"geometry.prob_hi={BIG} {BIG} {BIG}", "amr.n_cell=64 64 64"],
    ),
    "corner of a box 8 fine cells thick in x": (3, (0, 0, 0), (THIN, HALF, HALF), []),
}


def offsets(rng, n, side, n_normal):
    near = rng.uniform(-2.0 if side == "coarse" else 0.0, 2.0, (4 * n, 3))
    wide = rng.uniform(-6.0 if side == "coarse" else 0.0, 6.0 if side == "coarse" else 9.0, (4 * n, 3))
    U = np.where(rng.random((4 * n, 3)) < 0.5, near, wide)
    if side == "coarse":
        U = U[U[:, :n_normal].min(axis=1) < 0]
    return U[:n]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rng = np.random.default_rng(20261231)
    for name, (n_normal, lo, hi, extra) in CASES.items():
        for side in ("fine", "coarse"):
            U = offsets(rng, n, side, n_normal)
            if hi[0] == THIN:
                if side == "fine":
                    U[:, 0] = np.mod(U[:, 0], 8.0)
            exact, table = solve("corner", side, U, tag="eccheck", extra=refine_box(lo, hi) + extra)
            err = np.linalg.norm(exact - table, axis=1) / K_PHYS[side]
            w = np.argmax(err)
            print(f"{name}, {side} side: {len(U)} positions")
            print(f"    error / a_phys: worst {err[w]:.1e} at U = {np.round(U[w], 2)}, median {np.median(err):.1e}")
            dist = np.abs(U[:, :n_normal])
            m = (dist.min(axis=1) < 0.5) & (dist.max(axis=1) > 4.0)
            print(f"    within 0.5 cells of one face and more than 4 from another: {m.sum()} positions, worst {err[m].max():.1e}")


if __name__ == "__main__":
    main()
