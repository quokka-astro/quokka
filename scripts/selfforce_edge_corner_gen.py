#!/usr/bin/env python3
"""Generate the edge and corner corrections to the planar self-force table.

The planar table (selfforce_kernel_gen.py) describes one flat coarse/fine face.  Where two or
three faces of a refined box meet, the sum of the face contributions is not the exact
self-force.  This script tabulates what is missing:

    edge table   = exact - faces             (refined region x, y >= 0)
    corner table = exact - faces - edges     (refined region x, y, z >= 0)

Conventions, which src/gravity/self_force_kernel.hpp must follow exactly:

  * U_i is the distance from face i in own-level cells, positive into the refined box;
    q_i = floor(U_i - 1/2) and w_i = U_i - 1/2 - q_i.
  * Exchanging the normals is a symmetry, so only pieces with q_1 <= q_2 <= q_3 are stored and
    the force components follow the same order.  An edge block adds the direction along the
    edge as its last index and last component, with the parity class and folding of the
    planar table.
  * For a coarse particle a face counts only if every other normal has q >= 0, and an edge
    only if the third normal has q >= 0.  Within one piece the exact force is one polynomial,
    and this rule makes the sum of faces one polynomial too, so that their difference is
    reproduced exactly by three nodes per direction.
  * On the coarse side a piece with every q >= 0 cannot be reached; it is stored as zeros.

Pieces with q = -1 straddle a face, and a particle can only be probed on its own side.  The
polynomial is fitted there and extrapolated across, which amplifies solver noise, so the solves
use a tight Poisson tolerance.

Run from the repository root after `quokka build -d 3d BinaryOrbitCIC`; takes under a minute.
The planar table must exist and is not modified.
"""

import io
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfforce_kernel_gen as gen  # noqa: E402
from selfforce_probe import run_probe  # noqa: E402
from selfforce_tables import write_table  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HALF = gen.BOX / 2
NPROC = 8
TIGHT = ["poisson_reltol=1e-11", "poisson_abstol=1e-11"]
N_NORMAL = {"edge": 2, "corner": 3}
BOX_LO = {"edge": (0.0, 0.0, -HALF), "corner": (0.0, 0.0, 0.0)}

# Range of q spanned by each table.
RANGE = {
    ("edge", "fine"): (-1, 5),
    ("corner", "fine"): (-1, 4),
    ("edge", "coarse"): (-4, 3),
    ("corner", "coarse"): (-3, 2),
}

_raw = np.load(os.path.join(HERE, "selfforce_kernel_raw.npz"))
FACE = {
    "fine": _raw["fine"].reshape(len(gen.NF_QN), 2, 2, 3, 3, 3, 3),
    "coarse": _raw["coarse"].reshape(len(gen.NC_QN), 1, 1, 3, 3, 3, 3),
}
FACE_QN = {"fine": gen.NF_QN, "coarse": gen.NC_QN}


def cell_size(side):
    return gen.HF if side == "fine" else gen.HC


def lagrange(nodes, w):
    return np.array([np.prod([(w - nodes[j]) / (nodes[i] - nodes[j]) for j in range(3) if j != i]) for i in range(3)])


def basis_n(w):
    return lagrange(gen.NODES_N, w)


def basis_t(w):
    return lagrange(gen.NODES_T, w)


def tangential(u, side):
    """Parity class, folded weight and reflection sign for an offset u along a face or edge."""
    q = int(np.floor(u - 0.5 + 1e-12))
    w, sign = u - 0.5 - q, 1.0
    if w > 0.5 + 1e-12:
        w, sign = 1.0 - w, -1.0
    return ((q + 1) & 1 if side == "fine" else 0), w, sign


def faces(q, w, U, side):
    """Sum of the planar kernels over the first len(q) directions, by the rule above."""
    K = np.zeros(3)
    n = len(q)
    for d in range(n):
        if side == "coarse" and any(q[j] < 0 for j in range(n) if j != d):
            continue
        if not FACE_QN[side][0] <= q[d] <= FACE_QN[side][-1]:
            continue
        t1, t2 = (d + 1) % 3, (d + 2) % 3
        p1, w1, s1 = tangential(U[t1], side)
        p2, w2, s2 = tangential(U[t2], side)
        block = FACE[side][q[d] - FACE_QN[side][0], p1, p2]
        K[[d, t1, t2]] += np.einsum("a,b,c,abcd->d", basis_n(w[d]), basis_t(w1), basis_t(w2), block) * [1.0, s1, s2]
    return K


def edges(q, w, U, side, table):
    """Sum of the tabulated edge corrections at a corner."""
    lo, hi = RANGE["edge", side]
    K = np.zeros(3)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        k = 3 - i - j
        if side == "coarse" and q[k] < 0:
            continue
        a, b = (i, j) if q[i] <= q[j] else (j, i)
        if q[a] < lo or q[b] > hi or (side == "coarse" and q[a] >= 0):
            continue
        p, wt, s = tangential(U[k], side)
        block = table[q[a], q[b], p]
        K[[a, b, k]] += np.einsum("a,b,c,abcd->d", basis_n(w[a]), basis_n(w[b]), basis_t(wt), block) * [1.0, 1.0, s]
    return K


def probe_weights(q, side):
    """Normal weights at which the piece q can be probed on the particle's own side."""
    if side == "fine":
        return list(itertools.product(*[gen.NF_QN_M1_PROBE if x == -1 else gen.NODES_N for x in q]))
    if min(q) <= -2:  # outside the box whatever the other weights are
        return list(itertools.product(gen.NODES_N, repeat=len(q)))
    straddle = [x == -1 for x in q]
    if sum(straddle) == 1:
        nodes = gen.NC_QN_M1_PROBE
    else:
        nodes = [0.0, 0.25, 0.4, 0.75, 1.0]
    grid = itertools.product(*[nodes if s else gen.NODES_N for s in straddle])
    return [w for w in grid if any(s and x < 0.5 for s, x in zip(straddle, w))]


def requests(kind, side):
    """List of (q, parity, w, tangential node, U)."""
    out = []
    lo, hi = RANGE[kind, side]
    for q in itertools.combinations_with_replacement(range(lo, hi + 1), N_NORMAL[kind]):
        if side == "coarse" and q[0] >= 0:
            continue
        for w in probe_weights(q, side):
            U = tuple(a + 0.5 + b for a, b in zip(q, w))
            if kind == "corner":
                out.append((q, 0, w, 0, U))
                continue
            for parity in (0, 1) if side == "fine" else (0,):
                for c, wt in enumerate(gen.NODES_T):
                    out.append((q, parity, w, c, U + (parity - 1 + 0.5 + wt,)))
    return out


def solve(kind, side, U, tag="ecgen", extra=()):
    """Exact self-force and C++ table value, as K = a h^2 / (G m), at the offsets U."""
    h = cell_size(side)
    args = gen.CALIB_BC + TIGHT + [
        "problem.refine_box_lo=" + " ".join(f"{v:.17e}" for v in BOX_LO[kind]),
        f"problem.refine_box_hi={HALF:.17e} {HALF:.17e} {HALF:.17e}",
    ] + list(extra)
    chunks = [c for c in np.array_split(np.asarray(U) * h, NPROC) if len(c)]
    with ThreadPoolExecutor(NPROC) as pool:
        runs = list(pool.map(lambda c: run_probe(c[1], extra=args, nproc=1, tag=f"{tag}_{kind}_{side}_{c[0]}"), enumerate(chunks)))
    for meta, _ in runs:
        if meta["finest_level"] != 1 or abs(meta["dx_fine"] / gen.HF - 1) > 1e-12 or abs(meta["m"] / gen.MASS - 1) > 1e-12:
            raise RuntimeError(f"unexpected calibration set-up: {meta}")
    unit = h**2 / (gen.G * gen.MASS)
    return np.concatenate([a for _, a in runs]) * unit, np.concatenate([m["kernel"] for m, _ in runs]) * unit


def build(kind, side, edge_table=None):
    reqs = requests(kind, side)
    points = sorted({r[4] for r in reqs})
    exact = dict(zip(points, solve(kind, side, points)[0]))
    print(f"{kind}, {side} side: {len(points)} solves")

    groups = {}
    for q, parity, w, c, U in reqs:
        K = exact[U] - faces(q, w, U, side)
        if kind == "corner":
            K = K - edges(q, w, U, side, edge_table)
        groups.setdefault((q, parity, c), []).append((w, K))

    n = N_NORMAL[kind]
    table = {}
    for (q, parity, c), samples in groups.items():
        rows = []
        for w, _ in samples:
            row = np.ones(1)
            for x in w:
                row = np.outer(row, basis_n(x)).ravel()
            rows.append(row)
        coef, _, rank, _ = np.linalg.lstsq(np.array(rows), np.array([K for _, K in samples]), rcond=None)
        if rank != 3**n:
            raise RuntimeError(f"{kind} {side} piece {q}: probe points do not determine the polynomial")
        if kind == "corner":
            table[q] = coef.reshape(3, 3, 3, 3)
        else:
            table.setdefault((*q, parity), np.zeros((3, 3, 3, 3)))[:, :, c] = coef.reshape(3, 3, 3)
    return table


def flatten(kind, side, table):
    """Pieces in the order of the C++ index: last normal slowest, first normal fastest."""
    lo, hi = RANGE[kind, side]
    zero = np.zeros((3, 3, 3, 3))
    out = []
    if kind == "edge":
        for q2 in range(lo, hi + 1):
            for q1 in range(lo, q2 + 1):
                for parity in (0, 1) if side == "fine" else (0,):
                    out.append(table.get((q1, q2, parity), zero))
    else:
        for q3 in range(lo, hi + 1):
            for q2 in range(lo, q3 + 1):
                for q1 in range(lo, q2 + 1):
                    out.append(table.get((q1, q2, q3), zero))
    return np.array(out).ravel()


def write_header(tables):
    with io.StringIO() as f:
        f.write("""// GENERATED FILE -- do not edit by hand.
// Regenerate with: python3 scripts/selfforce_edge_corner_gen.py  (see that script for the method
// and the index conventions).
//
// Corrections to the planar self-force kernel where two (edge) or three (corner) faces of a
// refined box meet, as K = a h^2 / (G m) with h the cell size of the particle's own level.
//   edge   = exact - faces            corner = exact - faces - edges
// Pieces are stored for q1 <= q2 <= q3 only, with the components in the same order.
//
// Calibrated for gravity_coarse_fine_order = 3 and a refinement ratio of 2.

#ifndef SELF_FORCE_EDGE_CORNER_DATA_HPP_
#define SELF_FORCE_EDGE_CORNER_DATA_HPP_

#include <array>

#include "AMReX_REAL.H"

namespace quokka::SelfForceKernel
{
""")
        for (kind, side) in tables:
            lo, hi = RANGE[kind, side]
            f.write(f"constexpr int {side}_{kind}_q_lo = {lo};\nconstexpr int {side}_{kind}_q_hi = {hi};\n")
        f.write("""
// With a <= b <= c the offsets of q from q_lo, the blocks of 27 nodes x 3 components are
//   edge   block = (b (b + 1) / 2 + a) * n_parity + parity         (n_parity = 2 fine, 1 coarse)
//   corner block = c (c + 1) (c + 2) / 6 + b (b + 1) / 2 + a
""")
        for (kind, side), vals in tables.items():
            f.write(f"constexpr std::array<amrex::Real, {len(vals)}> {side}_{kind}_table = {{\n")
            for i in range(0, len(vals), 6):
                f.write("    " + " ".join(f"{v:+.12e}," for v in vals[i : i + 6]) + "\n")
            f.write("};\n\n")
        f.write("} // namespace quokka::SelfForceKernel\n\n#endif // SELF_FORCE_EDGE_CORNER_DATA_HPP_\n")
        write_table("self_force_edge_corner_data.hpp", f.getvalue())
    print(f"{sum(len(v) for v in tables.values())} reals")


def main():
    tables = {}
    for side in ("fine", "coarse"):
        edge = build("edge", side)
        corner = build("corner", side, edge)
        tables["edge", side] = flatten("edge", side, edge)
        tables["corner", side] = flatten("corner", side, corner)
    write_header(tables)


if __name__ == "__main__":
    main()
