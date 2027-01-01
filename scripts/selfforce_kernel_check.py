#!/usr/bin/env python3
"""Validate the tabulated self-force kernel against fresh exact probes.

Reimplements the runtime lookup (index arithmetic, tangential folding, Lagrange
reconstruction) in Python and compares it with directly measured exact self-forces at random
positions that were not used to build the table.  This checks the whole scheme -- the claimed
polynomial exactness, the tangential period and reflection symmetries, and the index algebra --
before any of it is written in C++.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfforce_probe import run_probe  # noqa: E402
import selfforce_kernel_gen as gen  # noqa: E402

G = gen.G
PLO = gen.PLO
HC = gen.HC
HF = gen.HF
MASS = gen.MASS

RAW = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selfforce_kernel_raw.npz'))
FINE = RAW['fine'].reshape(len(gen.NF_QN), 2, 2, 3, 3, 3, 3)
COARSE = RAW['coarse'].reshape(len(gen.NC_QN), 3, 3, 3, 3)


def lag(nodes, w):
    n = np.asarray(nodes, dtype=float)
    out = np.ones(3)
    for i in range(3):
        for j in range(3):
            if i != j:
                out[i] *= (w - n[j]) / (n[i] - n[j])
    return out


def lookup(pos, side):
    """Kernel for a particle at pos, with the refined region at x >= 0.

    side='fine'  -> particle on level 1 (x > 0); side='coarse' -> particle on level 0 (x < 0).
    Returns the acceleration in cm/s^2.
    """
    h = HF if side == 'fine' else HC
    iface = gen.I_F0 if side == 'fine' else gen.I_C0

    # normal direction (x), fine region on the + side
    U = (pos[0] - PLO) / h - iface
    i0n = int(np.floor(U - 0.5))
    wn = U - 0.5 - i0n
    qn = i0n

    # tangential directions
    qt = []
    wt = []
    sgn = []
    for d in (1, 2):
        V = (pos[d] - PLO) / h
        i0 = int(np.floor(V - 0.5))
        w = V - 0.5 - i0
        if w > 0.5:
            w = 1.0 - w
            sgn.append(-1.0)
        else:
            sgn.append(1.0)
        wt.append(w)
        qt.append((i0 + 1) & 1 if side == 'fine' else 0)

    if side == 'fine':
        if not (gen.NF_QN[0] <= qn <= gen.NF_QN[-1]):
            return np.zeros(3)
        blk = FINE[qn - gen.NF_QN[0], qt[0], qt[1]]
    else:
        if not (gen.NC_QN[0] <= qn <= gen.NC_QN[-1]):
            return np.zeros(3)
        blk = COARSE[qn - gen.NC_QN[0]]

    Ln = lag(gen.NODES_N, wn)
    L1 = lag(gen.NODES_T, wt[0])
    L2 = lag(gen.NODES_T, wt[1])
    K = np.einsum('a,b,c,abcd->d', Ln, L1, L2, blk)
    K[1] *= sgn[0]
    K[2] *= sgn[1]
    return K * (G * MASS / h**2)


def main():
    rng = np.random.default_rng(20260921)
    pts = []
    tags = []
    # fine side: 0 .. 7 fine cells from the interface, random tangential offsets
    for _ in range(40):
        x = rng.uniform(0.0, 7.0) * HF
        y = PLO + rng.uniform(20.0, 44.0) * HF
        z = PLO + rng.uniform(20.0, 44.0) * HF
        pts.append([x, y, z])
        tags.append('fine')
    # coarse side: -0.9 .. -7 coarse cells
    for _ in range(30):
        x = -rng.uniform(0.2, 7.0) * HC
        y = PLO + rng.uniform(10.0, 22.0) * HC
        z = PLO + rng.uniform(10.0, 22.0) * HC
        pts.append([x, y, z])
        tags.append('coarse')

    pts = np.array(pts)
    meta, exact = run_probe(pts, nproc=1, tag='check', extra=gen.CALIB_BC)
    pref_f = G * MASS / HF**2

    print(f'{"side":7s} {"x/h":>9s} {"a_exact (x,y,z)":>40s} {"a_table":>40s} '
          f'{"|dK|":>10s} {"|dK|/K_phys":>12s}')
    K_PHYS = 34.2 / pref_f     # the binary's real mutual acceleration, in fine-cell K units
    worst = {}
    for p, e, t in zip(pts, exact, tags):
        m = lookup(p, t)
        h = HF if t == 'fine' else HC
        d = e - m
        dK = np.linalg.norm(d) / (G * MASS / HF**2)
        rel = dK / K_PHYS
        worst[t] = max(worst.get(t, 0.0), rel)
        print(f'{t:7s} {p[0]/h:+9.4f} ({e[0]:+.4e},{e[1]:+.4e},{e[2]:+.4e}) '
              f'({m[0]:+.4e},{m[1]:+.4e},{m[2]:+.4e}) {dK:10.3e} {rel:12.3e}')
    print()
    for t, v in worst.items():
        print(f'worst {t}-side residual, as a fraction of the binary physical force: {v:.4e}')


if __name__ == '__main__':
    main()
