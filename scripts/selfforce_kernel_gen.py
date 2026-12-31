#!/usr/bin/env python3
"""Generate the tabulated gravitational self-force kernel for a planar coarse/fine interface.

Mechanism
---------
Cloud-in-cell deposition W, the composite AMR Poisson solve G and the composite gradient D are
all linear, and the CIC weights are linear in the particle's sub-cell offset.  The self-force
-G m W^T D G W is therefore

  * exactly linear in the particle mass,
  * exactly (G m / h^2) times a dimensionless function of the geometry in units of h,
  * exactly a polynomial of degree <= 2 in each of the three sub-cell offsets, because the
    kernel is bilinear in (deposition weights) x (gather weights).

For a planar interface the geometry is fixed by
  * which side the particle is on (its AMR level),
  * the CIC base-cell index in the normal direction relative to the interface, qn,
  * the sub-cell CIC weights (w_n, w_t1, w_t2),
  * on the fine side only, the parity class qt of each tangential base cell relative to the
    coarse grid (tangential translation by one coarse cell is an exact symmetry, and every
    coarse-cell edge and centre is a reflection plane).

Three Lagrange nodes per offset therefore reconstruct the kernel exactly.  This script probes
the exact self-force at those nodes and writes them out as a C++ header.

Run from the repository root, after `quokka build -d 3d BinaryOrbitCIC`.
"""

import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfforce_probe import run_probe  # noqa: E402
from selfforce_tables import write_table  # noqa: E402

G = 6.67428e-08
BOX = 5e13
NCELL = 32               # level-0 cells per side in the calibration run
PLO = -BOX / 2
HC = BOX / NCELL         # coarse cell size
HF = HC / 2              # fine cell size
MASS = 2.0e34
I_F0 = NCELL             # fine index of the first cell inside the refined half-space x >= 0
I_C0 = NCELL // 2        # coarse index of the first refined coarse cell

# Table extent.  qn is the CIC base-cell index in the normal direction relative to the
# interface, in cells of the particle's own level.  The range follows from a tolerance of 1e-3 on
# the self-force left uncorrected, relative to the mutual force of two equal masses 8 fine cells
# apart; it covers 6 fine cells on either side (scan_radius in self_force_kernel.hpp).
NF_QN = list(range(-1, 6))      # fine side: 7 slots
NC_QN = list(range(-4, 0))      # coarse side: 4 slots

NODES_N = [0.0, 0.5, 1.0]       # Lagrange nodes in the normal CIC weight w_n
NODES_T = [0.0, 0.25, 0.5]      # Lagrange nodes in the folded tangential CIC weight

# qn = -1 means the CIC base cell lies on the *other* side of the interface, so only part of
# w_n is physically reachable.  Probe inside the reachable window and fit the (exact) quadratic,
# then evaluate it at NODES_N so that the runtime can use one uniform node set everywhere.
NF_QN_M1_PROBE = [0.5, 0.75, 1.0]
NC_QN_M1_PROBE = [0.0, 0.2, 0.4]

# Calibrate in a fully periodic box.  A non-periodic (Dirichlet phi = 0) face makes the particle
# attract its own image in that face, which is a domain-boundary self-force present on a uniform
# grid too and not a function of the local coarse/fine geometry: measured up to -10 cm/s^2 two
# cells from a reflecting face, versus 5e-4 cm/s^2 (solver noise) with all faces periodic.
# Calibrating periodically keeps the table a pure coarse/fine kernel.
CALIB_BC = ['quokka.bc=periodic periodic periodic']


def lagrange_fit_eval(xs_probe, vals, xs_out):
    """Exact quadratic through (xs_probe, vals), evaluated at xs_out. vals: (3, ncomp)."""
    coef = np.linalg.solve(np.vander(np.asarray(xs_probe, dtype=float), 3), np.asarray(vals))
    return np.vander(np.asarray(xs_out, dtype=float), 3) @ coef


class PositionSet:
    """Collects probe positions, de-duplicating exact repeats."""

    def __init__(self):
        self.index = {}
        self.list = []

    def add(self, pos):
        key = tuple(np.float64(p).view(np.int64) for p in pos)
        if key not in self.index:
            self.index[key] = len(self.list)
            self.list.append(tuple(float(p) for p in pos))
        return self.index[key]


def build_requests():
    """Return (PositionSet, fine_requests, coarse_requests).

    Each request is (entry_key, node_key, position_id).
    """
    ps = PositionSet()
    fine, coarse = [], []

    # ---- fine side: particle on level 1, normal +x, interface at x = 0 ----
    # tangential base-cell parity class qt = (i0_t + 1) & 1; pick a representative i0_t.
    i0t_for_qt = {0: I_F0 - 1, 1: I_F0}   # 31 is odd -> qt 0; 32 is even -> qt 1
    for qn in NF_QN:
        wn_probe = NF_QN_M1_PROBE if qn == -1 else NODES_N
        for a_n, wn in enumerate(wn_probe):
            Vn = I_F0 + qn + 0.5 + wn
            x = PLO + Vn * HF
            for qt1 in (0, 1):
                for a_t1, wt1 in enumerate(NODES_T):
                    Vt1 = i0t_for_qt[qt1] + 0.5 + wt1
                    y = PLO + Vt1 * HF
                    for qt2 in (0, 1):
                        for a_t2, wt2 in enumerate(NODES_T):
                            Vt2 = i0t_for_qt[qt2] + 0.5 + wt2
                            z = PLO + Vt2 * HF
                            pid = ps.add((x, y, z))
                            fine.append(((qn, qt1, qt2), (a_n, a_t1, a_t2), pid, wn))

    # ---- coarse side: particle on level 0, refined region at x >= 0 ----
    i0t_coarse = I_C0 - 1
    for qn in NC_QN:
        wn_probe = NC_QN_M1_PROBE if qn == -1 else NODES_N
        for a_n, wn in enumerate(wn_probe):
            Vn = I_C0 + qn + 0.5 + wn
            x = PLO + Vn * HC
            for a_t1, wt1 in enumerate(NODES_T):
                y = PLO + (i0t_coarse + 0.5 + wt1) * HC
                for a_t2, wt2 in enumerate(NODES_T):
                    z = PLO + (i0t_coarse + 0.5 + wt2) * HC
                    pid = ps.add((x, y, z))
                    coarse.append(((qn, 0, 0), (a_n, a_t1, a_t2), pid, wn))
    return ps, fine, coarse


def assemble(requests, accel, h, qn_list, m1_probe):
    """K[(qn,qt1,qt2)][a_n, a_t1, a_t2, comp]."""
    pref = G * MASS / h**2
    raw = {}
    for ekey, nkey, pid, _wn in requests:
        raw.setdefault(ekey, np.full((3, 3, 3, 3), np.nan))
        raw[ekey][nkey] = accel[pid] / pref
    # refit qn = -1 from its shifted probe window onto NODES_N
    for ekey in list(raw):
        if ekey[0] != -1:
            continue
        block = raw[ekey]                                  # (a_n, a_t1, a_t2, comp)
        flat = block.reshape(3, -1)
        raw[ekey] = lagrange_fit_eval(m1_probe, flat, NODES_N).reshape(3, 3, 3, 3)
    for ekey in raw:
        assert np.all(np.isfinite(raw[ekey])), ekey
    return raw


def main():
    ps, fine_req, coarse_req = build_requests()
    print(f'{len(ps.list)} distinct probe positions '
          f'({len(fine_req)} fine node requests, {len(coarse_req)} coarse)')
    meta, accel = run_probe(np.array(ps.list), nproc=1, tag='kernel', extra=CALIB_BC)
    assert abs(meta['dx_fine'] - HF) / HF < 1e-12
    assert abs(meta['m'] - MASS) / MASS < 1e-12

    Kf = assemble(fine_req, accel, HF, NF_QN, NF_QN_M1_PROBE)
    Kc = assemble(coarse_req, accel, HC, NC_QN, NC_QN_M1_PROBE)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selfforce_kernel_raw.npz'),
             fine=np.array([Kf[(qn, q1, q2)] for qn in NF_QN for q1 in (0, 1) for q2 in (0, 1)]),
             coarse=np.array([Kc[(qn, 0, 0)] for qn in NC_QN]),
             nf_qn=np.array(NF_QN), nc_qn=np.array(NC_QN))
    write_header(Kf, Kc)


def write_header(Kf, Kc):
    def flat(K, qn_list, qts):
        vals = []
        for qn in qn_list:
            for q1 in qts:
                for q2 in qts:
                    vals.extend(K[(qn, q1, q2)].reshape(-1).tolist())
        return vals

    fine = flat(Kf, NF_QN, (0, 1))
    coarse = flat(Kc, NC_QN, (0,))

    def fmt(vals, per_line=4):
        lines = []
        for i in range(0, len(vals), per_line):
            lines.append('    ' + ' '.join(f'{v:+.17e},' for v in vals[i:i + per_line]))
        return '\n'.join(lines)

    with io.StringIO() as f:
        f.write(f'''// GENERATED FILE -- do not edit by hand.
// Regenerate with: python3 scripts/selfforce_kernel_gen.py  (see that script for the method).
//
// Tabulated dimensionless gravitational self-force kernel K for a planar coarse/fine
// interface, defined by a_self = (G m / h^2) * K, with h the cell size of the level the
// particle is on.  Components are in the local interface frame (normal, t1, t2) with the
// normal pointing into the refined region.
//
// The kernel is exactly bilinear in (deposition weights) x (gather weights), hence exactly a
// degree-2 polynomial in each sub-cell CIC weight, so the three Lagrange nodes stored per
// offset reconstruct it exactly (up to the Poisson solver tolerance).
//
// Calibration geometry: 32^3 level-0 cells, two levels, refined half-space x >= 0,
// gravity_coarse_fine_order = {int(META_ORDER)}, refinement ratio 2.

#ifndef SELF_FORCE_KERNEL_DATA_HPP_
#define SELF_FORCE_KERNEL_DATA_HPP_

#include <array>

#include "AMReX_REAL.H"

namespace quokka::SelfForceKernel
{{
// CIC base-cell index in the normal direction, relative to the interface, spanned by the table
constexpr int fine_qn_lo = {NF_QN[0]};
constexpr int fine_qn_hi = {NF_QN[-1]};
constexpr int coarse_qn_lo = {NC_QN[0]};
constexpr int coarse_qn_hi = {NC_QN[-1]};

// Lagrange nodes: normal CIC weight w_n in [0,1), folded tangential weight in [0,0.5]
constexpr std::array<amrex::Real, 3> node_n = {{0.0, 0.5, 1.0}};
constexpr std::array<amrex::Real, 3> node_t = {{0.0, 0.25, 0.5}};

// Layout: fine[((((qn - fine_qn_lo) * 2 + qt1) * 2 + qt2) * 27 + (a_n * 3 + a_t1) * 3 + a_t2) * 3 + comp]
constexpr int fine_n_qn = {len(NF_QN)};
constexpr int coarse_n_qn = {len(NC_QN)};

constexpr std::array<amrex::Real, {len(fine)}> fine_table = {{
{fmt(fine)}
}};

// Layout: coarse[(((qn - coarse_qn_lo) * 27 + (a_n * 3 + a_t1) * 3 + a_t2) * 3 + comp]
constexpr std::array<amrex::Real, {len(coarse)}> coarse_table = {{
{fmt(coarse)}
}};

}} // namespace quokka::SelfForceKernel

#endif // SELF_FORCE_KERNEL_DATA_HPP_
''')
        write_table('self_force_kernel_data.hpp', f.getvalue())
    print(f'fine {len(fine)} reals, coarse {len(coarse)} reals')


META_ORDER = 3

if __name__ == '__main__':
    main()
