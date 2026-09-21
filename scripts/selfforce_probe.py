#!/usr/bin/env python3
"""Driver for the gravitational self-force probe harness (gravity_self_force_mode=probe).

Writes a probe-position file, runs the BinaryOrbitCIC executable once, and parses the
`[PROBE]` / `[PROBE_META]` lines back into numpy arrays.  Used both for the premise checks
and for generating the tabulated self-force kernel.

Run from the repository root.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "3d", "src", "problems", "BinaryOrbitCIC", "BinaryOrbitCIC")
TESTS = os.path.join(REPO, "tests")
TOML = os.path.join(REPO, "inputs", "BinaryOrbitProbe.toml")


def run_probe(positions, extra=None, nproc=8, particle_mass=None, tag="probe"):
    """positions: (N,3) array in cm.  extra: list of extra `key=value` command-line args.

    Returns (meta_dict, accel array of shape (N,3)).
    """
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    pos_file = os.path.join(TESTS, f"probe_positions_{tag}.txt")
    with open(pos_file, "w") as f:
        for p in positions:
            f.write(f"{p[0]:.17e} {p[1]:.17e} {p[2]:.17e}\n")

    args = [
        "mpirun",
        "--allow-run-as-root",
        "-np",
        str(nproc),
        EXE,
        TOML,
        f"gravity_self_force_probe_file={os.path.basename(pos_file)}",
        "amrex.abort_on_unused_inputs=1",
    ]
    if particle_mass is not None:
        pfile = os.path.join(REPO, "inputs", f"BinaryOrbitProbe_particles_{tag}.txt")
        with open(pfile, "w") as f:
            f.write("1\n")
            f.write(f"3.90625e11 3.90625e11 3.90625e11 {particle_mass:.17e} 0. 0. 0.\n")
        args.append(f"problem.particles_file=../inputs/{os.path.basename(pfile)}")
    if extra:
        args.extend(extra)

    proc = subprocess.run(args, cwd=TESTS, capture_output=True, text=True)
    # NOTE: the return code is ignored on purpose. BinaryOrbitCIC's end-of-run check needs two
    # particles to measure a separation and reports failure with the single probe particle; the
    # probe output itself is still valid.
    meta = {}
    accel = []
    kern = []
    got = []
    for line in proc.stdout.splitlines():
        if line.startswith("[PROBE_META]"):
            toks = line.split()[1:]
            for i in range(0, len(toks) - 2, 3):
                meta[toks[i]] = float(toks[i + 2]) if "." in toks[i + 2] or "e" in toks[i + 2] else int(toks[i + 2])
        elif line.startswith("[PROBE]"):
            v = [float(t) for t in line.split()[1:]]
            got.append(v[0:3])
            accel.append(v[3:6])
            kern.append(v[6:9] if len(v) >= 9 else [np.nan] * 3)
    accel = np.array(accel)
    kern = np.array(kern)
    got = np.array(got)
    if len(accel) != len(positions):
        sys.stderr.write(proc.stdout[-6000:])
        sys.stderr.write(proc.stderr[-4000:])
        raise RuntimeError(f"expected {len(positions)} probe results, got {len(accel)}")
    assert np.allclose(got, positions, rtol=1e-12, atol=0.0), "probe positions came back changed"
    meta["kernel"] = kern
    return meta, accel


if __name__ == "__main__":
    dxf = 5e13 / 64.0
    y = 0.5 * dxf
    xs = np.array([(-6 + i) * dxf for i in range(16)])
    pos = np.column_stack([xs, np.full_like(xs, y), np.full_like(xs, y)])
    meta, a = run_probe(pos)
    print(meta)
    for p, aa in zip(pos, a):
        print(f"{p[0]/dxf:+8.3f}  {aa[0]:+.8e} {aa[1]:+.8e} {aa[2]:+.8e}")
