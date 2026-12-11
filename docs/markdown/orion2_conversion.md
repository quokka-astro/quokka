# Restarting from an ORION2 checkpoint

`scripts/python/orion2_to_quokka_checkpoint.py` converts an ORION2 (Chombo HDF5) MHD checkpoint
into a native Quokka checkpoint directory. Every AMR box is copied one-to-one, and the
scale-free ORION2 data is rescaled to physical units chosen on the command line.
`src/problems/OrionRestart` is a test problem that restarts from the converted checkpoint.

## 1. Convert the snapshot

The converter only needs `numpy` and `h5py`. From the Quokka repository root:

```bash
uv venv                        # creates .venv in the repo
uv pip install h5py numpy
.venv/bin/python scripts/python/orion2_to_quokka_checkpoint.py \
    chk.0000.3d.hdf5 chk_orion \
    --length 1.3886e19 --mean-density 4e-21 --vdisp 2e5
```

- **`--length`**: the box side, in cm.
- **`--mean-density`**: the volume-mean density, in g cm^-3.
- **`--vdisp`**: the mass-weighted 3D velocity dispersion, in cm s^-1.

Run `--help` for the other options:

- `--max-level` truncates the hierarchy.
- `--no-passive-scalar` and `--no-radiation` drop those components.
- `--erad-temperature` replaces E_rad with a uniform value.
- `--reset-time` sets the restart time to zero.

Peak memory is a little more than the size of the input file. A 25 GB snapshot with 7 levels
needs about 32 GB of RAM and takes about 4 minutes, so run it on a compute node.

At the end the converter prints the `geometry.*` and `amr.*` settings that match the snapshot.
It also writes the targets and scale factors to `chk_orion/metadata.yaml`.

## 2. Build and run the restart test

```bash
quokka config -d 3d && quokka build -d 3d OrionRestart   # or cmake -DAMReX_SPACEDIM=3 + ninja OrionRestart
mpirun -np 192 build/3d/src/problems/OrionRestart/OrionRestart \
    inputs/OrionRestart.toml restartfile=/path/to/chk_orion
```

Before running, check `inputs/OrionRestart.toml` against the converter's printed settings.
These must match the converted checkpoint:

- `geometry.prob_hi` must equal `--length`.
- `amr.n_cell` and `amr.max_level` must match the ORION2 hierarchy.

The test passes if all of these hold:

- The composite mean density and velocity dispersion reproduce the converter's targets.
- The normalised div B stays below `orion.divb_tol`.
- Mass is conserved over `max_timesteps` steps.

## Physics caveats

- **Compile-time constants.** The isothermal sound speed (10 K, mu = 2.33) and `c_hat_over_c`
  are set in `testOrionRestart.cpp`. Because the sound speed is fixed, `--vdisp` sets the
  Mach number.
- **div B.** ORION2 snapshots already carry a small div B (about 3e-7 in units of max|B|/dx).
  Quokka preserves it.
- **Radiation flux.** It starts at zero, because ORION2 uses flux-limited diffusion and does
  not store a flux.
