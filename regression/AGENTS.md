# qreg — Quokka nightly GPU regression

qreg runs the GPU tests in `quokka-tests.ini` every night on `development`, gives each a light,
rolls the benchmark forward, bisects failures to the PR that broke them, and publishes the
dashboard https://quokka-astro.github.io/regression-testing-results-new/. `scan A B` finds every
PR in a range that breaks reproducibility. On red/black a Claude Code agent
(`.claude/skills/quokka-regression/SKILL.md`) explains the breaking PR and reports.

## Lights and tolerances

| Light | Meaning | Benchmark afterwards |
|---|---|---|
| Green | bitwise identical | unchanged |
| Yellow | differs, every relative error ≤ tolerance | tonight's output |
| Red | beyond tolerance, NaN, missing variable, different grid | tonight's output (old one archived) |
| Black | did not build, crashed, timed out, no plotfile | unchanged |
| New | no benchmark yet, or `--seed` | tonight's output |

The **last** plotfile of each side is compared (`fcompare`, plus `particle_compare` for particle
tests). Tolerance alone decides: no noise check, no reruns. Precedence, lowest first:
`[tolerance] rel` (1e-10) < ini `tolerance`/`particle_tolerance` < `[tests."<name>"]`
`rel_tol`/`abs_tol`/`particle_rel_tol`/`particle_abs_tol` < `var_rel_tol = { "<glob>" = tol }`.
Only DiskGalaxy-GPU has overrides (GPU atomics in particle deposition; see `defaults.toml`).
Commits are named by PR number (`(#N)` of the squash subject); commands accept `2484`, `#2484`,
`pr2484` or any git ref.

## Code vs deployment

- **Code**: this directory, in a Quokka clone used *only* for the code and pinned to a commit
  (e.g. `<root>/quokka-qreg`). Scripts find it from their own location.
- **Deployment root** `QR_ROOT`: test clone `quokka/`, `amrex/`, `build/`, `ccache/`, `tools/`,
  `runs/`, `benchmarks/`, `scans/`, `logs/`, Pages clone `web-new/`, `secrets/`, site config
  `config.toml` (`QREG_CONFIG`) and optional `qreg.env`.
- **Never run qreg from `<root>/quokka`**: it checks that clone out and `git clean -fdx`es it for
  every commit tested; `config.check_layout` refuses this.
- **Config**: public `defaults.toml` (tolerances, run settings, dashboard URL), with the private
  site config merged over it table by table (`config.example.toml`: secret files, Pages clone,
  local overrides). Scan pages publish the effective config minus `config.PRIVATE_KEYS`.
  Nothing deployment-specific (paths, hosts, secrets) belongs in this directory.
- **Container** (`<root>/qreg.env`, see `qreg.env.example`): `QREG_SINGULARITY` (default
  `singularity`), `QREG_SIF` (default `<root>/quokka.sif`; CUDA, CMake, Python ≥ 3.11),
  `QREG_BIND` (extra binds; root and code are always bound). Python is 3.12 stdlib-only and runs
  in the container; the host Python may lack `tomllib`.

New deployment:

```bash
export QR_ROOT=/path/to/qreg-deployment
git clone https://github.com/quokka-astro/quokka.git "$QR_ROOT/quokka-qreg"
git -C "$QR_ROOT/quokka-qreg" checkout <commit>              # pin; update between runs
"$QR_ROOT/quokka-qreg/regression/scripts/setup.sh"          # clones, web-new, secrets/, configs
# edit $QR_ROOT/config.toml and qreg.env; add the image; fill secrets/{slack.webhook,github.token}
"$QR_ROOT/quokka-qreg/regression/scripts/qreg" nightly --seed   # baseline
# cron: 00 04 * * * QR_ROOT=/path/to/qreg-deployment /path/to/qreg-deployment/quokka-qreg/regression/scripts/nightly.sh
```

Pages pushes use the SSH key; the agent's issues use `secrets/github.token`. Without a Slack
webhook, messages go to `runs/<id>/slack.json`.

## Commands (with `QR_ROOT` set)

```bash
scripts/nightly.sh [--no-publish] [--no-agent] [nightly opts]   # cron entry point
scripts/scan.sh A B [--tests ...] [--rel-tol X] [--slack]       # scan + publish; A is the older end
scripts/qreg nightly [--seed] [--commit REF] [--tests A B] [--rebuild-fcompare]
scripts/qreg bisect RUN_ID | scan A B | report [--scan DIR] | deliver | evaluate --commit REF --tests X
scripts/pages-push.sh MESSAGE                                    # commit + push web-new/
scripts/test.sh [-p 'test_scan.py']                              # unit tests (~2 s, no GPU/builds)
```

Real nightly/scan/bisect runs build Quokka and use the GPU for tens of minutes: run them with
`nohup ... > "$QR_ROOT/logs/<name>.log" 2>&1 &`. Exit codes everywhere: 0 ok, 1 red, 2 black,
3 infrastructure (`nightly.sh` prints, and so triggers cron mail, only on 3).

## How it works

- `nightly.sh` (host) holds `.lock` and runs: `qreg nightly` → push site → on 1/2
  `QREG_LOCK_HELD=1 qreg bisect` → re-render, push → `qreg deliver` (Slack) → `claude -p` agent
  (started in this directory with `--add-dir $QR_ROOT`; `secrets/` denied). Anything it calls that
  takes the lock needs `QREG_LOCK_HELD=1` or it deadlocks.
- `ini.load_tests` parses `quokka-tests.ini` from the commit under test (old inis with the former
  AMReX `[main]`/`[AMReX]`/`[source]` sections still parse) and merges tolerances.
- `engine.evaluate` checks out a commit, builds once per CMake configuration (ccache), runs each
  test after `gpu.wait_free`, returns `TestRun`s. `compare.compare_plotfiles` classifies.
- `nightly.run`: judge vs `benchmarks/current/<test>` → `runs/<id>/summary.json` →
  `prepare_bisect` (hard-links both ends into `runs/<id>/bisect/`) → `promote_all`. Anything
  needing the previous benchmark must happen before promotion.
- `scan.Session` is the bisection engine for both `nightly.bisect` and `scan.run`: resumable
  per-(commit, test) cache in `state.json`; all tests run only at the two ends, each differing
  test is bisected alone; black at both ends = same; nightly benchmarks and known failures at
  the same commit are reused. Scans push progress while running and keep only red plotfiles.
  A change that a later PR exactly reverts is invisible.
- `summary.json` / `scans/*/report.json` are the single source of truth: `report.py` renders the
  static site (`report._about_page` is the readers' explanation), `slack.py` the messages.
  Change the JSON producer and the renderers together.
- Pages: `web-new/` is `quokka-astro/regression-testing-results-new`, site at its root, deployed
  by its own workflow. Never hand-edit its HTML; never put `[skip ci]` in its commits.
- Scripts source `scripts/env.sh` and take paths from env (`QR_ROOT`, `QREG`, `PAGES_PUSH`,
  `PAGES_DIR`, `CLAUDE`) so tests run them against stubs.
- `secrets/` must never be read, printed, or put in argv, URLs or logs; scripts read the files
  via `GIT_ASKPASS`/curl config. `runs/` and `benchmarks/` are live cron state.

## Known issues

- SedovAMR-GPU is black on every commit: its own end-of-run energy check fails and the ini does
  not set `ignore_return_code`.
- Restart and compile-only tests in the ini are skipped.
