# qreg — Quokka nightly regression

qreg replaces the AMReX `regression_testing` harness that this directory used to drive. It reads
the test list in `quokka-tests.ini` (here, at every commit it tests) and runs on a GPU host with a
Singularity image; all of its state lives in a separate deployment directory (see
[Deploying](#deploying-from-a-quokka-clone)).

Runs Quokka's GPU regression tests every night against `development`, gives each test a
traffic light, and **always rolls the benchmark forward**, so each night only flags what
changed since the previous one. When a test breaks, it **bisects the PRs merged since the
previous run to name the PR that broke it**. A Claude Code agent then investigates and
reports. A second command, `scan`, finds every PR in a range that breaks reproducibility.

Dashboard: **https://quokka-astro.github.io/regression-testing-results-new/**
(legacy regtest tables: https://quokka-astro.github.io/regression-testing-results/).


## Lights

| Light | Meaning | Benchmark afterwards |
|---|---|---|
| 🟢 Green | bitwise identical to the benchmark | unchanged |
| 🟡 Yellow | differs, but every relative error ≤ the test's tolerance | replaced by tonight's output |
| 🔴 Red | beyond tolerance, NaN, missing variable, or different grid structure | replaced (old one archived 30 days) |
| ⚫ Black | did not build, crashed, timed out, or wrote no plotfile | unchanged |
| ⚪ New | no benchmark yet, or a baseline (`--seed`) run | tonight's output |

The **last plotfile** of the run is compared with the **last plotfile** of the benchmark,
whatever their step numbers (`fcompare`, plus `particle_compare` for particle tests). Step
numbers, simulation times and Δt/t of both are shown, so timestep drift is visible.

**Tolerances** are the only thing that decides "reproducible". There is no noise check and
nothing is ever re-run to see whether a difference goes away: if a test stops being
reproducible beyond its tolerance, that is a failure to inspect. Where they come from:

1. `defaults.toml [tolerance] rel` — default for every test (`1e-10`).
2. the ini's `tolerance` / `particle_tolerance` keys (`regression/quokka-tests.ini`).
3. `defaults.toml [tests."<name>"]` (`rel_tol`, `abs_tol` for grid variables;
   `particle_rel_tol`, `particle_abs_tol` for particle data) — beats both.
4. `defaults.toml [tests."<name>"] var_rel_tol = { "<glob>" = tol }` — per variable, matched
   against the variable name (first match wins); beats everything above.

Currently only **DiskGalaxy-GPU** has overrides, as it is not bitwise reproducible on GPUs
(atomics in particle deposition; run-to-run noise ~1e-4 in hydro/MHD fields, ~0.2% in
particles): hydro/MHD grid fields **2e-3**, particle data (`CIC_particles_*`,
`StochasticStellarPop_particles_*`) **5e-3**, and particle-deposited grid fields (`particle.*`) **5e-3**. Run pages show the
tolerance that applied to each variable.

**Commits are named by PR number** everywhere (dashboard, run and scan pages, Slack): the
"(#1234)" GitHub appends to a squash-merge subject, linking to the PR; the short hash is
the fallback. Commands accept PR numbers too (`2484`, `#2484`, `pr2484`).

## The nightly run

Cron runs `scripts/nightly.sh` nightly (see [Deploying](#deploying-from-a-quokka-clone)). Paths
below (`runs/`, `benchmarks/`, `logs/`, ...) are in the deployment root. On the host it:

1. Takes the workspace lock (`.lock`; waits up to 4 h, e.g. for a running scan).
2. Runs `qreg nightly`: checks out HEAD of `development`, builds all tests (one CMake build
   per configuration, ccache), runs them one by one (each waits for a free GPU), compares
   each with its benchmark, writes `runs/<run_id>/summary.json`, then promotes every
   non-green result to be the new benchmark.
3. Renders the site into `web-new/` and pushes it (results are public within a minute).
4. **On red or black: `qreg bisect <run_id>`.** For each test that fails tonight but was
   fine in the previous run, it bisects the PRs merged since then to find the one that
   broke it. Both ends are already on disk (the previous benchmark and tonight's output,
   hard-linked aside before promotion), so it runs **only that test, only at PRs in between**
   — about log2(N) runs for N PRs. Tests that were already failing the night before are not
   bisected (tonight's PRs did not break them). If there are no new commits since the
   previous run, a failure means the test is not reproducible run to run, and the run page
   says so. The site is re-rendered and pushed again.
5. Posts one Slack message (`qreg deliver`): lights, largest errors of red tests, the
   breaking PR, and the PRs since the last run; loud only when something is red. Without
   a webhook the message is saved to `runs/<run_id>/slack.json` instead.
6. On red or black, runs the agent (`claude -p` with the `quokka-regression` skill, 30 min
   limit): it starts from the breaking PR, classifies the failure as expected & safe, a bug,
   or unclear, and reports to Slack or opens a GitHub issue. Its analysis appears on the run page.

Exit codes: 0 all green/yellow/new, 1 any red, 2 any black, 3 infrastructure (including a
failed push or Slack post). It prints output — and so triggers cron mail — only on exit 3.
Options: `--no-publish` (no push, no Slack; the agent runs dry), `--no-agent`, and any
`qreg nightly` option (`--seed`, `--commit REF`, `--tests A B`, `--rebuild-fcompare`).
Logs: `logs/nightly-<timestamp>.log`.

## The dashboard

- **Latest run**: banner with the overall light, "*test* broken by #N" for bisected
  failures, and a sortable table of tests (errors, worst variable, steps and times).
- **History**: one row per test, one column per **PR**. Normally a night is one column, its
  last PR. A night with a failure adds, before it, **✓ the last PR that still reproduces the
  previous benchmark** and **✕ the PR that breaks it** (cells of tests not run there are
  hollow). Nights are separated by a gap; hover for the title and date.
- **Run pages** (`runs/<run_id>/`): every test with per-variable errors (✓ identical,
  ≈ within tolerance, ✕ beyond), fcompare output, log tail, a **Breaking PRs** section
  (last reproducible PR → breaking PR, with the errors across the break), the PRs since the
  previous run, and the agent's analysis.
- **Reproducibility scans**: one row per finished scan, linking to its report.
- **About** (`about.html`, linked from every page): a short explanation for readers of how
  the regression works and how to read the lights, history and run pages. Its text lives in
  `report._about_page`; keep it in step with this README.

The site is static HTML rendered here and pushed to `quokka-astro/regression-testing-results-new`
(`web-new/`); its workflow `.github/workflows/pages.yml` uploads it unchanged (no Jekyll,
~30 s). Deploys queue rather than cancel each other. Don't edit the HTML there by hand: every
run regenerates it (`qreg report` re-renders everything from `runs/` and `scans/`).

## Scanning a range of PRs

```bash
nohup scripts/scan.sh 2484 2497 > "$QR_ROOT/logs/scan-2484-2497.log" 2>&1 &
```

finds every PR after #2484, up to and including #2497, that changes any test's output beyond
its tolerance relative to the PR before it, and publishes the report on the dashboard
(`scans/pr2484-pr2497/`). **The first argument is the older end** (A, the baseline), the second
the newer (B). Ends can be PR numbers or any git revision. A reversed range (or the same
commit twice, or ends on different branches) is refused before anything is built, with exit
code 3 and a message saying how to fix it. How it works:

- Every test runs at the two ends only. A test within tolerance there is done.
- Each test that differs (or starts/stops running) is bisected on its own: only that test is
  built and run at the PRs in between. Cost grows with the number of breaks, not with the
  number of PRs or tests. A PR where it doesn't build or run is skipped (`git bisect skip`).
- A test that fails to run at both ends counts as reproduced; nothing more is run for it.
- A test whose current nightly benchmark came from the very same commit with the same run
  settings is not run again: the benchmark is reused (hard-linked). Scanning up to the last
  nightly's PR therefore runs almost nothing at that end.
- Likewise a test that already failed to build or run at a commit — recorded by a nightly at
  that commit, or by another scan with the same run settings — is not built again there.
- **Progress on the dashboard:** after every stage (each commit built and run) the scan writes a
  running report. `scan.sh` re-renders and pushes the site whenever it changed (checked every
  minute; `QREG_PROGRESS_POLL` seconds), so the scan's page shows "Scan in progress", what is
  running now, the commits done so far and the latest log lines, and the dashboard lists it as
  Running. Breaking commits appear when it finishes. (`qreg scan` alone does not push.)
- Resumable: rerun the same command after an interruption. It takes the workspace lock one
  commit at a time, so the nightly can run in between.
- When it finishes, only plotfiles of **red** results are kept: the compared plotfile on both
  sides of each break where a test's output changed beyond tolerance, in `scans/<a7>-<b7>/`.
  Green/yellow plotfiles, intermediate plotfiles and checkpoints are deleted. A test that
  failed to build or run (black) keeps no plotfile; its failure and reason are recorded in
  `state.json`, and are reused instead of rebuilding. Run logs are always kept.

`scripts/qreg scan A B` does the same without pushing the site; `--tests` limits the tests,
`--rel-tol X` overrides every tolerance, `--slack` posts a summary. Limitation: a change
that a later PR exactly reverts is invisible.

## Commands

Everything Python runs inside the Quokka CUDA Singularity image through `scripts/qreg`. Set
`QR_ROOT` to the deployment root first (cron sets it on the command line).

```bash
scripts/nightly.sh [--no-publish] [--no-agent] [qreg nightly options]   # cron entry point
scripts/scan.sh A B [--tests ...] [--rel-tol X] [--slack]               # scan + publish (A older than B)
scripts/qreg nightly [--seed] [--commit REF] [--tests A B] [--rebuild-fcompare]
scripts/qreg bisect RUN_ID          # find the breaking PR for a run's failures (nightly.sh does this)
scripts/qreg scan A B ...           # scan without publishing (A older than B)
scripts/qreg report [--scan DIR]    # re-render the site (or one scan's report)
scripts/qreg deliver                # (re)post Slack for runs not yet delivered (last 7 days)
scripts/qreg evaluate --commit REF --tests X   # build + run only, no comparison
scripts/pages-push.sh MESSAGE       # commit and push web-new/
scripts/test.sh                     # unit tests
```

## Deploying from a Quokka clone

The code (this `regression/` directory) and the data are kept apart:

- **Code**: a Quokka clone used *only* for qreg's code, pinned to a commit you choose, e.g.
  `<root>/quokka-qreg`. The scripts find the code from their own location.
- **Deployment root** (`QR_ROOT`): everything else — the test clone `<root>/quokka`, `amrex/`,
  `build/`, `ccache/`, `tools/`, `runs/`, `benchmarks/`, `scans/`, `logs/`, the Pages clone
  `web-new/`, `secrets/`, the site config `<root>/config.toml` (`QREG_CONFIG` to put it
  elsewhere) and the optional `<root>/qreg.env`.

**Never run qreg from the test clone `<root>/quokka`.** qreg checks that clone out at every commit
it tests (`git checkout --force`, `git clean -fdx`), so it would delete its own code mid-run; it
refuses to start if its code lies inside it.

Configuration has two layers. `defaults.toml` (here, public) holds the tolerances and run
settings shared by every deployment. The private **site config** `<root>/config.toml` (start from
`config.example.toml`) is merged over it table by table and holds what is specific to the host:
the secret file locations, the Pages clone, and any local overrides. Container settings come from
`<root>/qreg.env` (start from `qreg.env.example`), which the scripts source:

| Variable | Meaning | Default |
|---|---|---|
| `QR_ROOT` | deployment root | this directory (only for trying things out) |
| `QREG_CONFIG` | site config | `<root>/config.toml` |
| `QREG_SINGULARITY` | Singularity/Apptainer binary | `singularity` on `PATH` |
| `QREG_SIF` | container image (CUDA, CMake, Python >= 3.11) | `<root>/quokka.sif` |
| `QREG_BIND` | extra bind mounts, comma-separated | none (`<root>` and the code are always bound) |

Steps for a new deployment:

```bash
export QR_ROOT=/path/to/qreg-deployment
git clone https://github.com/quokka-astro/quokka.git "$QR_ROOT/quokka-qreg"   # code only
git -C "$QR_ROOT/quokka-qreg" checkout <commit>                               # pin it
"$QR_ROOT/quokka-qreg/regression/scripts/setup.sh"    # test clone, amrex, web-new, secrets/, configs
$EDITOR "$QR_ROOT/config.toml" "$QR_ROOT/qreg.env"    # paths, image, binds
# put the image at $QR_ROOT/quokka.sif (or set QREG_SIF); fill in secrets/*
"$QR_ROOT/quokka-qreg/regression/scripts/qreg" nightly --seed   # baseline: every test New
crontab -e   # 00 04 * * * QR_ROOT=/path/to/qreg-deployment /path/to/qreg-deployment/quokka-qreg/regression/scripts/nightly.sh
```

To update qreg, check out a newer commit in the code clone (between runs: the scripts are read
while they run). Run the unit tests with `scripts/test.sh` (needs only the image).

- **Slack**: put the incoming-webhook URL in `secrets/slack.webhook`. Without it, messages are
  saved to `runs/<run_id>/slack.json`; undelivered runs from the last 7 days are posted on the
  next run.
- **GitHub**: pushes to `web-new/` use your SSH key (works from cron without an agent).
  The agent's issues use the token in `secrets/github.token`.
- **Pages**: in `regression-testing-results-new`, Settings → Pages → Source is "GitHub Actions".
- **Re-seed** after deliberately resetting history: `scripts/qreg nightly --seed`.
- Interactive agent loop instead of cron: open Claude Code in this directory (with `QR_ROOT`
  set) and run `/loop 24h use the quokka-regression skill in loop mode`.

## Configuration

`defaults.toml` (public) and the site config (private, merged over it) take the same keys:

| Section | Keys |
|---|---|
| `root` | deployment root (site config only; default: the site config's directory) |
| `[tolerance]` | `rel` (default 1e-10), optional `abs` |
| `[select]` | `include` / `exclude` test names |
| `[tests."<name>"]` | per-test `rel_tol`, `abs_tol`, `particle_rel_tol`, `particle_abs_tol`, `var_rel_tol` |
| `[fcompare]` | `rebuild` — rebuild fcompare/particle_compare from `amrex/` every run (default false) |
| `[branches]` | `quokka` — branch the nightly tests (`development`) |
| `[run]` | `num_jobs` (build parallelism), `timeout_s` per test |
| `[gpu]` | `free_mem_mb` needed before a test starts, `poll_s`, `max_wait_s` |
| `[retention]` | `archive_days` (replaced benchmarks), `pages_days` (run pages on the site); `runs_days` is not enforced yet — `runs/` is never pruned |
| `[slack]` | `webhook_file` (site config) |
| `[github]` | `repo` (links and issues); `token_file` (site config) |
| `[pages]` | `base_url`, `subdir` (`""` = site at repo root), `legacy_index`; `repo_dir` (site config) |
| `[agent]` | informational: `nightly.sh` always runs the agent on red/black with a 30-min limit (`--no-agent` to skip) |

Each scan publishes the effective configuration next to its report, without the site-only keys
(`root`, `[slack]`, `token_file`, `repo_dir`).

## Layout

Code (`regression/` in Quokka):

```
quokka-tests.ini            the tests (read from every commit tested)
defaults.toml               public defaults and tolerances
config.example.toml         template for the site config
qreg.env.example            template for the container settings
src/qreg/                   runner (stdlib Python 3.12, runs in the container)
scripts/                    qreg, nightly.sh, scan.sh, pages-push.sh, setup.sh, test.sh, env.sh,
                            agent-{git,slack,issue}.sh (the agent's only tools)
tests/                      unit tests (no GPU, no builds); tests/data: fixtures
.claude/skills/quokka-regression/SKILL.md    the agent's procedure
```

Deployment root (`QR_ROOT`, never committed):

```
config.toml, qreg.env       site config, container settings
secrets/                    github.token, slack.webhook (chmod 600)
quokka-qreg/                the pinned Quokka clone the code runs from (suggested location)
quokka/ amrex/ build/ ccache/ tools/          test clone, build dirs, caches, fcompare
runs/<run_id>/              summary.json, <test>/run.log + compare.log, build logs,
                            bisect/ (state + plotfiles around breaks), slack.json, agent.md
benchmarks/current/<test>/  reference plotfile + meta.json (commit, run);  benchmarks/archive/<date>/
scans/<a7>-<b7>/            state.json (resume), report.json/.html/.md, plotfiles around breaks
web-new/                    Pages repo: index.html, runs/, scans/, assets/, .github/workflows/pages.yml
logs/                       nightly-*.log, scan logs
```

## Known issues

- **SedovAMR-GPU is black on every commit**: Quokka's own end-of-run check fails ("Kinetic
  energy production is incorrect by more than 1 percent!", exit code 1) and the ini does not
  set `ignore_return_code`. Fix upstream (relax the check or set `ignore_return_code = 1`).
- Restart and compile-only tests in the ini are skipped.
