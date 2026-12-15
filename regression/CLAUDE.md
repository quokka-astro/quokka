# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with the code in `regression/`.

qreg: nightly GPU regression testing of Quokka's `development` branch. `README.md` is the
user-facing manual (lights, nightly steps, scans, config, deploying).

Code vs data: the code is this directory (`QREG_CODE`, in a Quokka checkout used only for the
code); all data live in the deployment root `QR_ROOT` (clones, `runs/`, `benchmarks/`, `scans/`,
`logs/`, `secrets/`, the private site config `config.toml` and `qreg.env`). `defaults.toml` here
holds the public defaults and tolerances; the site config is merged over it.

## Commands

All Python runs inside the Singularity image (`QREG_SIF`, default `<root>/quokka.sif`; Python 3.12,
stdlib only). The host Python may be older than 3.11 (no `tomllib`), so run `python3 -m qreg` and
the tests through the container. Container settings (`QREG_SINGULARITY`, `QREG_SIF`, `QREG_BIND`)
come from the environment or `<root>/qreg.env`.

```bash
scripts/test.sh                              # full unit suite (fast, ~2 s; no GPU, no git, no builds)
scripts/test.sh -p 'test_scan.py'            # one file (args go to `unittest discover`)
singularity exec "$QREG_SIF" bash -c "cd $PWD && python3 -m unittest tests.test_scan.LockTest"   # one class/method
scripts/qreg <subcommand> ...                # qreg in the container (--nv, PYTHONPATH=src)
scripts/qreg report                          # re-render web-new/ from runs/ and scans/ (cheap, no GPU)
scripts/pages-push.sh "message"              # commit + push web-new/ (Pages deploys in ~30 s)
```

Subcommands: `nightly`, `bisect RUN_ID`, `scan A B` (A = older end), `report`, `deliver`, `evaluate`. Real
nightly/scan/bisect runs build Quokka and use the GPU for tens of minutes; run them in the
background with `nohup ... > <root>/logs/<name>.log 2>&1 &`, never in the foreground.

## Architecture

The pipeline is split by host vs container. `scripts/nightly.sh` (cron, host) holds the flock on
`.lock` and orchestrates: `qreg nightly` → push site → on exit 1/2 `QREG_LOCK_HELD=1 qreg bisect`
→ re-render, push → `qreg deliver` (Slack) → `claude -p` agent with the `quokka-regression` skill
(`.claude/skills/quokka-regression/SKILL.md`). Exit codes everywhere: 0 ok, 1 red, 2 black,
3 infrastructure (only 3 prints, to trigger cron mail).

Core flow, shared by the nightly, the scan and the bisection:
- `ini.load_tests` parses Quokka's own `regression/quokka-tests.ini` into `TestSpec`s, merging
  tolerances (`[tolerance]` < ini keys < `[tests."<name>"]`, from defaults.toml + site config).
- `engine.evaluate(cfg, sha, outdir, tests)` checks out a commit, builds (one CMake build per
  configuration group, ccache), runs each test after `gpu.wait_free`, and returns `TestRun`s
  (status ok, or crashed/timeout/build_failed/no_output/setup_failed/skipped; last plotfile; reason).
- `compare.compare_plotfiles` runs AMReX `fcompare`/`particle_compare` on the **last** plotfile
  of each side and `classify`s the result into a light (green bitwise / yellow within tolerance /
  red). Black = no usable output. Tolerance alone decides; there is deliberately no noise check
  or rerun (user decision).
- `nightly.run`: judge vs `benchmarks/current/<test>` → write `runs/<id>/summary.json` →
  `prepare_bisect` (hard-links old benchmark + tonight's output into `runs/<id>/bisect/`) →
  `promote_all` (every non-green result becomes the benchmark; old one archived). Order matters:
  anything that needs the previous benchmark must happen before promotion.
- `scan.Session` is the bisection engine: per-(commit, test) result cache in `state.json`
  (resumable), `seed()` for ends already on disk, `find_breaks()` runs all tests only at the two
  ends and bisects each differing test on its own; black at both ends = same. `evaluate_fn` /
  `compare_fn` are injectable — tests use fakes instead of builds. `scan.run` (range scans) and
  `nightly.bisect` (culprits for a failing night) are both thin wrappers over it.
- `summary.json` / `scans/*/report.json` are the single source of truth. `report.py` renders the
  whole static site from them (`publish_local`); `slack.py` builds messages from them; the agent
  reads them. Changing what is shown means changing the JSON producer and the renderers together.

Conventions:
- Commits are shown by PR number via `tags.py` (trailing `(#N)` of the squash subject, else
  short sha); `gitutil.resolve` accepts `2484`, `#2484`, `pr2484` or any git ref.
- Pages: `web-new/` is a separate git repo (`quokka-astro/regression-testing-results-new`) with
  the site at its root, deployed by its own `.github/workflows/pages.yml`. Never hand-edit its
  HTML (regenerated every run), and never put `[skip ci]` in its commit messages (it skips the
  deploy). `web/` is the legacy repo; don't push to it.
- `nightly.sh` holds `.lock`; anything it calls that takes the lock must run with
  `QREG_LOCK_HELD=1` or it deadlocks.
- Shell scripts source `scripts/env.sh` (code dir, `QR_ROOT`, `QREG_CONFIG`, `<root>/qreg.env`)
  and take paths from env (`QR_ROOT`, `QREG`, `PAGES_PUSH`, `PAGES_DIR`, `CLAUDE`) so
  `tests/test_nightly_sh.py` etc. can run them against stubs. Nothing may assume the code lives
  in the deployment root, and the code must never be inside `<root>/quokka`: qreg checks that
  clone out and cleans it for every commit it tests (`config.check_layout` refuses this).
- Nothing deployment-specific (absolute paths, host names, secret locations) goes into this
  directory: it is part of the public Quokka repo. Put it in the site config or `qreg.env`.
  Scan pages publish the effective config, minus `config.PRIVATE_KEYS`.
- `secrets/` (Slack webhook, GitHub token) must never be read, printed or put in argv, URLs or
  logs; scripts read them via `GIT_ASKPASS`/files. Without a Slack webhook, messages are saved
  to `runs/<id>/slack.json`.
- `runs/` and `benchmarks/` in the deployment root are live state of the cron job, so don't
  delete or rewrite them casually.
