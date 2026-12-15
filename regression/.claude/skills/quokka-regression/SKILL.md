---
name: quokka-regression
description: Use to run or investigate Quokka's nightly regression tests (qreg, regression/ in the Quokka repo) — when a nightly run has red or black lights, when asked to run the regression (or loop it daily), or to explain the breaking PRs found by the nightly bisection or by a scan.
---

# Quokka regression: run, investigate, report

Deployment root: QR (the prompt names it; also `$QR_ROOT`) holds `runs/`, `scans/`, `benchmarks/`
and the test clone `QR/quokka`. The code and scripts are in the `regression/` directory you start
in (`scripts/...` below are relative to it). Read its `README.md` once if you have not.

The runner (`scripts/qreg`, `scripts/nightly.sh`) already builds, runs, compares, rolls
benchmarks forward, **bisects each newly failing test to the PR that broke it**, and posts the
light summary to Slack. **Your job is the *why*:** for each red (beyond its tolerance) or
black (build failure / crash / no output) test, explain what the breaking PR changed and
whether that is expected, then report. Commits are named by PR number (`#1234`, from the
"(#1234)" at the end of the subject) — use that in messages, with the short hash if there is none.

## Modes

- **Investigate a run** (default; what cron asks for): you are given `runs/<run_id>/`.
- **Loop** (a person runs you with `/loop 24h`): each iteration, run
  `scripts/nightly.sh --no-agent`, then investigate the newest `QR/runs/*/` if its
  `summary.json` has `exit_code` 1 or 2. On a green day say so in one line and stop.
- **Explain a scan**: given `scans/<a7>-<b7>/report.json` (`breaks[]`: each breaking commit
  with `before` and per-test errors), do steps 2–3 for each breaking PR and post *one* Slack
  message summarising all of them. Never open issues for scan results (historical changes,
  usually intended).

If the prompt says **DRY RUN**, do everything except posting to Slack or touching GitHub;
write `agent.md` and say what you *would* have posted/filed.

## Procedure (investigate a run)

1. Read `runs/<id>/summary.json`. List tests with `light` `red` or `black`. For each, note
   `reason`, `max_rel`/`max_abs`, `worst`, `time_drift`, run vs bench `step`/`time`.
   Read `runs/<id>/<test>/compare.log` and the tail of `runs/<id>/<test>/run.log`;
   for black build failures read the `runs/<id>/build-*.log` around the first `error`
   (`runs/` and `scans/` paths are under QR).
2. Find the cause. If the test has `culprits` (from the nightly bisection; `bisect.status`
   is `done`), each names the breaking PR (`after`, `after_subject`), the last reproducible
   one (`before`), and the errors across that single PR (`light`, `max_rel`, `worst`): the
   suspect list is that one commit. If `bisect.status` is `none`, its `reason` says why (e.g.
   no new commits: the test is not reproducible run to run — itself a bug to report).
   Otherwise (a test that was already failing) `commits_since` lists commits since the
   previous run. For each, use
   `scripts/agent-git.sh show --stat <sha>` and, for plausible suspects, `scripts/agent-git.sh diff <sha>~1 <sha> -- <paths>`
   (read-only git in QR/quokka).
   Map the test to its code: `QR/quokka/regression/quokka-tests.ini` gives `target` and
   `inputFile`; problem sources are in `QR/quokka/src/problems/<target>/`; shared physics in
   `QR/quokka/src/`. An `extern/amrex` (or other submodule) bump is a suspect for everything.
3. Classify each failing test:
   - **expected & safe** — the commit intentionally changes this physics/numerics or the
     test's input (commit message / PR title / diff says so), and the error pattern fits
     (e.g. small diffs everywhere after a solver change; a changed step count with a
     timestep-control change; red only in the variables the change touches).
   - **bug** — crash, NaN, build failure, or a large unexplained difference with no
     commit that intends it, or a change whose intent clearly does not cover this test.
   - **unclear** — you cannot tie it to a commit with confidence.
   Be honest: confident means you can name the commit and the mechanism.
4. Report (write the message to a file first, then send it):
   - expected & safe → `scripts/agent-slack.sh <file>`: one short message —
     ":white_check_mark: Regression <run_id>: <tests> changed as expected by #<PR> (<subject>): <one-line reason>."
   - confident bug → search first: `scripts/agent-issue.sh search "<test name>"`. If an open
     issue already covers it, `scripts/agent-issue.sh comment <n> <file>`; otherwise
     `scripts/agent-issue.sh create "Regression: <test> <short cause> (#<PR>)" <file>`.
     Issue body: failing test(s) and light, max rel/abs error and worst variable, the
     breaking PR (`#<PR>`, which GitHub links) or commit link
     `https://github.com/quokka-astro/quokka/commit/<sha>`, the
     evidence (diff hunk / log lines), and the run page
     `https://quokka-astro.github.io/regression-testing-results-new/runs/<run_id>/index.html`.
     Then post the issue URL to Slack with a one-line summary.
   - unclear → Slack: findings, suspect commits, what a human should look at. No issue.
5. Write your full analysis to `runs/<id>/agent.md` (plain text/markdown: per test →
   classification, suspect commit, evidence, what you posted). It is shown on the run page.

## Rules

- Never modify Quokka sources, benchmarks, run outputs, config, or git state. Read-only
  except `agent.md` and the message files you create under `runs/<id>/`.
- Never print or read files in `QR/secrets/`; the helper scripts use them for you.
- One Slack message per run (plus the issue link if any). Keep it short; the report page has details.
- If a helper says Slack/GitHub is not configured, record that in `agent.md` and stop there.
