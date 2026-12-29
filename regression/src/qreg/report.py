"""Static HTML reports: nightly site (index + per-run pages) and scan reports."""
from __future__ import annotations

import json
import math
import shutil
import tomllib
from html import escape
from pathlib import Path

from . import compare, config, tags
from .config import Config

ASSETS = Path(__file__).parent / "assets"
ICON = {"green": "✓", "yellow": "≈", "red": "✕", "black": "⊘", "new": "★", "skipped": "–", "none": ""}
LABEL = {"green": "Green", "yellow": "Yellow", "red": "Red", "black": "Black", "new": "New",
         "skipped": "Skipped", "none": "—"}
MEANING = {"green": "bitwise identical", "yellow": "differs, within tolerance", "red": "beyond tolerance",
           "black": "did not build / crashed / no output", "new": "baseline (no comparison)",
           "skipped": "not run"}
SEVERITY = ["red", "black", "yellow", "green", "new", "skipped"]
HISTORY = 60
LOG_TAIL = 200


def e(x) -> str:
    return escape("" if x is None else str(x))


def badge(light: str, big=False) -> str:
    return (f'<span class="badge b-{light}{" lg" if big else ""}" title="{e(MEANING.get(light, ""))}">'
            f'<span class="i" aria-hidden="true">{ICON[light]}</span>{LABEL[light]}</span>')


def fnum(x, fmt="{:.3e}") -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    if x == 0:
        return "0"
    return fmt.format(x)


def overall(summary: dict) -> str:
    lights = [t["light"] for t in summary["tests"]]
    for l in SEVERITY:
        if l in lights:
            return l
    return "none"


def _page(title: str, body: str, css_href: str | None, js_href: str | None, inline_css: bool = False) -> str:
    css = (f"<style>{(ASSETS / 'style.css').read_text()}</style>" if inline_css
           else f'<link rel="stylesheet" href="{css_href}">')
    js = (f"<script>{(ASSETS / 'app.js').read_text()}</script>" if inline_css
          else (f'<script src="{js_href}" defer></script>' if js_href else ""))
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="color-scheme" content="light dark"><title>{e(title)}</title>{css}</head>'
            f'<body><div class="wrap">{body}</div>{js}</body></html>\n')


def _commit_link(repo: str, sha: str, subject: str | None = None) -> str:
    """PR number (#1234) linking to the PR when the subject has one, else the short hash."""
    return (f'<a class="mono" href="{e(tags.url(repo, sha, subject))}" title="{e(sha)}">'
            f'{e(tags.tag(sha, subject))}</a>')


def _tail(path: str | None, n=LOG_TAIL) -> str:
    if not path:
        return ""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    cut = len(lines) > n
    return ("… (" + str(len(lines) - n) + " earlier lines omitted)\n" if cut else "") + "\n".join(lines[-n:])


# ---------------------------------------------------------------- nightly
def _banner(s: dict, repo: str, run_href: str | None) -> str:
    ov = overall(s)
    q = s["quokka"]
    reds = [t for t in s["tests"] if t["light"] == "red"]
    chips = "".join(f'{badge(l)} <span class="meta">×{s["counts"][l]}</span>'
                    for l in SEVERITY if s["counts"].get(l))
    alert = (f'<div class="alert-text">⚠ REGRESSION: {len(reds)} test{"s" if len(reds) != 1 else ""} '
             f'beyond tolerance</div>' if reds else "")
    seed = '<div class="meta"><b>Baseline run</b>: outputs recorded as the new benchmarks.</div>' if s.get("seed") else ""
    for t in s["tests"]:
        for cu in t.get("culprits") or []:
            seed += (f'<div class="meta"><b>{e(t["name"])}</b> broken by '
                     f'{_commit_link(repo, cu["after"], cu.get("after_subject"))} {e(tags.title(cu.get("after_subject")))}</div>')
    link = f' · <a href="{run_href}">run details</a>' if run_href else ""
    return (f'<section class="card banner{" alert" if reds else ""}"><div>{badge(ov, big=True)}</div><div>{alert}'
            f'<div class="meta"><b>{e(s["run_id"])}</b> · Quokka {_commit_link(repo, q["sha"], q.get("subject"))} {e(tags.title(q.get("subject")))}'
            f' · AMReX <span class="mono">{e((s.get("amrex_sha") or "")[:9])}</span>{link}</div>{seed}'
            f'<div class="chips">{chips}</div></div></section>')


def _tests_table(s: dict, run_href: str) -> str:
    rows = []
    for t in sorted(s["tests"], key=lambda t: (SEVERITY.index(t["light"]), t["name"])):
        w = t.get("worst") or {}
        wname = f'{w.get("name", "")}' + (f' (L{w["level"]})' if w.get("level") is not None else "") if w else ""
        run = t.get("run") or {}
        bench = t.get("bench") or {}
        rel_over = t["light"] == "red" and t.get("max_rel") is not None
        rows.append(
            f'<tr class="{"row-red" if t["light"] == "red" else ""}">'
            f'<td data-v="{SEVERITY.index(t["light"])}">{badge(t["light"])}</td>'
            f'<td class="tname"><a href="{run_href}#{e(t["name"])}">{e(t["name"])}</a></td>'
            f'<td class="num{" over" if rel_over else ""}" data-v="{t.get("max_rel") if t.get("max_rel") is not None else ""}">{fnum(t.get("max_rel"))}</td>'
            f'<td class="num" data-v="{t.get("max_abs") if t.get("max_abs") is not None else ""}">{fnum(t.get("max_abs"))}</td>'
            f'<td class="mono">{e(wname)}</td>'
            f'<td class="num">{e(run.get("step", ""))}{" / " + e(bench.get("step")) if bench else ""}</td>'
            f'<td class="num">{fnum(run.get("time"), "{:.6g}") if run else ""}'
            f'{" / " + fnum(bench.get("time"), "{:.6g}") if bench else ""}</td>'
            f'<td class="num" data-v="{t.get("time_drift") if t.get("time_drift") is not None else ""}">{fnum(t.get("time_drift"), "{:.1e}")}</td>'
            f'<td class="num" data-v="{t.get("wall_s") or 0}">{fnum(t.get("wall_s"), "{:.0f}")}</td>'
            f'<td class="reason">{e(t.get("reason", ""))}</td></tr>')
    head = ('<tr><th data-sort="num">Light</th><th data-sort="text">Test</th>'
            '<th class="num" data-sort="num">Max rel err</th><th class="num" data-sort="num">Max abs err</th>'
            '<th>Worst variable</th><th class="num">Step run / bench</th><th class="num">Time run / bench</th>'
            '<th class="num" data-sort="num">Δt / t</th><th class="num" data-sort="num">Wall s</th><th>Note</th></tr>')
    return (f'<div class="tbl-wrap"><table class="sortable"><thead>{head}</thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def history_columns(summaries: list[dict]) -> list[dict]:
    """One column per nightly run, named by its last PR. A run whose failures were bisected also
    gets, before it, the last reproducible PR and the breaking PR of each failing test."""
    cols = []
    for s in summaries:
        q = s["quokka"]
        b = s.get("bisect") or {}
        order = [b.get("base")] + [c["sha"] for c in b.get("commits") or s.get("commits_since") or []]
        extra: dict[str, dict] = {}

        def col(sha, subject, kind):
            c = extra.setdefault(sha, {"sha": sha, "subject": subject, "kind": kind, "cells": {}})
            if kind == "break":
                c["kind"] = "break"
            return c

        for t in s["tests"]:
            for cu in t.get("culprits") or []:
                if cu["before"] != order[0] and cu["before"] != q["sha"]:
                    col(cu["before"], cu.get("before_subject"), "good")["cells"][t["name"]] = cu.get("before_light") or "green"
                if cu["after"] != q["sha"]:
                    col(cu["after"], cu.get("after_subject"), "break")["cells"][t["name"]] = cu.get("light") or "red"
        night = sorted(extra.values(), key=lambda c: order.index(c["sha"]) if c["sha"] in order else 0)
        night.append({"sha": q["sha"], "subject": q.get("subject"), "kind": "night",
                      "cells": {t["name"]: t["light"] for t in s["tests"]}})
        for k, c in enumerate(night):
            c.update(tag=tags.tag(c["sha"], c["subject"]), run_id=s["run_id"], date=s.get("date", s["run_id"][:10]),
                     first_of_night=k == 0)
        cols.extend(night)
    return cols


def _history(summaries: list[dict], repo: str = "quokka-astro/quokka") -> str:
    runs = summaries[-HISTORY:]
    names = sorted({t["name"] for s in runs for t in s["tests"]})
    cols = history_columns(runs)
    mark = {"good": "✓ ", "break": "✕ ", "night": ""}
    gap = {i for i, c in enumerate(cols) if c["first_of_night"] and i > 0}   # spacer track between nights
    tracks = " ".join(("8px 20px" if i in gap else "20px") for i in range(len(cols)))
    html = [f'<div class="hist" style="grid-template-columns: max-content {tracks}">', '<span></span>']
    for i, c in enumerate(cols):
        if i in gap:
            html.append('<span class="sp"></span>')
        what = {"good": "last reproducible PR", "break": "breaking PR", "night": "nightly run"}[c["kind"]]
        tip = f'{c["tag"]} {tags.title(c["subject"])} · {what} · {c["run_id"]}'
        html.append(f'<a class="xlab k-{c["kind"]}" href="{e(tags.url(repo, c["sha"], c["subject"]))}" '
                    f'title="{e(tip)}">{e(mark[c["kind"]] + c["tag"])}</a>')
    for n in names:
        html.append(f'<span class="name">{e(n)}</span>')
        for i, c in enumerate(cols):
            if i in gap:
                html.append('<span class="sp"></span>')
            light = c["cells"].get(n, "none")
            if c["kind"] == "night":
                s = next(x for x in runs if x["run_id"] == c["run_id"])
                t = next((t for t in s["tests"] if t["name"] == n), None)
                tip = f'{n} · {c["tag"]} · {c["run_id"]} · {LABEL[light]}'
                if t and t.get("max_rel") is not None and light in ("yellow", "red"):
                    tip += f' · max rel {fnum(t["max_rel"])}'
                href = f'runs/{e(c["run_id"])}/index.html#{e(n)}'
            else:
                state = ("not run here (only failing tests are bisected)" if light == "none" else
                         "reproduces the previous benchmark" if c["kind"] == "good" and light in ("green", "yellow")
                         else f"{LABEL[light]} relative to the PR before it")
                tip = f'{n} · {c["tag"]} · {state}'
                href = f'runs/{e(c["run_id"])}/index.html#bisect'
            html.append(f'<a class="cell c-{light}" href="{href}" '
                        f'title="{e(tip)}" aria-label="{e(tip)}">{ICON.get(light, "")}</a>')
    html.append("</div>")
    legend = "".join(f'<span>{badge(l)} {e(MEANING[l])}</span>' for l in ("green", "yellow", "red", "black", "new"))
    legend += ('<span class="meta">Columns are PRs: the last PR of each night; a failing night adds '
               '✓ the last PR that still reproduces the previous benchmark and ✕ the PR that breaks it.</span>')
    return "".join(html) + f'<div class="legend">{legend}</div>'


VAR_MARK = {"green": "identical", "yellow": "within tolerance", "red": "beyond tolerance"}


def _var_mark(light: str) -> str:
    t = VAR_MARK[light]
    return f'<span class="vs v-{light}" title="{t}" aria-label="{t}">{ICON[light]}</span>'


def _var_table(rows: list[dict], rel_tol, abs_tol, var_tol: dict | None = None) -> str:
    if not rows:
        return ""
    out = []
    for r in rows:
        tol = compare.match_var_tol(var_tol or {}, r["name"], rel_tol)
        over = (r["rel"] is not None and (math.isnan(r["rel"]) or r["rel"] > tol)) or \
               (abs_tol is not None and r["abs"] > abs_tol)
        nonzero = r["rel"] != 0 or r["abs"] != 0
        out.append(f'<tr><td class="num">{"" if r["level"] is None else r["level"]}</td>'
                   f'<td class="mono">{e(r["name"])}</td>'
                   f'<td class="num">{fnum(r["abs"])}</td>'
                   f'<td class="num{" over" if over else ""}">{fnum(r["rel"])}</td>'
                   f'<td class="num meta">{fnum(tol)}</td>'
                   f'<td>{_var_mark("red" if over else ("yellow" if nonzero else "green"))}</td></tr>')
    return ('<div class="tbl-wrap"><table><thead><tr><th class="num">Level</th><th>Variable</th>'
            '<th class="num">Abs err</th><th class="num">Rel err</th><th class="num">Rel tol</th>'
            '<th></th></tr></thead>'
            f'<tbody>{"".join(out)}</tbody></table></div>')


def _bisect_section(s: dict, repo: str) -> str:
    b = s.get("bisect")
    if not b:
        return ""
    head = '<section class="card" id="bisect"><h2>Breaking PRs</h2>'
    missing = b.get("missing") or []
    if b["status"] == "pending" and not missing:
        return head + f'<p class="meta">Bisecting {e(", ".join(b["tests"]))}: results appear here when it finishes.</p></section>'
    if b["status"] == "none":
        return head + f'<p class="meta">{e(b.get("reason", ""))}</p></section>'
    rows = []
    for t in s["tests"]:
        for cu in t.get("culprits") or []:
            w = cu.get("worst") or {}
            gap = (f'<div class="meta">somewhere in {len(cu["skipped"])} commits where it did not build or run</div>'
                   if cu.get("skipped") else "")
            rows.append(f'<tr class="{"row-red" if cu.get("light") == "red" else ""}"><td>{e(t["name"])}</td>'
                        f'<td>{_commit_link(repo, cu["before"], cu.get("before_subject"))} '
                        f'{e(tags.title(cu.get("before_subject")))}</td>'
                        f'<td>{_commit_link(repo, cu["after"], cu.get("after_subject"))} '
                        f'{e(tags.title(cu.get("after_subject")))}{gap}</td>'
                        f'<td>{badge(cu.get("light") or "black")}</td>'
                        f'<td class="num">{fnum(cu.get("max_rel"))}</td><td class="num">{fnum(cu.get("max_abs"))}</td>'
                        f'<td class="mono">{e(w.get("name", ""))}</td></tr>')
    n_runs = sum(len(v) for v in (b.get("runs") or {}).values())
    base = {"sha": b["base"], "subject": b.get("base_subject")}
    note = (f'<p class="meta">Bisected between {_commit_link(repo, base["sha"], base.get("subject"))} '
            f'(run {e(b.get("base_run", ""))}) and {_commit_link(repo, s["quokka"]["sha"], s["quokka"].get("subject"))}: '
            f'{n_runs} test run{"s" if n_runs != 1 else ""} at the PRs in between, failing tests only. '
            'Light and errors compare the breaking PR with the one before it.</p>')
    if missing:   # partly done: the defined tests are bisected, these wait for a definition
        note += (f'<p class="meta">Still pending for {e(", ".join(missing))}: no test definition at '
                 f'{_commit_link(repo, s["quokka"]["sha"], s["quokka"].get("subject"))}, so they were not bisected.</p>')
    if not rows:
        return head + note + '<p class="meta">No single PR found: see the tests above.</p></section>'
    return (head + note + '<div class="tbl-wrap"><table><thead><tr><th>Test</th><th>Last reproducible PR</th>'
            '<th>Breaking PR</th><th>Light</th><th class="num">Max rel err</th><th class="num">Max abs err</th>'
            f'<th>Worst variable</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')


def _run_page(s: dict, repo: str, agent_md: str | None, runs_dir: Path | None) -> str:
    body = [f'<header class="top"><h1>Run {e(s["run_id"])}</h1><nav><a href="../../index.html">← All runs</a><a href="../../about.html">About</a></nav></header>',
            _banner(s, repo, None)]
    if agent_md:
        body.append(f'<section class="card"><h2>Agent analysis</h2><div class="agent">{e(agent_md)}</div></section>')
    body.append(f'<section class="card"><h2>Tests</h2>{_tests_table(s, "")}</section>')
    body.append(_bisect_section(s, repo))
    cs = s.get("commits_since") or []
    if cs:
        items = "".join(f'<li>{_commit_link(repo, c["sha"], c.get("subject"))} {e(tags.title(c.get("subject")))} <span class="meta">{e(c.get("author", ""))}</span></li>'
                        for c in reversed(cs))
        body.append(f'<section class="card"><h2>Commits since previous run ({len(cs)})</h2><ul>{items}</ul></section>')
    for t in sorted(s["tests"], key=lambda t: (SEVERITY.index(t["light"]), t["name"])):
        tol = t.get("tolerance") or {}
        run, bench = t.get("run") or {}, t.get("bench") or {}
        kv = [("rel tol", fnum(tol.get("rel"), "{:.1e}")), ("abs tol", fnum(tol.get("abs"), "{:.1e}") or "—"),
              ("run plotfile", run.get("plotfile", "—")), ("bench plotfile", bench.get("plotfile", "—")),
              ("bench from", (bench.get("sha") or "—")[:10]), ("wall time", fnum(t.get("wall_s"), "{:.0f} s"))]
        parts = [f'<section class="card test-sec" id="{e(t["name"])}"><h3>{badge(t["light"])} {e(t["name"])}</h3>',
                 f'<div class="reason">{e(t.get("reason", ""))}</div>',
                 '<div class="grid2">' + "".join(f'<div class="kv">{k}: <b>{e(v)}</b></div>' for k, v in kv) + "</div>",
                 ]
        tables = (_var_table(t.get("grid") or [], tol.get("rel", 0), tol.get("abs"), tol.get("vars")) +
                  _var_table(t.get("particles") or [], tol.get("particle_rel", 0), tol.get("particle_abs"),
                             tol.get("vars")))
        if tables and t["light"] in ("red", "yellow"):
            parts.append(tables)
        elif tables:
            parts.append(f'<details><summary>Per-variable errors</summary>{tables}</details>')
        if t.get("compare_log"):
            parts.append(f'<details><summary>Comparison output</summary><pre>{e(t["compare_log"])}</pre></details>')
        log = _tail(t.get("log"))
        if log:
            parts.append(f'<details{" open" if t["light"] == "black" else ""}><summary>Log (last {LOG_TAIL} lines)'
                         f'</summary><pre>{e(log)}</pre></details>')
        parts.append("</section>")
        body.append("".join(parts))
    body.append('<footer>Generated by qreg.</footer>')
    return _page(f"Quokka regression {s['run_id']}", "".join(body), "../../assets/style.css", "../../assets/app.js")


RUNNING_BADGE = ('<span class="badge b-new" title="scan in progress"><span class="i" aria-hidden="true">⟳</span>'
                 'Running</span>')


def _scans_section(scans: list[dict]) -> str:
    rows = []
    for x in sorted(scans, key=lambda x: x.get("generated", ""), reverse=True):
        nb = x["breaks"]
        if x.get("running"):
            light = RUNNING_BADGE + ' <span class="meta">in progress</span>'
        else:
            light = badge("red") + f' <span class="meta">×{nb}</span>' if nb else badge("green")
        rows.append(f'<tr><td><a class="mono" href="{e(x["href"])}">{e(x["label"])}</a></td>'
                    f'<td>{light}</td><td class="num">{x["commits_total"]}</td>'
                    f'<td class="num">{x["commits_evaluated"]}</td><td>{e(x.get("generated", "")[:10])}</td></tr>')
    return ('<section class="card"><h2>Reproducibility scans</h2><p class="meta">Commit ranges bisected for '
            'commits that change any test\'s output. Green: every commit reproduces the one before it.</p>'
            '<div class="tbl-wrap"><table><thead><tr><th>Range</th><th>Breaking commits</th>'
            '<th class="num">Commits</th><th class="num">Built &amp; run</th><th>Date</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>')


_ABOUT_AFTER = {"green": "unchanged", "yellow": "replaced by this run's output",
                 "red": "replaced (the old one is archived)", "black": "unchanged (nothing to promote)",
                 "new": "this run's output"}


def _about_page(repo: str, legacy_url: str) -> str:
    rows = "".join(f'<tr><td>{badge(l)}</td><td>{e(MEANING[l])}</td><td>{e(_ABOUT_AFTER[l])}</td></tr>'
                   for l in ("green", "yellow", "red", "black", "new"))
    gh = f"https://github.com/{e(repo)}"
    body = f'''<header class="top"><h1>About this dashboard</h1><nav><a href="index.html">← Dashboard</a></nav></header>
<section class="card prose"><h2>How it works</h2>
<p>Every night at 04:00 (Canberra time) a GPU machine checks out the latest commit of
<a href="{gh}/tree/development"><code>development</code></a>, builds every GPU test in
<a href="{gh}/blob/development/regression/quokka-tests.ini"><code>regression/quokka-tests.ini</code></a>
inside the Quokka CUDA container, runs each one, and compares its <b>last plotfile</b> with that
test's <b>benchmark</b> using AMReX <code>fcompare</code> (and <code>particle_compare</code> for
particle tests). The step numbers of the two plotfiles need not match; steps, simulation times and
the relative time difference are shown so that timestep drift is visible.</p>
<p><b>The benchmark is always rolled forward.</b> The benchmark is the output of the previous
night, so each night only flags what changed since the previous one; a change is reported once,
on the night it lands, and becomes the new reference afterwards.</p>
<p>When a test fails (red or black) but was fine the previous night, the PRs merged in between
are <b>bisected</b>: only the failing test is rebuilt and run at the PRs in between, to name the
PR that broke it. If no PR was merged, the failure means the test is not reproducible from run to
run. An automated agent then reads the breaking PR's diff and reports whether the change looks
intended, or opens an issue if it is clearly a bug.</p></section>
<section class="card prose"><h2>Lights</h2>
<div class="tbl-wrap"><table><thead><tr><th>Light</th><th>Meaning</th><th>Benchmark afterwards</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p>A test is reproducible if it is <b>bitwise identical</b>, or <b>within tolerance</b>: every
variable's maximum relative error is at or below its tolerance (default 10<sup>-10</sup>).
DiskGalaxy is not bitwise reproducible on GPUs, so it has 0.2% for hydro/MHD fields and 0.5% for
particle data and particle-deposited fields. Run pages list the tolerance for each variable.
Beyond tolerance, NaNs, a
missing variable or a different grid structure is red. There is no rerun: a test that stops
being reproducible is a failure to look at. Lights are shown with an icon as well as a colour.</p></section>
<section class="card prose"><h2>Reading the dashboard</h2>
<ul>
<li><b>Banner</b>: the latest night's overall light (the worst test), its PR, and
&ldquo;<i>test</i> broken by #N&rdquo; for failures whose breaking PR was found.</li>
<li><b>Latest run</b>: one row per test: maximum relative and absolute errors and the variable
where they occur, step and simulation time of the run vs the benchmark, and wall time. Click a
column header to sort, a test name for its details.</li>
<li><b>History</b>: one row per test and one column per <b>PR</b> (most recent on the right).
Commits are named by their PR number. Normally a night is a single column, its last PR. A night
with a failure adds two columns before it: <b>✓ #N</b>, the last reproducible PR (it still
reproduces the previous benchmark), and <b>✕ #M</b>, the breaking PR. Tests that were not run at those PRs are
shown hollow. Nights are separated by a small gap; hover over a cell or label for the PR title
and the date, click it for the run page.</li>
<li><b>Run pages</b>: per-variable errors for every test (✓ identical, ≈ within tolerance,
✕ beyond), the comparison output, the tail of the run log, the <b>Breaking PRs</b> table (last
reproducible PR, breaking PR, and the errors across that single PR), the PRs merged since the
previous night, and the agent's analysis.</li>
<li><b>Reproducibility scans</b>: on-demand audits of a range of PRs that list every PR breaking
any test's reproducibility relative to the PR before it. Every test runs at the two ends of the
range; only tests that differ are bisected.</li>
</ul>
<p class="meta">Older reports from the previous regression system:
<a href="{e(legacy_url)}">legacy regtest tables</a>. The site is generated by qreg; full logs and
plotfiles stay on the regression machine.</p></section>'''
    return _page("About · Quokka nightly regression", body, "assets/style.css", None)


def render_nightly(summaries: list[dict], out: Path, legacy_url: str = "../index.html",
                   repo: str = "quokka-astro/quokka", runs_dir: Path | None = None,
                   scans: list[dict] | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)
    for f in ("style.css", "app.js"):
        shutil.copy(ASSETS / f, out / "assets" / f)
    summaries = sorted(summaries, key=lambda s: s.get("started", s["run_id"]))
    for s in summaries:
        agent = None
        if runs_dir and (runs_dir / s["run_id"] / "agent.md").is_file():
            agent = (runs_dir / s["run_id"] / "agent.md").read_text()
        d = out / "runs" / s["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(_run_page(s, repo, agent, runs_dir))
    (out / "about.html").write_text(_about_page(repo, legacy_url))
    body = [f'<header class="top"><h1>Quokka nightly regression</h1><nav>'
            f'<a href="about.html">About</a>'
            f'<a href="{e(legacy_url)}">Legacy regtest reports</a>'
            f'<a href="https://github.com/{e(repo)}">Quokka on GitHub</a></nav></header>']
    if summaries:
        latest = summaries[-1]
        href = f'runs/{e(latest["run_id"])}/index.html'
        body.append(_banner(latest, repo, href))
        body.append(f'<section class="card"><h2>Latest run</h2>{_tests_table(latest, href)}</section>')
        body.append(f'<section class="card"><h2>History (last {min(HISTORY, len(summaries))} runs)</h2>'
                    f'{_history(summaries, repo)}</section>')
    else:
        body.append('<section class="card">No runs yet.</section>')
    if scans:
        body.append(_scans_section(scans))
    body.append('<footer>Lights compare each run with the previous benchmark; every non-green result '
                'becomes the new benchmark. <a href="about.html">How to read this page</a>.</footer>')
    (out / "index.html").write_text(_page("Quokka nightly regression", "".join(body),
                                          "assets/style.css", "assets/app.js"))
    return out / "index.html"


def _publish_scan_config(src: Path, dst: Path) -> None:
    """Publish a scan's saved config as .txt (browsers display it instead of downloading it).
    Scans saved before the public/private split kept the raw site config: publish those
    regenerated without the private keys (comments are lost), and nothing if it doesn't parse."""
    dst.unlink(missing_ok=True)
    if not src.is_file():
        return
    text = src.read_text()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return

    def has(d, path):
        return path[0] in d and (len(path) == 1 or (isinstance(d[path[0]], dict) and has(d[path[0]], path[1:])))

    if any(has(data, k) for k in config.PRIVATE_KEYS):
        text = config.public_toml(data)
    dst.write_text(text)


def publish_local(cfg: Config, out: Path | None = None, log=print) -> Path:
    """Render all run summaries into the Pages clone (web/<subdir>) or web-preview/<subdir>."""
    from .nightly import load_summaries
    web = Path(cfg.pages.get("repo_dir", cfg.paths.web))
    sub = cfg.pages.get("subdir", "nightly")
    if out is None:
        out = (web if (web / ".git").exists() else cfg.paths.root / "web-preview") / sub
    keep = int(cfg.retention.get("pages_days", 180))
    sums = load_summaries(cfg)
    if out.joinpath("runs").is_dir() and sums:
        from datetime import date
        today = date.fromisoformat(sums[-1]["date"])
        for d in out.joinpath("runs").iterdir():
            try:
                if (today - date.fromisoformat(d.name[:10])).days > keep:
                    shutil.rmtree(d)
            except ValueError:
                pass
    repo = cfg.github.get("repo", "quokka-astro/quokka")
    scans = []
    for rj in sorted(cfg.paths.scans.glob("*/report.json")):   # unfinished scans have no report.json
        try:
            rep = json.loads(rj.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        slug = scan_slug(rep)
        dst = out / "scans" / slug
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.toml").unlink(missing_ok=True)     # served as application/toml: browsers download it
        _publish_scan_config(rj.parent / "config.toml", dst / "config.toml.txt")
        render_scan(rep, dst, repo, filename="index.html", home="../../index.html", markdown=False)
        scans.append({"label": scan_label(rep), "href": f"scans/{slug}/index.html", "breaks": len(rep["breaks"]),
                      "commits_total": rep["commits_total"], "commits_evaluated": rep["commits_evaluated"],
                      "running": rep.get("status") == "running",
                      "generated": rep.get("generated", "")})
    p = render_nightly(sums, out, cfg.pages.get("legacy_index", "../index.html"), repo, cfg.paths.runs, scans)
    _hide_root(out, cfg.paths.root)
    log(f"report: {p}")
    return p


def _hide_root(out: Path, root: Path) -> None:
    """Replace the private deployment root in every published page and text file by "$QR_ROOT"
    (log tails and comparison commands carry absolute paths)."""
    roots = sorted({str(root), str(root.resolve())}, key=len, reverse=True)
    for f in out.rglob("*"):
        if f.suffix not in (".html", ".txt") or ".git" in f.relative_to(out).parts or not f.is_file():
            continue
        text = f.read_text(errors="replace")
        new = text
        for r in roots:
            new = new.replace(r, "$QR_ROOT")
        if new != text:
            f.write_text(new)


# ---------------------------------------------------------------- scan
def _subjects(rep: dict) -> dict[str, str]:
    subj = {c["sha"]: c.get("subject", "") for c in rep.get("commits", [])}
    subj.update({br["sha"]: br.get("subject", "") for br in rep.get("breaks", [])})
    return subj


def scan_label(rep: dict) -> str:
    a, b = rep["range"]
    subj = _subjects(rep)
    return tags.range_label(a, subj.get(a), b, subj.get(b))


def scan_slug(rep: dict) -> str:
    a, b = rep["range"]
    subj = _subjects(rep)
    return tags.slug(a, subj.get(a), b, subj.get(b))


def render_scan(rep: dict, out: Path, repo: str = "quokka-astro/quokka", filename: str = "report.html",
                home: str | None = None, markdown: bool = True) -> Path:
    """Self-contained scan report. On the website: filename="index.html", home=link back to the dashboard."""
    out.mkdir(parents=True, exist_ok=True)
    a, b = rep["range"]
    subj = _subjects(rep)
    label = scan_label(rep)
    nb = len(rep["breaks"])
    if rep.get("rel_tol_override") is not None:
        tol_note = f'<code>--rel-tol {rep["rel_tol_override"]:.0e}</code> for every test'
    else:
        tol_note = "per-test tolerances"
    conf = next((n for n in ("config.toml.txt", "config.toml") if (out / n).is_file()), None)
    if conf:
        tol_note += f' (<a href="{conf}">config.toml used</a>)'
    nav = (f'<nav><a href="{e(home)}">← Dashboard</a><a href="{e(home.replace("index.html", "about.html"))}">About</a></nav>'
           if home else "")
    running = rep.get("status") == "running"
    title = f'<header class="top"><h1>Reproducibility scan <span class="mono">{e(label)}</span></h1>{nav}</header>'
    if running:
        tail = "\n".join(rep.get("log_tail") or [])
        running_lg = RUNNING_BADGE.replace('class="badge', 'class="badge lg')   # outside the f-string: Python 3.11
        head = (title + f'<section class="card banner"><div>{running_lg}</div><div>'
                f'<div class="alert-text" style="color:var(--ink)">Scan in progress</div>'
                f'<div class="meta">Now: <b>{e(rep.get("current") or "")}</b></div>'
                f'<div class="meta"><b>{rep["commits_total"]}</b> commits in range · <b>{rep["commits_evaluated"]}</b> '
                f'built and run so far · {tol_note} · running for {fnum((rep.get("wall_s") or 0) / 3600, "{:.1f}")} h'
                f' · updated {e(rep.get("generated", ""))}</div>'
                '<div class="meta">This page is re-published after every stage; breaking commits are listed '
                'when the scan finishes.</div></div></section>'
                + (f'<section class="card"><h2>Latest log</h2><pre>{e(tail)}</pre></section>' if tail else ""))
        rep = {**rep, "breaks": []}
        nb = 0
    else:
        head = None
    head = head or (title + f'<section class="card banner{" alert" if nb else ""}"><div>{badge("red" if nb else "green", big=True)}</div><div>'
            f'<div class="{"alert-text" if nb else "meta"}">{nb} commit{"s" if nb != 1 else ""} break reproducibility</div>'
            f'<div class="meta"><b>{rep["commits_total"]}</b> commits in range · <b>{rep["commits_evaluated"]}</b> built and run'
            f' (bisection) · {tol_note} · wall time {fnum((rep.get("wall_s") or 0) / 3600, "{:.1f}")} h'
            f' · generated {e(rep.get("generated", ""))}</div></div></section>')
    body = [head]
    if nb:
        rows = []
        for br in rep["breaks"]:
            for i, t in enumerate(br["tests"]):
                first = i == 0
                where = (f'<div class="meta">somewhere in {len(br["skipped"])} unbuildable commits after '
                         f'{_commit_link(repo, br["before"], subj.get(br["before"]))}</div>') if br.get("skipped") else ""
                w = t.get("worst") or {}
                rows.append(
                    f'<tr class="{"row-red" if t.get("light") == "red" else ""}">'
                    + (f'<td rowspan="{len(br["tests"])}">{_commit_link(repo, br["sha"], br.get("subject"))}</td>'
                       f'<td rowspan="{len(br["tests"])}">{e(tags.title(br.get("subject")))}{where}<div class="meta">{e(br.get("author", ""))} · {e(br.get("date", "")[:10])}</div></td>'
                       if first else "")
                    + f'<td>{e(t["name"])}</td><td>{badge(t.get("light", "black"))}</td>'
                    f'<td class="num">{fnum(t.get("max_rel"))}</td><td class="num">{fnum(t.get("max_abs"))}</td>'
                    f'<td class="mono">{e(w.get("name", ""))}</td>'
                    f'<td class="num">{e(" → ".join(str(x) for x in t.get("steps", [])))}</td></tr>')
        body.append('<section class="card"><h2>Breaking commits</h2><div class="tbl-wrap"><table><thead><tr>'
                    '<th>Commit</th><th>Subject</th><th>Test</th><th>Light</th><th class="num">Max rel err</th>'
                    '<th class="num">Max abs err</th><th>Worst variable</th><th class="num">Step before → after</th>'
                    f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')
    by_test: dict[str, dict] = {}        # test -> {"reasons": {reason: [commit sha, ...]}}
    for k, v in (rep.get("black") or {}).items():
        sha = k.split("#")[0]
        for t, r in v.items():
            shas = by_test.setdefault(t, {}).setdefault(r, [])
            if sha not in shas:
                shas.append(sha)
    if by_test:
        items = []
        for t in sorted(by_test):
            for r, shas in by_test[t].items():
                links = ", ".join(_commit_link(repo, x, subj.get(x)) for x in shas)
                items.append(f'<li><b>{e(t)}</b> at {links}: <span class="mono">{e(r)}</span></li>')
        body.append('<section class="card"><h2>Tests that did not build or run</h2><p class="meta">A test that fails '
                    'at both ends of the range counts as reproduced.</p>'
                    f'<ul>{"".join(items)}</ul></section>')
    ev = {c["sha"]: c.get("tests_run") for c in rep.get("evaluated", [])}
    reused = {c["sha"]: c.get("tests_reused") or [] for c in rep.get("evaluated", [])}
    ntests = len(rep.get("tests", []))

    def ran(sha):
        if sha not in ev:
            return "inferred"
        tr = ev[sha]
        ru = reused.get(sha) or []
        if ru:
            done = [t for t in (tr or []) if t not in ru]
            return ((f"ran {e(', '.join(done))}; " if done else "") + "nightly benchmark reused for " +
                    ("all tests" if len(ru) >= ntests else e(", ".join(ru))))
        if tr is None or len(tr) >= ntests:
            return "built &amp; run: all tests"
        return "built &amp; run: " + e(", ".join(tr)) + " only"
    brk = {b_["sha"] for b_ in rep["breaks"]}
    items = "".join(f'<tr><td>{_commit_link(repo, c["sha"], c.get("subject"))}</td><td>{e(tags.title(c.get("subject")))}</td>'
                    f'<td>{ran(c["sha"])}</td>'
                    f'<td>{badge("red") if c["sha"] in brk else ""}</td></tr>' for c in rep.get("commits", []))
    body.append(f'<section class="card"><h2>All commits in range</h2><div class="tbl-wrap"><table><thead><tr><th>Commit</th>'
                f'<th>Subject</th><th>Status</th><th></th></tr></thead><tbody>{items}</tbody></table></div></section>')
    body.append(f'<footer>Tests: {e(", ".join(rep.get("tests", [])))}. Generated by qreg scan.</footer>')
    html_path = out / filename
    html_path.write_text(_page(f"Quokka scan {label}", "".join(body), None, None, inline_css=True))
    if not markdown:
        return html_path
    md = [f"# Reproducibility scan `{label}`", "",
          f"{nb} breaking commit(s) among {rep['commits_total']} ({rep['commits_evaluated']} built and run).", ""]
    if nb:
        md += ["| Commit | Subject | Test | Light | Max rel err | Max abs err |", "|---|---|---|---|---|---|"]
        for br in rep["breaks"]:
            for t in br["tests"]:
                md.append(f"| {tags.tag(br['sha'], br.get('subject'))} | {tags.title(br.get('subject')).replace('|', '/')} | {t['name']} | {t.get('light')} | "
                          f"{fnum(t.get('max_rel'))} | {fnum(t.get('max_abs'))} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    return html_path
