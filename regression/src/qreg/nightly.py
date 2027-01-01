"""Nightly pipeline: evaluate HEAD of development, compare to benchmarks, roll forward."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import benchmarks, compare, engine, gitutil, ini, plotfile, scan, tools
from .config import Config
from .engine import TestRun
from .plotfile import Plotfile

_BLACK = {"build_failed", "setup_failed", "crashed", "timeout", "no_output"}


def _write_json(path: Path, obj) -> None:
    """Write via a sibling temporary file and rename, so an interrupted write never leaves a
    truncated summary behind (deliver and the next nightly read every summary)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


@contextlib.contextmanager
def summary_lock(path: Path):
    """flock(2) on a sibling of summary.json, held by every read-modify-write of it, so that
    `bisect` and `deliver` run by hand next to each other never write back a stale copy."""
    with open(path.with_name(path.name + ".lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def judge(tr: TestRun, bench: Plotfile | None, spec: ini.TestSpec, seed: bool,
          compare_fn: Callable[[Path, Path, ini.TestSpec], compare.Comparison]) -> dict:
    """Light + promotion decision for one test. compare_fn(bench_path, run_path, spec)."""
    r = {"name": tr.name, "status": tr.status, "reason": tr.reason, "wall_s": tr.wall_s,
         "log": str(tr.log) if tr.log else None, "light": None, "promote": False,
         "max_rel": None, "max_abs": None, "worst": None, "grid": [], "particles": [],
         "run": None, "bench": None, "time_drift": None, "compare_log": ""}
    if tr.plotfile:
        r["run"] = {"step": tr.plotfile.step, "time": tr.plotfile.time, "plotfile": tr.plotfile.path.name}
    if bench:
        r["bench"] = {"step": bench.step, "time": bench.time, "plotfile": bench.path.name}
    if tr.status == "skipped":
        r["light"] = "skipped"
        return r
    if tr.status in _BLACK:
        r["light"] = "black"
        return r
    if seed or bench is None:
        r["light"], r["promote"] = "new", True
        r["reason"] = "baseline" if seed else "no previous benchmark"
        return r
    c = compare_fn(bench.path, tr.plotfile.path, spec)
    r.update(light=c.light, reason=c.reason, promote=c.light != "green",
             max_rel=c.max_rel, max_abs=c.max_abs, compare_log=c.log,
             worst=c.worst.as_dict() if c.worst else None,
             grid=[v.as_dict() for v in c.grid], particles=[v.as_dict() for v in c.particles])
    if bench.time:
        r["time_drift"] = abs(tr.plotfile.time - bench.time) / abs(bench.time)
    return r


def promote_all(cfg: Config, summary_path: Path, log=print) -> bool:
    """Promote every test marked promote=True; record outcome per test in the summary."""
    s = json.loads(summary_path.read_text())
    outdir = summary_path.parent
    ok = True
    for t in s["tests"]:
        if not t.get("promote") or t.get("promoted"):
            continue
        try:
            pf = plotfile.find_last(outdir / t["name"], f'{t["name"]}_plt')
            if pf is None or pf.path.name != (t.get("run") or {}).get("plotfile"):
                raise FileNotFoundError(f"run plotfile for {t['name']} not found")
            benchmarks.promote(cfg, t["name"], pf, {"quokka_sha": s["quokka"]["sha"], "run_id": s["run_id"],
                                                    "light": t["light"]}, s["date"])
            t["promoted"] = True
        except Exception as exc:  # keep going; the failure is recorded and reported
            t["promoted"] = False
            t["promote_error"] = str(exc)[:300]
            log(f"promotion failed for {t['name']}: {exc}")
            ok = False
        with summary_lock(summary_path):   # merge this test's outcome into the current summary
            cur = json.loads(summary_path.read_text())
            for ct in cur["tests"]:
                if ct["name"] == t["name"]:
                    ct["promoted"] = t["promoted"]
                    if "promote_error" in t:
                        ct["promote_error"] = t["promote_error"]
            _write_json(summary_path, cur)
    return ok


# Lights of the previous run under which its benchmark equals that run's own output
# (non-green results were promoted; green ones are bitwise identical to the benchmark).
_BASE_OK = {"green", "yellow", "red", "new"}


def _seed_result(name: str, pf: Plotfile | None, dst_dir: Path, status="ok", reason="") -> dict:
    r = {"name": name, "status": status, "reason": reason, "wall_s": 0.0, "log": None, "seeded": True,
         "plotfile": None}
    if pf is not None:
        dst = dst_dir / name / pf.path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        scan._link_copy(pf.path, dst)
        r["plotfile"] = {"path": str(dst), "step": pf.step, "time": pf.time}
    return r


def prepare_bisect(cfg: Config, summary: dict, outdir: Path, prev: dict | None, results: dict, log=print,
                   history: list[dict] | None = None) -> None:
    """Before promotion: for each test that failed tonight (red/black) but was fine the last time it
    ran, seed a bisection between that run's commit and tonight's with both known outputs
    (hard-linked copies of the old benchmark and of tonight's plotfile). `qreg bisect` runs it.
    `history` (earlier summaries, oldest first; default [prev]) finds the last run of a test that
    `--tests` left out of the previous run. Each test is bisected from its own last run (`starts`,
    when they differ), seeded there with its benchmark, which is that run's output; the commit list
    runs from the oldest of them."""
    runs = [h for h in (history if history is not None else [prev] if prev else [])
            if h and h.get("quokka", {}).get("sha")]
    if not runs:
        return
    todo, last = [], {}
    for t in summary["tests"]:
        if t["light"] not in ("red", "black"):
            continue
        lr = next((h for h in reversed(runs) if any(x["name"] == t["name"] for x in h.get("tests", []))), None)
        pt = next((x for x in lr["tests"] if x["name"] == t["name"]), None) if lr else None
        if not pt or pt.get("light") not in _BASE_OK or (pt.get("promote") and pt.get("promoted") is False):
            continue                      # failed (or unknown) last time too: nothing to pin on the new PRs
        todo.append(t["name"])
        last[t["name"]] = lr
    if not todo:
        return
    base_run = min(last.values(), key=lambda h: next(i for i, x in enumerate(runs) if x is h))
    base, head = base_run["quokka"]["sha"], summary["quokka"]["sha"]
    commits = summary.get("commits_since") or []
    if base_run is not runs[-1]:      # an older start than the previous run: its own commit list
        try:
            commits = gitutil.log_range(cfg.paths.quokka, base, head)
        except RuntimeError as exc:
            log(f"bisect: cannot list commits since {base[:10]}: {exc}")
            return
    if not commits:
        summary["bisect"] = {"status": "none", "tests": todo,
                             "reason": "no new commits since the previous run: not reproducible run to run"}
        return
    bdir = outdir / "bisect"
    ses = scan.Session(cfg, bdir, [base, head], {}, [], log)
    seeded, starts = [], {}
    in_range = {base} | {c["sha"] for c in commits}
    for name in todo:
        bench = benchmarks.current(cfg, name)
        if bench is None:
            continue
        start = last[name]["quokka"]["sha"]
        if start not in in_range:       # not on the listed history: cannot start there
            continue
        ses.seed(start, name, _seed_result(name, bench, bdir / start))
        if start != base:
            starts[name] = start
        tr = results.get(name)
        if tr is not None and tr.status == "ok" and tr.plotfile:
            ses.seed(head, name, _seed_result(name, tr.plotfile, bdir / head))
        else:
            ses.seed(head, name, _seed_result(name, None, bdir / head, status=tr.status if tr else "no_output",
                                              reason=tr.reason if tr else ""))
        seeded.append(name)
    if seeded:
        summary["bisect"] = {"status": "pending", "tests": seeded, "base": base, "base_run": base_run["run_id"],
                             "base_subject": base_run["quokka"].get("subject", "")}
        if commits is not summary.get("commits_since"):
            summary["bisect"]["commits"] = commits
        if starts:
            summary["bisect"]["starts"] = starts
        log(f"bisect pending for {', '.join(seeded)} ({len(commits)} commits since {base_run['run_id']})")


def bisect(cfg: Config, run_id: str, log=print, specs: list | None = None,
           evaluate_fn=None, compare_fn=None) -> dict:
    """Find, for each failing test of run `run_id`, the PR(s) that broke it: bisect between the
    previous run's commit and tonight's, running only that test at the commits in between."""
    path = cfg.paths.runs / run_id / "summary.json"
    s = json.loads(path.read_text())
    b = s.get("bisect") or {}
    if b.get("status") != "pending":
        return s
    names, base = b["tests"], b["base"]
    cs = b.get("commits") or s.get("commits_since") or []
    shas = [base] + [c["sha"] for c in cs]
    info = {c["sha"]: c for c in cs}
    info[base] = {"sha": base, "subject": b.get("base_subject", "")}
    if specs is None:
        specs = list(scan.specs_at(cfg, s["quokka"]["sha"]).values())
    specs = [sp for sp in specs if sp.name in names]
    missing = sorted(set(names) - {sp.name for sp in specs})
    if not specs:   # keep the bisection pending rather than mark it done without looking
        raise engine.InfraError(f"no test definition for {', '.join(missing)} at {s['quokka']['sha'][:10]}")
    ses = scan.Session(cfg, path.parent / "bisect", shas, info, specs, log,
                       evaluate_fn=evaluate_fn, compare_fn=compare_fn)
    # each test from its own start (its last run; the base unless `starts` says otherwise)
    start_of = {sp.name: (b.get("starts") or {}).get(sp.name, base) for sp in specs}
    start_of = {n: (st if st in shas else base) for n, st in start_of.items()}
    breaks: dict = {}
    for st in sorted(set(start_of.values()), key=shas.index):
        group = [n for n, x in start_of.items() if x == st]
        breaks.update(scan.find_breaks(shas[shas.index(st):], group, ses.comparison, ses.usable, ses.ev, log))
    culprits: dict[str, list] = {}
    for t in s["tests"]:
        if t["name"] not in breaks:
            continue
        t["culprits"] = culprits[t["name"]] = []
        start = start_of[t["name"]]
        for br in breaks[t["name"]]:
            d = ses.describe(t["name"], br)
            if br.before == start:
                before_light = "green"
            else:
                c = ses.comparison(t["name"], start, br.before)
                before_light = c["light"] if c else "black"
            t["culprits"].append({
                "before": br.before, "after": br.after, "skipped": br.skipped, "kind": br.kind,
                "before_subject": info.get(br.before, {}).get("subject", ""),
                "after_subject": info.get(br.after, {}).get("subject", ""),
                "light": d.get("light"), "reason": d.get("reason", ""), "max_rel": d.get("max_rel"),
                "max_abs": d.get("max_abs"), "worst": d.get("worst"), "before_light": before_light})
        log(f"{t['name']}: broken by " + (", ".join(c["after"][:10] for c in t["culprits"]) or "nothing found"))
    runs = {k: sorted(n for n, r in v.items() if not r.get("seeded"))
            for k, v in ses.st.data["evals"].items() if any(not r.get("seeded") for r in v.values())}
    # The builds above took a long time: merge into the summary as it is now (deliver may have
    # written it meanwhile), not into the copy read at the start.
    with summary_lock(path):
        s = json.loads(path.read_text())
        b = s.get("bisect") or {}
        if b.get("status") != "pending":   # another bisect of this run finished first
            return s
        for t in s["tests"]:
            if t["name"] in culprits:
                t["culprits"] = culprits[t["name"]]
        b["runs"] = runs
        if missing:   # bisect what is defined; stay pending (seeds kept) until the rest can be bisected too
            b["missing"] = missing
            _write_json(path, s)
            raise engine.InfraError(f"no test definition for {', '.join(missing)} at {s['quokka']['sha'][:10]}")
        b.pop("missing", None)
        b["status"] = "done"
        ses.cleanup(breaks)
        _write_json(path, s)
    return s


def exit_code(counts: dict) -> int:
    if counts.get("black"):
        return 2
    if counts.get("red"):
        return 1
    return 0


def next_run_id(day: str, existing: set[str]) -> str:
    if day not in existing:
        return day
    i = 1
    while f"{day}-{i}" in existing:
        i += 1
    return f"{day}-{i}"


def load_summaries(cfg: Config) -> list[dict]:
    out = []
    for p in sorted(cfg.paths.runs.glob("*/summary.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    out.sort(key=lambda s: s.get("started", ""))
    return out


def run(cfg: Config, commit: str | None = None, seed: bool = False, only: list[str] | None = None,
        rebuild_fcompare: bool | None = None, log=print) -> dict:
    q = cfg.paths.quokka
    gitutil.fetch(q)
    sha = gitutil.checkout(q, commit or f"origin/{cfg.quokka_branch}")
    info = gitutil.commit_info(q, sha)
    day = datetime.now().strftime("%Y-%m-%d")
    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    run_id = next_run_id(day, {p.name for p in cfg.paths.runs.iterdir()})
    outdir = cfg.paths.runs / run_id
    log(f"run {run_id}: quokka {sha[:10]} {info['subject']}")
    history = load_summaries(cfg)
    prev = history[-1] if history else None
    commits_since = []
    if prev and prev.get("quokka", {}).get("sha"):
        try:
            commits_since = gitutil.log_range(q, prev["quokka"]["sha"], sha)
        except RuntimeError:
            commits_since = []
    specs = ini.load_tests(cfg.paths.ini, cfg, only=only)
    toolsdir = tools.ensure(cfg, rebuild_fcompare, log)
    results = engine.evaluate(cfg, sha, outdir, specs, log, checkout=False)

    def cmp(bench, runpf, spec):
        return compare.compare_plotfiles(toolsdir, bench, runpf, spec)

    tests = []
    for spec in specs:
        tr = results[spec.name]
        bench = benchmarks.current(cfg, spec.name)
        r = judge(tr, bench, spec, seed, cmp)
        r["tolerance"] = {"rel": spec.rel_tol, "abs": spec.abs_tol,
                          "particle_rel": spec.particle_rel_tol, "particle_abs": spec.particle_abs_tol,
                          "vars": dict(spec.var_rel_tol)}
        if bench:
            r["bench"]["sha"] = benchmarks.meta(cfg, spec.name).get("quokka_sha")
        if r["compare_log"]:
            (outdir / spec.name / "compare.log").write_text(r["compare_log"])
        r["promoted"] = False
        tests.append(r)
        log(f"{spec.name}: {r['light']} {r['reason']}")
    counts: dict[str, int] = {}
    for r in tests:
        counts[r["light"]] = counts.get(r["light"], 0) + 1
    summary = {
        "kind": "nightly", "run_id": run_id, "date": day, "started": datetime.now().isoformat(timespec="seconds"),
        "quokka": info, "amrex_sha": gitutil.submodule_sha(q, "extern/amrex"),
        "prev_run_id": prev["run_id"] if prev else None, "commits_since": commits_since,
        "seed": seed, "tests": tests, "counts": counts, "undelivered": True,
    }
    summary["exit_code"] = exit_code(counts)
    if not seed:
        prepare_bisect(cfg, summary, outdir, prev, results, log, history=history)   # needs the benchmarks BEFORE promotion
    # Record the result BEFORE any benchmark is replaced.
    _write_json(outdir / "summary.json", summary)
    promoted_ok = promote_all(cfg, outdir / "summary.json", log)
    with summary_lock(outdir / "summary.json"):
        summary = json.loads((outdir / "summary.json").read_text())   # promote_all set the "promoted" flags
        if not promoted_ok:
            summary["exit_code"] = 3  # benchmark not rolled forward: needs a human
            _write_json(outdir / "summary.json", summary)
    failed = {t["name"] for t in summary["tests"] if t.get("promote") and not t.get("promoted")}
    # Plotfiles are now either promoted (copied) or identical to the benchmark: purge them.
    for spec in specs:
        if spec.name in failed:
            continue  # keep the plotfile so the promotion can be redone
        for p in (outdir / spec.name).glob(f"{spec.name}_*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
    benchmarks.prune(cfg, day)
    return summary


def page_url(cfg: Config, run_id: str) -> str:
    base = cfg.pages.get("base_url", "").rstrip("/")
    sub = cfg.pages.get("subdir", "nightly").strip("/")
    return "/".join(x for x in (base, sub, "runs", run_id, "index.html") if x)


def deliver(cfg: Config, post_fn=None, log=print) -> bool:
    """Post Slack for every summary still marked undelivered (oldest first). True if all delivered."""
    from . import slack
    if post_fn is None:
        def post_fn(payload, path):
            return slack.post(cfg, payload, path, log=log)
    all_ok = True
    paths = sorted(cfg.paths.runs.glob("*/summary.json"))
    newest = max((json.loads(p.read_text()).get("date", "") for p in paths), default="")
    for p in paths:
        # held across read, post and write: a concurrent bisect neither loses its result to this
        # write nor gets a second post (it waits for the post, a few seconds at most)
        with summary_lock(p):
            s = json.loads(p.read_text())
            if not s.get("undelivered"):
                continue
            if newest and (datetime.fromisoformat(newest) - datetime.fromisoformat(s["date"])).days > 7:
                continue  # too old to be worth posting
            payload = slack.nightly_message(s, page_url(cfg, s["run_id"]), cfg.github.get("repo", "quokka-astro/quokka"))
            if post_fn(payload, p.parent / "slack.json"):
                s["undelivered"] = False
                _write_json(p, s)
            else:
                all_ok = False
    return all_ok
