"""Commit-range scan: find every commit that breaks reproducibility, by bisection.

The algorithm (bisect_breaks) is pure; run() wires it to real builds and fcompare.
"""
from __future__ import annotations

import collections
import contextlib
import fcntl
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import benchmarks, compare, engine, gitutil, ini, tags, tools
from .config import Config
from .plotfile import Plotfile


@dataclass
class Break:
    test: str
    before: str
    after: str
    skipped: list[str] = field(default_factory=list)
    kind: str = "changed"   # changed | black (stopped building/running) | fixed (started working)


class OptionsMismatch(RuntimeError):
    pass


Same = Callable[[str, str, str], "bool | None"]


def bisect_breaks(commits: list[str], same: Same, tests: list[str]) -> dict[str, list[Break]]:
    """commits oldest->newest. same(test, a, b) -> True/False, or None if a side is unusable."""
    out: dict[str, list[Break]] = {}
    for test in tests:
        found: list[Break] = []

        def usable(i):
            return same(test, commits[i], commits[i]) is not None

        def split(lo: int, hi: int):
            s = same(test, commits[lo], commits[hi])
            if s:
                return
            if hi == lo + 1:
                found.append(Break(test, commits[lo], commits[hi]))
                return
            mid = (lo + hi) // 2
            order = [mid]
            for d in range(1, hi - lo):
                order += [mid + d, mid - d]
            probe = next((m for m in order if lo < m < hi and usable(m)), None)
            if probe is None:
                found.append(Break(test, commits[lo], commits[hi], commits[lo + 1:hi]))
                return
            split(lo, probe)
            split(probe, hi)

        lo, hi = 0, len(commits) - 1

        def boundary(good: int, bad: int) -> tuple[int, int]:
            """Adjacent (g, b) with usable(g), not usable(b), between a good and a bad index."""
            while abs(bad - good) > 1:
                m = (good + bad) // 2
                if usable(m):
                    good = m
                else:
                    bad = m
            return good, bad

        if not usable(lo) and not usable(hi):
            out[test] = []   # fails to run at both ends: counts as reproduced, nothing to look for
            continue
        elif not usable(lo):
            g, b = boundary(hi, lo)
            found.append(Break(test, commits[b], commits[g], kind="fixed"))
            lo = g
        elif not usable(hi):
            g, b = boundary(lo, hi)
            found.append(Break(test, commits[g], commits[b], kind="black"))
            hi = g
        if lo < hi:
            split(lo, hi)
        found.sort(key=lambda b: commits.index(b.after))
        out[test] = found
    return out


class State:
    """Persistent scan state: per-commit evaluation results and pairwise comparisons."""

    def __init__(self, data: dict):
        self.data = data
        data.setdefault("evals", {})
        data.setdefault("pairs", {})

    def check_options(self, tests: list[str], rel_tol: float) -> None:
        opts = {"tests": sorted(tests), "rel_tol": rel_tol}
        have = self.data.setdefault("options", opts)
        if have != opts:
            raise OptionsMismatch(f"this scan directory was created with {have}, not {opts}; "
                                  "delete its state.json (or the directory) to start over")

    def get_or_eval(self, key: str, tests: list[str], evaluate: Callable[[str, list[str]], dict]) -> dict:
        """Results for `tests` at commit `key`; evaluates only those not cached. A result whose
        plotfile was cleaned up still counts (it is re-run only if a comparison needs the plotfile)."""
        have = self.data["evals"].setdefault(key, {})
        missing = [t for t in tests if t not in have]
        if missing:
            have.update(evaluate(key, missing))
        return have


def find_breaks(shas: list[str], names: list[str], comparison, usable, ev, log=print) -> dict[str, list[Break]]:
    """Every test at the two ends; then only the tests whose output differs beyond their configured
    tolerance (or that start/stop running) are bisected, one test at a time. No commit is run twice:
    a difference within tolerance counts as the same, anything beyond it is a break to inspect.
    comparison(test, ka, kb) -> dict | None (None: a side failed to run); usable(test, key) -> bool;
    ev(key, tests) evaluates. A test that fails to run at both ends counts as reproduced."""
    a, b = shas[0], shas[-1]
    ev(a, names)
    ev(b, names)

    def same(test, x, y):
        if x == y:
            return True if usable(test, x) else None
        c = comparison(test, x, y)
        if c is None:
            return None
        return c["light"] in ("green", "yellow")

    cands = []
    for t in names:
        ua, ub = usable(t, a), usable(t, b)
        if (ua and ub and not same(t, a, b)) or ua != ub:
            cands.append(t)
    if cands:
        log(f"differ between ends: {', '.join(cands)}; bisecting only these")
    breaks = bisect_breaks(shas, same, cands)
    for t in names:
        breaks.setdefault(t, [])
    return breaks


_RUN_FIELDS = ("target", "input_file", "dim", "cmake_opts", "numprocs", "use_mpi", "runtime_params", "link_files")


def _run_key(spec: ini.TestSpec) -> tuple:
    """What determines a test's output (tolerances do not)."""
    return tuple(str(getattr(spec, f)) for f in _RUN_FIELDS)


def run_key_json(spec: ini.TestSpec) -> list:
    """The run settings of a test as stored with each result (JSON round-trips lists, not tuples)."""
    return json.loads(json.dumps(list(_run_key(spec)), default=str))


_FAILED = {"build_failed", "crashed", "timeout", "no_output", "setup_failed"}


def recorded_failures(cfg: Config, sha: str) -> dict:
    """{test: (result, source, run_key or None)} for failures already recorded at `sha` by a
    nightly run (summary.json) or a scan (state.json; with the run settings it used)."""
    found = {}
    for sj in sorted(cfg.paths.runs.glob("*/summary.json")):
        try:
            s = json.loads(sj.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if s.get("quokka", {}).get("sha") != sha:
            continue
        for t in s.get("tests", []):
            if t.get("status") in _FAILED:
                found[t["name"]] = (t, f"nightly {s.get('run_id', sj.parent.name)}", None)
    for st in sorted(cfg.paths.scans.glob("*/state.json")):
        try:
            evals = json.loads(st.read_text()).get("evals", {})
        except (OSError, json.JSONDecodeError):
            continue
        for key, res in evals.items():
            if key.split("#")[0] != sha:
                continue
            for name, r in res.items():
                if r.get("status") in _FAILED and r.get("run_key") and name not in found:
                    found[name] = (r, f"scan {st.parent.name}", r["run_key"])
    return found


def _link_copy(src: Path, dst: Path) -> None:
    """Hard-linked copy: free, and deleting it (scan cleanup) or replacing the source (nightly
    promotion) leaves the other intact."""
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=link)


def reuse_benchmarks(cfg: Config, sha: str, specs: list[ini.TestSpec], outdir: Path,
                     spec_at: Callable[[str], dict], log=print) -> dict:
    """Results for tests whose current nightly benchmark was produced by this very commit with the
    same run settings, so they need not be run again. spec_at(sha) -> {name: TestSpec} from that
    commit's ini (what the nightly ran)."""
    out = {}
    then = None
    for sp in specs:
        m = benchmarks.meta(cfg, sp.name)
        if m.get("quokka_sha") != sha:
            continue
        pf = benchmarks.current(cfg, sp.name)
        if pf is None:
            continue
        if then is None:
            then = spec_at(sha)
        old = then.get(sp.name)
        if old is None or _run_key(old) != _run_key(sp):
            log(f"  {sp.name}: benchmark is from {sha[:10]} but with other run settings; running it")
            continue
        dst = outdir / sp.name / pf.path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        _link_copy(pf.path, dst)
        out[sp.name] = {"name": sp.name, "status": "ok", "wall_s": 0.0, "log": None, "reused": True,
                        "reason": f"reused nightly benchmark {m.get('run_id', '')}".strip(),
                        "plotfile": {"path": str(dst), "step": pf.step, "time": pf.time}}
        log(f"  -> {sp.name}: reused nightly benchmark {m.get('run_id', '')}")
    rest = [sp for sp in specs if sp.name not in out]
    failed = recorded_failures(cfg, sha) if rest else {}
    for sp in rest:
        if sp.name not in failed:
            continue
        r, source, key = failed[sp.name]
        if key is not None:
            if key != run_key_json(sp):
                continue
        else:                                    # nightly: it ran that commit's own ini
            if then is None:
                then = spec_at(sha)
            old = then.get(sp.name)
            if old is None or _run_key(old) != _run_key(sp):
                continue
        out[sp.name] = {"name": sp.name, "status": r["status"], "wall_s": 0.0, "log": r.get("log"),
                        "reused": True, "plotfile": None,
                        "reason": f"{r.get('reason', '')} (recorded by {source})".strip()}
        log(f"  -> {sp.name}: {r['status']} at this commit, recorded by {source}; not rebuilt")
    return out


def load_tests_at(cfg: Config, sha: str, only: list[str] | None = None) -> list:
    """ini.load_tests on regression/quokka-tests.ini as of commit `sha`, read from git's object
    store, so neither the working tree of <root>/quokka nor a concurrent checkout decides it.
    Raises InfraError if that commit has no such file, or as ini.load_tests does."""
    try:
        text = gitutil.git(cfg.paths.quokka, "show", f"{sha}:regression/quokka-tests.ini")
    except RuntimeError as exc:
        raise engine.InfraError(f"no regression/quokka-tests.ini at {sha[:10]}") from exc
    with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as f:
        f.write(text)
    try:
        return ini.load_tests(Path(f.name), cfg, only=only)
    finally:
        os.unlink(f.name)


def specs_at(cfg: Config, sha: str) -> dict:
    """{name: TestSpec} from regression/quokka-tests.ini as of commit `sha`."""
    try:
        return {t.name: t for t in load_tests_at(cfg, sha)}
    except engine.InfraError:          # e.g. nothing selected at that commit: no metadata, nothing to reuse
        return {}


@contextlib.contextmanager
def workspace_lock(cfg: Config):
    """Same lock file nightly.sh takes (flock(2)), held per evaluated commit so the nightly
    run can get in between commits of a long scan. QREG_LOCK_HELD=1: the caller (nightly.sh)
    already holds it."""
    if os.environ.get("QREG_LOCK_HELD") == "1":
        yield
        return
    with open(cfg.paths.root / ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _pf(d: dict | None) -> Plotfile | None:
    if not d or not d.get("plotfile"):
        return None
    p = d["plotfile"]
    return Plotfile(Path(p["path"]), p["step"], p["time"])


class Session:
    """Per-(commit, test) evaluations and pairwise comparisons over one commit list, persisted in
    sdir/state.json (resumable). Shared by `qreg scan` and the nightly's bisection of failures.
    evaluate_fn(key, specs, outdir) / compare_fn(path_a, path_b, spec) are injectable for tests."""

    def __init__(self, cfg: Config, sdir: Path, shas: list[str], info: dict, specs: list[ini.TestSpec],
                 log=print, evaluate_fn=None, compare_fn=None, on_progress=None):
        self.cfg, self.sdir, self.shas, self.info, self.log = cfg, sdir, shas, info, log
        self._on_progress = on_progress or (lambda current: None)   # (str: what runs now | None: stage done)
        self.spec_by = {s.name: s for s in specs}
        self.names = [s.name for s in specs]
        sdir.mkdir(parents=True, exist_ok=True)
        self.state_file = sdir / "state.json"
        self.st = State(json.loads(self.state_file.read_text()) if self.state_file.is_file() else {})
        self._evaluate_fn = evaluate_fn
        self._compare_fn = compare_fn
        self._toolsdir = None

    def save(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st.data, indent=1))
        tmp.replace(self.state_file)

    def seed(self, key: str, test: str, result: dict) -> None:
        """Pre-known result (e.g. a benchmark or tonight's run): never evaluated again."""
        self.st.data["evals"].setdefault(key, {}).setdefault(test, result)
        self.save()

    def _evaluate(self, key: str, tests: list[str]) -> dict:
        sha = key.split("#")[0]
        what = "all tests" if len(tests) == len(self.names) else ", ".join(tests)
        self._on_progress(f"building and running {what} at "
                          f"{tags.tag(sha, self.info.get(sha, {}).get('subject'))}")
        try:
            return self._evaluate_inner(key, tests)
        finally:
            self._on_progress(None)

    def _evaluate_inner(self, key: str, tests: list[str]) -> dict:
        sha = key.split("#")[0]
        what = "all tests" if len(tests) == len(self.names) else ", ".join(tests)
        pos = f"{self.shas.index(sha) + 1}/{len(self.shas)}" if sha in self.shas else "?"
        self.log(f"evaluate {key[:12]} ({pos}) [{what}]: {self.info.get(sha, {}).get('subject', '')}")
        outdir = self.sdir / key.replace("#", "-run")
        specs = [self.spec_by[t] for t in tests]
        if self._evaluate_fn:
            return self._evaluate_fn(key, specs, outdir)
        # one lock scope: a nightly promotion must not replace a benchmark while it is being reused
        with workspace_lock(self.cfg):
            out = reuse_benchmarks(self.cfg, sha, specs, outdir, lambda s: specs_at(self.cfg, s), self.log)
            rest = [t for t in tests if t not in out]
            if rest:
                gitutil.checkout(self.cfg.paths.quokka, sha)
                # the ini may change between commits; use the test definitions given to the session
                res = engine.evaluate(self.cfg, sha, outdir, [self.spec_by[t] for t in rest], self.log, checkout=False)
                out.update({k: v.as_dict() for k, v in res.items()})
        for name, r in out.items():
            r.setdefault("run_key", run_key_json(self.spec_by[name]))
        return out

    def ev(self, key, tests):
        r = self.st.get_or_eval(key, tests, self._evaluate)
        self.save()
        return r

    def usable(self, test, key):
        r = self.ev(key, [test])[test]
        return r["status"] == "ok" and _pf(r) is not None

    def _rejudge(self, test: str, res: dict) -> dict:
        """Recompute light/reason from the stored per-variable errors with the current tolerances."""
        if res.get("structural") or "grid" not in res:
            return res
        rows = lambda key: [compare.VarErr(r["level"], r["name"], r["abs"], r["rel"]) for r in res[key]]
        c = compare.classify(rows("grid"), rows("particles"), self.spec_by[test], None)
        return {**res, "light": c.light, "reason": c.reason, "max_rel": c.max_rel, "max_abs": c.max_abs,
                "worst": c.worst.as_dict() if c.worst else None}

    def comparison(self, test: str, ka: str, kb: str) -> dict | None:
        pk = f"{test}|{ka}|{kb}"
        pairs = self.st.data["pairs"]
        if pk in pairs:
            res = pairs[pk]
            if res is None or "grid" in res or res.get("structural"):
                return None if res is None else self._rejudge(test, res)
            if res.get("light") == "green":
                return res                       # bitwise identical: true under any tolerance
            # An old entry without per-variable errors cannot be re-judged: compare again.
        # Comparing needs both plotfiles: re-run the test where its plotfile was cleaned up.
        for k in (ka, kb):
            r = self.st.data["evals"].get(k, {}).get(test)
            p = _pf(r) if r else None
            if r and r.get("status") == "ok" and (p is None or not p.path.exists()):
                del self.st.data["evals"][k][test]
                self.save()
        ra, rb = self.ev(ka, [test])[test], self.ev(kb, [test])[test]
        pa, pb = _pf(ra), _pf(rb)
        if ra["status"] != "ok" or rb["status"] != "ok" or not pa or not pb:
            res = None
        else:
            if self._compare_fn:
                c = self._compare_fn(pa.path, pb.path, self.spec_by[test])
            else:
                if self._toolsdir is None:
                    self._toolsdir = tools.ensure(self.cfg, None, self.log)
                c = compare.compare_plotfiles(self._toolsdir, pa.path, pb.path, self.spec_by[test])
            res = {"light": c.light, "reason": c.reason, "max_rel": c.max_rel, "max_abs": c.max_abs,
                   "worst": c.worst.as_dict() if c.worst else None,
                   "steps": [pa.step, pb.step], "times": [pa.time, pb.time],
                   # re-judged later only if the rows alone explain the light (not e.g. a refusal)
                   "structural": compare.classify(c.grid, c.particles, self.spec_by[test], None).light != c.light
                   or c.reason.startswith("NaN"),
                   "grid": [r.as_dict() for r in c.grid], "particles": [r.as_dict() for r in c.particles]}
        pairs[pk] = res
        self.save()
        return res

    def find_breaks(self, names: list[str] | None = None) -> dict[str, list[Break]]:
        return find_breaks(self.shas, names or self.names, self.comparison, self.usable, self.ev, self.log)

    def describe(self, test: str, br: Break) -> dict:
        """Numbers for one break: the comparison across it, or why there is none."""
        c = self.comparison(test, br.before, br.after) if br.kind == "changed" and not br.skipped else None
        if c is None:
            after_r = self.st.data["evals"].get(br.after, {}).get(test, {})
            c = {"light": "black" if br.kind != "fixed" else "new",
                 "reason": {"black": "stopped building/running: " + after_r.get("reason", ""),
                            "fixed": "started building/running again"}.get(br.kind, "changed across unbuildable commits")}
        return {"name": test, "kind": br.kind, **c}

    def cleanup(self, breaks: dict[str, list[Break]]) -> None:
        """Keep the compared plotfile on both sides of every red break (output changed beyond
        tolerance); delete every other plotfile and checkpoint (green/yellow results, and tests
        that stopped or started building/running, whose failure is recorded in state.json and
        reused, never rebuilt). Hard links to benchmarks are safe to delete."""
        keep = {(br.test, k) for bl in breaks.values() for br in bl if br.kind == "changed"
                for k in (br.before, br.after)}
        for key, res in self.st.data["evals"].items():
            for t, r in res.items():
                pf = _pf(r)
                kept = pf.path if pf and (t, key) in keep else None
                tdir = (pf.path.parent if pf else None) or (Path(r["log"]).parent if r.get("log") else None)
                if tdir is None or not tdir.is_dir() or not tdir.resolve().is_relative_to(self.sdir.resolve()):
                    continue
                for d in tdir.iterdir():
                    if d.is_dir() and ("_plt" in d.name or "_chk" in d.name) and d != kept:
                        shutil.rmtree(d, ignore_errors=True)
                if pf and kept is None:
                    r["plotfile_deleted"] = True
        self.save()

def run(cfg: Config, a: str, b: str, only: list[str] | None = None, rel_tol: float | None = None,
        log=print) -> dict:
    """Scan a..b for breaking commits. `a` is the older end and `b` the newer: the commits are
    a itself plus `git log --first-parent a..b`, oldest first. Raises ValueError (before
    anything is built) unless a is an ancestor of b, e.g. when the ends are reversed."""
    q = cfg.paths.quokka
    with workspace_lock(cfg):          # not while a nightly is using the clone
        gitutil.fetch(q)
    br = f"origin/{cfg.quokka_branch}"
    sa, sb = gitutil.resolve(q, a, br), gitutil.resolve(q, b, br)
    gitutil.check_range(q, sa, sb, a, b)
    commits = [gitutil.commit_info(q, sa)] + gitutil.log_range(q, sa, sb)
    shas = [c["sha"] for c in commits]
    info = {c["sha"]: c for c in commits}
    sdir = cfg.paths.scans / f"{sa[:7]}-{sb[:7]}"
    if rel_tol is not None:
        cfg.rel_tol = rel_tol
        cfg.tests = {k: {kk: vv for kk, vv in v.items() if "rel_tol" not in kk} for k, v in cfg.tests.items()}
    specs = load_tests_at(cfg, sb, only=only)   # the newer end's definitions, whatever is checked out
    if rel_tol is not None:
        for s in specs:
            s.rel_tol = s.particle_rel_tol = rel_tol
    names = [s.name for s in specs]
    tail: collections.deque = collections.deque(maxlen=40)

    def tlog(msg):
        tail.append(f"[{datetime.now():%H:%M:%S}] {msg}")
        log(msg)

    t_start = time.time()

    def build(status: str, breaks: dict | None = None, current: str | None = None) -> dict:
        st = ses.st
        by_commit: dict[str, dict] = {}
        for t, bl in (breaks or {}).items():
            for br in bl:
                e = by_commit.setdefault(br.after, {**info[br.after], "before": br.before,
                                                    "skipped": br.skipped, "tests": []})
                e["tests"].append(ses.describe(t, br))
        evaluated = sorted({k.split("#")[0] for k in st.data["evals"]}, key=shas.index)
        return {
            "kind": "scan", "status": status, "range": [sa, sb],
            "generated": datetime.now().isoformat(timespec="seconds"),
            "commits_total": len(shas), "commits_evaluated": len(evaluated),
            "evaluated": [{**info[s], "tests_run": sorted({t for k, v in st.data["evals"].items()
                                                             if k.split("#")[0] == s for t in v}),
                           "tests_reused": sorted({t for k, v in st.data["evals"].items()
                                                   if k.split("#")[0] == s for t, r in v.items() if r.get("reused")})}
                          for s in evaluated],
            "tests": names,
            "tolerance": cfg.rel_tol,
            "rel_tol_override": rel_tol,
            "breaks": [by_commit[s] for s in shas if s in by_commit],
            "wall_s": round(time.time() - t_start),
            "commits": commits,
            "black": {k: {t: r["reason"] for t, r in v.items() if r["status"] not in ("ok",)}
                      for k, v in st.data["evals"].items()},
            "current": current,
            "log_tail": list(tail) if status == "running" else [],
        }

    def progress(current):
        # After every stage: a running report the site (scan.sh) re-renders and pushes.
        write_report(sdir, build("running", current=current or "comparing results"))

    ses = Session(cfg, sdir, shas, info, specs, tlog, on_progress=progress)
    if cfg.source_text:
        save_config(cfg, sdir)
    ses.st.check_options(names, cfg.rel_tol)
    progress("starting: building and running every test at both ends")
    breaks = ses.find_breaks()

    report = build("done", breaks)
    write_report(sdir, report)

    ses.cleanup(breaks)
    report["dir"] = str(sdir)
    return report

def write_report(sdir: Path, report: dict) -> None:
    """Write report.json atomically (the site may be rendered from it at any moment)."""
    sdir.mkdir(parents=True, exist_ok=True)
    tmp = sdir / "report.json.tmp"
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(sdir / "report.json")


def save_config(cfg: Config, sdir: Path) -> None:
    """Keep the config.toml this scan runs with (published next to its page)."""
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "config.toml").write_text(cfg.source_text)


def asdicts(breaks: dict[str, list[Break]]) -> dict:
    return {k: [asdict(b) for b in v] for k, v in breaks.items()}
