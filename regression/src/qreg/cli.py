"""Command-line interface: python3 -m qreg <command>."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import config, engine, gitutil, ini, nightly, scan


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _tests(cfg, names):
    return ini.load_tests(cfg.paths.ini, cfg, only=names or None)


def cmd_evaluate(cfg, a) -> int:
    gitutil.fetch(cfg.paths.quokka)
    sha = gitutil.resolve(cfg.paths.quokka, a.commit)
    out = Path(a.out) if a.out else cfg.paths.root / "evaluate" / sha[:10]
    gitutil.checkout(cfg.paths.quokka, sha)     # the test definitions come from the commit's own ini
    res = engine.evaluate(cfg, sha, out, _tests(cfg, a.tests), log, checkout=False)
    print(json.dumps({k: v.as_dict() for k, v in res.items()}, indent=1))
    return 0


def cmd_nightly(cfg, a) -> int:
    try:
        summary = nightly.run(cfg, commit=a.commit, seed=a.seed, only=a.tests,
                              rebuild_fcompare=True if a.rebuild_fcompare else None, log=log)
    except engine.InfraError as e:
        log(f"INFRASTRUCTURE FAILURE: {e}")
        return 3
    log(f"counts: {summary['counts']}  exit={summary['exit_code']}")
    if not a.no_report:
        from . import report
        report.publish_local(cfg, log=log)
    print(f"SUMMARY={cfg.paths.runs / summary['run_id'] / 'summary.json'}")
    return summary["exit_code"]


def cmd_scan(cfg, a) -> int:
    try:
        rep = scan.run(cfg, a.a, a.b, only=a.tests, rel_tol=a.rel_tol, log=log)
    except engine.InfraError as e:
        log(f"INFRASTRUCTURE FAILURE: {e}")
        return 3
    except ValueError as e:                  # bad range (reversed, same commit, unrelated)
        log(f"ERROR: {e}")
        return 3
    from . import report
    out = report.render_scan(rep, Path(rep["dir"]))
    log(f"{len(rep['breaks'])} breaking commit(s) among {rep['commits_total']} "
        f"({rep['commits_evaluated']} evaluated). Report: {out}")
    report.publish_local(cfg, log=log)   # dashboard + scans/<pr-a>-<pr-b>/ (scripts/scan.sh pushes it)
    if a.slack:
        from . import slack
        slack.post(cfg, slack.scan_message(rep), Path(rep["dir"]) / "slack.json", log=log)
    return 1 if rep["breaks"] else 0


def cmd_bisect(cfg, a) -> int:
    try:
        nightly.bisect(cfg, a.run_id, log=log)
    except engine.InfraError as e:
        log(f"INFRASTRUCTURE FAILURE: {e}")
        return 3
    return 0


def cmd_deliver(cfg, a) -> int:
    from . import slack
    if slack.webhook(cfg) is None:
        log("Slack webhook not configured: payloads written to runs/<id>/slack.json only")
        for p in sorted(cfg.paths.runs.glob("*/summary.json")):
            s = json.loads(p.read_text())
            (p.parent / "slack.json").write_text(json.dumps(
                slack.nightly_message(s, nightly.page_url(cfg, s["run_id"])), indent=1))
        return 0
    return 0 if nightly.deliver(cfg, log=log) else 3


def cmd_report(cfg, a) -> int:
    from . import report
    if a.scan:
        rep = json.loads((Path(a.scan) / "report.json").read_text())
        print(report.render_scan(rep, Path(a.scan)))
    else:
        print(report.publish_local(cfg, out=Path(a.out) if a.out else None, log=log))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="qreg")
    p.add_argument("--config", default="config.toml",
                   help="site config of the deployment (paths, secrets, Pages clone)")
    p.add_argument("--defaults", default=str(config.DEFAULTS),
                   help="public defaults merged under the site config ('' for none)")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="build and run tests at one commit (no comparison)")
    e.add_argument("--commit", default="origin/development")
    e.add_argument("--tests", nargs="+")
    e.add_argument("--out")
    n = sub.add_parser("nightly", help="nightly regression: run, compare, roll benchmarks forward")
    n.add_argument("--commit", help="test this ref instead of origin/<branch>")
    n.add_argument("--seed", action="store_true", help="baseline run: no comparison, all tests become benchmarks")
    n.add_argument("--tests", nargs="+")
    n.add_argument("--rebuild-fcompare", action="store_true")
    n.add_argument("--no-report", action="store_true")
    s = sub.add_parser("scan", help="find every commit in A..B that breaks reproducibility")
    s.add_argument("a", help="older end (the baseline): PR number (2484, #2484, pr2484) or git revision")
    s.add_argument("b", help="newer end; candidates are the first-parent commits after a, up to and including b")
    s.add_argument("--tests", nargs="+")
    s.add_argument("--rel-tol", type=float)
    s.add_argument("--slack", action="store_true")
    bi = sub.add_parser("bisect", help="find the PR that broke each newly failing test of a nightly run")
    bi.add_argument("run_id")
    sub.add_parser("deliver", help="post Slack for runs not yet delivered")
    r = sub.add_parser("report", help="re-render HTML (nightly site, or one scan with --scan DIR)")
    r.add_argument("--scan")
    r.add_argument("--out")
    a = p.parse_args(argv)
    if not Path(a.config).is_file():
        log(f"INFRASTRUCTURE FAILURE: site config {a.config} not found (see config.example.toml)")
        return 3
    cfg = config.load(Path(a.config), Path(a.defaults) if a.defaults else None)
    problem = config.check_layout(cfg)
    if problem:
        log(f"INFRASTRUCTURE FAILURE: {problem}")
        return 3
    try:
        return _dispatch(cfg, a)
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # anything unexpected is an infrastructure failure, never "red"
        import traceback
        traceback.print_exc()
        log(f"INFRASTRUCTURE FAILURE: {type(exc).__name__}: {exc}")
        return 3


def _dispatch(cfg, a) -> int:
    return {"evaluate": cmd_evaluate, "nightly": cmd_nightly, "scan": cmd_scan, "bisect": cmd_bisect,
            "report": cmd_report, "deliver": cmd_deliver}[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
