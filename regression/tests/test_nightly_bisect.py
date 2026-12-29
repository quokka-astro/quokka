"""Nightly: bisect each failing test between the previous run's commit and tonight's."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import config, nightly
from qreg.compare import Comparison
from qreg.engine import TestRun
from qreg.ini import TestSpec
from qreg.plotfile import Plotfile

P, C1, C2, C3, H = (x * 40 for x in "0abcd")      # previous run's commit, 3 in between, tonight's


def _plotfile(d: Path, name: str, step=10) -> Plotfile:
    pf = d / f"{name}_plt{step:07d}"
    pf.mkdir(parents=True)
    shutil.copy(DATA / "Header_sedov", pf / "Header")
    return Plotfile(pf, step, 1.0)


class BisectFixture(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        p = self.d / "config.toml"
        p.write_text(f'root = "{self.d}"\n')
        self.cfg = config.load(p)
        for t in ("T-GPU", "W-GPU", "U-GPU"):                       # benchmarks = previous run's output
            b = self.cfg.paths.bench_current / t
            _plotfile(b, t)
            (b / "meta.json").write_text(json.dumps({"quokka_sha": P}))
        self.outdir = self.cfg.paths.runs / "2026-12-10"
        tonight = self.d / "tonight"
        self.results = {
            "T-GPU": TestRun("T-GPU", "ok", _plotfile(tonight, "T-GPU")),         # red tonight
            "U-GPU": TestRun("U-GPU", "ok", _plotfile(tonight, "U-GPU")),         # green
            "V-GPU": TestRun("V-GPU", "crashed", reason="exit code 1: boom"),     # black, black before too
            "W-GPU": TestRun("W-GPU", "crashed", reason="exit code 6: abort"),    # black, fine before
        }
        commits = [{"sha": s, "subject": f"PR {i} (#{100 + i})", "date": "", "author": "a"}
                   for i, s in enumerate((C1, C2, C3, H), 1)]
        self.summary = {"run_id": "2026-12-10", "quokka": commits[-1], "commits_since": commits,
                        "prev_run_id": "2026-12-09",
                        "tests": [{"name": "T-GPU", "light": "red"}, {"name": "U-GPU", "light": "green"},
                                  {"name": "V-GPU", "light": "black"}, {"name": "W-GPU", "light": "black"}]}
        self.prev = {"run_id": "2026-12-09", "quokka": {"sha": P, "subject": "PR 0 (#100)"},
                     "tests": [{"name": "T-GPU", "light": "green"}, {"name": "U-GPU", "light": "green"},
                               {"name": "V-GPU", "light": "black"}, {"name": "W-GPU", "light": "yellow"}]}


class PrepareTest(BisectFixture):
    def test_seeds_only_tests_that_newly_fail(self):
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        b = self.summary["bisect"]
        self.assertEqual(b["status"], "pending")
        self.assertEqual(sorted(b["tests"]), ["T-GPU", "W-GPU"])      # V failed last night too; U is green
        st = json.loads((self.outdir / "bisect" / "state.json").read_text())
        p_t = Path(st["evals"][P]["T-GPU"]["plotfile"]["path"])
        self.assertTrue(str(p_t).startswith(str(self.outdir / "bisect")))   # a copy, not the benchmark
        self.assertTrue((p_t / "Header").is_file())
        self.assertEqual(st["evals"][H]["T-GPU"]["status"], "ok")
        self.assertEqual(st["evals"][H]["W-GPU"]["status"], "crashed")
        self.assertEqual(st["evals"][P]["W-GPU"]["status"], "ok")

    def test_no_new_commits_means_nothing_to_bisect(self):
        self.summary["commits_since"] = []
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        self.assertEqual(self.summary["bisect"]["status"], "none")
        self.assertIn("no new commits", self.summary["bisect"]["reason"])

    def test_first_run_has_no_bisection(self):
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, None, self.results, log=lambda *a: None)
        self.assertNotIn("bisect", self.summary)


class BisectRunTest(BisectFixture):
    def test_finds_the_breaking_pr_running_only_failing_tests_in_between(self):
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        (self.outdir / "summary.json").write_text(json.dumps(self.summary))
        # T's output changes at C3; W stops running at C2.
        version = {"T-GPU": {P: 0, C1: 0, C2: 0, C3: 1, H: 1}}
        black_from = {"W-GPU": C2}
        order = [P, C1, C2, C3, H]
        runs = []

        def evaluate_fn(key, specs, outdir):
            out = {}
            for sp in specs:
                runs.append((key, sp.name))
                if sp.name in black_from and order.index(key) >= order.index(black_from[sp.name]):
                    out[sp.name] = {"name": sp.name, "status": "crashed", "reason": "exit code 6: abort",
                                    "plotfile": None, "wall_s": 1, "log": None}
                else:
                    v = version.get(sp.name, {}).get(key, 0)
                    out[sp.name] = {"name": sp.name, "status": "ok", "wall_s": 1, "log": None, "reason": "",
                                    "plotfile": {"path": f"/nonexistent/{sp.name}/v{v}", "step": 10, "time": 1.0}}
            return out

        def ver(path, test):
            p = str(path)
            if "/nonexistent/" in p:
                return int(p.rsplit("v", 1)[1])
            return version.get(test, {}).get(H if H in p else P, 0)     # seeded ends: bisect/<sha>/...

        def compare_fn(a, b, spec):
            same = ver(a, spec.name) == ver(b, spec.name)
            return Comparison("green" if same else "red", "x", max_rel=0.0 if same else 0.5, max_abs=0.0 if same else 1.0)

        specs = [TestSpec(name=n, target=n, input_file="i") for n in ("T-GPU", "W-GPU")]
        nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None, specs=specs,
                       evaluate_fn=evaluate_fn, compare_fn=compare_fn)
        s = json.loads((self.outdir / "summary.json").read_text())
        self.assertEqual(s["bisect"]["status"], "done")
        t = next(x for x in s["tests"] if x["name"] == "T-GPU")
        self.assertEqual([(c["before"], c["after"]) for c in t["culprits"]], [(C2, C3)])
        self.assertEqual(t["culprits"][0]["light"], "red")
        self.assertEqual(t["culprits"][0]["after_subject"], "PR 3 (#103)")
        w = next(x for x in s["tests"] if x["name"] == "W-GPU")
        self.assertEqual([(c["before"], c["after"], c["kind"]) for c in w["culprits"]], [(C1, C2, "black")])
        self.assertNotIn("culprits", next(x for x in s["tests"] if x["name"] == "U-GPU"))
        # Only the failing tests ran, only in between, never at the ends (seeded).
        self.assertTrue(runs)
        self.assertTrue(all(k in (C1, C2, C3) for k, _ in runs))
        self.assertTrue(all(n in ("T-GPU", "W-GPU") for _, n in runs))

    def test_missing_test_definitions_keep_the_bisection_pending(self):
        from qreg import engine
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        (self.outdir / "summary.json").write_text(json.dumps(self.summary))
        with self.assertRaises(engine.InfraError):
            nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None, specs=[])
        s = json.loads((self.outdir / "summary.json").read_text())
        self.assertEqual(s["bisect"]["status"], "pending")

    def test_defined_tests_are_bisected_while_a_missing_one_keeps_it_pending(self):
        from qreg import engine
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        (self.outdir / "summary.json").write_text(json.dumps(self.summary))

        def evaluate_fn(key, specs, outdir):
            return {sp.name: {"name": sp.name, "status": "ok", "wall_s": 1, "log": None, "reason": "",
                              "plotfile": {"path": f"/nonexistent/{sp.name}", "step": 10, "time": 1.0}}
                    for sp in specs}

        def compare_fn(a, b, spec):
            return Comparison("green", "x", max_rel=0.0, max_abs=0.0)

        specs = [TestSpec(name="T-GPU", target="T-GPU", input_file="i")]   # W-GPU has no definition
        with self.assertRaises(engine.InfraError):
            nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None, specs=specs,
                           evaluate_fn=evaluate_fn, compare_fn=compare_fn)
        s = json.loads((self.outdir / "summary.json").read_text())
        self.assertEqual(s["bisect"]["status"], "pending")
        self.assertEqual(s["bisect"]["missing"], ["W-GPU"])
        self.assertIn("culprits", next(x for x in s["tests"] if x["name"] == "T-GPU"))
        self.assertNotIn("culprits", next(x for x in s["tests"] if x["name"] == "W-GPU"))
        self.assertFalse((self.outdir / "summary.json.tmp").exists())


def _ok_eval(key, specs, outdir):
    return {sp.name: {"name": sp.name, "status": "ok", "wall_s": 1, "log": None, "reason": "",
                      "plotfile": {"path": f"/nonexistent/{sp.name}", "step": 10, "time": 1.0}} for sp in specs}


def _green(a, b, spec):
    return Comparison("green", "x", max_rel=0.0, max_abs=0.0)


class SubsetHistoryTest(BisectFixture):
    """A `--tests` run in between leaves some tests out: each is bisected from its own last run."""

    def _subset(self, sha, tests):
        return {"run_id": "2026-12-09-1", "quokka": {"sha": sha, "subject": "PR 1 (#101)"}, "tests": tests}

    def test_test_left_out_of_the_previous_run_is_bisected_from_its_last_run(self):
        from unittest import mock
        sub = self._subset(C1, [{"name": "U-GPU", "light": "green"}])
        commits = self.summary["commits_since"]
        self.summary["commits_since"] = commits[1:]                       # since the subset run at C1
        with mock.patch.object(nightly.gitutil, "log_range", return_value=commits) as lr:
            nightly.prepare_bisect(self.cfg, self.summary, self.outdir, sub, self.results,
                                   log=lambda *a: None, history=[self.prev, sub])
        lr.assert_called_once_with(self.cfg.paths.quokka, P, H)
        b = self.summary["bisect"]
        self.assertEqual((b["status"], b["base"], b["base_run"]), ("pending", P, "2026-12-09"))
        self.assertEqual(sorted(b["tests"]), ["T-GPU", "W-GPU"])
        self.assertEqual(b["commits"], commits)
        st = json.loads((self.outdir / "bisect" / "state.json").read_text())
        self.assertEqual(sorted(st["evals"][P]), ["T-GPU", "W-GPU"])      # both last ran at P: seeded there

    def test_a_test_whose_last_run_is_later_starts_there(self):
        from unittest import mock
        sub = self._subset(C1, [{"name": "W-GPU", "light": "green"}])
        with mock.patch.object(nightly.gitutil, "log_range", return_value=self.summary["commits_since"]):
            nightly.prepare_bisect(self.cfg, self.summary, self.outdir, sub, self.results,
                                   log=lambda *a: None, history=[self.prev, sub])
        b = self.summary["bisect"]
        self.assertEqual(b["base"], P)                                    # T last ran at P, the older one
        self.assertEqual(sorted(b["tests"]), ["T-GPU", "W-GPU"])
        self.assertEqual(b["starts"], {"W-GPU": C1})
        st = json.loads((self.outdir / "bisect" / "state.json").read_text())
        self.assertEqual(list(st["evals"][P]), ["T-GPU"])
        self.assertEqual(list(st["evals"][C1]), ["W-GPU"])                # W's benchmark is C1's output

    def test_each_test_is_bisected_only_from_its_own_start(self):
        # W last ran at C1 (a --tests night). It changed at C1 and again at C3: only C3 is tonight's
        # culprit. It was black at P, which must not hide that.
        from unittest import mock
        sub = self._subset(C1, [{"name": "W-GPU", "light": "green"}])
        self.results["W-GPU"] = TestRun("W-GPU", "ok", _plotfile(self.d / "tonight", "W-GPU"))
        self.summary["tests"][3]["light"] = "red"
        with mock.patch.object(nightly.gitutil, "log_range", return_value=self.summary["commits_since"]):
            nightly.prepare_bisect(self.cfg, self.summary, self.outdir, sub, self.results,
                                   log=lambda *a: None, history=[self.prev, sub])
        (self.outdir / "summary.json").write_text(json.dumps(self.summary))
        version = {"T-GPU": {P: 0, C1: 0, C2: 0, C3: 1, H: 1}, "W-GPU": {C1: 1, C2: 1, C3: 2, H: 2}}
        runs = []

        def evaluate_fn(key, specs, outdir):
            out = {}
            for sp in specs:
                runs.append((key, sp.name))
                if sp.name == "W-GPU" and key == P:
                    out[sp.name] = {"name": sp.name, "status": "crashed", "reason": "x", "plotfile": None,
                                    "wall_s": 1, "log": None}
                    continue
                v = version[sp.name][key]
                out[sp.name] = {"name": sp.name, "status": "ok", "wall_s": 1, "log": None, "reason": "",
                                "plotfile": {"path": f"/nonexistent/{sp.name}/v{v}", "step": 10, "time": 1.0}}
            return out

        def ver(path, test):
            p = str(path)
            if "/nonexistent/" in p:
                return int(p.rsplit("v", 1)[1])
            for k in (H, C1, P):                                          # seeded: bisect/<sha>/...
                if k in p:
                    return version[test].get(k, 0)

        def compare_fn(a, b, spec):
            same = ver(a, spec.name) == ver(b, spec.name)
            return Comparison("green" if same else "red", "x", max_rel=0.0 if same else 0.5, max_abs=0.0 if same else 1.0)

        specs = [TestSpec(name=n, target=n, input_file="i") for n in ("T-GPU", "W-GPU")]
        nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None, specs=specs,
                       evaluate_fn=evaluate_fn, compare_fn=compare_fn)
        s = json.loads((self.outdir / "summary.json").read_text())
        culprits = {t["name"]: [(c["before"], c["after"]) for c in t.get("culprits") or []] for t in s["tests"]}
        self.assertEqual(culprits["T-GPU"], [(C2, C3)])
        self.assertEqual(culprits["W-GPU"], [(C2, C3)])
        self.assertNotIn((P, "W-GPU"), runs)                              # W never built before its start

    def test_bisect_uses_the_bisection_own_commit_list(self):
        self.summary["commits_since"] = self.summary["commits_since"][1:]
        self.summary["bisect"] = {"status": "pending", "tests": ["T-GPU"], "base": P, "base_run": "2026-12-09",
                                  "commits": [{"sha": s, "subject": f"PR {i}"} for i, s in enumerate((C1, C2, C3, H), 1)]}
        self.outdir.mkdir(parents=True)
        (self.outdir / "summary.json").write_text(json.dumps(self.summary))
        seen = []

        def evaluate_fn(key, specs, outdir):
            seen.append(key)
            return _ok_eval(key, specs, outdir)

        nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None,
                       specs=[TestSpec(name="T-GPU", target="T-GPU", input_file="i")],
                       evaluate_fn=evaluate_fn, compare_fn=_green)
        self.assertIn(P, seen)                     # nothing seeded here: both ends are built
        self.assertIn(H, seen)


class SummaryRaceTest(BisectFixture):
    def test_bisect_keeps_what_deliver_wrote_while_it_was_building(self):
        nightly.prepare_bisect(self.cfg, self.summary, self.outdir, self.prev, self.results, log=lambda *a: None)
        self.summary["undelivered"] = True
        path = self.outdir / "summary.json"
        path.write_text(json.dumps(self.summary))

        def evaluate_fn(key, specs, outdir):
            s = json.loads(path.read_text())                 # deliver, in another process, meanwhile
            s["undelivered"] = False
            path.write_text(json.dumps(s))
            return _ok_eval(key, specs, outdir)

        specs = [TestSpec(name=n, target=n, input_file="i") for n in ("T-GPU", "W-GPU")]
        nightly.bisect(self.cfg, "2026-12-10", log=lambda *a: None, specs=specs,
                       evaluate_fn=evaluate_fn, compare_fn=_green)
        s = json.loads(path.read_text())
        self.assertEqual(s["bisect"]["status"], "done")
        self.assertFalse(s["undelivered"])                    # not reset by a stale copy
        self.assertIn("culprits", next(x for x in s["tests"] if x["name"] == "T-GPU"))

    def test_deliver_holds_the_summary_lock_while_posting(self):
        import fcntl
        from tests.fixtures import summary
        self.outdir.mkdir(parents=True)
        path = self.outdir / "summary.json"
        path.write_text(json.dumps(summary(["red"], run_id="2026-12-10")))
        held = []

        def post_fn(payload, slack_path):
            with open(path.with_name("summary.json.lock"), "a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                except BlockingIOError:
                    held.append(True)
            return True

        self.assertTrue(nightly.deliver(self.cfg, post_fn=post_fn, log=lambda *a: None))
        self.assertEqual(held, [True])
        self.assertFalse(json.loads(path.read_text())["undelivered"])
