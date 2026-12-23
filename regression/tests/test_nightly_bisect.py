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
