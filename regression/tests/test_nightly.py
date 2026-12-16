import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from qreg import compare, nightly
from qreg.engine import TestRun
from qreg.ini import TestSpec
from qreg.plotfile import Plotfile

SPEC = TestSpec("T", "t", "i")
PF = Plotfile(Path("/r/T_plt0000010"), 10, 1.0)
BENCH = Plotfile(Path("/b/T_plt0000012"), 12, 1.02)


def fake_compare(light, rel=0.0):
    def f(bench, run, spec):
        return compare.Comparison(light, light, [compare.VarErr(0, "rho", rel, rel)], [],
                                  compare.VarErr(0, "rho", rel, rel), rel, rel)
    return f


class JudgeTest(unittest.TestCase):
    def test_crash_is_black_not_promoted(self):
        r = nightly.judge(TestRun("T", "crashed", None, reason="exit 1"), BENCH, SPEC, False, fake_compare("green"))
        self.assertEqual(r["light"], "black")
        self.assertFalse(r["promote"])

    def test_no_benchmark_is_new_and_promoted(self):
        r = nightly.judge(TestRun("T", "ok", PF), None, SPEC, False, fake_compare("green"))
        self.assertEqual((r["light"], r["promote"]), ("new", True))

    def test_seed_is_new_even_with_benchmark(self):
        r = nightly.judge(TestRun("T", "ok", PF), BENCH, SPEC, True, fake_compare("red"))
        self.assertEqual((r["light"], r["promote"]), ("new", True))

    def test_green_not_promoted(self):
        r = nightly.judge(TestRun("T", "ok", PF), BENCH, SPEC, False, fake_compare("green"))
        self.assertEqual((r["light"], r["promote"]), ("green", False))

    def test_red_promoted_with_drift(self):
        r = nightly.judge(TestRun("T", "ok", PF), BENCH, SPEC, False, fake_compare("red", 0.5))
        self.assertEqual((r["light"], r["promote"]), ("red", True))
        self.assertEqual(r["run"]["step"], 10)
        self.assertEqual(r["bench"]["step"], 12)
        self.assertAlmostEqual(r["time_drift"], 0.02 / 1.02)
        self.assertEqual(r["max_rel"], 0.5)

    def test_yellow_promoted(self):
        r = nightly.judge(TestRun("T", "ok", PF), BENCH, SPEC, False, fake_compare("yellow", 1e-12))
        self.assertTrue(r["promote"])

    def test_crash_with_ignore_return_code_handled_by_engine(self):
        r = nightly.judge(TestRun("T", "skipped", None, reason="unsupported"), BENCH, SPEC, False, fake_compare("green"))
        self.assertEqual(r["light"], "skipped")


class ExitCodeTest(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(nightly.exit_code({"green": 3, "yellow": 1}), 0)
        self.assertEqual(nightly.exit_code({"green": 3, "red": 1}), 1)
        self.assertEqual(nightly.exit_code({"red": 1, "black": 1}), 2)

    def test_run_id_suffix(self):
        existing = {"2026-12-08", "2026-12-08-1"}
        self.assertEqual(nightly.next_run_id("2026-12-08", existing), "2026-12-08-2")
        self.assertEqual(nightly.next_run_id("2026-12-09", existing), "2026-12-09")


class DeliverTest(unittest.TestCase):
    def test_marks_delivered_only_on_success_and_resends_old(self):
        import json, tempfile
        from qreg import config
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            from tests.fixtures import summary
            for rid in ("2026-12-06", "2026-12-07"):
                (cfg.paths.runs / rid).mkdir(parents=True)
                (cfg.paths.runs / rid / "summary.json").write_text(json.dumps(summary(["green"], run_id=rid)))
            posted = []
            ok = nightly.deliver(cfg, lambda payload, path: posted.append(path) or path.parent.name != "2026-12-06")
            self.assertFalse(ok)
            self.assertEqual([x.parent.name for x in posted], ["2026-12-06", "2026-12-07"])
            s6 = json.loads((cfg.paths.runs / "2026-12-06" / "summary.json").read_text())
            s7 = json.loads((cfg.paths.runs / "2026-12-07" / "summary.json").read_text())
            self.assertTrue(s6["undelivered"])
            self.assertFalse(s7["undelivered"])

    def test_stale_undelivered_runs_not_posted(self):
        import json, tempfile
        from qreg import config
        from tests.fixtures import summary
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            for rid in ("2026-11-01", "2026-12-08"):
                (cfg.paths.runs / rid).mkdir(parents=True)
                (cfg.paths.runs / rid / "summary.json").write_text(json.dumps(summary(["green"], run_id=rid)))
            posted = []
            nightly.deliver(cfg, lambda payload, path: posted.append(path.parent.name) or True)
            self.assertEqual(posted, ["2026-12-08"])


class PromoteAfterSummaryTest(unittest.TestCase):
    def test_summary_written_before_promotion_and_records_failures(self):
        import json, tempfile
        from qreg import benchmarks, config
        from tests.test_plotfile import make_plt
        from tests.fixtures import summary
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            out = cfg.paths.runs / "2026-12-08"
            s = summary(["red", "yellow"])
            make_plt(out / "T0-GPU", "T0-GPU_plt0000100")
            # T1's plotfile is missing -> its promotion fails
            for t in s["tests"]:
                t["run"]["plotfile"] = f'{t["name"]}_plt0000100'
            (out / "summary.json").write_text(json.dumps(s))
            ok = nightly.promote_all(cfg, out / "summary.json")
            self.assertFalse(ok)
            saved = json.loads((out / "summary.json").read_text())
            self.assertTrue(saved["tests"][0]["promoted"])
            self.assertFalse(saved["tests"][1]["promoted"])
            self.assertIn("promote_error", saved["tests"][1])
            self.assertEqual(benchmarks.current(cfg, "T0-GPU").step, 100)
