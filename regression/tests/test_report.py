import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.fixtures import summary
from qreg import report


class NightlyReportTest(unittest.TestCase):
    def test_renders_index_and_run_page(self):
        s1 = summary(["green", "green"], run_id="2026-12-07")
        s2 = summary(["green", "red"], run_id="2026-12-08", subject="Evil <script>alert(1)</script>")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            report.render_nightly([s1, s2], out, legacy_url="../index.html", repo="quokka-astro/quokka")
            idx = (out / "index.html").read_text()
            self.assertIn("T0-GPU", idx)
            self.assertIn("T1-GPU", idx)
            self.assertIn("../index.html", idx)
            self.assertNotIn("<script>alert", idx)
            self.assertIn("&lt;script&gt;", idx)
            run = (out / "runs" / "2026-12-08" / "index.html").read_text()
            self.assertIn("gasDensity", run)
            self.assertIn("5.000e-01", run)
            self.assertTrue((out / "assets" / "style.css").is_file())
            self.assertIn("runs/2026-12-07/index.html", idx)  # history links

    def test_labels_not_colour_only(self):
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly([summary(["red"])], Path(d), legacy_url="../", repo="r/q")
            idx = (Path(d) / "index.html").read_text()
            self.assertIn(">Red<", idx)


class ScanReportTest(unittest.TestCase):
    def test_scan_report(self):
        rep = {"range": ["a" * 40, "b" * 40], "commits_total": 4, "commits_evaluated": 3, "noisy": ["X-GPU"],
               "tests": ["Sedov-GPU", "X-GPU"], "tolerance": 1e-10, "wall_s": 3600, "generated": "now",
               "commits": [{"sha": "a" * 40, "subject": "s", "date": "", "author": ""}],
               "evaluated": [{"sha": "a" * 40, "subject": "s", "date": "", "author": ""}], "black": {},
               "breaks": [{"sha": "c" * 40, "subject": "Change <b>solver</b>", "date": "", "author": "",
                           "before": "a" * 40, "skipped": [],
                           "tests": [{"name": "Sedov-GPU", "light": "red", "max_rel": 0.25, "max_abs": 1.0,
                                      "reason": "r", "worst": None, "steps": [1, 2], "times": [1.0, 1.0]}]}]}
        with tempfile.TemporaryDirectory() as d:
            p = report.render_scan(rep, Path(d))
            html = p.read_text()
            self.assertIn("Sedov-GPU", html)
            self.assertIn("&lt;b&gt;solver", html)
            self.assertIn("X-GPU", html)
            md = (Path(d) / "report.md").read_text()
            self.assertIn("cccccc", md)


class VarTableSymbols(unittest.TestCase):
    def test_status_column_uses_symbols_with_accessible_names(self):
        rows = [{"level": 0, "name": "a", "abs": 0.0, "rel": 0.0},
                {"level": 0, "name": "b", "abs": 1e-14, "rel": 1e-13},
                {"level": 0, "name": "c", "abs": 1.0, "rel": 0.5}]
        html = report._var_table(rows, 1e-10, None)
        for word in ("beyond tol<", "within tol<", ">identical<"):
            self.assertNotIn(word, html)
        self.assertIn('class="vs v-green" title="identical" aria-label="identical">✓<', html)
        self.assertIn('class="vs v-yellow" title="within tolerance" aria-label="within tolerance">≈<', html)
        self.assertIn('class="vs v-red" title="beyond tolerance" aria-label="beyond tolerance">✕<', html)


class ScanTestsRunColumn(unittest.TestCase):
    def test_partial_commits_name_their_tests(self):
        a, m = "a" * 40, "m" * 40
        rep = {"range": [a, m], "commits_total": 2, "commits_evaluated": 2, "noisy": [], "tests": ["S-GPU", "X-GPU"],
               "tolerance": 1e-10, "wall_s": 1, "generated": "now", "black": {}, "breaks": [],
               "commits": [{"sha": a, "subject": "s", "date": "", "author": ""},
                           {"sha": m, "subject": "t", "date": "", "author": ""}],
               "evaluated": [{"sha": a, "subject": "s", "date": "", "author": "", "tests_run": ["S-GPU", "X-GPU"]},
                             {"sha": m, "subject": "t", "date": "", "author": "", "tests_run": ["X-GPU"]}]}
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(rep, Path(d)).read_text()
        self.assertIn("all tests", html)
        self.assertIn("X-GPU only", html)


class ScanReusedColumn(unittest.TestCase):
    def test_reused_benchmarks_are_labelled(self):
        a, m = "a" * 40, "m" * 40
        rep = {"range": [a, m], "commits_total": 2, "commits_evaluated": 2, "tests": ["S-GPU", "X-GPU"],
               "tolerance": 1e-10, "wall_s": 1, "generated": "now", "black": {}, "breaks": [],
               "commits": [{"sha": a, "subject": "s", "date": "", "author": ""},
                           {"sha": m, "subject": "t", "date": "", "author": ""}],
               "evaluated": [{"sha": a, "subject": "s", "date": "", "author": "", "tests_run": ["S-GPU", "X-GPU"]},
                             {"sha": m, "subject": "t", "date": "", "author": "", "tests_run": ["S-GPU", "X-GPU"],
                              "tests_reused": ["X-GPU"]}]}
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(rep, Path(d)).read_text()
        self.assertIn("ran S-GPU; nightly benchmark reused for X-GPU", html)
