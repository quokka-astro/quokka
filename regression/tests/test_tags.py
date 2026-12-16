import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA, ROOT  # noqa: F401
from tests.fixtures import summary
from qreg import config, report, slack, tags

A = "6d1808d450bf8730330b3789ccfd2777ef2c898f"
B = "62b5c76722ebbd639993bf619446b6ee7918d8d5"
M = "370152c8bba80dc0a870432989278a583df84acd"


class TagTest(unittest.TestCase):
    def test_pr_number_from_squash_subject(self):
        self.assertEqual(tags.pr_number("Add board mirroring: set Status from the PR (#2468)"), 2468)
        self.assertEqual(tags.pr_number("Merge pull request #77 from x/y"), 77)
        self.assertIsNone(tags.pr_number("Fix typo in docs"))
        self.assertIsNone(tags.pr_number(None))

    def test_tag_falls_back_to_short_hash(self):
        self.assertEqual(tags.tag(A, "Thing (#2468)"), "#2468")
        self.assertEqual(tags.tag(A, "Thing"), "6d1808d")

    def test_url_points_to_pr_or_commit(self):
        self.assertEqual(tags.url("o/r", A, "Thing (#5)"), "https://github.com/o/r/pull/5")
        self.assertEqual(tags.url("o/r", A, "Thing"), f"https://github.com/o/r/commit/{A}")

    def test_subject_without_trailing_pr(self):
        self.assertEqual(tags.title("Thing (#5)"), "Thing")
        self.assertEqual(tags.title("Thing"), "Thing")

    def test_scan_slug(self):
        self.assertEqual(tags.slug(A, "x (#2468)", B, "y (#2498)"), "pr2468-pr2498")
        self.assertEqual(tags.slug(A, "x", B, "y (#2498)"), "6d1808d-pr2498")


def scan_rep(breaks=True):
    commits = [{"sha": A, "subject": "Add board mirroring (#2468)", "date": "2026-12-07T00:00:00", "author": "N"},
               {"sha": M, "subject": "Remove CI leftovers (#2448)", "date": "", "author": "N"},
               {"sha": B, "subject": "Bump yaml-cpp", "date": "", "author": "d"}]
    brk = [{**commits[1], "before": A, "skipped": [],
            "tests": [{"name": "Sedov-GPU", "light": "red", "max_rel": 0.25, "max_abs": 1.0, "reason": "r",
                       "worst": None, "steps": [1, 2], "times": [1.0, 1.0]}]}] if breaks else []
    return {"kind": "scan", "range": [A, B], "commits_total": 3, "commits_evaluated": 2, "noisy": [],
            "tests": ["Sedov-GPU"], "tolerance": 1e-10, "wall_s": 60, "generated": "2026-12-09T05:34:55",
            "commits": commits, "evaluated": commits[:1] + commits[2:], "black": {}, "breaks": brk}


class TagsInPagesTest(unittest.TestCase):
    def test_run_page_and_banner_use_pr_tags(self):
        s = summary(["red"], subject="Iterate dust coefficients (#2202)")
        s["commits_since"] = [{"sha": M, "subject": "Remove CI leftovers (#2448)", "date": "", "author": "N"}]
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly([s], Path(d))
            idx = (Path(d) / "index.html").read_text()
            run = (Path(d) / "runs" / s["run_id"] / "index.html").read_text()
        self.assertIn('href="https://github.com/quokka-astro/quokka/pull/2202"', idx)
        self.assertIn(">#2202<", idx)
        self.assertNotIn("(#2202)", idx)                 # not repeated in the subject
        self.assertIn('href="https://github.com/quokka-astro/quokka/pull/2448"', run)
        self.assertIn(M, run)                            # full hash kept (tooltip)

    def test_scan_page_uses_pr_tags_with_hash_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(scan_rep(), Path(d)).read_text()
            md = (Path(d) / "report.md").read_text()
        self.assertIn("#2468..62b5c76", html)
        self.assertIn('href="https://github.com/quokka-astro/quokka/pull/2448"', html)
        self.assertIn("#2448", md)

    def test_slack_uses_pr_tags(self):
        s = summary(["red"], subject="Iterate dust coefficients (#2202)")
        m = json.dumps(slack.nightly_message(s, "https://x/run"))
        self.assertIn("pull/2202|#2202", m)
        m2 = json.dumps(slack.scan_message(scan_rep()))
        self.assertIn("#2468..62b5c76", m2)
        self.assertIn("pull/2448|#2448", m2)


class ScansOnSiteTest(unittest.TestCase):
    def test_publish_local_adds_scan_pages_and_index_section(self):
        with tempfile.TemporaryDirectory() as d:
            site = Path(d) / "site"
            (site / ".git").mkdir(parents=True)
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n[pages]\nrepo_dir = "{site}"\nsubdir = ""\n')
            cfg = config.load(p)
            sd = cfg.paths.scans / "6d1808d-62b5c76"
            sd.mkdir(parents=True)
            (sd / "report.json").write_text(json.dumps(scan_rep()))
            (cfg.paths.scans / "unfinished").mkdir()              # no report.json yet: skipped
            report.publish_local(cfg, log=lambda *a: None)
            page = site / "scans" / "pr2468-62b5c76" / "index.html"
            self.assertTrue(page.is_file())
            self.assertIn('href="../../index.html"', page.read_text())   # back to the dashboard
            idx = (site / "index.html").read_text()
        self.assertIn("Reproducibility scans", idx)
        self.assertIn('href="scans/pr2468-62b5c76/index.html"', idx)
        self.assertIn("#2468..62b5c76", idx)


def _stub(path: Path, body: str):
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


class ScanShTest(unittest.TestCase):
    def run_sh(self, scan_rc):
        d = Path(tempfile.mkdtemp())
        calls = d / "calls.log"
        _stub(d / "qreg", f'echo "qreg $*" >> {calls}; exit {scan_rc}')
        _stub(d / "push", f'echo "push $*" >> {calls}')
        env = dict(os.environ, QR_ROOT=str(d), QREG=str(d / "qreg"), PAGES_PUSH=str(d / "push"))
        p = subprocess.run(["bash", str(ROOT / "scripts" / "scan.sh"), "A", "B"], env=env, capture_output=True, text=True)
        return p.returncode, calls.read_text() if calls.exists() else ""

    def test_scan_then_push(self):
        rc, calls = self.run_sh(1)                 # 1 = breaks found: still published
        self.assertEqual(rc, 1)
        self.assertIn("qreg scan A B", calls)
        self.assertIn("push scan A..B", calls)

    def test_infra_failure_not_pushed(self):
        rc, calls = self.run_sh(3)
        self.assertEqual(rc, 3)
        self.assertNotIn("push", calls)


class ScanBlackSectionTest(unittest.TestCase):
    def test_failures_grouped_by_test_with_pr_tags(self):
        r = scan_rep(breaks=False)
        r["black"] = {A: {"SedovAMR-GPU": "exit code 1: KE check"}, A + "#2": {"SedovAMR-GPU": "exit code 1: KE check"},
                      B: {"SedovAMR-GPU": "exit code 1: KE check"}}
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(r, Path(d)).read_text()
        self.assertEqual(html.count("SedovAMR-GPU</b>"), 1)          # one entry per test
        self.assertIn("exit code 1: KE check", html)
        self.assertIn(">#2468<", html)
        self.assertIn(">62b5c76<", html)
        self.assertNotIn("6d1808d450<", html.split("did not build or run")[1].split("</section>")[0])
