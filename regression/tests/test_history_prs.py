"""History grid by PR: one column per night (its last PR); failing nights add the last
reproducible PR and the breaking PR."""
import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.fixtures import summary
from qreg import report, slack

P, C1, C2, C3, H = (x * 40 for x in "0abcd")


def nights():
    s1 = summary(["green", "green"], run_id="2026-12-09", subject="Night one (#100)")
    s1["quokka"]["sha"] = P
    s2 = summary(["red", "green"], run_id="2026-12-10", subject="Night two (#104)")
    s2["quokka"]["sha"] = H
    s2["commits_since"] = [{"sha": c, "subject": f"PR (#{n})", "date": "", "author": "a"}
                           for c, n in ((C1, 101), (C2, 102), (C3, 103), (H, 104))]
    s2["bisect"] = {"status": "done", "tests": ["T0-GPU"], "base": P, "base_run": "2026-12-09",
                    "runs": {C1: ["T0-GPU"], C2: ["T0-GPU"]}}
    s2["tests"][0]["culprits"] = [{"before": C1, "after": C2, "kind": "changed", "skipped": [],
                                   "before_subject": "PR (#101)", "after_subject": "PR (#102)",
                                   "light": "red", "before_light": "green", "max_rel": 0.25, "max_abs": 1.0,
                                   "worst": {"level": 0, "name": "gasDensity", "abs": 1.0, "rel": 0.25}}]
    return [s1, s2]


class ColumnsTest(unittest.TestCase):
    def test_columns_are_prs_with_bisected_ones_inserted(self):
        cols = report.history_columns(nights())
        self.assertEqual([(c["tag"], c["kind"]) for c in cols],
                         [("#100", "night"), ("#101", "good"), ("#102", "break"), ("#104", "night")])
        good, brk = cols[1], cols[2]
        self.assertEqual(good["cells"], {"T0-GPU": "green"})        # other tests: not run there
        self.assertEqual(brk["cells"], {"T0-GPU": "red"})
        self.assertEqual(cols[3]["cells"]["T0-GPU"], "red")
        self.assertTrue(cols[1]["first_of_night"] and not cols[2]["first_of_night"])

    def test_green_nights_show_only_their_last_pr(self):
        s = nights()[:1]
        self.assertEqual([c["tag"] for c in report.history_columns(s)], ["#100"])


class RenderTest(unittest.TestCase):
    def test_grid_labels_and_run_page_section(self):
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly(nights(), Path(d))
            idx = (Path(d) / "index.html").read_text()
            run = (Path(d) / "runs" / "2026-12-10" / "index.html").read_text()
        self.assertIn("✕ #102", idx)                       # breaking PR column label
        self.assertIn("✓ #101", idx)                       # last reproducible PR column label
        self.assertIn("broken by", idx)                    # banner names the PR
        self.assertIn('href="https://github.com/quokka-astro/quokka/pull/102"', idx)
        self.assertIn('id="bisect"', run)
        self.assertIn("Breaking PRs", run)
        self.assertIn(">#101<", run)
        self.assertIn(">#102<", run)

    def test_pending_bisection_is_shown(self):
        s = nights()
        s[1]["bisect"]["status"] = "pending"
        del s[1]["tests"][0]["culprits"]
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly(s, Path(d))
            run = (Path(d) / "runs" / "2026-12-10" / "index.html").read_text()
        self.assertIn("Bisecting", run)

    def test_partly_done_bisection_shows_culprits_and_missing_tests(self):
        s = nights()
        s[1]["bisect"].update(status="pending", tests=["T0-GPU", "T1-GPU"], missing=["T1-GPU"])
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly(s, Path(d))
            run = (Path(d) / "runs" / "2026-12-10" / "index.html").read_text()
        self.assertIn(">#102<", run)                       # the finished test's culprit
        self.assertIn("Still pending for T1-GPU", run)
        self.assertNotIn("results appear here when it finishes", run)


class SlackTest(unittest.TestCase):
    def test_red_line_names_breaking_pr(self):
        m = json.dumps(slack.nightly_message(nights()[1], "https://x/run"))
        self.assertIn("broken by <https://github.com/quokka-astro/quokka/pull/102|#102>", m)


class HistoryLabelsTest(unittest.TestCase):
    """Column labels link to their PR on GitHub, and the grid's text is body-sized."""

    def test_column_labels_link_to_their_pr(self):
        with tempfile.TemporaryDirectory() as d:
            report.render_nightly(nights(), Path(d))
            idx = (Path(d) / "index.html").read_text()
        for n, kind in ((100, "night"), (101, "good"), (102, "break"), (104, "night")):
            self.assertRegex(idx, rf'<a class="xlab k-{kind}" href="https://github.com/quokka-astro/quokka/pull/{n}"')

    def test_grid_text_is_not_smaller_than_tables(self):
        import re
        css = (Path(report.__file__).parent / "assets" / "style.css").read_text()
        for sel in (r"\.hist", r"\.hist \.xlab", r"\.hist \.name"):
            m = re.search(rf"^{sel} \{{[^}}]*font-size: (\d+)px", css, re.M)
            self.assertIsNotNone(m, sel)
            self.assertGreaterEqual(int(m.group(1)), 14, sel)
