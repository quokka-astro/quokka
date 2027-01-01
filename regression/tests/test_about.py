"""The site has an About page explaining how it works and how to read it."""
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.fixtures import summary
from qreg import report


class AboutPageTest(unittest.TestCase):
    def render(self):
        d = tempfile.mkdtemp()
        report.render_nightly([summary(["green"], run_id="2026-12-09")], Path(d))
        return Path(d)

    def test_about_page_explains_lights_history_and_bisection(self):
        about = (self.render() / "about.html").read_text()
        for text in ("How it works", "bitwise identical", "within tolerance", "did not build",
                     "benchmark", "last reproducible", "breaking", "Reproducibility scans",
                     'href="index.html"', 'href="assets/style.css"'):
            self.assertIn(text, about)

    def test_about_page_is_linked_from_dashboard_and_run_pages(self):
        out = self.render()
        self.assertIn('href="about.html"', (out / "index.html").read_text())
        self.assertIn('href="../../about.html"', (out / "runs" / "2026-12-09" / "index.html").read_text())
