import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.fixtures import summary
from qreg import config, nightly, report


def _cfg(d, pages):
    p = Path(d) / "config.toml"
    p.write_text(f'root = "{d}"\n[pages]\n{pages}')
    return config.load(p)


class RootSiteTest(unittest.TestCase):
    """A dedicated Pages repo serves the dashboard from its root (subdir = "")."""

    def test_page_url_without_subdir(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, 'base_url = "https://x.github.io/r-new/"\nsubdir = ""\n')
            self.assertEqual(nightly.page_url(cfg, "2026-12-09"), "https://x.github.io/r-new/runs/2026-12-09/index.html")

    def test_page_url_with_subdir_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, 'base_url = "https://x.github.io/r"\nsubdir = "nightly"\n')
            self.assertEqual(nightly.page_url(cfg, "a"), "https://x.github.io/r/nightly/runs/a/index.html")

    def test_publish_local_writes_repo_root(self):
        with tempfile.TemporaryDirectory() as d:
            site = Path(d) / "site"
            (site / ".git").mkdir(parents=True)
            cfg = _cfg(d, f'repo_dir = "{site}"\nsubdir = ""\nlegacy_index = "https://old/"\n')
            run = cfg.paths.runs / "2026-12-09"
            run.mkdir(parents=True)
            s = summary(["green"], run_id="2026-12-09")
            s["run_id"] = s["date"] = "2026-12-09"
            (run / "summary.json").write_text(json.dumps(s))
            report.publish_local(cfg, log=lambda *a: None)
            self.assertTrue((site / "index.html").is_file())
            self.assertTrue((site / "runs" / "2026-12-09" / "index.html").is_file())
            self.assertIn('href="https://old/"', (site / "index.html").read_text())
