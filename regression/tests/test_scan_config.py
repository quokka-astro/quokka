"""Each scan keeps the config it ran with (without private keys), and the site publishes it."""
import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.test_tags import scan_rep
from qreg import config, report, scan


class ScanConfigTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        (self.d / "config.toml").write_text(
            f'root = "{self.d}"\n[tests."X-GPU"]\nrel_tol = 2e-3\n'
            '[slack]\nwebhook_file = "/site/secrets/slack.webhook"\n')
        self.text = '[tests."X-GPU"]\nrel_tol = 0.002\n'   # root and [slack] are private
        self.cfg = config.load(self.d / "config.toml")

    def test_config_keeps_the_public_settings_it_was_loaded_with(self):
        (self.d / "config.toml").write_text("changed later\n")
        self.assertEqual(self.cfg.source_text, self.text)

    def test_save_config_writes_a_copy_into_the_scan_dir(self):
        sdir = self.d / "scans" / "aaaaaaa-bbbbbbb"
        scan.save_config(self.cfg, sdir)
        self.assertEqual((sdir / "config.toml").read_text(), self.text)

    def test_site_publishes_the_scan_config_and_links_it(self):
        sdir = self.cfg.paths.scans / "6d1808d-62b5c76"
        sdir.mkdir(parents=True)
        (sdir / "report.json").write_text(json.dumps(scan_rep()))
        (sdir / "config.toml").write_text("# the scan's own config\n")
        out = self.d / "site"
        report.publish_local(self.cfg, out=out, log=lambda *a: None)
        page_dir = next((out / "scans").iterdir())
        # .txt so browsers display it instead of downloading application/toml
        self.assertEqual((page_dir / "config.toml.txt").read_text(), "# the scan's own config\n")
        self.assertFalse((page_dir / "config.toml").exists())
        html = (page_dir / "index.html").read_text()
        self.assertIn('href="config.toml.txt"', html)
        self.assertIn("per-test tolerances", html)
        self.assertNotIn("tolerance 1e-10", html)

    def test_old_scan_config_with_private_keys_is_published_without_them(self):
        """Scans saved before the public/private split kept the raw site config."""
        sdir = self.cfg.paths.scans / "6d1808d-62b5c76"
        sdir.mkdir(parents=True)
        (sdir / "report.json").write_text(json.dumps(scan_rep()))
        (sdir / "config.toml").write_text(
            '# old raw config\nroot = "/site/root"\n[tests."X-GPU"]\nrel_tol = 2e-3\n'
            '[github]\nrepo = "o/r"\ntoken_file = "/site/secrets/github.token"\n'
            '[pages]\nrepo_dir = "/site/web-new"\nbase_url = "https://x"\n')
        out = self.d / "site"
        report.publish_local(self.cfg, out=out, log=lambda *a: None)
        pub = (next((out / "scans").iterdir()) / "config.toml.txt").read_text()
        for private in ("/site/", "root", "token_file", "repo_dir"):
            self.assertNotIn(private, pub)
        for public in ('rel_tol = 0.002', 'repo = "o/r"', 'base_url = "https://x"'):
            self.assertIn(public, pub)

    def test_unparsable_scan_config_is_not_published(self):
        sdir = self.cfg.paths.scans / "6d1808d-62b5c76"
        sdir.mkdir(parents=True)
        (sdir / "report.json").write_text(json.dumps(scan_rep()))
        (sdir / "config.toml").write_text('root = "/site/root"\nthis is not toml\n')
        out = self.d / "site"
        report.publish_local(self.cfg, out=out, log=lambda *a: None)
        self.assertFalse((next((out / "scans").iterdir()) / "config.toml.txt").exists())

    def test_published_pages_hide_the_deployment_root(self):
        """Log tails and comparison commands carry absolute paths under the private root."""
        sdir = self.cfg.paths.scans / "6d1808d-62b5c76"
        sdir.mkdir(parents=True)
        rep = scan_rep()
        rep.update(status="running", current="x", log_tail=[f"[12:00:00] building in {self.d}/build/abc"])
        (sdir / "report.json").write_text(json.dumps(rep))
        out = self.d / "site"
        report.publish_local(self.cfg, out=out, log=lambda *a: None)
        html = (next((out / "scans").iterdir()) / "index.html").read_text()
        self.assertNotIn(str(self.d), html)
        self.assertIn("$QR_ROOT/build/abc", html)

    def test_scan_page_without_config_has_no_link(self):
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(scan_rep(), Path(d)).read_text()
        self.assertNotIn('href="config.toml"', html)

    def test_rel_tol_override_is_stated(self):
        r = scan_rep()
        r["rel_tol_override"] = 1e-6
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(r, Path(d)).read_text()
        self.assertIn("--rel-tol 1e-06", html)
