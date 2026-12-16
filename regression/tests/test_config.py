import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import config, ini


class ConfigTest(unittest.TestCase):
    def test_defaults_when_file_minimal(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            self.assertEqual(cfg.rel_tol, 1e-10)
            self.assertIsNone(cfg.abs_tol)
            self.assertFalse(cfg.fcompare_rebuild)
            self.assertEqual(cfg.paths.bench_current, Path(d) / "benchmarks" / "current")

    def test_config_override_beats_ini(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n[tests."DiskGalaxy-GPU"]\nrel_tol = 1e-3\n')
            cfg = config.load(p)
            tests = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)}
            self.assertEqual(tests["DiskGalaxy-GPU"].rel_tol, 1e-3)


class LayeredConfigTest(unittest.TestCase):
    """Public defaults (in the Quokka tree) under a private site config (in the deployment dir)."""

    def write(self, d, name, text):
        p = Path(d) / name
        p.write_text(text)
        return p

    def test_site_config_overlays_defaults_table_by_table(self):
        with tempfile.TemporaryDirectory() as d:
            dflt = self.write(d, "defaults.toml",
                              '[tolerance]\nrel = 1e-9\n[run]\nnum_jobs = 8\ntimeout_s = 100\n'
                              '[tests."A-GPU"]\nrel_tol = 1e-3\n[pages]\nbase_url = "https://x.test"\n')
            site = self.write(d, "config.toml",
                              '[run]\nnum_jobs = 4\n[pages]\nrepo_dir = "/site/web"\n')
            cfg = config.load(site, dflt)
            self.assertEqual(cfg.rel_tol, 1e-9)                 # from defaults
            self.assertEqual(cfg.num_jobs, 4)                   # site wins
            self.assertEqual(cfg.run_timeout_s, 100)            # rest of [run] kept
            self.assertEqual(cfg.tests["A-GPU"]["rel_tol"], 1e-3)
            self.assertEqual(cfg.pages, {"base_url": "https://x.test", "repo_dir": "/site/web"})
            self.assertEqual(cfg.root, Path(d).resolve())       # no root key: the site config's dir

    def test_missing_defaults_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            site = self.write(d, "config.toml", f'root = "{d}"\n')
            self.assertEqual(config.load(site, Path(d) / "nope.toml").rel_tol, 1e-10)

    def test_shipped_defaults_parse_and_hold_no_deployment_paths(self):
        import tomllib
        data = tomllib.loads(config.DEFAULTS.read_text())
        self.assertIn("DiskGalaxy-GPU", data["tests"])
        self.assertNotIn("root", data)
        self.assertNotIn("slack", data)
        self.assertNotIn("token_file", data.get("github", {}))
        self.assertNotIn("repo_dir", data.get("pages", {}))

    def test_public_toml_drops_private_keys_and_round_trips(self):
        import tomllib
        data = {"root": "/site", "tolerance": {"rel": 1e-10},
                "tests": {"D-GPU": {"rel_tol": 2e-3, "var_rel_tol": {"particle.*": 5e-3}}},
                "select": {"include": [], "exclude": ["X"]}, "fcompare": {"rebuild": False},
                "slack": {"webhook_file": "/site/secrets/slack.webhook"},
                "github": {"repo": "o/r", "token_file": "/site/secrets/github.token"},
                "pages": {"repo_dir": "/site/web", "base_url": "https://x.test"}}
        text = config.public_toml(data)
        self.assertNotIn("/site", text)
        back = tomllib.loads(text)
        self.assertEqual(back["tests"], data["tests"])
        self.assertEqual(back["github"], {"repo": "o/r"})
        self.assertEqual(back["pages"], {"base_url": "https://x.test"})
        self.assertEqual(back["select"], data["select"])
        self.assertNotIn("slack", back)
        self.assertNotIn("root", back)


class LayoutTest(unittest.TestCase):
    def test_code_inside_the_test_clone_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = config.Config(root=Path(d))
            self.assertIsNotNone(config.check_layout(cfg, Path(d) / "quokka" / "regression"))
            self.assertIsNotNone(config.check_layout(cfg, Path(d) / "quokka"))

    def test_separate_code_clone_is_fine(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = config.Config(root=Path(d))
            self.assertIsNone(config.check_layout(cfg, Path(d) / "quokka-qreg" / "regression"))
            self.assertIsNone(config.check_layout(cfg, Path(d)))     # standalone layout
            self.assertIsNone(config.check_layout(cfg))              # this checkout
