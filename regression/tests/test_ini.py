import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import config, ini


def _cfg(d, extra=""):
    p = Path(d) / "config.toml"
    p.write_text(f'root = "{d}"\n{extra}')
    return config.load(p)


class IniTest(unittest.TestCase):
    def test_load_upstream_ini(self):
        with tempfile.TemporaryDirectory() as d:
            tests = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", _cfg(d))}
        self.assertEqual(len(tests), 9)
        dg = tests["DiskGalaxy-GPU"]
        self.assertEqual(dg.rel_tol, 0.002)
        self.assertEqual(dg.particle_rel_tol, 0.02)
        self.assertIn("max_timesteps=300", dg.runtime_params)
        self.assertEqual(tests["Sedov-GPU"].rel_tol, 1e-10)
        self.assertEqual(tests["Sedov-GPU"].target, "HydroBlast3D")
        self.assertEqual(tests["Sedov-GPU"].particle_types, ["tracer_particles"])
        self.assertTrue(tests["RadhydroShell-GPU"].link_files)
        self.assertNotIn("main", tests)

    def test_in_tree_ini_without_regtest_sections_parses_like_the_old_one(self):
        # regression/quokka-tests.ini dropped the AMReX regression_testing [main]/[AMReX]/[source]
        # sections; old commits (scanned or bisected) still have them. Both must give the same tests.
        from tests.helpers import ROOT
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d)
            new = {t.name: t for t in ini.load_tests(ROOT / "quokka-tests.ini", cfg)}
            old = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)}
        self.assertTrue(new)
        self.assertFalse({"main", "AMReX", "source"} & set(new))
        for name in new.keys() & old.keys():
            self.assertEqual(new[name], old[name])

    def test_include_exclude(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, 'exclude = ["Turbulence-GPU"]\n')
            names = [t.name for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)]
            self.assertNotIn("Turbulence-GPU", names)
            names = [t.name for t in ini.load_tests(DATA / "quokka-tests.ini", cfg, only=["Sedov-GPU"])]
            self.assertEqual(names, ["Sedov-GPU"])

    def test_unknown_test_or_missing_ini_is_infrastructure(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d)
            with self.assertRaisesRegex(ini.InfraError, "Sedov-GPUU"):
                ini.load_tests(DATA / "quokka-tests.ini", cfg, only=["Sedov-GPU", "Sedov-GPUU"])
            with self.assertRaises(ini.InfraError):
                ini.load_tests(Path(d) / "missing.ini", cfg)

    def test_historical_lookup_with_nothing_selected_is_empty_not_an_error(self):
        from unittest import mock
        from qreg import scan
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, 'include = ["Only-In-New-Commits"]\n')
            with mock.patch.object(scan.gitutil, "git", return_value=(DATA / "quokka-tests.ini").read_text()):
                self.assertEqual(scan.specs_at(cfg, "abc"), {})

    def test_load_tests_at_reads_the_commit_not_the_working_tree(self):
        from unittest import mock
        from qreg import scan
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d)
            text = (DATA / "quokka-tests.ini").read_text()
            with mock.patch.object(scan.gitutil, "git", return_value=text) as git:
                names = [t.name for t in scan.load_tests_at(cfg, "abc", only=["Sedov-GPU"])]
            self.assertEqual(names, ["Sedov-GPU"])
            git.assert_called_once_with(cfg.paths.quokka, "show", "abc:regression/quokka-tests.ini")
            with mock.patch.object(scan.gitutil, "git", side_effect=RuntimeError("no such path")):
                with self.assertRaises(ini.InfraError):
                    scan.load_tests_at(cfg, "abc")

    def test_scan_takes_its_tests_from_the_newer_end_and_fetches_under_the_lock(self):
        import fcntl
        from unittest import mock
        from qreg import scan
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d)
            locked = []

            def fetch(q):
                with open(cfg.paths.root / ".lock", "a") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(f, fcntl.LOCK_UN)
                        locked.append(False)
                    except BlockingIOError:
                        locked.append(True)

            class Stop(Exception):
                pass

            g = scan.gitutil
            with mock.patch.dict("os.environ", {"QREG_LOCK_HELD": ""}), \
                    mock.patch.object(g, "fetch", side_effect=fetch), \
                    mock.patch.object(g, "resolve", side_effect=lambda q, ref, br: ref * 40), \
                    mock.patch.object(g, "check_range"), \
                    mock.patch.object(g, "commit_info", return_value={"sha": "a" * 40}), \
                    mock.patch.object(g, "log_range", return_value=[{"sha": "b" * 40}]), \
                    mock.patch.object(scan, "load_tests_at", side_effect=Stop) as lt:
                with self.assertRaises(Stop):
                    scan.run(cfg, "a", "b", only=["Sedov-GPU"], log=lambda *a: None)
            self.assertEqual(locked, [True])
            lt.assert_called_once_with(cfg, "b" * 40, only=["Sedov-GPU"])


class NoNoisyFlagTest(unittest.TestCase):
    def test_tolerance_override_only(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, '[tests."DiskGalaxy-GPU"]\nrel_tol = 1e-2\nparticle_rel_tol = 1e-2\n')
            tests = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)}
        dg = tests["DiskGalaxy-GPU"]
        self.assertEqual((dg.rel_tol, dg.particle_rel_tol), (1e-2, 1e-2))
        self.assertFalse(hasattr(dg, "known_noisy"))
