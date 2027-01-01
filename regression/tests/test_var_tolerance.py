"""Per-variable tolerances: glob patterns over variable names, per test, in config.toml."""
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from tests.test_ini import _cfg
from qreg import compare, config, ini, report
from qreg.compare import VarErr
from qreg.ini import TestSpec

DG = dict(name="DiskGalaxy-GPU", target="DiskGalaxy", input_file="x",
          rel_tol=1e-2, particle_rel_tol=5e-2, var_rel_tol={"particle.*": 5e-2})


def light(grid=(), particles=(), **kw):
    return compare.classify(list(grid), list(particles), TestSpec(**{**DG, **kw}), None).light


class ClassifyTest(unittest.TestCase):
    def test_hydro_mhd_fields_use_one_percent(self):
        self.assertEqual(light([VarErr(0, "gasDensity", 1, 0.009)]), "yellow")
        self.assertEqual(light([VarErr(0, "x-BField", 1, 0.011)]), "red")

    def test_particle_deposited_fields_use_five_percent(self):
        self.assertEqual(light([VarErr(0, "particle.CIC.mass_density", 1, 0.03)]), "yellow")
        self.assertEqual(light([VarErr(0, "particle.StochasticStellarPop.birth_mass_density", 1, 0.06)]), "red")

    def test_particle_data_uses_five_percent(self):
        self.assertEqual(light(particles=[VarErr(None, "CIC_particles_vz", 1, 0.0102)]), "yellow")
        self.assertEqual(light(particles=[VarErr(None, "CIC_particles_vz", 1, 0.051)]), "red")

    def test_pattern_can_tighten_too(self):
        self.assertEqual(light([VarErr(0, "gasDensity", 1, 1e-4)], var_rel_tol={"gas*": 1e-6}), "red")

    def test_reason_names_the_tolerance(self):
        c = compare.classify([VarErr(0, "x-BField", 1, 0.011)], [], TestSpec(**DG), None)
        self.assertIn("1.000e-02", c.reason)


class ConfigTest(unittest.TestCase):
    def test_var_rel_tol_from_config(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(d, '[tests."DiskGalaxy-GPU"]\nrel_tol = 1e-2\nparticle_rel_tol = 5e-2\n'
                          'var_rel_tol = { "particle.*" = 5e-2 }\n')
            dg = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)}["DiskGalaxy-GPU"]
        self.assertEqual(dg.rel_tol, 1e-2)
        self.assertEqual(dg.particle_rel_tol, 5e-2)
        self.assertEqual(dg.var_rel_tol, {"particle.*": 5e-2})
        self.assertEqual(compare.rel_tol_for(dg, "particle.CIC.mass_density", particle=False), 5e-2)
        self.assertEqual(compare.rel_tol_for(dg, "gasEnergy", particle=False), 1e-2)

    def test_repo_config_sets_diskgalaxy(self):
        with tempfile.TemporaryDirectory() as d:      # an empty site config over the shipped defaults
            (Path(d) / "config.toml").write_text("")
            cfg = config.load(Path(d) / "config.toml", config.DEFAULTS)
        dg = {t.name: t for t in ini.load_tests(DATA / "quokka-tests.ini", cfg)}["DiskGalaxy-GPU"]
        self.assertEqual((dg.rel_tol, dg.particle_rel_tol), (2e-3, 5e-3))
        self.assertEqual(compare.rel_tol_for(dg, "particle.StochasticStellarPop.birth_mass_density", False), 5e-3)
        self.assertEqual(compare.rel_tol_for(dg, "z-BField", False), 2e-3)


class RunPageTest(unittest.TestCase):
    def test_variable_marks_use_per_variable_tolerance(self):
        html = report._var_table([{"level": 0, "name": "particle.CIC.mass_density", "abs": 1, "rel": 0.03}],
                                 1e-2, None, {"particle.*": 5e-2})
        self.assertNotIn('class="num over"', html)
        self.assertIn("5.000e-02", html)                     # shows the tolerance that applied


class CachedComparisonTest(unittest.TestCase):
    """A scan's cached comparisons are re-judged with the current tolerances."""

    def test_resumed_scan_uses_new_tolerance(self):
        import json
        from qreg import scan
        from qreg.compare import Comparison
        d = Path(tempfile.mkdtemp())
        p = d / "config.toml"
        p.write_text(f'root = "{d}"\n')
        cfg = config.load(p)
        A, B = "a" * 40, "b" * 40
        for k in (A, B):
            (d / "pf" / k).mkdir(parents=True)

        def evaluate_fn(key, specs, outdir):
            return {s.name: {"name": s.name, "status": "ok", "reason": "", "wall_s": 0, "log": None,
                             "plotfile": {"path": str(d / "pf" / key), "step": 1, "time": 1.0}} for s in specs}

        def compare_fn(a, b, spec):
            return compare.classify([], [VarErr(None, "CIC_particles_vz", 1.0, 0.0102)], spec, None)

        def session(spec):
            return scan.Session(cfg, d / "scan", [A, B], {}, [spec], log=lambda *a: None,
                                evaluate_fn=evaluate_fn, compare_fn=compare_fn)

        old = TestSpec(**{**DG, "particle_rel_tol": 1e-2, "var_rel_tol": {}})
        self.assertEqual(session(old).comparison("DiskGalaxy-GPU", A, B)["light"], "red")

        def boom(a, b, spec):
            raise AssertionError("should not recompare")
        s = session(TestSpec(**DG))
        s._compare_fn = boom
        self.assertEqual(s.comparison("DiskGalaxy-GPU", A, B)["light"], "yellow")   # from cached errors


class StaleCachedComparisonTest(unittest.TestCase):
    """An old cached comparison (no per-variable errors) whose plotfiles were cleaned up is not
    trusted: the test is re-run at those commits and compared again. Green stays valid."""

    def setUp(self):
        from qreg import scan
        self.scan = scan
        self.d = Path(tempfile.mkdtemp())
        p = self.d / "config.toml"
        p.write_text(f'root = "{self.d}"\n')
        self.cfg = config.load(p)
        self.A, self.B = "a" * 40, "b" * 40
        self.runs = []

    def session(self):
        d = self.d

        def evaluate_fn(key, specs, outdir):
            out = {}
            for s in specs:
                self.runs.append((key, s.name))
                (d / "pf" / key).mkdir(parents=True, exist_ok=True)
                out[s.name] = {"name": s.name, "status": "ok", "reason": "", "wall_s": 0, "log": None,
                               "plotfile": {"path": str(d / "pf" / key), "step": 1, "time": 1.0}}
            return out

        def compare_fn(a, b, spec):
            return compare.classify([], [VarErr(None, "CIC_particles_vz", 1.0, 0.0102)], spec, None)

        return self.scan.Session(self.cfg, d / "scan", [self.A, self.B], {}, [TestSpec(**DG)],
                                 log=lambda *a: None, evaluate_fn=evaluate_fn, compare_fn=compare_fn)

    def seed_old_state(self, light):
        import json
        gone = lambda k: {"name": "DiskGalaxy-GPU", "status": "ok", "reason": "", "wall_s": 0, "log": None,
                          "plotfile": {"path": str(self.d / "deleted" / k), "step": 1, "time": 1.0}}
        (self.d / "scan").mkdir(parents=True)
        (self.d / "scan" / "state.json").write_text(json.dumps({
            "evals": {self.A: {"DiskGalaxy-GPU": gone(self.A)}, self.B: {"DiskGalaxy-GPU": gone(self.B)}},
            "pairs": {f"DiskGalaxy-GPU|{self.A}|{self.B}": {"light": light, "reason": "old", "max_rel": 0.0102,
                                                          "max_abs": 1.0, "worst": None}}}))

    def test_stale_red_is_recomputed(self):
        self.seed_old_state("red")
        c = self.session().comparison("DiskGalaxy-GPU", self.A, self.B)
        self.assertEqual(c["light"], "yellow")               # 1.02% within DG's 5% particle tol
        self.assertIn("grid", c)
        self.assertEqual(sorted(self.runs), sorted([(self.A, "DiskGalaxy-GPU"), (self.B, "DiskGalaxy-GPU")]))

    def test_stale_green_is_kept(self):
        self.seed_old_state("green")
        self.assertEqual(self.session().comparison("DiskGalaxy-GPU", self.A, self.B)["light"], "green")
        self.assertEqual(self.runs, [])


class ResumeAfterCleanupTest(StaleCachedComparisonTest):
    """Resuming a finished scan: results whose plotfiles were cleaned up are not re-run unless a
    comparison that is not cached (or cannot be re-judged) needs them."""

    def deleted(self, k, name="DiskGalaxy-GPU"):
        return {"name": name, "status": "ok", "reason": "", "wall_s": 0, "log": None, "plotfile_deleted": True,
                "plotfile": {"path": str(self.d / "deleted" / k), "step": 1, "time": 1.0}}

    def test_green_ends_rerun_nothing(self):
        import json
        (self.d / "scan").mkdir(parents=True)
        (self.d / "scan" / "state.json").write_text(json.dumps({
            "evals": {self.A: {"DiskGalaxy-GPU": self.deleted(self.A)}, self.B: {"DiskGalaxy-GPU": self.deleted(self.B)}},
            "pairs": {f"DiskGalaxy-GPU|{self.A}|{self.B}": {"light": "green", "reason": "", "max_rel": 0,
                                                          "max_abs": 0, "worst": None}}}))
        self.assertFalse(any(self.session().find_breaks().values()))
        self.assertEqual(self.runs, [])

    def test_uncached_comparison_reruns_only_what_it_needs(self):
        import json
        (self.d / "scan").mkdir(parents=True)
        (self.d / "scan" / "state.json").write_text(json.dumps({
            "evals": {self.A: {"DiskGalaxy-GPU": self.deleted(self.A)}, self.B: {"DiskGalaxy-GPU": self.deleted(self.B)}},
            "pairs": {}}))
        c = self.session().comparison("DiskGalaxy-GPU", self.A, self.B)
        self.assertEqual(c["light"], "yellow")
        self.assertEqual(sorted(self.runs), sorted([(self.A, "DiskGalaxy-GPU"), (self.B, "DiskGalaxy-GPU")]))
