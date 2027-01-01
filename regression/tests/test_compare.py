import unittest

from tests.helpers import DATA
from qreg import compare
from qreg.ini import TestSpec


def spec(**kw):
    d = dict(name="T", target="t", input_file="i", compare_particles=True,
             particle_types=["tracer_particles"])
    d.update(kw)
    return TestSpec(**d)


class ParseTest(unittest.TestCase):
    def test_parse_fcompare_agree(self):
        rows = compare.parse_fcompare((DATA / "fcompare_agree.txt").read_text())
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0].name, "gasDensity")
        self.assertEqual(rows[0].level, 0)
        self.assertTrue(all(r.abs_err == 0 and r.rel_err == 0 for r in rows))

    def test_parse_fcompare_disagree_levels(self):
        rows = compare.parse_fcompare((DATA / "fcompare_disagree.txt").read_text())
        self.assertEqual(len(rows), 20)
        self.assertEqual({r.level for r in rows}, {0, 1})
        md = [r for r in rows if r.name == "magnetic_divergence" and r.level == 0][0]
        self.assertAlmostEqual(md.rel_err, 1.436483402)

    def test_parse_particle_compare(self):
        rows = compare.parse_particle_compare((DATA / "pcompare_disagree.txt").read_text())
        self.assertEqual(len(rows), 8)
        self.assertIsNone(rows[0].level)
        self.assertAlmostEqual(rows[3].rel_err, 1.51694642e12)


class ClassifyTest(unittest.TestCase):
    def grid(self, rel, abs_=1.0, name="rho"):
        return [compare.VarErr(0, name, abs_, rel)]

    def test_all_zero_is_green(self):
        rows = compare.parse_fcompare((DATA / "fcompare_agree.txt").read_text())
        prow = compare.parse_particle_compare((DATA / "pcompare_agree.txt").read_text())
        c = compare.classify(rows, prow, spec(), None)
        self.assertEqual(c.light, "green")
        self.assertEqual(c.max_rel, 0)

    def test_disagree_is_red_with_worst(self):
        rows = compare.parse_fcompare((DATA / "fcompare_disagree.txt").read_text())
        c = compare.classify(rows, [], spec(compare_particles=False), None)
        self.assertEqual(c.light, "red")
        self.assertEqual(c.worst.name, "magnetic_divergence")
        self.assertEqual(c.worst.level, 0)

    def test_small_diff_is_yellow(self):
        c = compare.classify(self.grid(1e-12), [], spec(compare_particles=False), None)
        self.assertEqual(c.light, "yellow")

    def test_abs_tol_also_required(self):
        c = compare.classify(self.grid(1e-12, abs_=5.0), [], spec(compare_particles=False, abs_tol=1.0), None)
        self.assertEqual(c.light, "red")

    def test_per_test_tolerance(self):
        c = compare.classify(self.grid(1e-3), [], spec(compare_particles=False, rel_tol=2e-3), None)
        self.assertEqual(c.light, "yellow")

    def test_particles_use_particle_tolerance(self):
        p = [compare.VarErr(None, "tracer_particles_position_x", 1.0, 1e-2)]
        c = compare.classify(self.grid(0, 0), p, spec(particle_rel_tol=2e-2), None)
        self.assertEqual(c.light, "yellow")

    def test_nan_is_red(self):
        c = compare.classify([compare.VarErr(0, "rho", float("nan"), float("nan"))], [],
                             spec(compare_particles=False), None)
        self.assertEqual(c.light, "red")
        self.assertIn("NaN", c.reason)

    def test_structural_error_is_red(self):
        c = compare.classify([], [], spec(), "number of levels differs")
        self.assertEqual(c.light, "red")
        self.assertIn("structure differs", c.reason)

    def test_parse_nan_token(self):
        txt = " level = 0\n rho      nan     nan\n"
        rows = compare.parse_fcompare(txt)
        self.assertEqual(len(rows), 1)
        c = compare.classify(rows, [], spec(compare_particles=False), None)
        self.assertEqual(c.light, "red")


class ErrorSummaryTest(unittest.TestCase):
    def test_extracts_amrex_assertion_msg(self):
        out = ("0::Assertion `pf_a.finestLevel() == pf_b.finestLevel()' failed, file \"fcompare.cpp\", "
               "line 131, Msg: ERROR: number of levels do not match !!!\nSIGABRT\nSee Backtrace.0 file for details\n")
        self.assertEqual(compare.error_summary(out, 1), "ERROR: number of levels do not match !!!")

    def test_falls_back_to_exit_code(self):
        self.assertEqual(compare.error_summary("", 3), "exit code 3")


class RealFormatProblemTest(unittest.TestCase):
    """fcompare reports NaNs, missing variables and grid mismatches as text + non-zero exit."""

    def outcome(self, fixture, rc=1):
        txt = (DATA / fixture).read_text()
        return compare.outcome_from_fcompare(txt, rc, spec(compare_particles=False))

    def test_nan_row_is_red(self):
        c = self.outcome("fcompare_nan.txt")
        self.assertEqual(c.light, "red")
        self.assertIn("NaN", c.reason)
        self.assertIn("gasEnergy", c.reason)

    def test_missing_variable_is_red_structure(self):
        c = self.outcome("fcompare_missing_var.txt")
        self.assertEqual(c.light, "red")
        self.assertIn("structure differs", c.reason)
        self.assertIn("scalar_0", c.reason)

    def test_grid_mismatch_after_level0_rows_is_red(self):
        c = self.outcome("fcompare_grid_mismatch.txt")
        self.assertEqual(c.light, "red")
        self.assertIn("grids do not match at level 1", c.reason)

    def test_nonzero_exit_never_green(self):
        c = compare.outcome_from_fcompare((DATA / "fcompare_agree.txt").read_text(), 1,
                                          spec(compare_particles=False))
        self.assertEqual(c.light, "red")

    def test_zero_exit_agree_is_green(self):
        self.assertEqual(self.outcome("fcompare_agree.txt", rc=0).light, "green")
