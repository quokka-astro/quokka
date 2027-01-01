"""Scan cleanup: keep plotfiles only where a test went red; delete green/yellow and black ones."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import config, scan
from qreg.ini import TestSpec

A, M, B = "a" * 40, "m" * 40, "b" * 40


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        p = self.d / "config.toml"
        p.write_text(f'root = "{self.d}"\n')
        self.cfg = config.load(p)
        self.sdir = self.d / "scan"
        evals = {}
        for k in (A, M, B):
            evals[k] = {}
            for t in ("Red-GPU", "Same-GPU", "Dies-GPU"):
                tdir = self.sdir / k / t
                for step in (0, 300):
                    pf = tdir / f"{t}_plt{step:07d}"
                    pf.mkdir(parents=True)
                    shutil.copy(DATA / "Header_sedov", pf / "Header")
                (tdir / f"{t}_chk0000300").mkdir()
                (tdir / "run.log").write_text("log")
                evals[k][t] = {"name": t, "status": "ok", "reason": "", "wall_s": 0, "log": str(tdir / "run.log"),
                               "plotfile": {"path": str(tdir / f"{t}_plt0000300"), "step": 300, "time": 1.0}}
        (self.sdir / "state.json").write_text(json.dumps({"evals": evals, "pairs": {}}))
        specs = [TestSpec(name=t, target=t, input_file="i") for t in ("Red-GPU", "Same-GPU", "Dies-GPU")]
        self.ses = scan.Session(self.cfg, self.sdir, [A, M, B], {}, specs, log=lambda *a: None)
        self.ses.cleanup({"Red-GPU": [scan.Break("Red-GPU", A, M, [], "changed")],
                          "Same-GPU": [],
                          "Dies-GPU": [scan.Break("Dies-GPU", M, B, [], "black")]})

    def files(self, k, t):
        return sorted(p.name for p in (self.sdir / k / t).iterdir())

    def test_red_break_keeps_the_compared_plotfile_on_both_sides(self):
        for k in (A, M):
            self.assertIn("Red-GPU_plt0000300", self.files(k, "Red-GPU"))
            self.assertTrue((self.sdir / k / "Red-GPU" / "Red-GPU_plt0000300" / "Header").is_file())

    def test_intermediate_plotfiles_and_checkpoints_always_go(self):
        for k in (A, M):
            self.assertEqual(self.files(k, "Red-GPU"), ["Red-GPU_plt0000300", "run.log"])

    def test_green_yellow_plotfiles_deleted(self):
        for k in (A, M, B):
            self.assertEqual(self.files(k, "Same-GPU"), ["run.log"])
        self.assertEqual(self.files(B, "Red-GPU"), ["run.log"])        # B is not next to the red break

    def test_black_break_keeps_no_plotfiles_and_records_the_failure_state(self):
        for k in (A, M, B):
            self.assertEqual(self.files(k, "Dies-GPU"), ["run.log"])
        st = json.loads((self.sdir / "state.json").read_text())
        self.assertTrue(st["evals"][M]["Dies-GPU"]["plotfile_deleted"])
        self.assertFalse(st["evals"][A]["Red-GPU"].get("plotfile_deleted", False))
