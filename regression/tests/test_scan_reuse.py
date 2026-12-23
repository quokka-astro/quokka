import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import config, scan
from qreg.ini import TestSpec

SHA = "92234d64ed801be221366894a98a7c3dc449b878"


def spec(**kw):
    base = dict(name="Sedov-GPU", target="HydroBlast3D", input_file="inputs/blast.toml", runtime_params="max_timesteps=10")
    base.update(kw)
    return TestSpec(**base)


class ReuseBenchmarksTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        p = self.d / "config.toml"
        p.write_text(f'root = "{self.d}"\n')
        self.cfg = config.load(p)
        b = self.cfg.paths.bench_current / "Sedov-GPU"
        pf = b / "Sedov-GPU_plt0016576"
        pf.mkdir(parents=True)
        shutil.copy(DATA / "Header_sedov", pf / "Header")
        (pf / "Level_0").mkdir()
        (pf / "Level_0" / "Cell_D_00000").write_text("data")
        (b / "meta.json").write_text(json.dumps({"quokka_sha": SHA, "run_id": "2026-12-09", "light": "new"}))
        self.bench_pf = pf
        self.out = self.d / "scans" / "x" / SHA

    def reuse(self, sha=SHA, then=None, now=None):
        now = now or spec()
        then = then or spec()
        return scan.reuse_benchmarks(self.cfg, sha, [now], self.out, lambda s: {then.name: then}, log=lambda *a: None)

    def test_reused_when_commit_and_run_settings_match(self):
        r = self.reuse()["Sedov-GPU"]
        self.assertEqual(r["status"], "ok")
        self.assertTrue(r["reused"])
        p = Path(r["plotfile"]["path"])
        self.assertTrue(str(p).startswith(str(self.out)))          # a copy inside the scan dir
        self.assertEqual(r["plotfile"]["step"], 16576)
        self.assertTrue((p / "Header").is_file())
        shutil.rmtree(p)                                            # the scan's cleanup...
        self.assertTrue((self.bench_pf / "Level_0" / "Cell_D_00000").is_file())   # ...never touches the benchmark

    def test_not_reused_for_another_commit(self):
        self.assertEqual(self.reuse(sha="0" * 40), {})

    def test_not_reused_when_run_settings_differ(self):
        self.assertEqual(self.reuse(then=spec(runtime_params="max_timesteps=20")), {})
        self.assertEqual(self.reuse(then=spec(target="Other")), {})

    def test_tolerance_does_not_block_reuse(self):
        self.assertIn("Sedov-GPU", self.reuse(then=spec(rel_tol=1e-2), now=spec(rel_tol=1e-10)))

    def test_missing_benchmark_not_reused(self):
        self.assertEqual(scan.reuse_benchmarks(self.cfg, SHA, [spec(name="Other-GPU")], self.out,
                                               lambda s: {"Other-GPU": spec(name="Other-GPU")}, log=lambda *a: None), {})


class ReuseRecordedFailuresTest(ReuseBenchmarksTest):
    """A test that failed to build/run at a commit (seen by a nightly or another scan) is not
    built again at that commit: the recorded failure is reused."""

    def write_nightly(self, sha=SHA, status="crashed"):
        d = self.cfg.paths.runs / "2026-12-09"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"run_id": "2026-12-09", "quokka": {"sha": sha}, "tests": [
            {"name": "Amr-GPU", "status": status, "light": "black", "reason": "exit code 1: KE check"}]}))

    def reuse_amr(self, then=None):
        now = spec(name="Amr-GPU")
        then = then or now
        return scan.reuse_benchmarks(self.cfg, SHA, [now], self.out, lambda s: {then.name: then}, log=lambda *a: None)

    def test_nightly_black_reused(self):
        self.write_nightly()
        r = self.reuse_amr()["Amr-GPU"]
        self.assertEqual(r["status"], "crashed")
        self.assertIn("KE check", r["reason"])
        self.assertTrue(r["reused"])
        self.assertIsNone(r["plotfile"])

    def test_nightly_black_not_reused_with_other_run_settings(self):
        self.write_nightly()
        self.assertEqual(self.reuse_amr(then=spec(name="Amr-GPU", runtime_params="max_timesteps=99")), {})

    def test_nightly_black_at_other_commit_not_reused(self):
        self.write_nightly(sha="1" * 40)
        self.assertEqual(self.reuse_amr(), {})

    def test_skipped_is_not_a_failure(self):
        self.write_nightly(status="skipped")
        self.assertEqual(self.reuse_amr(), {})

    def test_failure_recorded_by_another_scan_reused(self):
        d = self.cfg.paths.scans / "aaaaaaa-bbbbbbb"
        d.mkdir(parents=True)
        (d / "state.json").write_text(json.dumps({"evals": {SHA: {"Amr-GPU": {
            "name": "Amr-GPU", "status": "build_failed", "reason": "error: boom", "plotfile": None,
            "run_key": scan.run_key_json(spec(name="Amr-GPU"))}}}, "pairs": {}}))
        r = self.reuse_amr()["Amr-GPU"]
        self.assertEqual(r["status"], "build_failed")

    def test_other_scan_failure_with_other_settings_not_reused(self):
        d = self.cfg.paths.scans / "aaaaaaa-bbbbbbb"
        d.mkdir(parents=True)
        (d / "state.json").write_text(json.dumps({"evals": {SHA: {"Amr-GPU": {
            "name": "Amr-GPU", "status": "build_failed", "reason": "x", "plotfile": None,
            "run_key": scan.run_key_json(spec(name="Amr-GPU", runtime_params="other"))}}}, "pairs": {}}))
        self.assertEqual(self.reuse_amr(), {})
