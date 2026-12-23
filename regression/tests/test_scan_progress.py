"""Long scans publish their progress: a running report after every stage, pushed by scan.sh."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.test_tags import scan_rep, _stub
from qreg import config, report, scan
from qreg.ini import TestSpec

ROOT = Path(__file__).resolve().parents[1]
A, M, B = "a" * 40, "m" * 40, "b" * 40


class SessionProgressTest(unittest.TestCase):
    def test_progress_hook_called_before_and_after_each_evaluation(self):
        d = Path(tempfile.mkdtemp())
        p = d / "config.toml"
        p.write_text(f'root = "{d}"\n')
        cfg = config.load(p)
        calls = []

        def evaluate_fn(key, specs, outdir):
            return {s.name: {"name": s.name, "status": "crashed", "reason": "x", "plotfile": None} for s in specs}

        ses = scan.Session(cfg, d / "s", [A, M, B], {M: {"subject": "Thing (#7)"}},
                           [TestSpec(name="T-GPU", target="t", input_file="i"),
                            TestSpec(name="U-GPU", target="u", input_file="i")], log=lambda *a: None,
                           evaluate_fn=evaluate_fn, on_progress=calls.append)
        ses.ev(M, ["T-GPU"])
        self.assertEqual(len(calls), 2)
        self.assertIn("#7", calls[0])                 # names what is being built and run
        self.assertIn("T-GPU", calls[0])
        self.assertIsNone(calls[1])                   # stage finished


class ProgressReportTest(unittest.TestCase):
    def test_write_report_is_atomic_json(self):
        d = Path(tempfile.mkdtemp())
        scan.write_report(d, {"kind": "scan", "status": "running"})
        self.assertEqual(json.loads((d / "report.json").read_text())["status"], "running")
        self.assertEqual([p.name for p in d.iterdir()], ["report.json"])

    def test_running_scan_page(self):
        r = scan_rep(breaks=False)
        r.update(status="running", current="building and running DiskGalaxy-GPU at #2448",
                 log_tail=["[12:00:00] evaluate 370152c (5/9)", "[12:01:00] build DiskGalaxy"])
        with tempfile.TemporaryDirectory() as d:
            html = report.render_scan(r, Path(d)).read_text()
        self.assertIn("Scan in progress", html)
        self.assertIn("building and running DiskGalaxy-GPU at #2448", html)
        self.assertIn("[12:01:00] build DiskGalaxy", html)
        self.assertNotIn("break reproducibility", html)

    def test_dashboard_lists_running_scan(self):
        d = Path(tempfile.mkdtemp())
        p = d / "config.toml"
        p.write_text(f'root = "{d}"\n')
        cfg = config.load(p)
        sd = cfg.paths.scans / "6d1808d-62b5c76"
        sd.mkdir(parents=True)
        r = scan_rep(breaks=False)
        r.update(status="running", current="x", log_tail=[])
        (sd / "report.json").write_text(json.dumps(r))
        report.publish_local(cfg, out=d / "site", log=lambda *a: None)
        idx = (d / "site" / "index.html").read_text()
        self.assertIn("Running", idx)
        self.assertIn("in progress", idx)


class ScanShWatcherTest(unittest.TestCase):
    def test_progress_is_pushed_while_scanning_then_final_push(self):
        d = Path(tempfile.mkdtemp())
        calls = d / "calls.log"
        rj = d / "scans" / "x" / "report.json"
        _stub(d / "qreg", f'''echo "qreg $1" >> {calls}
if [ "$1" = scan ]; then
  mkdir -p {rj.parent}; sleep 1.5; echo running > {rj}; sleep 3; echo done > {rj}
fi''')
        _stub(d / "push", f'echo "push $*" >> {calls}')
        env = dict(os.environ, QR_ROOT=str(d), QREG=str(d / "qreg"), PAGES_PUSH=str(d / "push"),
                   QREG_PROGRESS_POLL="1")
        p = subprocess.run(["bash", str(ROOT / "scripts" / "scan.sh"), "A", "B"], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = calls.read_text().splitlines()
        self.assertIn("push scan A..B progress", lines)
        prog = lines.index("push scan A..B progress")
        self.assertEqual(lines[prog - 1], "qreg report")          # re-rendered before each push
        self.assertEqual(lines[-1], "push scan A..B")             # final push last
        self.assertLess(lines.count("push scan A..B progress"), 4)  # only when the report changed
