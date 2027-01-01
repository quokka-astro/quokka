"""Exercise scripts/nightly.sh control flow with stub collaborators."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT


def stub(path: Path, body: str):
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


class NightlyShTest(unittest.TestCase):
    def run_sh(self, test_rc, deliver_rc, push_rc=0):
        d = Path(tempfile.mkdtemp())
        (d / "runs" / "2026-12-07").mkdir(parents=True)          # older run: must NOT be picked
        (d / "runs" / "2026-12-07" / "summary.json").write_text("{}")
        calls = d / "calls.log"
        new_sum = d / "runs" / "2026-12-08" / "summary.json"
        stub(d / "qreg", f'''echo "qreg $* LOCK_HELD=${{QREG_LOCK_HELD:-}}" >> {calls}
case "$1" in
  nightly) mkdir -p {new_sum.parent}; echo '{{}}' > {new_sum}; touch -d '2020-01-01' {new_sum};
           echo "SUMMARY={new_sum}"; exit {test_rc};;
  deliver) exit {deliver_rc};;
  *) exit 0;;
esac''')
        stub(d / "push", f'echo "push $*" >> {calls}; exit {push_rc}')
        stub(d / "claude", f'echo "claude $* PWD=$PWD" >> {calls}')
        env = dict(os.environ, QR_ROOT=str(d), QREG=str(d / "qreg"), PAGES_PUSH=str(d / "push"),
                   CLAUDE=str(d / "claude"))
        env.pop("QREG_CONFIG", None)
        p = subprocess.run(["bash", str(ROOT / "scripts" / "nightly.sh")], env=env, capture_output=True, text=True)
        self.root = d
        return p.returncode, calls.read_text() if calls.exists() else "", p.stdout

    def test_red_with_failed_delivery_still_runs_agent_and_exits_3(self):
        rc, calls, out = self.run_sh(test_rc=1, deliver_rc=3)
        self.assertEqual(rc, 3)
        self.assertIn("claude", calls)
        self.assertIn("runs/2026-12-08", calls.split("claude", 1)[1])
        self.assertIn("INFRASTRUCTURE", out)

    def test_green_no_agent(self):
        rc, calls, out = self.run_sh(test_rc=0, deliver_rc=0)
        self.assertEqual(rc, 0)
        self.assertNotIn("claude", calls)
        self.assertEqual(out, "")

    def test_infra_failure_skips_publish_and_agent(self):
        rc, calls, _ = self.run_sh(test_rc=3, deliver_rc=0)
        self.assertEqual(rc, 3)
        self.assertNotIn("deliver", calls)
        self.assertNotIn("claude", calls)

    def test_agent_cannot_read_secrets(self):
        rc, calls, _ = self.run_sh(test_rc=2, deliver_rc=0)
        line = [l for l in calls.splitlines() if l.startswith("claude")][0]
        self.assertIn("--disallowedTools", line)
        self.assertIn("secrets/**", line)
        self.assertIn("Write(//", line)
        self.assertNotIn("Bash(git", line)  # git only through the guarded wrapper
        # the skill runs the helpers as scripts/agent-*.sh from the code directory
        for h in ("agent-git.sh", "agent-slack.sh", "agent-issue.sh"):
            self.assertIn(f"Bash(scripts/{h}:*)", line)

    def test_red_bisects_before_slack_with_lock_held(self):
        rc, calls, _ = self.run_sh(test_rc=1, deliver_rc=0)
        lines = calls.splitlines()
        bis = [i for i, l in enumerate(lines) if l.startswith("qreg bisect")]
        dlv = [i for i, l in enumerate(lines) if l.startswith("qreg deliver")]
        self.assertEqual(len(bis), 1)
        self.assertIn("2026-12-08", lines[bis[0]])
        self.assertIn("LOCK_HELD=1", lines[bis[0]])
        self.assertLess(bis[0], dlv[0])                       # Slack names the breaking PR

    def test_green_does_not_bisect(self):
        rc, calls, _ = self.run_sh(test_rc=0, deliver_rc=0)
        self.assertNotIn("qreg bisect", calls)

    def test_agent_starts_in_the_code_dir_with_the_deployment_root_added(self):
        rc, calls, _ = self.run_sh(test_rc=1, deliver_rc=0)
        line = [l for l in calls.splitlines() if l.startswith("claude")][0]
        self.assertIn(f"--add-dir {self.root} ", line)
        self.assertIn(f"Read(/{self.root}/secrets/**)", line)
        self.assertTrue(line.endswith(f"PWD={ROOT}"), line)
        self.assertTrue((self.root / "logs").is_dir())          # logs go to the root, not the code dir
