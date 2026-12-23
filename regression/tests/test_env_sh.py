"""The scripts separate the code (this regression/ dir) from the deployment root (QR_ROOT)."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT


def run(cmd, env):
    return subprocess.run(["bash", "-c", cmd], env=dict(os.environ, **env), capture_output=True, text=True)


class EnvShTest(unittest.TestCase):
    def test_root_and_config_come_from_env_not_from_the_code_location(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"QR_ROOT": d}
            p = run(f'unset QREG_CONFIG; . "{ROOT}/scripts/env.sh"; echo "$QREG_CODE|$QR|$QREG_CONFIG|$QR_ROOT"', env)
            self.assertEqual(p.stdout.strip(), f"{ROOT}|{d}|{d}/config.toml|{d}")
            p = run(f'. "{ROOT}/scripts/env.sh"; echo "$QREG_CONFIG"', dict(env, QREG_CONFIG="/x/site.toml"))
            self.assertEqual(p.stdout.strip(), "/x/site.toml")

    def test_qreg_runs_the_container_with_site_settings(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sing = d / "sing"
            sing.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            sing.chmod(0o755)
            (d / "qreg.env").write_text(f"QREG_SINGULARITY={sing}\nQREG_SIF=/img/q.sif\nQREG_BIND=/shared\n")
            p = run(f'unset QREG_CONFIG; "{ROOT}/scripts/qreg" report', {"QR_ROOT": str(d)})
            args = p.stdout.splitlines()
            self.assertEqual(args[args.index("--bind") + 1], f"{d},{ROOT},/shared")
            self.assertEqual(args[args.index("--pwd") + 1], str(d))
            self.assertIn("/img/q.sif", args)
            self.assertEqual(args[args.index("--config") + 1], f"{d}/config.toml")
            self.assertEqual(args[args.index("--defaults") + 1], f"{ROOT}/defaults.toml")
            self.assertIn(f"PYTHONPATH={ROOT}/src,PYTHONUNBUFFERED=1", args)
            self.assertEqual(args[-1], "report")


class AgentWrappersTest(unittest.TestCase):
    """The agent's wrappers send or show nothing from outside <root>/runs/ (secrets/ above all)."""

    def test_posting_wrappers_take_only_files_under_runs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "secrets").mkdir()
            (d / "secrets" / "github.token").write_text("dummy\n")
            (d / "runs" / "r1").mkdir(parents=True)
            msg = d / "runs" / "r1" / "msg.txt"
            msg.write_text("hello\n")
            sneaky = d / "runs" / "r1" / "link.txt"
            sneaky.symlink_to(d / "secrets" / "github.token")
            (d / "config.toml").write_text('repo = "example/repo"\n')   # so agent-issue.sh gets to the path guard
            env = {"QR_ROOT": str(d), "QREG_CONFIG": str(d / "config.toml")}
            for f in (d / "secrets" / "github.token", sneaky, d / "runs" / ".." / "secrets" / "github.token"):
                p = run(f'"{ROOT}/scripts/agent-slack.sh" "{f}"', env)
                self.assertEqual(p.returncode, 2, f)
                self.assertIn("message-file under", p.stdout)
                p = run(f'"{ROOT}/scripts/agent-issue.sh" comment 1 "{f}"', env)
                self.assertEqual(p.returncode, 2, f)
                self.assertIn("must be under", p.stdout)
                self.assertNotIn("dummy", p.stdout + p.stderr)
            p = run(f'"{ROOT}/scripts/agent-slack.sh" "{msg}"', env)          # no webhook: accepted, not sent
            self.assertEqual(p.returncode, 0)
            self.assertIn("not configured", p.stdout)

    def test_git_wrapper_refuses_no_index(self):
        with tempfile.TemporaryDirectory() as d:
            p = run(f'"{ROOT}/scripts/agent-git.sh" diff --no-index /etc/hostname /dev/null', {"QR_ROOT": d})
            self.assertEqual(p.returncode, 2)
            self.assertIn("not allowed", p.stdout)
