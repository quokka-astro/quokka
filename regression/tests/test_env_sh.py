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

    def test_git_wrapper_takes_pathspecs_and_refuses_outside_paths(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "quokka"
            q.mkdir()
            g = ["git", "-C", str(q), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(g + ["init", "-q"], check=True)
            for i in (1, 2):
                (q / "f.txt").write_text(f"v{i}\n")
                subprocess.run(g + ["add", "f.txt"], check=True)
                subprocess.run(g + ["commit", "-qm", f"c{i}"], check=True)
            marker, conv = Path(d) / "ran", Path(d) / "conv"
            subprocess.run(g + ["config", "diff.external", f"touch {marker}; true"], check=True)
            subprocess.run(g + ["config", "diff.conv.textconv", f"touch {conv}; cat"], check=True)
            (q / ".gitattributes").write_text("*.txt diff=conv\n")
            (Path(d) / "secret").write_text("dummy\n")
            env = {"QR_ROOT": d}
            for args in ("diff HEAD~1 HEAD f.txt", "diff HEAD~1 HEAD -- f.txt", "log -n 1 f.txt",
                         "log -p -n 1 f.txt", "show HEAD"):
                p = run(f'"{ROOT}/scripts/agent-git.sh" {args}', env)
                self.assertEqual(p.returncode, 0, (args, p.stderr))
            self.assertFalse(marker.exists())                    # diff.external never runs
            self.assertFalse(conv.exists())                      # nor a textconv driver
            for path in (f"{d}/secret", "../secret", "sub/../../secret", "~/x"):
                # the second operand is inside the clone, so each path must be refused on its own
                p = run(f'"{ROOT}/scripts/agent-git.sh" diff \'{path}\' f.txt', env)
                self.assertEqual(p.returncode, 2, path)
                self.assertIn("outside the Quokka clone", p.stdout)
                self.assertNotIn("dummy", p.stdout + p.stderr)
