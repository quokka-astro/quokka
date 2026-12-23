"""scripts/pages-push.sh against a local bare repo."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


class PagesPushTest(unittest.TestCase):
    def test_commit_message_does_not_skip_the_deploy_workflow(self):
        d = Path(tempfile.mkdtemp())
        git("init", "-q", "--bare", "-b", "main", str(d / "origin.git"), cwd=d)
        git("clone", "-q", str(d / "origin.git"), str(d / "site"), cwd=d)
        site = d / "site"
        (site / "index.html").write_text("v1")
        git("add", "-A", cwd=site)
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init", cwd=site)
        git("push", "-q", "origin", "HEAD", cwd=site)
        (site / "index.html").write_text("v2")
        env = dict(os.environ, PAGES_DIR=str(site))
        p = subprocess.run(["bash", str(ROOT / "scripts" / "pages-push.sh"), "2026-12-10"], env=env,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        msg = git("log", "-1", "--format=%B", "origin/main", cwd=site)
        self.assertIn("2026-12-10", msg)
        self.assertNotIn("skip ci", msg.lower())
