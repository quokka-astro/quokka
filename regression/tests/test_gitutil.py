import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from qreg import gitutil


def _repo():
    """Bare 'origin' with development = [base, fix (#5), bump (#12)], cloned like quokka/."""
    d = Path(tempfile.mkdtemp())
    run = lambda *a, cwd=d: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout
    run("init", "-q", "-b", "development", "work")
    w = d / "work"
    shas = []
    for i, msg in enumerate(["base", "Fix solver (#5)", "Bump thing (#12)"]):
        (w / "f").write_text(str(i))
        run("add", "f", cwd=w)
        run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg, cwd=w)
        shas.append(run("rev-parse", "HEAD", cwd=w).strip())
    run("clone", "-q", str(w), "q")
    return d / "q", shas


class ResolvePrTest(unittest.TestCase):
    def test_pr_number_forms(self):
        q, shas = _repo()
        for ref in ("#5", "pr5", "PR5", "5"):
            self.assertEqual(gitutil.resolve(q, ref), shas[1], ref)
        self.assertEqual(gitutil.resolve(q, "12"), shas[2])

    def test_hashes_and_refs_still_work(self):
        q, shas = _repo()
        self.assertEqual(gitutil.resolve(q, shas[0][:7]), shas[0])
        self.assertEqual(gitutil.resolve(q, "origin/development"), shas[2])

    def test_unknown_pr_is_a_clear_error(self):
        q, _ = _repo()
        with self.assertRaises(RuntimeError) as cm:
            gitutil.resolve(q, "#999")
        self.assertIn("#999", str(cm.exception))


class CheckRangeTest(unittest.TestCase):
    """A scan's first end must be older than the second; anything else is refused up front."""

    def test_older_then_newer_is_accepted(self):
        q, shas = _repo()
        gitutil.check_range(q, shas[0], shas[2])       # no exception

    def test_reversed_range_is_refused_and_says_swap(self):
        q, shas = _repo()
        with self.assertRaises(ValueError) as cm:
            gitutil.check_range(q, shas[2], shas[0], "12", "5")
        msg = str(cm.exception)
        self.assertIn("newer", msg)
        self.assertIn("5 12", msg)                     # the corrected command line

    def test_same_commit_is_refused(self):
        q, shas = _repo()
        with self.assertRaises(ValueError) as cm:
            gitutil.check_range(q, shas[1], shas[1], "5", "#5")
        self.assertIn("same commit", str(cm.exception))

    def test_unrelated_commits_are_refused(self):
        q, shas = _repo()
        w = q.parent / "work"
        run = lambda *a: subprocess.run(["git", *a], cwd=w, check=True, capture_output=True, text=True).stdout
        run("checkout", "-q", "-b", "side", shas[0])
        (w / "g").write_text("x")
        run("add", "g")
        run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "side")
        side = run("rev-parse", "HEAD").strip()
        subprocess.run(["git", "-C", str(q), "fetch", "-q", "origin", "side"], check=True, capture_output=True)
        with self.assertRaises(ValueError) as cm:
            gitutil.check_range(q, side, shas[2])
        self.assertIn("not an ancestor", str(cm.exception))
