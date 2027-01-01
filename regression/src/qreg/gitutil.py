"""Git helpers for the Quokka clone."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path


def git(repo: Path, *args: str, check=True) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()[:500]}")
    return p.stdout.strip()


def fetch(repo: Path) -> None:
    git(repo, "fetch", "--quiet", "--prune", "origin")


_PR_REF = re.compile(r"^(?:#|pr)?(\d{1,6})$", re.IGNORECASE)


def resolve(repo: Path, ref: str, branch: str = "origin/development") -> str:
    """Commit for `ref`: a PR number ("#2484", "pr2484", or bare digits up to 6 long; real short
    hashes are 7+ characters), found as the squash-merge commit on `branch` whose subject ends in
    "(#2484)"; anything else is a git revision."""
    m = _PR_REF.match(ref.strip())
    if m:
        n = m.group(1)
        out = git(repo, "log", "--first-parent", "--format=%H", "-E",
                  f"--grep=\\(#{n}\\)$", f"--grep=^Merge pull request #{n}\\b", branch)
        if not out:
            raise RuntimeError(f"no commit for PR #{n} on {branch} (subject ending in '(#{n})')")
        return out.splitlines()[0]
    return git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")


def check_range(repo: Path, sa: str, sb: str, a: str | None = None, b: str | None = None) -> None:
    """Refuse a scan range unless commit `sa` is strictly older than `sb` (an ancestor of it).
    `a`/`b` are the ends as the user typed them, for the message. Raises ValueError."""
    a, b = a or sa[:7], b or sb[:7]
    if sa == sb:
        raise ValueError(f"{a} and {b} are the same commit: nothing to scan")
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", sa, sb]).returncode == 0:
        return
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", sb, sa]).returncode == 0:
        raise ValueError(f"{a} is newer than {b}: the first end must be the older one. "
                         f"Swap them: scan {b} {a}")
    raise ValueError(f"{a} is not an ancestor of {b} (different branches?): cannot scan {a}..{b}")


def checkout(repo: Path, ref: str) -> str:
    sha = resolve(repo, ref)
    git(repo, "checkout", "--quiet", "--force", "--detach", sha)
    git(repo, "clean", "-fdxq")
    git(repo, "submodule", "update", "--init", "--recursive", "--force", "--quiet")
    return sha


def commit_info(repo: Path, sha: str) -> dict:
    out = git(repo, "show", "-s", "--format=%H%x00%s%x00%cI%x00%an", sha)
    h, s, d, a = out.split("\x00")
    return {"sha": h, "subject": s, "date": d, "author": a}


def log_range(repo: Path, a: str, b: str) -> list[dict]:
    """First-parent commits in (a, b], oldest first."""
    out = git(repo, "log", "--first-parent", "--reverse", "--format=%H%x00%s%x00%cI%x00%an", f"{a}..{b}")
    res = []
    for line in out.splitlines():
        h, s, d, au = line.split("\x00")
        res.append({"sha": h, "subject": s, "date": d, "author": au})
    return res


def submodule_sha(repo: Path, path: str) -> str:
    out = git(repo, "ls-tree", "HEAD", path, check=False)
    return out.split()[2] if out else ""
