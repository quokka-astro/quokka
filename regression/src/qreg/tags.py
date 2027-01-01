"""Commit name tags: every commit on development is a squash-merged PR, so name it by its PR
number (from the "(#1234)" GitHub appends to the subject), falling back to the short hash."""
from __future__ import annotations

import re

_SQUASH = re.compile(r"\s*\(#(\d+)\)\s*$")
_MERGE = re.compile(r"^Merge pull request #(\d+)\b")


def pr_number(subject: str | None) -> int | None:
    if not subject:
        return None
    m = _SQUASH.search(subject) or _MERGE.match(subject)
    return int(m.group(1)) if m else None


def tag(sha: str, subject: str | None) -> str:
    n = pr_number(subject)
    return f"#{n}" if n is not None else sha[:7]


def url(repo: str, sha: str, subject: str | None) -> str:
    n = pr_number(subject)
    return f"https://github.com/{repo}/pull/{n}" if n is not None else f"https://github.com/{repo}/commit/{sha}"


def title(subject: str | None) -> str:
    """Subject without the trailing "(#N)" (the tag already shows it)."""
    return _SQUASH.sub("", subject or "")


def slug(a_sha: str, a_subject: str | None, b_sha: str, b_subject: str | None) -> str:
    """URL-safe name for a scan range, e.g. pr2468-pr2498 (or a short hash for a side with no PR)."""
    def one(sha, subject):
        n = pr_number(subject)
        return f"pr{n}" if n is not None else sha[:7]
    return f"{one(a_sha, a_subject)}-{one(b_sha, b_subject)}"


def range_label(a_sha: str, a_subject: str | None, b_sha: str, b_subject: str | None) -> str:
    return f"{tag(a_sha, a_subject)}..{tag(b_sha, b_subject)}"
