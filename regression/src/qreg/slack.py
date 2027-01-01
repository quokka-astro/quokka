"""Slack messages (Block Kit via incoming webhook). Quiet unless something is red."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from . import tags
from .config import Config

EMOJI = {"green": ":large_green_circle:", "yellow": ":large_yellow_circle:", "red": ":red_circle:",
         "black": ":black_circle:", "new": ":white_circle:", "skipped": ":heavy_minus_sign:"}
ORDER = ("red", "black", "yellow", "green", "new", "skipped")


def _repo_url(cfg_repo: str = "quokka-astro/quokka") -> str:
    return f"https://github.com/{cfg_repo}"


def _ref(repo: str, sha: str, subject: str | None) -> str:
    """Slack link named by PR number (#1234), or the short hash when the subject has none."""
    return f"<{tags.url(repo, sha, subject)}|{tags.tag(sha, subject)}>"


def nightly_message(summary: dict, page_url: str, repo: str = "quokka-astro/quokka") -> dict:
    q = summary["quokka"]
    sha7 = tags.tag(q["sha"], q.get("subject"))
    counts = summary["counts"]
    reds = [t for t in summary["tests"] if t["light"] == "red"]
    blacks = [t for t in summary["tests"] if t["light"] == "black"]
    blocks = []
    if reds:
        blocks.append({"type": "header", "text": {"type": "plain_text", "emoji": True,
                       "text": f":rotating_light: REGRESSION: {len(reds)} test(s) beyond tolerance"}})
    title = "Quokka nightly regression" + (" — baseline established" if summary.get("seed") else "")
    tally = "  ".join(f"{EMOJI[k]} {counts[k]} {k}" for k in ORDER if counts.get(k))
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text":
                   f"*{title}* · {summary['run_id']} · {_ref(repo, q['sha'], q.get('subject'))} "
                   f"{tags.title(q.get('subject'))}\n{tally}"}})
    lights = "\n".join(f"{EMOJI[t['light']]} {t['name']}" for t in
                       sorted(summary["tests"], key=lambda t: (ORDER.index(t["light"]), t["name"])))
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": lights}})
    if reds:
        lines = []
        for t in reds:
            w = t.get("worst") or {}
            drift = f", Δt/t {t['time_drift']:.1e}" if t.get("time_drift") else ""
            by = "".join(f" · broken by {_ref(repo, c['after'], c.get('after_subject'))}" for c in t.get("culprits") or [])
            lines.append(f"*{t['name']}*: max rel {t['max_rel']:.3e}, max abs {t['max_abs']:.3e} "
                         f"(worst `{w.get('name', '?')}`{', level ' + str(w['level']) if w.get('level') is not None else ''})"
                         f"{drift}{by}")
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}})
    if blacks:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(
            f":black_circle: *{t['name']}*: {t['reason'][:200]}"
            + "".join(f" · broken by {_ref(repo, c['after'], c.get('after_subject'))}" for c in t.get("culprits") or [])
            for t in blacks)}})
    cs = summary.get("commits_since") or []
    if cs:
        shown = cs[-10:]
        lines = [f"{_ref(repo, c['sha'], c.get('subject'))} {tags.title(c.get('subject'))}" for c in shown]
        if len(cs) > 10:
            lines.insert(0, f"…and {len(cs) - 10} more")
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text":
                       f"*Commits since last run ({len(cs)}):*\n" + "\n".join(lines)}]})
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": f"<{page_url}|Full report>"}]})
    fallback = (f"REGRESSION: {len(reds)} red. " if reds else "") + f"Quokka nightly {summary['run_id']} {sha7}: " + \
        ", ".join(f"{counts[k]} {k}" for k in ORDER if counts.get(k))
    return {"text": fallback, "blocks": blocks}


def scan_message(rep: dict, repo: str = "quokka-astro/quokka") -> dict:
    a, b = rep["range"]
    from .report import scan_label
    head = (f"*Quokka reproducibility scan* {scan_label(rep)}: {len(rep['breaks'])} breaking commit(s) "
            f"among {rep['commits_total']} ({rep['commits_evaluated']} evaluated)")
    lines = []
    for br in rep["breaks"]:
        tests = ", ".join(f"{t['name']} ({t.get('max_rel', float('nan')):.3e})" if t.get("max_rel") is not None
                          else t["name"] for t in br["tests"])
        where = f" (somewhere in {len(br['skipped'])} unbuildable commits)" if br.get("skipped") else ""
        lines.append(f"{_ref(repo, br['sha'], br.get('subject'))} {tags.title(br.get('subject'))}{where}: {tests}")
    blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": head}}]
    if lines:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)[:2900]}})
    return {"text": head.replace("*", ""), "blocks": blocks}


def webhook(cfg: Config) -> str | None:
    p = Path(cfg.slack.get("webhook_file", ""))
    if p.is_file():
        url = p.read_text().strip()
        return url or None
    return None


def post(cfg: Config, payload: dict, fallback_path: Path, log=print) -> bool:
    """Post to Slack; always also write the payload to fallback_path. Returns delivered?"""
    fallback_path.write_text(json.dumps(payload, indent=1))
    url = webhook(cfg)
    if not url:
        log(f"Slack webhook not configured ({cfg.slack.get('webhook_file')}); payload saved to {fallback_path}")
        return False
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            ok = r.status == 200
    except OSError as e:
        log(f"Slack post failed: {e}")
        return False
    log("Slack: posted" if ok else "Slack: post failed")
    return ok
