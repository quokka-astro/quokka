"""Run fcompare / particle_compare, parse their output, and assign a light."""
from __future__ import annotations

import fnmatch
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .ini import TestSpec

LIGHTS = ("green", "yellow", "red", "black", "new", "skipped")


@dataclass
class VarErr:
    level: int | None
    name: str
    abs_err: float
    rel_err: float

    def as_dict(self):
        return {"level": self.level, "name": self.name, "abs": self.abs_err, "rel": self.rel_err}


@dataclass
class Comparison:
    light: str
    reason: str
    grid: list[VarErr] = field(default_factory=list)
    particles: list[VarErr] = field(default_factory=list)
    worst: VarErr | None = None
    max_rel: float = 0.0
    max_abs: float = 0.0
    log: str = ""


_NUM = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf|-nan|NaN))"
_ROW = re.compile(r"^\s*(\S+)\s+" + _NUM + r"\s+" + _NUM + r"\s*$", re.IGNORECASE)
_LEVEL = re.compile(r"^\s*level\s*=\s*(\d+)")


def _f(s: str) -> float:
    return float(s.lower().replace("-nan", "nan"))


def parse_fcompare(text: str) -> list[VarErr]:
    rows, level = [], None
    for line in text.splitlines():
        m = _LEVEL.match(line)
        if m:
            level = int(m[1])
            continue
        if level is None:
            continue
        m = _ROW.match(line)
        if m:
            rows.append(VarErr(level, m[1], _f(m[2]), _f(m[3])))
    return rows


def parse_particle_compare(text: str) -> list[VarErr]:
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line)
        if m:
            rows.append(VarErr(None, m[1], _f(m[2]), _f(m[3])))
    return rows


def rel_tol_for(spec: TestSpec, name: str, particle: bool) -> float:
    """Relative tolerance for one variable: the first matching `var_rel_tol` glob, else the
    test's particle or grid tolerance."""
    return match_var_tol(getattr(spec, "var_rel_tol", None) or {}, name,
                         spec.particle_rel_tol if particle else spec.rel_tol)


def match_var_tol(patterns: dict, name: str, default: float) -> float:
    for pat, tol in patterns.items():
        if fnmatch.fnmatchcase(name, pat):
            return float(tol)
    return default


def _within(r: VarErr, rel_tol: float, abs_tol: float | None) -> bool:
    if r.rel_err > rel_tol:
        return False
    if abs_tol is not None and r.abs_err > abs_tol:
        return False
    return True


def classify(grid: list[VarErr], particles: list[VarErr], spec: TestSpec,
             structural_error: str | None) -> Comparison:
    if structural_error:
        return Comparison("red", f"structure differs: {structural_error}", grid, particles)
    rows = grid + particles
    nan = [r for r in rows if math.isnan(r.abs_err) or math.isnan(r.rel_err)]
    finite = [r for r in rows if r not in nan]
    worst = max(finite, key=lambda r: (r.rel_err, r.abs_err), default=None)
    c = Comparison("green", "bitwise identical", grid, particles, worst,
                   max((r.rel_err for r in finite), default=0.0),
                   max((r.abs_err for r in finite), default=0.0))
    if nan:
        c.light, c.reason = "red", "NaN in " + ", ".join(sorted({r.name for r in nan}))
        c.worst = nan[0]
        return c
    if all(r.abs_err == 0 and r.rel_err == 0 for r in rows):
        return c
    bad = [(r, rel_tol_for(spec, r.name, False)) for r in grid]
    bad = [(r, t) for r, t in bad if not _within(r, t, spec.abs_tol)]
    pbad = [(r, rel_tol_for(spec, r.name, True)) for r in particles]
    bad += [(r, t) for r, t in pbad if not _within(r, t, spec.particle_abs_tol)]
    if bad:
        w, t = max(bad, key=lambda x: x[0].rel_err / x[1] if x[1] else math.inf)
        c.light, c.reason = "red", f"{w.name} rel err {w.rel_err:.3e} beyond tolerance {t:.3e}"
    else:
        c.light, c.reason = "yellow", f"max rel err {c.max_rel:.3e} within tolerance"
    return c


def error_summary(out: str, returncode: int) -> str:
    """Best one-line reason from a failed AMReX tool run."""
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    for l in lines:
        if "Msg:" in l:
            return l.split("Msg:", 1)[1].strip()[:300]
    for l in lines:
        if "error" in l.lower() and "Backtrace" not in l:
            return l[:300]
    useful = [l for l in lines if "Backtrace" not in l and l != "SIGABRT"]
    return (useful[-1] if useful else f"exit code {returncode}")[:300]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    # AMReX tools write Backtrace.N into the cwd on abort: keep that out of our tree.
    with tempfile.TemporaryDirectory() as d:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=d)


_NAN_ROW = re.compile(r"^\s*(\S+)\s+<\s*NaN present in ([^>]*)>", re.IGNORECASE)
_MISSING_ROW = re.compile(r"^\s*(\S+)\s+<\s*variable not present in both files\s*>")


def outcome_from_fcompare(text: str, returncode: int, spec: TestSpec,
                          particles: list[VarErr] | None = None) -> Comparison:
    """Light from fcompare output. fcompare is run with huge tolerances, so a non-zero exit
    means NaN / missing variable / grid or level mismatch — never a mere numeric difference."""
    grid = parse_fcompare(text)
    level = None
    problems: list[str] = []
    for line in text.splitlines():
        m = _LEVEL.match(line)
        if m:
            level = int(m[1])
            continue
        m = _NAN_ROW.match(line)
        if m:
            grid.append(VarErr(level, m[1], float("nan"), float("nan")))
            continue
        m = _MISSING_ROW.match(line)
        if m:
            problems.append(f"variable {m[1]} not present in both files")
            continue
        if line.strip().startswith("ERROR:"):
            problems.append(line.strip()[len("ERROR:"):].strip())
    structural = "; ".join(dict.fromkeys(problems)) or None
    has_nan = any(math.isnan(r.rel_err) for r in grid)
    if structural is None and not grid:
        structural = error_summary(text, returncode)
    if returncode != 0 and structural is None and not has_nan:
        structural = f"fcompare failed (exit {returncode}): {error_summary(text, returncode)}"
    return classify(grid, particles or [], spec, structural)


def compare_plotfiles(tools: Path, bench: Path, run: Path, spec: TestSpec) -> Comparison:
    """Compare run plotfile against bench plotfile with fcompare (+ particle_compare)."""
    tools, bench, run = tools.resolve(), bench.resolve(), run.resolve()
    log = []
    cmd = [str(tools / "fcompare.ex"), "--abort_if_not_all_found", "-n", "0",
           "--rel_tol", "1e300", "--abs_tol", "1e300", str(bench), str(run)]
    p = _run(cmd)
    out = p.stdout + p.stderr
    log.append("$ " + " ".join(cmd) + "\n" + out)
    fc_rc = p.returncode
    particles: list[VarErr] = []
    pstruct = None
    if spec.compare_particles:
        for ptype in spec.particle_types:
            if not (bench / ptype).exists() and not (run / ptype).exists():
                continue
            if (bench / ptype).exists() != (run / ptype).exists():
                pstruct = f"particles {ptype} present in only one plotfile"
                continue
            pcmd = [str(tools / "particle_compare.ex"), str(bench), str(run), ptype]
            pp = _run(pcmd)
            pout = pp.stdout + pp.stderr
            log.append("$ " + " ".join(pcmd) + "\n" + pout)
            rows = parse_particle_compare(pout)
            if not rows:
                pstruct = f"particles {ptype}: " + error_summary(pout, pp.returncode)
            particles += rows
    c = outcome_from_fcompare(out, fc_rc, spec, particles)
    if pstruct and c.light != "red":
        c = classify(c.grid, c.particles, spec, pstruct)
    c.log = "\n".join(log)
    return c
