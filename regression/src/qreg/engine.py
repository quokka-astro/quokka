"""Evaluate one Quokka commit: checkout, configure, build all targets, run tests."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import gitutil, gpu, plotfile
from .config import Config
from .gpu import InfraError  # noqa: F401  (re-export)
from .ini import TestSpec


@dataclass
class TestRun:
    name: str
    status: str            # ok | build_failed | setup_failed | crashed | timeout | no_output | skipped
    plotfile: plotfile.Plotfile | None = None
    wall_s: float = 0.0
    log: Path | None = None
    reason: str = ""

    def as_dict(self):
        pf = self.plotfile
        return {"name": self.name, "status": self.status, "wall_s": self.wall_s,
                "log": str(self.log) if self.log else None, "reason": self.reason,
                "plotfile": None if pf is None else {"path": str(pf.path), "step": pf.step, "time": pf.time}}


def group_key(t: TestSpec) -> str:
    return hashlib.sha1(f"{t.dim}|{t.cmake_opts}".encode()).hexdigest()[:10]


def build_groups(tests: list[TestSpec]) -> dict[str, list[TestSpec]]:
    groups: dict[str, list[TestSpec]] = {}
    for t in tests:
        groups.setdefault(group_key(t), []).append(t)
    return groups


def run_command(spec: TestSpec, exe: Path) -> list[str]:
    cmd = ["mpirun", "-n", str(spec.numprocs)] if spec.use_mpi else []
    cmd += [str(exe), Path(spec.input_file).name,
            f"plotfile_prefix={spec.name}_plt", f"checkpoint_prefix={spec.name}_chk"]
    cmd += spec.runtime_params.split()
    return cmd


def _env(cfg: Config) -> dict:
    env = dict(os.environ)
    env.update(CCACHE_DIR=str(cfg.paths.ccache), CCACHE_BASEDIR=str(cfg.paths.quokka),
               CCACHE_NOHASHDIR="1", CMAKE_C_COMPILER_LAUNCHER="ccache",
               CMAKE_CXX_COMPILER_LAUNCHER="ccache", CMAKE_CUDA_COMPILER_LAUNCHER="ccache")
    return env


def _sh(cmd: list[str], logf: Path, cwd: Path, env: dict, timeout: float | None = None) -> int:
    with open(logf, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        # own process group, so a timeout kills mpirun AND its ranks (which hold the GPU)
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            f.write(f"\n*** TIMEOUT after {timeout}s ***\n")
            return -999
        except BaseException:                  # e.g. Ctrl-C: the group is in its own session, so stop it too
            _kill_group(proc)
            raise


def _kill_group(proc: subprocess.Popen, grace: float = 10) -> None:
    """SIGTERM the whole process group, then SIGKILL whatever is left of it after `grace` s (even if
    the leader has exited: an MPI rank that ignores SIGTERM would otherwise keep the GPU)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _find_exe(build_dir: Path, target: str) -> Path | None:
    """The newest executable named `target`: the build tree is reused across commits, so a target
    that moved to another directory leaves a stale copy behind."""
    found = [Path(root) / target for root, _dirs, files in os.walk(build_dir) if target in files]
    found = [p for p in found if os.access(p, os.X_OK)]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def _tail(path: Path, n=1) -> str:
    try:
        lines = [l for l in path.read_text(errors="replace").splitlines() if l.strip()]
        return " | ".join(lines[-n:])[:300]
    except OSError:
        return ""


_MPI_NOISE = re.compile(r"^(Primary job|mpirun (detected|noticed|has exited)|MPI_ABORT was invoked|-{10,}$)")
_PROBLEM = re.compile(r"(?i)(incorrect|failed|failure|amrex::abort|abort(ed|ing)?\b|assert|segmentation fault"
                      r"|exception|\berror:|\bnan\b|out of memory)")


def _failure_line(path: Path) -> str:
    """Most informative line of a failed run's log: mpirun's trailer dropped, last problem-looking line,
    else the last non-blank line."""
    try:
        lines = [l.strip() for l in path.read_text(errors="replace").splitlines()]
    except OSError:
        return ""
    cut = next((i for i, l in enumerate(lines) if _MPI_NOISE.match(l) and not l.startswith("-")), len(lines))
    body = [l for l in lines[:cut] if l and not re.fullmatch(r"-{3,}", l)]
    hit = next((l for l in reversed(body) if _PROBLEM.search(l)), None)
    return (hit or (body[-1] if body else ""))[:300]


def build(cfg: Config, tests: list[TestSpec], outdir: Path, log=print) -> dict[str, Path | str]:
    """Returns name -> executable Path, or name -> failure reason str."""
    env = _env(cfg)
    result: dict[str, Path | str] = {}
    for key, group in build_groups(tests).items():
        bdir = cfg.paths.build / key
        bdir.mkdir(parents=True, exist_ok=True)
        blog = outdir / f"build-{key}.log"
        t0 = group[0]
        cmd = ["cmake", "-S", str(cfg.paths.quokka), "-B", str(bdir), "-G", "Ninja",
               "-DCMAKE_BUILD_TYPE=Release", f"-DAMReX_SPACEDIM={t0.dim}", *t0.cmake_opts.split()]
        log(f"configure {key}: {' '.join(cmd)}")
        if _sh(cmd, blog, cfg.paths.quokka, env) != 0:
            for t in group:
                result[t.name] = "cmake configure failed: " + _tail(blog)
            continue
        targets = sorted({t.target for t in group})
        log(f"build {key}: {' '.join(targets)}")
        rc = _sh(["cmake", "--build", str(bdir), "-j", str(cfg.num_jobs), "--target", *targets],
                 blog, cfg.paths.quokka, env)
        failed: set[str] = set()
        if rc != 0:  # attribute failures per target
            for tg in targets:
                if _sh(["cmake", "--build", str(bdir), "-j", str(cfg.num_jobs), "--target", tg],
                       blog, cfg.paths.quokka, env) != 0:
                    failed.add(tg)
        for t in group:
            exe = None if t.target in failed else _find_exe(bdir, t.target)
            result[t.name] = exe if exe else f"build of {t.target} failed (see {blog.name})"
    return result


def run_one(cfg: Config, spec: TestSpec, exe: Path, outdir: Path, log=print) -> TestRun:
    tdir = outdir / spec.name
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    src = cfg.paths.quokka
    rlog = tdir / "run.log"
    missing = [f for f in [spec.input_file, *spec.link_files] if not (src / f).exists()]
    if missing:
        rlog.write_text("missing in source tree: " + ", ".join(missing) + "\n")
        return TestRun(spec.name, "setup_failed", None, 0.0, rlog, "missing file(s): " + ", ".join(missing))
    shutil.copy(src / spec.input_file, tdir / Path(spec.input_file).name)
    for lf in spec.link_files:
        (tdir / Path(lf).name).symlink_to(src / lf)
    gpu.wait_free(cfg.gpu, log)
    cmd = run_command(spec, exe)
    log(f"run {spec.name}: {' '.join(cmd)}")
    t0 = time.time()
    rc = _sh(cmd, rlog, tdir, _env(cfg), timeout=cfg.run_timeout_s)
    wall = time.time() - t0
    pf = plotfile.find_last(tdir, f"{spec.name}_plt")
    if rc == -999:
        return TestRun(spec.name, "timeout", pf, wall, rlog, f"timed out after {cfg.run_timeout_s}s")
    if rc != 0 and not spec.ignore_return_code:
        return TestRun(spec.name, "crashed", pf, wall, rlog, f"exit code {rc}: {_failure_line(rlog)}")
    if pf is None:
        return TestRun(spec.name, "no_output", None, wall, rlog, "no plotfile written")
    return TestRun(spec.name, "ok", pf, wall, rlog, "")


def evaluate(cfg: Config, sha: str, outdir: Path, tests: list[TestSpec], log=print,
             checkout: bool = True) -> dict[str, TestRun]:
    outdir.mkdir(parents=True, exist_ok=True)
    if checkout:
        gitutil.checkout(cfg.paths.quokka, sha)
    runnable, res = [], {}
    for t in tests:
        if t.restart or t.compile_only:
            res[t.name] = TestRun(t.name, "skipped", reason="restart/compile-only tests unsupported")
        else:
            runnable.append(t)
    built = build(cfg, runnable, outdir, log)
    for t in runnable:
        b = built[t.name]
        if isinstance(b, str):
            res[t.name] = TestRun(t.name, "build_failed", reason=b, log=outdir / f"build-{group_key(t)}.log")
            continue
        res[t.name] = run_one(cfg, t, b, outdir, log)
        log(f"  -> {t.name}: {res[t.name].status} {res[t.name].reason}")
    return res
