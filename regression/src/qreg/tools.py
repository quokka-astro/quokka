"""Provide fcompare.ex and particle_compare.ex (reused unless rebuild requested)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import Config


def _build(cfg: Config, log) -> None:
    amrex = cfg.paths.amrex
    if not amrex.is_dir():
        subprocess.run(["git", "clone", "-q", "-b", "development",
                        "https://github.com/AMReX-Codes/amrex.git", str(amrex)], check=True)
    else:
        subprocess.run(["git", "-C", str(amrex), "pull", "-q", "--ff-only"], check=False)
    tools = cfg.paths.tools
    tools.mkdir(parents=True, exist_ok=True)
    for sub, prog, out in (("Tools/Plotfile", "programs=fcompare", "fcompare.ex"),
                           ("Tools/Postprocessing/C_Src", "EBASE=particle_compare", "particle_compare.ex")):
        d = amrex / sub
        log(f"building {out} in {d}")
        args = ["make", "-j", str(cfg.num_jobs), f"AMREX_HOME={amrex}", "DIM=3", "USE_MPI=FALSE", "USE_OMP=FALSE"]
        args.append(prog) if "programs" in prog else args.append(prog)
        subprocess.run(args, cwd=d, check=True, capture_output=True)
        exe = sorted(d.glob("fcompare*.ex" if out == "fcompare.ex" else "particle_compare*.ex"),
                     key=lambda p: p.stat().st_mtime)[-1]
        shutil.copy2(exe, tools / out)


def ensure(cfg: Config, rebuild: bool | None = None, log=print) -> Path:
    tools = cfg.paths.tools
    have = all((tools / n).is_file() for n in ("fcompare.ex", "particle_compare.ex"))
    if (cfg.fcompare_rebuild if rebuild is None else rebuild) or not have:
        _build(cfg, log)
    return tools
