"""Parse Quokka's regression/quokka-tests.ini into TestSpec objects.

Path keys in [main]/[AMReX]/[source] are ignored: qreg owns its paths.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .gpu import InfraError

_RESERVED = {"main", "AMReX", "source"}


@dataclass
class TestSpec:
    name: str
    target: str
    input_file: str
    dim: int = 3
    cmake_opts: str = ""
    numprocs: int = 1
    use_mpi: bool = False
    compare_particles: bool = False
    particle_types: list[str] = field(default_factory=list)
    rel_tol: float = 1e-10
    abs_tol: float | None = None
    particle_rel_tol: float = 1e-10
    particle_abs_tol: float | None = None
    # {glob over variable names: rel tol}, from config.toml; beats rel_tol / particle_rel_tol
    var_rel_tol: dict[str, float] = field(default_factory=dict)
    runtime_params: str = ""
    link_files: list[str] = field(default_factory=list)
    ignore_return_code: bool = False
    compile_only: bool = False
    restart: bool = False
    do_comparison: bool = True


def _flag(sec, key, default=False):
    v = sec.get(key)
    return default if v is None else v.strip() not in ("0", "", "False", "false")


def _opt_float(v):
    return None if v is None or str(v).strip() == "" else float(v)


def load_tests(ini_path: Path, cfg: Config, only: list[str] | None = None) -> list[TestSpec]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.optionxform = str
    if not cp.read(ini_path):
        raise InfraError(f"test list not readable: {ini_path}")
    unknown = sorted(set(only or ()) - set(cp.sections()))
    if unknown:                          # a misspelt --tests must not become an empty, all-green run
        raise InfraError(f"unknown test(s) in {ini_path.name}: {', '.join(unknown)}")
    out = []
    for name in cp.sections():
        if name in _RESERVED:
            continue
        if only and name not in only:
            continue
        if not only and cfg.include and name not in cfg.include:
            continue
        if name in cfg.exclude:
            continue
        s = cp[name]
        over = cfg.tests.get(name, {})
        rel = over.get("rel_tol", _opt_float(s.get("tolerance")))
        abs_ = over.get("abs_tol", _opt_float(s.get("abs_tolerance")))
        prel = over.get("particle_rel_tol", _opt_float(s.get("particle_tolerance")))
        pabs = over.get("particle_abs_tol", _opt_float(s.get("particle_abs_tolerance")))
        out.append(TestSpec(
            name=name,
            target=s.get("target", "").strip(),
            input_file=s.get("inputFile", "").strip(),
            dim=int(s.get("dim", "3")),
            cmake_opts=s.get("cmakeSetupOpts", "").strip(),
            numprocs=int(s.get("numprocs", "1")),
            use_mpi=_flag(s, "useMPI"),
            compare_particles=_flag(s, "compareParticles"),
            particle_types=s.get("particleTypes", "").split(),
            rel_tol=float(rel) if rel is not None else cfg.rel_tol,
            abs_tol=abs_ if abs_ is not None else cfg.abs_tol,
            particle_rel_tol=float(prel) if prel is not None else (float(rel) if rel is not None else cfg.rel_tol),
            particle_abs_tol=pabs if pabs is not None else (abs_ if abs_ is not None else cfg.abs_tol),
            var_rel_tol={str(k): float(v) for k, v in (over.get("var_rel_tol") or {}).items()},
            runtime_params=s.get("runtime_params", "").strip(),
            link_files=[s[k].strip() for k in ("link1File", "link2File", "link3File") if s.get(k, "").strip()],
            ignore_return_code=_flag(s, "ignore_return_code"),
            compile_only=_flag(s, "compileTest"),
            restart=_flag(s, "restartTest"),
            do_comparison=_flag(s, "doComparison", True),
        ))
    if not out:
        raise InfraError(f"no tests selected from {ini_path.name}")
    return out
