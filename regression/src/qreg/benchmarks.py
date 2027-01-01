"""benchmarks/current/<test>/<plotfile> + meta.json; replaced ones go to archive/<date>/."""
from __future__ import annotations

import json
import os
import shutil
from datetime import date as _date
from pathlib import Path

from . import plotfile
from .config import Config


def _dir(cfg: Config, test: str) -> Path:
    return cfg.paths.bench_current / test


def current(cfg: Config, test: str) -> plotfile.Plotfile | None:
    return plotfile.find_last(_dir(cfg, test), None)


def meta(cfg: Config, test: str) -> dict:
    p = _dir(cfg, test) / "meta.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def _archive_slot(cfg: Config, test: str, day: str) -> Path:
    base = cfg.paths.bench_archive
    name, i = day, 0
    while (base / name / test).exists():
        i += 1
        name = f"{day}-{i}"
    return base / name / test


def promote(cfg: Config, test: str, pf: plotfile.Plotfile, meta_: dict, day: str) -> None:
    """Atomic: build the new benchmark in current/<test>.tmp, then swap it in."""
    d = _dir(cfg, test)
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        tmp.mkdir(parents=True)
        shutil.copytree(pf.path, tmp / pf.path.name, symlinks=True)
        (tmp / "meta.json").write_text(json.dumps({**meta_, "step": pf.step, "time": pf.time,
                                                   "plotfile": pf.path.name}, indent=1))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if d.exists() and any(d.iterdir()):
        slot = _archive_slot(cfg, test, day)
        slot.parent.mkdir(parents=True, exist_ok=True)
        os.replace(d, slot) if d.stat().st_dev == slot.parent.stat().st_dev else shutil.move(str(d), str(slot))
    elif d.exists():
        d.rmdir()
    os.replace(tmp, d)


def prune(cfg: Config, today: str) -> None:
    keep = int(cfg.retention.get("archive_days", 30))
    t = _date.fromisoformat(today)
    base = cfg.paths.bench_archive
    if not base.is_dir():
        return
    for p in base.iterdir():
        try:
            d = _date.fromisoformat(p.name[:10])
        except ValueError:
            continue
        if (t - d).days > keep:
            shutil.rmtree(p)
