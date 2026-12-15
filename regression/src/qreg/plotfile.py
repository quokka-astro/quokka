"""Locate AMReX plotfiles and read their step and simulation time."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_PLT = re.compile(r"^(?P<prefix>.*plt)(?P<step>\d+)$")


@dataclass
class Plotfile:
    path: Path
    step: int
    time: float


def read_time(header: Path) -> float:
    """Header layout: version, nvars, <nvars names>, dim, time, ..."""
    lines = header.read_text().splitlines()
    nvars = int(lines[1])
    return float(lines[3 + nvars])


def find_last(directory: Path, prefix: str | None) -> Plotfile | None:
    """Highest-step complete plotfile (has Header) whose name is <prefix><digits>.

    prefix=None accepts any name ending in plt<digits>.
    """
    best = None
    if not directory.is_dir():
        return None
    for d in directory.iterdir():
        m = _PLT.match(d.name)
        if not m or not d.is_dir():
            continue
        if prefix is not None and m["prefix"] != prefix:
            continue
        if not (d / "Header").is_file():
            continue
        step = int(m["step"])
        if best is None or step > best[0]:
            best = (step, d)
    if best is None:
        return None
    try:
        t = read_time(best[1] / "Header")
    except (ValueError, IndexError):
        t = float("nan")
    return Plotfile(best[1], best[0], t)
