"""Load the qreg configuration into a Config object.

Two layers: the public defaults shipped next to the code (`regression/defaults.toml`: tolerances,
run settings, the dashboard URL) and the deployment's private site config (`<root>/config.toml`:
paths, secret file locations, the Pages clone). The site config is deep-merged over the defaults.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Paths:
    root: Path

    def __getattr__(self, name):  # pragma: no cover - only for typos
        raise AttributeError(name)

    @property
    def quokka(self): return self.root / "quokka"
    @property
    def amrex(self): return self.root / "amrex"
    @property
    def build(self): return self.root / "build"
    @property
    def runs(self): return self.root / "runs"
    @property
    def scans(self): return self.root / "scans"
    @property
    def bench_current(self): return self.root / "benchmarks" / "current"
    @property
    def bench_archive(self): return self.root / "benchmarks" / "archive"
    @property
    def web(self): return self.root / "web"
    @property
    def tools(self): return self.root / "tools"
    @property
    def secrets(self): return self.root / "secrets"
    @property
    def ccache(self): return self.root / "ccache"
    @property
    def ini(self): return self.quokka / "regression" / "quokka-tests.ini"


@dataclass
class Config:
    root: Path
    rel_tol: float = 1e-10
    abs_tol: float | None = None
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    tests: dict[str, dict] = field(default_factory=dict)
    fcompare_rebuild: bool = False
    num_jobs: int = 16
    run_timeout_s: int = 7200
    quokka_branch: str = "development"
    gpu: dict = field(default_factory=lambda: {"free_mem_mb": 6000, "poll_s": 60, "max_wait_s": 14400})
    retention: dict = field(default_factory=lambda: {"archive_days": 30, "runs_days": 7, "pages_days": 180})
    slack: dict = field(default_factory=dict)
    github: dict = field(default_factory=lambda: {"repo": "quokka-astro/quokka"})
    pages: dict = field(default_factory=dict)
    agent: dict = field(default_factory=lambda: {"enabled": True, "trigger": ["red", "black"]})
    source_text: str = ""        # effective config without private keys (copied into each scan)

    @property
    def paths(self) -> Paths:
        return Paths(self.root)


# Code directory (regression/ in a Quokka checkout): src/qreg/config.py -> regression/
CODE_DIR = Path(__file__).resolve().parents[2]
DEFAULTS = CODE_DIR / "defaults.toml"

# Deployment-specific keys: never copied into published files (see public_toml).
PRIVATE_KEYS = {("root",), ("slack",), ("github", "token_file"), ("pages", "repo_dir")}


def merge(base: dict, over: dict) -> dict:
    """Recursive dict merge; values in `over` win, tables are merged key by key."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def _toml_key(k: str) -> str:
    return k if k.replace("_", "").isalnum() and k.isascii() else _toml_value(k)


def public_toml(data: dict) -> str:
    """The effective configuration as TOML, without deployment-specific keys (published with scans).

    Top-level tables become [sections], each test's overrides a [tests."<name>"] table; anything
    deeper (e.g. var_rel_tol) is written inline.
    """
    def strip(d, prefix=()):
        return {k: strip(v, prefix + (k,)) if isinstance(v, dict) else v
                for k, v in d.items() if prefix + (k,) not in PRIVATE_KEYS}

    def section(name, d, subtables):
        lines = [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in d.items()
                  if not (subtables and isinstance(v, dict))]
        if name and (lines or not subtables):
            lines.insert(0, f"[{name}]")
        out = ["\n".join(lines)] if lines else []
        if subtables:
            out += [section(f"{name}.{_toml_key(k)}", v, False) for k, v in d.items() if isinstance(v, dict)]
        return "\n\n".join(out)

    data = strip(data)
    top = {k: v for k, v in data.items() if not isinstance(v, dict)}
    parts = [section("", top, False)] if top else []
    parts += [section(_toml_key(k), v, k == "tests") for k, v in data.items() if isinstance(v, dict)]
    return "\n\n".join(p for p in parts if p) + "\n"


def load(path: Path, defaults: Path | None = None) -> Config:
    """Load the site config `path`, merged over `defaults` (a defaults.toml) if given."""
    data = tomllib.loads(Path(path).read_text())
    if defaults is not None and Path(defaults).is_file():
        data = merge(tomllib.loads(Path(defaults).read_text()), data)
    root = Path(data.get("root", Path(path).resolve().parent))
    tol = data.get("tolerance", {})
    fc = data.get("fcompare", {})
    sel = data.get("select", {})
    cfg = Config(root=root)
    cfg.rel_tol = float(tol.get("rel", data.get("rel_tol", cfg.rel_tol)))
    a = tol.get("abs", data.get("abs_tol"))
    cfg.abs_tol = None if a is None else float(a)
    cfg.include = list(sel.get("include", data.get("include", [])))
    cfg.exclude = list(sel.get("exclude", data.get("exclude", [])))
    cfg.tests = dict(data.get("tests", {}))
    cfg.fcompare_rebuild = bool(fc.get("rebuild", False))
    run = data.get("run", {})
    cfg.num_jobs = int(run.get("num_jobs", cfg.num_jobs))
    cfg.run_timeout_s = int(run.get("timeout_s", cfg.run_timeout_s))
    cfg.quokka_branch = data.get("branches", {}).get("quokka", cfg.quokka_branch)
    for key in ("gpu", "retention", "slack", "github", "pages", "agent"):
        getattr(cfg, key).update(data.get(key, {}))
    cfg.source_text = public_toml(data)
    return cfg


def check_layout(cfg: Config, code_dir: Path = CODE_DIR) -> str | None:
    """qreg checks out and cleans (`git clean -fdx`) the test clone <root>/quokka for every commit
    it tests: the code it runs from must not live inside it, or it would delete itself mid-run."""
    test_clone = cfg.paths.quokka.resolve()
    code = Path(code_dir).resolve()
    if code == test_clone or test_clone in code.parents:
        return (f"qreg runs from {code}, inside the test clone {test_clone} that it checks out per "
                "commit; run it from a separate Quokka clone (see README.md, Deploying)")
    return None
