import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from tests.test_plotfile import make_plt
from qreg import benchmarks, config, plotfile


def cfg_in(d):
    p = Path(d) / "config.toml"
    p.write_text(f'root = "{d}"\n')
    return config.load(p)


class BenchmarkTest(unittest.TestCase):
    def test_promote_archives_previous(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = cfg_in(d)
            r1 = make_plt(Path(d) / "run1", "Sedov-GPU_plt0000100")
            benchmarks.promote(cfg, "Sedov-GPU", plotfile.find_last(r1.parent, None), {"sha": "a"}, "2026-12-07")
            self.assertEqual(benchmarks.current(cfg, "Sedov-GPU").step, 100)
            r2 = make_plt(Path(d) / "run2", "Sedov-GPU_plt0000105")
            benchmarks.promote(cfg, "Sedov-GPU", plotfile.find_last(r2.parent, None), {"sha": "b"}, "2026-12-08")
            cur = benchmarks.current(cfg, "Sedov-GPU")
            self.assertEqual(cur.step, 105)
            self.assertEqual(len([p for p in cur.path.parent.iterdir() if p.is_dir()]), 1)
            self.assertEqual(benchmarks.meta(cfg, "Sedov-GPU")["sha"], "b")
            arch = cfg.paths.bench_archive / "2026-12-08" / "Sedov-GPU"
            self.assertTrue((arch / "Sedov-GPU_plt0000100" / "Header").is_file())
            self.assertEqual(json.loads((arch / "meta.json").read_text())["sha"], "a")

    def test_second_promote_same_day_keeps_both_archives(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = cfg_in(d)
            for i, step in enumerate((1, 2, 3)):
                r = make_plt(Path(d) / f"r{i}", f"T_plt{step:07d}")
                benchmarks.promote(cfg, "T", plotfile.find_last(r.parent, None), {"i": i}, "2026-12-08")
            arch = sorted(p.name for p in cfg.paths.bench_archive.iterdir())
            self.assertEqual(arch, ["2026-12-08", "2026-12-08-1"])

    def test_current_none_without_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(benchmarks.current(cfg_in(d), "Nope"))

    def test_prune_removes_old_archives(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = cfg_in(d)
            (cfg.paths.bench_archive / "2026-10-01" / "T").mkdir(parents=True)
            (cfg.paths.bench_archive / "2026-12-01" / "T").mkdir(parents=True)
            benchmarks.prune(cfg, "2026-12-08")
            self.assertEqual([p.name for p in cfg.paths.bench_archive.iterdir()], ["2026-12-01"])


class AtomicPromoteTest(unittest.TestCase):
    def test_failed_copy_leaves_current_untouched(self):
        import shutil as _sh
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            cfg = cfg_in(d)
            r1 = make_plt(Path(d) / "run1", "T_plt0000100")
            benchmarks.promote(cfg, "T", plotfile.find_last(r1.parent, None), {"sha": "a"}, "2026-12-07")
            r2 = make_plt(Path(d) / "run2", "T_plt0000200")
            real = _sh.copytree

            def broken(src, dst, **kw):
                Path(dst).mkdir(parents=True)
                (Path(dst) / "Header").write_text("partial")
                raise OSError("disk full")

            with mock.patch("qreg.benchmarks.shutil.copytree", broken):
                with self.assertRaises(OSError):
                    benchmarks.promote(cfg, "T", plotfile.find_last(r2.parent, None), {"sha": "b"}, "2026-12-08")
            self.assertEqual(benchmarks.current(cfg, "T").step, 100)
            self.assertEqual(benchmarks.meta(cfg, "T")["sha"], "a")
            self.assertFalse((cfg.paths.bench_current / "T.tmp").exists())
