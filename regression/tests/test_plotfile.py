import shutil
import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA
from qreg import plotfile


def make_plt(parent: Path, name: str, header=True):
    d = parent / name
    d.mkdir(parents=True)
    if header:
        shutil.copy(DATA / "Header_sedov", d / "Header")
    return d


class PlotfileTest(unittest.TestCase):
    def test_find_last_picks_highest_step_with_header(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            make_plt(t, "Sedov-GPU_plt0000100")
            make_plt(t, "Sedov-GPU_plt0011083")
            make_plt(t, "Sedov-GPU_plt0099999", header=False)  # crashed mid-write
            make_plt(t, "Sedov-GPU_chk0200000")
            (t / "Sedov-GPU_plt0011083.old.123").mkdir()
            pf = plotfile.find_last(t, "Sedov-GPU_plt")
            self.assertEqual(pf.step, 11083)
            self.assertEqual(pf.path.name, "Sedov-GPU_plt0011083")
            self.assertEqual(pf.time, 1.0)

    def test_find_last_none_when_empty(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertIsNone(plotfile.find_last(Path(t), "X_plt"))

    def test_find_last_any_prefix(self):
        # benchmarks keep the original name; prefix=None matches any *plt<digits>
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            make_plt(t, "Sedov-GPU_plt0000042")
            self.assertEqual(plotfile.find_last(t, None).step, 42)
