import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

from tests.helpers import DATA  # noqa: F401
from qreg import cli


class CliRefusesBadRangeTest(unittest.TestCase):
    def test_reversed_range_exits_3_with_message_and_runs_nothing(self):
        a = SimpleNamespace(a="2497", b="2484", tests=None, rel_tol=None, slack=False)
        with mock.patch("qreg.scan.run", side_effect=ValueError("A is newer than B; swap them")) as run, \
                mock.patch("qreg.report.publish_local") as pub:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.cmd_scan(SimpleNamespace(), a)
        self.assertEqual(rc, 3)
        self.assertIn("swap them", buf.getvalue())
        run.assert_called_once()
        pub.assert_not_called()
