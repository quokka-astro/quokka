import tempfile
import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401
from qreg import cli


class CliTest(unittest.TestCase):
    def test_unexpected_exception_is_infrastructure_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')   # no quokka clone -> git fails
            self.assertEqual(cli.main(["--config", str(p), "nightly", "--no-report"]), 3)
            self.assertEqual(cli.main(["--config", str(p), "scan", "HEAD~1", "HEAD"]), 3)

    def test_missing_site_config_is_infrastructure_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cli.main(["--config", str(Path(d) / "config.toml"), "report"]), 3)
