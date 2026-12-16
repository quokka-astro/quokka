"""The scripts separate the code (this regression/ dir) from the deployment root (QR_ROOT)."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT


def run(cmd, env):
    return subprocess.run(["bash", "-c", cmd], env=dict(os.environ, **env), capture_output=True, text=True)


class EnvShTest(unittest.TestCase):
    def test_root_and_config_come_from_env_not_from_the_code_location(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"QR_ROOT": d}
            p = run(f'unset QREG_CONFIG; . "{ROOT}/scripts/env.sh"; echo "$QREG_CODE|$QR|$QREG_CONFIG|$QR_ROOT"', env)
            self.assertEqual(p.stdout.strip(), f"{ROOT}|{d}|{d}/config.toml|{d}")
            p = run(f'. "{ROOT}/scripts/env.sh"; echo "$QREG_CONFIG"', dict(env, QREG_CONFIG="/x/site.toml"))
            self.assertEqual(p.stdout.strip(), "/x/site.toml")

    def test_qreg_runs_the_container_with_site_settings(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sing = d / "sing"
            sing.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            sing.chmod(0o755)
            (d / "qreg.env").write_text(f"QREG_SINGULARITY={sing}\nQREG_SIF=/img/q.sif\nQREG_BIND=/shared\n")
            p = run(f'unset QREG_CONFIG; "{ROOT}/scripts/qreg" report', {"QR_ROOT": str(d)})
            args = p.stdout.splitlines()
            self.assertEqual(args[args.index("--bind") + 1], f"{d},{ROOT},/shared")
            self.assertEqual(args[args.index("--pwd") + 1], str(d))
            self.assertIn("/img/q.sif", args)
            self.assertEqual(args[args.index("--config") + 1], f"{d}/config.toml")
            self.assertEqual(args[args.index("--defaults") + 1], f"{ROOT}/defaults.toml")
            self.assertIn(f"PYTHONPATH={ROOT}/src,PYTHONUNBUFFERED=1", args)
            self.assertEqual(args[-1], "report")
