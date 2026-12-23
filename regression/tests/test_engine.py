import unittest
from pathlib import Path

from tests.helpers import DATA  # noqa: F401  (sets sys.path)
from qreg import engine
from qreg.ini import TestSpec


class CommandTest(unittest.TestCase):
    def test_run_command_with_mpi_and_params(self):
        s = TestSpec("DiskGalaxy-GPU", "DiskGalaxy", "inputs/DiskGalaxy.toml", use_mpi=True, numprocs=2,
                     runtime_params="max_timesteps=300 plotfile_interval=300")
        cmd = engine.run_command(s, Path("/b/DiskGalaxy"))
        self.assertEqual(cmd[:3], ["mpirun", "-n", "2"])
        self.assertIn("/b/DiskGalaxy", cmd)
        self.assertIn("DiskGalaxy.toml", cmd)
        self.assertIn("plotfile_prefix=DiskGalaxy-GPU_plt", cmd)
        self.assertIn("checkpoint_prefix=DiskGalaxy-GPU_chk", cmd)
        self.assertEqual(cmd[-2:], ["max_timesteps=300", "plotfile_interval=300"])

    def test_run_command_without_mpi(self):
        s = TestSpec("X", "t", "inputs/x.toml", use_mpi=False)
        self.assertEqual(engine.run_command(s, Path("/e"))[0], "/e")

    def test_build_groups_share_configuration(self):
        a = TestSpec("A", "ta", "i", cmake_opts="-DX=1", dim=3)
        b = TestSpec("B", "tb", "i", cmake_opts="-DX=1", dim=3)
        c = TestSpec("C", "tc", "i", cmake_opts="-DX=1", dim=2)
        groups = engine.build_groups([a, b, c])
        self.assertEqual(len(groups), 2)
        self.assertEqual(sorted(t.name for t in groups[engine.group_key(a)]), ["A", "B"])


class SetupFailureTest(unittest.TestCase):
    def test_missing_input_file_is_setup_failed_not_exception(self):
        import tempfile
        from qreg import config
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            (Path(d) / "quokka").mkdir()
            s = TestSpec("X", "t", "inputs/gone.toml")
            tr = engine.run_one(cfg, s, Path("/bin/true"), Path(d) / "out")
            self.assertEqual(tr.status, "setup_failed")
            self.assertIn("gone.toml", tr.reason)


class TimeoutKillsGroupTest(unittest.TestCase):
    def test_timeout_kills_children(self):
        import tempfile, time, os
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "child.pid"
            cmd = ["bash", "-c", f"sleep 30 & echo $! > {marker}; wait"]
            rc = engine._sh(cmd, Path(d) / "log", Path(d), dict(os.environ), timeout=1)
            self.assertEqual(rc, -999)
            pid = int(marker.read_text())
            time.sleep(0.5)
            self.assertFalse(Path(f"/proc/{pid}").exists())

    def test_timeout_kills_children_that_ignore_sigterm_after_the_leader_exits(self):
        import tempfile, time, os
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "child.pid"
            # the child ignores SIGTERM; the leader (bash) exits on it
            cmd = ["bash", "-c", f"(trap '' TERM; sleep 30) & echo $! > {marker}; wait"]
            rc = engine._sh(cmd, Path(d) / "log", Path(d), dict(os.environ), timeout=1)
            self.assertEqual(rc, -999)
            pid = int(marker.read_text())
            time.sleep(0.5)
            self.assertFalse(Path(f"/proc/{pid}").exists())


class FindExeTest(unittest.TestCase):
    def test_newest_copy_wins(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d) / "a" / "T", Path(d) / "a" / "sub" / "T"
            for p, t in ((old, 1000), (new, 2000)):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("")
                p.chmod(0o755)
                os.utime(p, (t, t))
            self.assertEqual(engine._find_exe(Path(d), "T"), new)


class FailureReasonTest(unittest.TestCase):
    def _reason(self, text):
        import tempfile
        from pathlib import Path
        from qreg import engine
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.log"
            p.write_text(text)
            return engine._failure_line(p)

    def test_skips_mpirun_boilerplate_and_picks_the_problem(self):
        log = ("Initial energy = 0.0133\n\trelative conservation error = 9.1e-16\n\n"
               "Energy conservation is OK.\nKinetic energy production is incorrect by more than 1 percent!\n\n"
               "Writing plotfile X_plt0000099\nAMReX (26.11) finalized\n"
               "--------------------------------------------------------------------------\n"
               "Primary job  terminated normally, but 1 process returned\n"
               "a non-zero exit code. Per user-direction, the job has been aborted.\n"
               "--------------------------------------------------------------------------\n"
               "mpirun detected that one or more processes exited with non-zero status, thus causing\n"
               "  Exit code:    1\n"
               "--------------------------------------------------------------------------\n")
        self.assertEqual(self._reason(log), "Kinetic energy production is incorrect by more than 1 percent!")

    def test_amrex_abort_message(self):
        log = "step 3\namrex::Abort::0::GPU last error detected in file foo.cpp line 12 !!!\nSIGABRT\n"
        self.assertIn("amrex::Abort", self._reason(log))

    def test_falls_back_to_last_meaningful_line(self):
        self.assertEqual(self._reason("a\nsomething odd happened\n-----\n"), "something odd happened")


class MpiAbortTrailerTest(FailureReasonTest):
    def test_mpi_abort_trailer_is_ignored(self):
        log = ("AMReX initialized\namrex::Abort::0::num_modes_y != 0 requires refine_n_dims >= 2 to converge. !!!\n"
               "SIGABRT\nResolution\tError Norm\n----------\t----------\nSee Backtrace.0 file for details\n"
               "--------------------------------------------------------------------------\n"
               "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD\nwith errorcode 6.\n"
               "NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.\n"
               "--------------------------------------------------------------------------\n")
        self.assertIn("num_modes_y != 0 requires refine_n_dims >= 2", self._reason(log))
