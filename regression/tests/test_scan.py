import math
import unittest

from tests.helpers import DATA  # noqa: F401
from qreg import scan

C = [f"c{i:02d}" for i in range(16)]


def oracle(versions: dict[str, list[int]], black: set[int] = frozenset()):
    """versions[test][i] = output 'version' at commit i; same() compares them."""
    calls = set()

    def same(test, a, b):
        ia, ib = C.index(a), C.index(b)
        calls.add(ia)
        calls.add(ib)
        if ia in black or ib in black:
            return None
        return versions[test][ia] == versions[test][ib]

    return same, calls


def steps(breaks):
    v, cur = [], 0
    for i in range(16):
        if i in breaks:
            cur += 1
        v.append(cur)
    return v


class BisectTest(unittest.TestCase):
    def test_single_break_found(self):
        same, calls = oracle({"A": steps({9})})
        res = scan.bisect_breaks(C, same, ["A"])
        self.assertEqual([(b.before, b.after) for b in res["A"]], [("c08", "c09")])
        self.assertLessEqual(len(calls), 2 + math.ceil(math.log2(16)) + 1)

    def test_two_breaks_found(self):
        same, _ = oracle({"A": steps({3, 12})})
        res = scan.bisect_breaks(C, same, ["A"])
        self.assertEqual([b.after for b in res["A"]], ["c03", "c12"])

    def test_unchanged_probes_only_endpoints(self):
        same, calls = oracle({"A": steps(set())})
        self.assertEqual(scan.bisect_breaks(C, same, ["A"])["A"], [])
        self.assertEqual(calls, {0, 15})

    def test_black_block_reported_as_range(self):
        same, _ = oracle({"A": steps({6})}, black={5, 6, 7})
        res = scan.bisect_breaks(C, same, ["A"])
        self.assertEqual(len(res["A"]), 1)
        b = res["A"][0]
        self.assertEqual((b.before, b.after), ("c04", "c08"))
        self.assertEqual(b.skipped, ["c05", "c06", "c07"])

    def test_black_midpoint_skipped_to_neighbour(self):
        same, _ = oracle({"A": steps({11})}, black={7})
        res = scan.bisect_breaks(C, same, ["A"])
        self.assertEqual([(b.before, b.after, b.skipped) for b in res["A"]], [("c10", "c11", [])])

    def test_independent_tests(self):
        same, _ = oracle({"A": steps({2}), "B": steps(set())})
        res = scan.bisect_breaks(C, same, ["A", "B"])
        self.assertEqual([b.after for b in res["A"]], ["c02"])
        self.assertEqual(res["B"], [])


class StateTest(unittest.TestCase):
    def test_cache_prevents_reevaluation(self):
        evals = []
        st = scan.State({})

        def evaluate(sha, tests):
            evals.append(sha)
            return {"A": {"status": "ok"}}

        st.get_or_eval("c01", ["A"], evaluate)
        st.get_or_eval("c01", ["A"], evaluate)
        st2 = scan.State(st.data)          # "resume" from saved data
        st2.get_or_eval("c01", ["A"], evaluate)
        self.assertEqual(evals, ["c01"])


class BlackTransitionTest(unittest.TestCase):
    def test_test_turning_black_is_reported(self):
        same, calls = oracle({"A": steps({4})}, black=set(range(10, 16)))
        res = scan.bisect_breaks(C, same, ["A"])
        got = [(b.before, b.after, b.kind) for b in res["A"]]
        self.assertIn(("c03", "c04", "changed"), got)
        self.assertIn(("c09", "c10", "black"), got)
        self.assertLessEqual(len(calls), 12)

    def test_black_from_start_reported(self):
        same, _ = oracle({"A": steps(set())}, black=set(range(0, 3)))
        res = scan.bisect_breaks(C, same, ["A"])
        self.assertEqual([(b.before, b.after, b.kind) for b in res["A"]], [("c02", "c03", "fixed")])


class StateGuardTest(unittest.TestCase):
    def test_mismatched_options_refused(self):
        st = scan.State({})
        st.check_options(["A", "B"], 1e-10)
        st.check_options(["A", "B"], 1e-10)  # same -> fine
        with self.assertRaises(scan.OptionsMismatch):
            st.check_options(["A"], 1e-10)
        with self.assertRaises(scan.OptionsMismatch):
            st.check_options(["A", "B"], 1e-6)

    def test_deleted_plotfile_is_still_a_result(self):
        # Re-running happens only when a comparison needs the plotfile (Session.comparison).
        evals = []
        st = scan.State({"evals": {"c01": {"A": {"status": "ok", "plotfile_deleted": True}}}})

        def evaluate(sha, tests):
            evals.append(sha)
            return {"A": {"status": "ok"}}

        st.get_or_eval("c01", ["A"], evaluate)
        self.assertEqual(evals, [])


class LockTest(unittest.TestCase):
    def test_workspace_lock_excludes_flock_cli(self):
        import subprocess, tempfile
        from pathlib import Path
        from qreg import config
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            with scan.workspace_lock(cfg):
                r = subprocess.run(["flock", "-n", str(Path(d) / ".lock"), "true"])
                self.assertNotEqual(r.returncode, 0)
            r = subprocess.run(["flock", "-n", str(Path(d) / ".lock"), "true"])
            self.assertEqual(r.returncode, 0)

    def test_lock_held_by_caller_is_not_taken_again(self):
        import os, subprocess, tempfile, time
        from pathlib import Path
        from qreg import config
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.toml"
            p.write_text(f'root = "{d}"\n')
            cfg = config.load(p)
            holder = subprocess.Popen(["flock", str(Path(d) / ".lock"), "sleep", "5"])   # like nightly.sh
            time.sleep(0.3)
            os.environ["QREG_LOCK_HELD"] = "1"
            try:
                t0 = time.time()
                with scan.workspace_lock(cfg):
                    pass
                self.assertLess(time.time() - t0, 1.0)      # did not wait for the holder
            finally:
                del os.environ["QREG_LOCK_HELD"]
                holder.kill()
                holder.wait()


class BlackAtBothEndsTest(unittest.TestCase):
    """A test unusable at both ends must not force evaluating every commit (scan is never exhaustive)."""

    def _same(self, black_for: dict[str, set[int]], versions: dict[str, list[int]]):
        calls = set()

        def same(test, a, b):
            ia, ib = C.index(a), C.index(b)
            calls.update((ia, ib))
            if ia in black_for.get(test, ()) or ib in black_for.get(test, ()):
                return None
            return versions[test][ia] == versions[test][ib]
        return same, calls

    def test_black_throughout_probes_only_endpoints(self):
        same, calls = self._same({"S": set(range(16))}, {"S": [0] * 16, "A": [0] * 16})
        res = scan.bisect_breaks(C, same, ["S", "A"])
        self.assertEqual(res["S"], [])
        self.assertEqual(calls, {0, 15})

    def test_black_at_both_ends_counts_as_same_even_if_middle_works(self):
        same, calls = self._same({"S": set(range(4)) | set(range(12, 16))}, {"S": [0] * 16})
        res = scan.bisect_breaks(C, same, ["S"])
        self.assertEqual(res["S"], [])
        self.assertEqual(calls, {0, 15})


class PerTestStateTest(unittest.TestCase):
    def test_only_missing_tests_are_evaluated(self):
        calls = []
        st = scan.State({})

        def evaluate(key, tests):
            calls.append((key, sorted(tests)))
            return {t: {"status": "ok"} for t in tests}

        st.get_or_eval("c01", ["A", "B"], evaluate)
        st.get_or_eval("c01", ["A"], evaluate)          # cached
        st.get_or_eval("c01", ["A", "C"], evaluate)     # only C is new
        self.assertEqual(calls, [("c01", ["A", "B"]), ("c01", ["C"])])
        self.assertEqual(sorted(st.data["evals"]["c01"]), ["A", "B", "C"])


class FindBreaksTest(unittest.TestCase):
    """Orchestration: every test at the two ends; only tests that differ beyond their tolerance are
    bisected, one test at a time. Nothing is ever re-run (no noise check)."""

    def run_scan(self, versions, black=None, within=()):
        black = black or {}
        evals = []

        def ev(key, tests):
            evals.append((key, sorted(tests)))
            return {t: None for t in tests}

        def comparison(test, ka, kb):
            ev(ka, [test]); ev(kb, [test])
            ia, ib = C.index(ka), C.index(kb)
            if ia in black.get(test, ()) or ib in black.get(test, ()):
                return None
            if versions[test][ia] == versions[test][ib]:
                return {"light": "green"}
            return {"light": "yellow" if test in within else "red"}   # within = inside its tolerance

        def usable(test, key):
            ev(key, [test])
            return C.index(key) not in black.get(test, ())

        breaks = scan.find_breaks(C, sorted(versions), comparison, usable, ev, log=lambda *a: None)
        return breaks, evals

    def test_identical_range_runs_only_endpoints(self):
        breaks, evals = self.run_scan({"A": [0] * 16, "B": [0] * 16})
        self.assertEqual({k for k, _ in evals}, {"c00", "c15"})
        self.assertTrue(all(v == [] for v in breaks.values()))

    def test_only_differing_test_is_bisected_and_nothing_rerun(self):
        breaks, evals = self.run_scan({"A": steps({9}), "B": [0] * 16, "C": [0] * 16})
        self.assertEqual([(b.before, b.after) for b in breaks["A"]], [("c08", "c09")])
        middle = {(k, t) for k, ts in evals for t in ts if k not in ("c00", "c15")}
        self.assertTrue(middle)
        self.assertEqual({t for _, t in middle}, {"A"})
        self.assertFalse(any("#" in k for k, _ in evals))     # no second run of any commit

    def test_difference_within_tolerance_is_not_a_break(self):
        breaks, evals = self.run_scan({"D": [0] * 15 + [1], "A": [0] * 16}, within={"D"})
        self.assertEqual(breaks["D"], [])
        self.assertEqual({k for k, _ in evals}, {"c00", "c15"})

    def test_difference_beyond_tolerance_is_a_break(self):
        breaks, _ = self.run_scan({"D": [0] * 15 + [1], "A": [0] * 16})
        self.assertEqual([(b.before, b.after) for b in breaks["D"]], [("c14", "c15")])

    def test_black_at_both_ends_is_same_and_never_rerun(self):
        breaks, evals = self.run_scan({"S": [0] * 16, "A": [0] * 16}, black={"S": set(range(16))})
        self.assertEqual({k for k, _ in evals}, {"c00", "c15"})
        self.assertEqual(breaks["S"], [])
