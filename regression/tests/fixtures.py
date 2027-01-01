"""Fixture summaries shared by report/slack tests."""


def test_row(name, light, rel=0.0, abs_=0.0, reason=""):
    return {"name": name, "light": light, "reason": reason or light, "status": "ok", "wall_s": 12.3,
            "max_rel": rel, "max_abs": abs_, "worst": {"level": 0, "name": "gasDensity", "abs": abs_, "rel": rel},
            "grid": [{"level": 0, "name": "gasDensity", "abs": abs_, "rel": rel}], "particles": [],
            "run": {"step": 100, "time": 1.0, "plotfile": f"{name}_plt0000100"},
            "bench": {"step": 101, "time": 1.001, "plotfile": f"{name}_plt0000101", "sha": "abc"},
            "time_drift": 0.001, "log": None, "promote": light != "green",
            "tolerance": {"rel": 1e-10, "abs": None, "particle_rel": 1e-10, "particle_abs": None}}


def summary(lights, run_id="2026-12-08", subject="Fix things", n_commits=3):
    tests = [test_row(f"T{i}-GPU", l, rel=(0.5 if l == "red" else 1e-12 if l == "yellow" else 0.0),
                      abs_=(2.0 if l == "red" else 0.0)) for i, l in enumerate(lights)]
    counts = {}
    for t in tests:
        counts[t["light"]] = counts.get(t["light"], 0) + 1
    return {"kind": "nightly", "run_id": run_id, "date": run_id[:10], "started": run_id + "T04:00:00",
            "quokka": {"sha": "62b5c76722ebbd639993bf619446b6ee7918d8d5", "subject": subject,
                       "date": "2026-12-07T10:00:00+00:00", "author": "A"},
            "amrex_sha": "f2cbba4afc9e", "prev_run_id": None,
            "commits_since": [{"sha": f"{i:040d}", "subject": f"commit {i}", "date": "", "author": "B"}
                              for i in range(n_commits)],
            "seed": False, "tests": tests, "counts": counts, "exit_code": 0, "undelivered": True}
