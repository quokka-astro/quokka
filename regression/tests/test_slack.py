import json
import unittest

from tests.helpers import DATA  # noqa: F401
from tests.fixtures import summary
from qreg import slack


def text_of(msg):
    return json.dumps(msg)


class NightlyMessageTest(unittest.TestCase):
    def test_quiet_when_no_red(self):
        m = text_of(slack.nightly_message(summary(["green", "yellow", "green"]), "https://x/run"))
        self.assertNotIn("REGRESSION", m)
        self.assertNotIn("rotating_light", m)
        self.assertIn("T1-GPU", m)  # every light listed

    def test_loud_with_red_errors_for_red_only(self):
        m = text_of(slack.nightly_message(summary(["green", "yellow", "red"]), "https://x/run"))
        self.assertIn(":rotating_light:", m)
        self.assertIn("REGRESSION", m)
        self.assertIn("5.000e-01", m)        # red test's max rel err
        self.assertNotIn("1.000e-12", m)     # yellow test's error not listed

    def test_commits_capped_at_ten(self):
        m = text_of(slack.nightly_message(summary(["green"], n_commits=15), "https://x/run"))
        self.assertIn("commit 14", m)        # newest 10 are shown
        self.assertNotIn("commit 4\\", m)
        self.assertIn("5 more", m)

    def test_link_and_sha(self):
        m = text_of(slack.nightly_message(summary(["green"]), "https://x/run"))
        self.assertIn("https://x/run", m)
        self.assertIn("62b5c76", m)

    def test_seed_message(self):
        s = summary(["new", "new"])
        s["seed"] = True
        m = text_of(slack.nightly_message(s, "https://x/run"))
        self.assertIn("aseline", m)
        self.assertNotIn("REGRESSION", m)


class ScanMessageTest(unittest.TestCase):
    def test_scan_message_lists_breaks(self):
        rep = {"range": ["a" * 40, "b" * 40], "commits_total": 4, "commits_evaluated": 3, "noisy": [],
               "breaks": [{"sha": "c" * 40, "subject": "Change solver (#12)", "skipped": [],
                           "tests": [{"name": "Sedov-GPU", "light": "red", "max_rel": 0.25}]}]}
        m = text_of(slack.scan_message(rep))
        self.assertIn("Change solver", m)
        self.assertIn("Sedov-GPU", m)
        self.assertIn("2.500e-01", m)
