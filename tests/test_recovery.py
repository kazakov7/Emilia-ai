import json
from pathlib import Path
import tempfile
import unittest

from jobs import begin, reconcile
from progress import locked_state


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.work = Path(self.folder.name)
        with locked_state(self.work) as state:
            state["step"] = "S02"

    def load(self):
        return json.loads((self.work / "state.json").read_text())

    def test_reconcile_lost_submission(self):
        self.assertTrue(begin(self.work, "S02", "job-1", "sha", "kevin/test"))
        self.assertFalse(begin(self.work, "S02", "job-2", "sha", "kevin/test"))
        self.assertEqual(reconcile(self.work, "job-1", "UNKNOWN"), "UNKNOWN")
        self.assertEqual(self.load()["phase"], "SUBMITTING")
        self.assertEqual(reconcile(self.work, "job-1", "QUEUED", 7), "WAITING_REMOTE")
        self.assertEqual(reconcile(self.work, "old", "COMPLETE", 6), "STALE")
        self.assertEqual(reconcile(self.work, "job-1", "COMPLETE", 6), "VERSION_MISMATCH")
        self.assertEqual(reconcile(self.work, "job-1", "COMPLETE", 7), "VERIFYING")
        self.assertEqual(reconcile(self.work, "job-1", "RUNNING", 7), "VERIFYING")
        self.assertFalse(begin(self.work, "S02", "job-2", "sha", "kevin/test"))
        self.assertTrue((self.work / "state.previous.json").is_file())

    def test_failed_job_requires_repair(self):
        begin(self.work, "S02", "job-1", "sha", "kevin/test")
        self.assertEqual(reconcile(self.work, "job-1", "FAILED", 1), "REPAIR")
        self.assertFalse(begin(self.work, "S02", "job-2", "sha", "kevin/test"))

    def test_same_project_has_one_writer(self):
        with locked_state(self.work):
            with self.assertRaises(BlockingIOError):
                with locked_state(self.work):
                    self.fail("Overlapping lock was allowed")


if __name__ == "__main__":
    unittest.main()
