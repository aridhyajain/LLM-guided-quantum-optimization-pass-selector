"""Tests for webapp/runner.py's single-slot background runner.

The run function is always a fake -- main.run_pipeline is never called,
so there are no Gemini calls and nothing slow.

Run: `python -m pytest webapp/tests -q`
"""

import threading
import time
import unittest

from webapp.runner import PipelineRunner

TIMEOUT = 5


def _wait_until_finished(runner):
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        job = runner.snapshot()
        if job is not None and job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("run did not finish in time")


class TestPipelineRunner(unittest.TestCase):
    def test_nothing_has_run_yet(self):
        self.assertIsNone(PipelineRunner(lambda path: {}).snapshot())

    def test_successful_run_stores_the_returned_dict(self):
        seen = []

        def fake_run(path):
            seen.append(path)
            return {"circuit_id": "example", "llm_source": "llm"}

        runner = PipelineRunner(fake_run)

        self.assertTrue(runner.start("input/example.qasm"))
        job = _wait_until_finished(runner)

        self.assertEqual(seen, ["input/example.qasm"])
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["circuit"], "example.qasm")
        self.assertEqual(job["result"], {"circuit_id": "example", "llm_source": "llm"})
        self.assertIsNone(job["error"])
        self.assertGreaterEqual(job["elapsed_seconds"], 0)

    def test_second_start_while_running_is_refused(self):
        release = threading.Event()
        started = threading.Event()
        calls = []

        def fake_run(path):
            calls.append(path)
            started.set()
            release.wait(TIMEOUT)
            return {}

        runner = PipelineRunner(fake_run)

        self.assertTrue(runner.start("input/a.qasm"))
        self.assertTrue(started.wait(TIMEOUT))
        # A double-click: the second request must not launch a second run.
        self.assertFalse(runner.start("input/a.qasm"))
        self.assertFalse(runner.start("input/b.qasm"))
        self.assertEqual(runner.snapshot()["status"], "running")
        self.assertEqual(runner.snapshot()["circuit"], "a.qasm")

        release.set()
        _wait_until_finished(runner)

        self.assertEqual(calls, ["input/a.qasm"])

    def test_a_new_run_can_start_once_the_previous_one_finished(self):
        runner = PipelineRunner(lambda path: {"path": path})

        self.assertTrue(runner.start("input/a.qasm"))
        _wait_until_finished(runner)
        self.assertTrue(runner.start("input/b.qasm"))
        job = _wait_until_finished(runner)

        self.assertEqual(job["circuit"], "b.qasm")
        self.assertEqual(job["result"], {"path": "input/b.qasm"})

    def test_failing_run_is_reported_and_frees_the_slot(self):
        def fake_run(path):
            raise FileNotFoundError("no such circuit")

        runner = PipelineRunner(fake_run)

        self.assertTrue(runner.start("input/missing.qasm"))
        job = _wait_until_finished(runner)

        self.assertEqual(job["status"], "error")
        self.assertEqual(job["error"], "FileNotFoundError: no such circuit")
        self.assertIsNone(job["result"])
        self.assertTrue(runner.start("input/example.qasm"))
        _wait_until_finished(runner)

    def test_snapshot_is_a_copy(self):
        runner = PipelineRunner(lambda path: {})
        runner.start("input/example.qasm")
        _wait_until_finished(runner)

        runner.snapshot()["status"] = "running"

        self.assertEqual(runner.snapshot()["status"], "done")


if __name__ == "__main__":
    unittest.main()
