"""Single-slot background runner for the web app's Run tab.

main.run_pipeline() takes 30 s to 2.5 min, so the app runs it on a worker
thread and polls for the outcome instead of blocking the Streamlit script.
Only one run may be active at a time: start() refuses while a job is
running, which is what stops a double-click from launching two runs.

No Streamlit import; the function to run is injected, so tests can pass a
fake instead of the real pipeline (see webapp/tests/test_runner.py).
"""

import threading
import time
from pathlib import Path


class PipelineRunner:
    def __init__(self, run_fn):
        self._run_fn = run_fn
        self._lock = threading.Lock()
        self._job = None

    def start(self, qasm_path):
        """Start a run on a worker thread.

        Returns False, starting nothing, if a run is already in progress.
        """
        with self._lock:
            if self._job is not None and self._job["status"] == "running":
                return False
            job = {
                "circuit": Path(qasm_path).name,
                "status": "running",
                "started": time.monotonic(),
                "finished": None,
                "result": None,
                "error": None,
            }
            self._job = job

        threading.Thread(
            target=self._work, args=(job, qasm_path), daemon=True
        ).start()
        return True

    def _work(self, job, qasm_path):
        try:
            result = self._run_fn(qasm_path)
        except Exception as exc:
            self._finish(job, "error", error=f"{type(exc).__name__}: {exc}")
        else:
            self._finish(job, "done", result=result)
        finally:
            # A BaseException (e.g. SystemExit) skips both branches above;
            # without this the slot would stay "running" forever.
            if job["status"] == "running":
                self._finish(job, "error", error="run aborted")

    def _finish(self, job, status, result=None, error=None):
        with self._lock:
            job["result"] = result
            job["error"] = error
            job["finished"] = time.monotonic()
            job["status"] = status

    def snapshot(self):
        """Return a copy of the latest job, or None if nothing has run yet.

        Keys: circuit (file name), status ("running" | "done" | "error"),
        result (run_fn's return value when done), error (str when failed),
        elapsed_seconds (so far if running, total once finished).
        """
        with self._lock:
            if self._job is None:
                return None
            job = dict(self._job)

        end = job["finished"] if job["finished"] is not None else time.monotonic()
        job["elapsed_seconds"] = end - job["started"]
        return job
