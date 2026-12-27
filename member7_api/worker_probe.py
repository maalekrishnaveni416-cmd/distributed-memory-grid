"""Run separately against the communication module in the working tree."""
import multiprocessing
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from member7_api.main import app
from member7_api.worker_bridge import WorkerTimeout, submit_worker_task


def _slow_worker(tasks, results):
    tasks.get()
    time.sleep(30)


def _failing_structured_worker(tasks, results):
    prompt = tasks.get()
    results.put({"task": prompt, "status": "Failed", "result": "private worker detail"})
    tasks.get()


class WorkerRoundTrip(unittest.TestCase):
    def test_http_to_actual_worker(self):
        before = {p.pid for p in multiprocessing.active_children()}
        with TestClient(app) as client:
            for prompt in ("First task", "Second task"):
                response = client.post("/worker/submit", json={"prompt": prompt})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {
                    "prompt": prompt,
                    "worker_result": "Task completed successfully",
                    "status": "worker_demo",
                })
        after = {p.pid for p in multiprocessing.active_children()}
        self.assertEqual(after, before)

    def test_timeout_cleanup_and_recovery(self):
        before = {p.pid for p in multiprocessing.active_children()}
        with patch("member7_api.worker_bridge._load_worker", return_value=_slow_worker):
            with self.assertRaises(WorkerTimeout):
                submit_worker_task("timeout check", timeout=0.3)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)
        self.assertEqual(submit_worker_task("recovery check"), "Task completed successfully")

    def test_structured_worker_failure_and_recovery(self):
        before = {p.pid for p in multiprocessing.active_children()}
        with TestClient(app) as client:
            with patch("member7_api.worker_bridge._load_worker", return_value=_failing_structured_worker):
                response = client.post("/worker/submit", json={"prompt": "failure check"})
                self.assertEqual(response.status_code, 502, response.text)
                self.assertEqual(response.json()["detail"], "Worker reported task failure")
            self.assertEqual(client.post("/worker/submit", json={"prompt": "recovery check"}).status_code, 200)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)
