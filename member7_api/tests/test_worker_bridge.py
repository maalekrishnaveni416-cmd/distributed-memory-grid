"""API contract checks, runnable without the teammate's feature branch."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from member7_api.main import app
from member7_api.worker_bridge import (
    WorkerBusy,
    WorkerFailure,
    WorkerTimeout,
    WorkerUnavailable,
    normalize_worker_result,
)


class WorkerEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    @patch("member7_api.main.submit_worker_task", return_value="Task completed successfully")
    def test_success(self, submit):
        response = self.client.post("/worker/submit", json={"prompt": "demo task"})
        submit.assert_called_once_with("demo task")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "prompt": "demo task",
            "worker_result": "Task completed successfully",
            "status": "worker_demo",
        })

    @patch("member7_api.main.submit_worker_task")
    def test_invalid_input(self, submit):
        for payload in ({}, {"prompt": "   "}, {"prompt": "x" * 4001}):
            with self.subTest(payload_length=len(str(payload))):
                self.assertEqual(
                    self.client.post("/worker/submit", json=payload).status_code, 422
                )
        submit.assert_not_called()

    def test_unavailable(self):
        with patch("member7_api.main.submit_worker_task", side_effect=WorkerUnavailable()):
            self.assertEqual(self.client.post("/worker/submit", json={"prompt": "demo"}).status_code, 503)

    def test_busy(self):
        with patch("member7_api.main.submit_worker_task", side_effect=WorkerBusy()):
            self.assertEqual(self.client.post("/worker/submit", json={"prompt": "demo"}).status_code, 503)

    def test_timeout(self):
        with patch("member7_api.main.submit_worker_task", side_effect=WorkerTimeout()):
            self.assertEqual(self.client.post("/worker/submit", json={"prompt": "demo"}).status_code, 504)

    def test_failure(self):
        with patch("member7_api.main.submit_worker_task", side_effect=WorkerFailure()):
            self.assertEqual(self.client.post("/worker/submit", json={"prompt": "demo"}).status_code, 502)

class WorkerResultTests(unittest.TestCase):
    def test_legacy_string_reply(self):
        self.assertEqual(normalize_worker_result("Task completed successfully", "demo"),
                         "Task completed successfully")

    def test_structured_success(self):
        self.assertEqual(normalize_worker_result(
            {"task": "demo", "status": "Success", "result": "Task completed successfully"},
            "demo",
        ), "Task completed successfully")

    def test_structured_failure(self):
        with self.assertRaisesRegex(WorkerFailure, "Worker reported task failure"):
            normalize_worker_result(
                {"task": "demo", "status": "Failed", "result": "private worker detail"},
                "demo",
            )

    def test_rejects_invalid_or_mismatched_reply(self):
        for reply in (
            None, 42, {},
            {"task": "other", "status": "Success", "result": "ok"},
            {"task": "demo", "status": "Unknown", "result": "ok"},
            {"task": "demo", "status": "Success", "result": 42},
        ):
            with self.subTest(reply=reply):
                with self.assertRaises(WorkerFailure):
                    normalize_worker_result(reply, "demo")
