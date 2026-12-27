"""Contract tests use test doubles, never real generated content."""
import asyncio
import unittest
from unittest.mock import patch
from uuid import UUID

from fastapi.testclient import TestClient
import httpx

from member7_api.main import app


class StubBackend:
    def __init__(self, delay=0, fail=False, invalid_chunk=False):
        self.requests = []
        self.closed = []
        self.delay = delay
        self.fail = fail
        self.invalid_chunk = invalid_chunk

    async def stream(self, request):
        self.requests.append(request)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("private backend detail")
            if self.invalid_chunk:
                yield 123
                return
            yield "Test "
            yield "response"
        finally:
            self.closed.append(request.request_id)


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.previous = app.state.inference_backend
        app.state.inference_backend = None
        self.addCleanup(setattr, app.state, "inference_backend", self.previous)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_unconfigured_status_and_http(self):
        self.assertEqual(self.client.get("/inference/status").json(), {"backend_configured": False})
        response = self.client.post("/inference/generate", json={"prompt": "demo"})
        self.assertEqual(response.status_code, 503)

    def test_invalid_http_input(self):
        for payload in ({}, {"prompt": "   "}, {"prompt": "x" * 4001},
                        {"prompt": "demo", "max_tokens": 0}, {"prompt": "demo", "max_tokens": 513}):
            with self.subTest(payload_length=len(str(payload))):
                self.assertEqual(self.client.post("/inference/generate", json=payload).status_code, 422)

    def test_http_collects_chunks_and_unique_request_ids(self):
        backend = StubBackend()
        app.state.inference_backend = backend
        self.assertEqual(self.client.get("/inference/status").json(), {"backend_configured": True})
        a = self.client.post("/inference/generate", json={"prompt": "a", "max_tokens": 16})
        b = self.client.post("/inference/generate", json={"prompt": "b"})
        self.assertEqual(a.status_code, 200)
        self.assertEqual(b.status_code, 200)
        self.assertEqual(a.json()["generated_text"], "Test response")
        aid = a.json()["request_id"]
        bid = b.json()["request_id"]
        UUID(aid)
        UUID(bid)
        self.assertNotEqual(aid, bid)
        self.assertEqual([(r.request_id, r.prompt, r.max_tokens) for r in backend.requests],
                         [(aid, "a", 16), (bid, "b", 128)])
        self.assertEqual(backend.closed, [aid, bid])

    def test_concurrent_http_requests_stay_separate(self):
        async def scenario():
            barrier = asyncio.Barrier(2)

            class OverlappingBackend:
                async def stream(self, request):
                    await barrier.wait()
                    yield request.prompt

            app.state.inference_backend = OverlappingBackend()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                async with asyncio.timeout(3):
                    responses = await asyncio.gather(
                        client.post("/inference/generate", json={"prompt": "request A"}),
                        client.post("/inference/generate", json={"prompt": "request B"}),
                    )
            self.assertEqual([r.status_code for r in responses], [200, 200])
            bodies = [r.json() for r in responses]
            self.assertEqual([b["generated_text"] for b in bodies], ["request A", "request B"])
            self.assertNotEqual(bodies[0]["request_id"], bodies[1]["request_id"])

        asyncio.run(scenario())

    def test_http_failure_and_invalid_chunk(self):
        for backend in (StubBackend(fail=True), StubBackend(invalid_chunk=True)):
            app.state.inference_backend = backend
            r = self.client.post("/inference/generate", json={"prompt": "demo"})
            self.assertEqual(r.status_code, 502)
            self.assertEqual(r.json()["detail"], "Inference coordinator failed")
            self.assertEqual(len(backend.closed), 1)

    def test_http_timeout_releases_request(self):
        backend = StubBackend(delay=2)
        app.state.inference_backend = backend
        with patch("member7_api.inference_gateway.INFERENCE_TIMEOUT_SECONDS", 0.05):
            r = self.client.post("/inference/generate", json={"prompt": "demo"})
        self.assertEqual(r.status_code, 504)
        self.assertEqual(len(backend.closed), 1)

    def test_websocket_unconfigured(self):
        with self.client.websocket_connect("/ws/inference/generate") as ws:
            ws.send_json({"prompt": "demo"})
            self.assertEqual(ws.receive_json()["type"], "error")
            self.assertEqual(ws.receive()["code"], 1013)

    def test_websocket_invalid(self):
        with self.client.websocket_connect("/ws/inference/generate") as ws:
            ws.send_text("not JSON")
            self.assertEqual(ws.receive_json()["type"], "error")
            self.assertEqual(ws.receive()["code"], 1008)

    def test_websocket_order_and_request_id(self):
        backend = StubBackend()
        app.state.inference_backend = backend
        with self.client.websocket_connect("/ws/inference/generate") as ws:
            ws.send_json({"prompt": "demo", "max_tokens": 20})
            start = ws.receive_json()
            request_id = start["request_id"]
            self.assertEqual(start["type"], "start")
            UUID(request_id)
            for chunk in ("Test ", "response"):
                self.assertEqual(ws.receive_json(), {
                    "type": "token", "request_id": request_id, "text": chunk,
                })
            self.assertEqual(ws.receive_json(), {
                "type": "done", "request_id": request_id, "status": "completed",
            })
            self.assertEqual(ws.receive()["code"], 1000)
        self.assertEqual(backend.closed, [request_id])
        self.assertEqual(backend.requests[0].max_tokens, 20)

    def test_websocket_backend_error(self):
        backend = StubBackend(fail=True)
        app.state.inference_backend = backend
        with self.client.websocket_connect("/ws/inference/generate") as ws:
            ws.send_json({"prompt": "demo"})
            start = ws.receive_json()
            error = ws.receive_json()
            self.assertEqual(error, {
                "type": "error", "request_id": start["request_id"],
                "message": "Inference coordinator failed",
            })
            self.assertEqual(ws.receive()["code"], 1011)
        self.assertEqual(backend.closed, [start["request_id"]])

    def test_websocket_timeout_releases_request(self):
        backend = StubBackend(delay=2)
        app.state.inference_backend = backend
        with patch("member7_api.inference_gateway.INFERENCE_TIMEOUT_SECONDS", 0.05):
            with self.client.websocket_connect("/ws/inference/generate") as ws:
                ws.send_json({"prompt": "demo"})
                start = ws.receive_json()
                self.assertEqual(ws.receive_json(), {
                    "type": "error", "request_id": start["request_id"], "message": "Inference timed out",
                })
                self.assertEqual(ws.receive()["code"], 1011)
        self.assertEqual(backend.closed, [start["request_id"]])
