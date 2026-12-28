import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from member7_api.inference_gateway import stream_generate


class WebSocketStub:
    def __init__(self, message=None, backend=None):
        self.message = message
        self.app = SimpleNamespace(state=SimpleNamespace(inference_backend=backend))
        self.events = []

    async def accept(self):
        self.events.append(("accept",))

    async def receive_text(self):
        if self.message is None:
            await asyncio.Event().wait()
        return self.message

    async def receive(self):
        await asyncio.Event().wait()

    async def send_json(self, data):
        self.events.append(("json", data))

    async def close(self, code):
        self.events.append(("close", code))


def test_initial_message_timeout_closes_idle_connection():
    socket = WebSocketStub()
    with patch("member7_api.inference_gateway.INITIAL_MESSAGE_TIMEOUT_SECONDS", 0.01):
        asyncio.run(stream_generate(socket))
    assert socket.events == [
        ("accept",),
        ("json", {"type": "error", "message": "Initial request timed out"}),
        ("close", 1008),
    ]


def test_prompt_received_before_timeout_streams_normally():
    class Backend:
        async def stream(self, request):
            yield "hello"

    socket = WebSocketStub('{"prompt":"test"}', Backend())
    asyncio.run(stream_generate(socket))
    assert [event[1]["type"] for event in socket.events if event[0] == "json"] == [
        "start", "token", "done"
    ]
    assert socket.events[-1] == ("close", 1000)


def test_invalid_prompt_still_closes_as_invalid():
    socket = WebSocketStub("not JSON")
    asyncio.run(stream_generate(socket))
    assert socket.events[-2:] == [
        ("json", {"type": "error", "message": "Invalid inference request"}),
        ("close", 1008),
    ]
