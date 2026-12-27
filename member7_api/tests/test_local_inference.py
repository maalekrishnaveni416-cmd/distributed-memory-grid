"""Automated tests for the local inference backend."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from member7_api.local_inference import (
    LocalInferenceBackend,
    StopGeneration,
)
from member7_api.inference_gateway import GenerationRequest


@pytest.fixture
def backend():
    with (
        patch(
            "member7_api.local_inference.AutoTokenizer"
            ".from_pretrained"
        ) as tokenizer_loader,
        patch(
            "member7_api.local_inference.AutoModelForCausalLM"
            ".from_pretrained"
        ) as model_loader,
    ):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "Test prompt"
        tokenizer.return_value = {}

        model = MagicMock()
        model.to.return_value = model

        tokenizer_loader.return_value = tokenizer
        model_loader.return_value = model

        instance = LocalInferenceBackend()

        yield instance


def make_request(prompt="Hello", max_tokens=32):
    return GenerationRequest(
        request_id="test-request",
        prompt=prompt,
        max_tokens=max_tokens,
    )


async def collect(backend, request):
    return [
        chunk
        async for chunk in backend.stream(request)
    ]


def test_backend_initialization(backend):
    assert backend.model is not None
    assert backend.tokenizer is not None
    backend.model.eval.assert_called_once()


def test_streaming_response(backend):
    def generate(**kwargs):
        streamer = kwargs["streamer"]
        streamer.on_finalized_text("Hello ")
        streamer.on_finalized_text("World", stream_end=True)

    backend.model.generate.side_effect = generate

    result = asyncio.run(
        collect(backend, make_request())
    )

    assert "".join(result) == "Hello World"


def test_max_token_limit(backend):
    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text(
            "Done", stream_end=True
        )

    backend.model.generate.side_effect = generate

    asyncio.run(
        collect(backend, make_request(max_tokens=50))
    )

    arguments = backend.model.generate.call_args.kwargs

    assert arguments["max_new_tokens"] == 50


def test_deterministic_generation(backend):
    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text(
            "Done", stream_end=True
        )

    backend.model.generate.side_effect = generate

    asyncio.run(
        collect(backend, make_request())
    )

    arguments = backend.model.generate.call_args.kwargs

    assert arguments["do_sample"] is False


def test_generation_failure(backend):
    backend.model.generate.side_effect = ValueError(
        "Simulated model failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Local inference failed"
    ):
        asyncio.run(
            collect(backend, make_request())
        )


def test_multiple_requests(backend):
    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text(
            "Success", stream_end=True
        )

    backend.model.generate.side_effect = generate

    async def scenario():
        return await asyncio.gather(
            collect(backend, make_request("First")),
            collect(backend, make_request("Second")),
        )

    results = asyncio.run(scenario())

    assert results == [["Success"], ["Success"]]
    assert backend.model.generate.call_count == 2


def test_stop_generation():
    import threading

    event = threading.Event()
    stopping = StopGeneration(event)

    assert stopping(None, None) is False

    event.set()

    assert stopping(None, None) is True


def test_lock_released_after_failure(backend):
    backend.model.generate.side_effect = RuntimeError(
        "Generation error"
    )

    with pytest.raises(RuntimeError):
        asyncio.run(
            collect(backend, make_request())
        )

    assert not backend.lock.locked()


def test_timeout_returns_promptly_and_keeps_model_reserved(backend):
    import threading

    started = threading.Event()
    release = threading.Event()
    calls = []

    def generate(**kwargs):
        calls.append(True)
        started.set()
        release.wait(3)
        kwargs["streamer"].on_finalized_text("done", stream_end=True)

    backend.model.generate.side_effect = generate

    async def scenario():
        try:
            request = asyncio.create_task(collect(backend, make_request()))
            assert await asyncio.to_thread(started.wait, 1)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(request, timeout=0.05)
            assert backend.lock.locked()

            with pytest.raises(TimeoutError):
                await asyncio.wait_for(collect(backend, make_request("second")), 0.05)
            assert len(calls) == 1
            release.set()
            async with asyncio.timeout(1):
                while backend.lock.locked():
                    await asyncio.sleep(0.01)
            assert await collect(backend, make_request("third")) == ["done"]
        finally:
            release.set()

    asyncio.run(scenario())


def test_worker_exit_without_stream_end_fails(backend):
    backend.model.generate.return_value = None

    with pytest.raises(RuntimeError, match="without completing"):
        asyncio.run(asyncio.wait_for(collect(backend, make_request()), 1))


def test_stream_drains_output_when_worker_finishes_during_empty_check(backend):
    import queue

    class RaceQueue(queue.Queue):
        def __init__(self):
            super().__init__()
            self.first_check = True

        def get_nowait(self):
            if self.first_check:
                self.first_check = False
                raise queue.Empty
            return super().get_nowait()

    class FakeStreamer:
        def __init__(self, *args, **kwargs):
            self.text_queue = RaceQueue()
            self.stop_signal = None

        def on_finalized_text(self, text, stream_end=False):
            self.text_queue.put(text)
            if stream_end:
                self.text_queue.put(self.stop_signal)

    class FinishedThread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

        def is_alive(self):
            return False

    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text("done", stream_end=True)

    backend.model.generate.side_effect = generate
    with patch("member7_api.local_inference.TextIteratorStreamer", FakeStreamer), \
         patch("member7_api.local_inference.threading.Thread", FinishedThread):
        assert asyncio.run(collect(backend, make_request())) == ["done"]
