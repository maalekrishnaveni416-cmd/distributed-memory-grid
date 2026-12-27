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