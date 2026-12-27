import asyncio
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from member7_api.inference_gateway import stream_generate
from member7_api.worker_bridge import WorkerFailure, WorkerTimeout, submit_worker_task


class Socket:
    def __init__(self, backend):
        self.app = SimpleNamespace(state=SimpleNamespace(inference_backend=backend))
        self.incoming = asyncio.Queue()
        self.sent = []

    async def accept(self):
        pass

    async def receive_text(self):
        return '{"prompt":"test"}'

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, payload):
        self.sent.append(payload)

    async def close(self, code):
        self.sent.append({'close': code})


def test_disconnect_while_waiting_for_first_chunk_closes_backend():
    async def scenario():
        started = asyncio.Event()
        closed = asyncio.Event()

        class Backend:
            async def stream(self, request):
                try:
                    started.set()
                    await asyncio.Event().wait()
                    yield 'unreachable'
                finally:
                    closed.set()

        socket = Socket(Backend())
        handler = asyncio.create_task(stream_generate(socket))
        try:
            await asyncio.wait_for(started.wait(), 1)
            await socket.incoming.put({'type': 'websocket.disconnect', 'code': 1000})
            await asyncio.wait_for(asyncio.shield(handler), 1)
            assert closed.is_set()
            assert [event['type'] for event in socket.sent] == ['start']
        finally:
            if not handler.done():
                handler.cancel()
                await asyncio.gather(handler, return_exceptions=True)

    asyncio.run(scenario())


def test_disconnect_between_chunks_closes_backend():
    async def scenario():
        waiting = asyncio.Event()
        closed = asyncio.Event()

        class Backend:
            async def stream(self, request):
                try:
                    yield 'first'
                    waiting.set()
                    await asyncio.Event().wait()
                    yield 'unreachable'
                finally:
                    closed.set()

        socket = Socket(Backend())
        handler = asyncio.create_task(stream_generate(socket))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            await socket.incoming.put({'type': 'websocket.disconnect', 'code': 1000})
            await asyncio.wait_for(asyncio.shield(handler), 1)
            assert closed.is_set()
            assert [event['type'] for event in socket.sent] == ['start', 'token']
        finally:
            if not handler.done():
                handler.cancel()
                await asyncio.gather(handler, return_exceptions=True)

    asyncio.run(scenario())


def test_disconnect_stops_generation_and_releases_lock_after_worker_exit():
    pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from member7_api.local_inference import LocalInferenceBackend

    with patch('member7_api.local_inference.AutoTokenizer.from_pretrained') as tokenizer_loader, \
         patch('member7_api.local_inference.AutoModelForCausalLM.from_pretrained') as model_loader:
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = 'prompt'
        tokenizer.return_value = {}
        tokenizer_loader.return_value = tokenizer
        model = MagicMock()
        model.to.return_value = model
        model_loader.return_value = model
        backend = LocalInferenceBackend()

    started, release = threading.Event(), threading.Event()
    calls = []

    def generate(**kwargs):
        calls.append(kwargs['stopping_criteria'][0])
        if len(calls) == 1:
            started.set()
            release.wait(10)
        kwargs['streamer'].on_finalized_text('recovered', stream_end=True)

    backend.model.generate.side_effect = generate

    async def scenario():
        socket = Socket(backend)
        handler = asyncio.create_task(stream_generate(socket))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            await socket.incoming.put({'type': 'websocket.disconnect', 'code': 1000})
            await asyncio.wait_for(handler, 1)
            assert calls[0].event.is_set()
            assert backend.lock.locked()
            release.set()
            async with asyncio.timeout(3):
                while backend.lock.locked():
                    await asyncio.sleep(0.01)
            next_socket = Socket(backend)
            await asyncio.wait_for(stream_generate(next_socket), 3)
            assert [event['type'] for event in next_socket.sent if 'type' in event] == [
                'start', 'token', 'done'
            ]
        finally:
            release.set()
            if not handler.done():
                handler.cancel()
                await asyncio.gather(handler, return_exceptions=True)

    asyncio.run(scenario())


def exit_worker(tasks, results):
    os._exit(12)


def stalled_worker(tasks, results):
    time.sleep(30)


def good_worker(tasks, results):
    prompt = tasks.get()
    results.put({'task': prompt, 'status': 'Success', 'result': 'recovered'})


@pytest.mark.parametrize('target,error', [(exit_worker, WorkerFailure), (stalled_worker, WorkerTimeout)])
def test_worker_slot_recovers_after_failure(target, error):
    with patch('member7_api.worker_bridge._load_worker', return_value=target):
        with pytest.raises(error):
            submit_worker_task('first', timeout=10 if target is exit_worker else 2)
    with patch('member7_api.worker_bridge._load_worker', return_value=good_worker):
        assert submit_worker_task('second', timeout=10) == 'recovered'
