"""Local CPU inference backend for Distributed Memory Grid."""

import asyncio
import threading
from queue import Empty

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from member7_api.inference_gateway import GenerationRequest


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


class StopGeneration(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class LocalInferenceBackend:
    """Generate and stream text using a local pretrained model."""

    def __init__(self):
        print("Loading local inference backend...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            local_files_only=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
            use_safetensors=True,
            local_files_only=True,
        ).to("cpu")

        self.model.eval()
        self.lock = asyncio.Lock()
        self._cleanup_tasks = set()

        print("Local inference backend ready.")

    async def _release_after_generation(self, worker):
        while worker.is_alive():
            await asyncio.sleep(0.01)
        self.lock.release()

    async def stream(self, request: GenerationRequest):
        await self.lock.acquire()
        worker = None
        stop_event = None
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant.",
                },
                {
                    "role": "user",
                    "content": request.prompt,
                },
            ]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
            )

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )

            stop_event = threading.Event()
            errors = []

            def generate():
                try:
                    with torch.inference_mode():
                        self.model.generate(
                            **inputs,
                            max_new_tokens=request.max_tokens,
                            do_sample=False,
                            streamer=streamer,
                            pad_token_id=self.tokenizer.eos_token_id,
                            stopping_criteria=StoppingCriteriaList(
                                [StopGeneration(stop_event)]
                            ),
                        )
                except Exception as exc:
                    errors.append(exc)
                    streamer.end()

            worker = threading.Thread(
                target=generate,
                daemon=True,
            )

            worker.start()

            try:
                while True:
                    try:
                        chunk = streamer.text_queue.get_nowait()
                    except Empty:
                        if not worker.is_alive():
                            try:
                                chunk = streamer.text_queue.get_nowait()
                            except Empty:
                                if errors:
                                    raise RuntimeError("Local inference failed") from errors[0]
                                raise RuntimeError("Generation stopped without completing the stream")
                        else:
                            await asyncio.sleep(0.01)
                            continue

                    if chunk == streamer.stop_signal:
                        break

                    if chunk:
                        yield chunk

                if errors:
                    raise RuntimeError(
                        "Local inference failed"
                    ) from errors[0]

            finally:
                stop_event.set()
        finally:
            if stop_event is not None:
                stop_event.set()
            if worker is not None and worker.is_alive():
                cleanup = asyncio.create_task(self._release_after_generation(worker))
                self._cleanup_tasks.add(cleanup)
                cleanup.add_done_callback(self._cleanup_tasks.discard)
            else:
                self.lock.release()
