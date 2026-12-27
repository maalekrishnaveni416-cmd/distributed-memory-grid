"""Local CPU inference backend for Distributed Memory Grid."""

import asyncio
import threading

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

        print("Local inference backend ready.")

    async def stream(self, request: GenerationRequest):
        async with self.lock:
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
                    chunk = await asyncio.to_thread(
                        next, streamer, None
                    )

                    if chunk is None:
                        break

                    if chunk:
                        yield chunk

                if errors:
                    raise RuntimeError(
                        "Local inference failed"
                    ) from errors[0]

            finally:
                stop_event.set()
                await asyncio.to_thread(worker.join)