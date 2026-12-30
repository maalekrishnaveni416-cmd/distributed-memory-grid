"""A small, backend-agnostic continuous-batching scheduler.

The scheduler advances every active request by one generation step per round.
When a request finishes, the next queued request is admitted immediately; the
remaining requests do not have to finish first. A real LLM backend can replace
``SimulatedTokenBackend`` by implementing ``next_token``.

This is a scheduling reference implementation, not a GPU tensor-batching
kernel. The backend interface is the integration boundary for a real model.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol
from uuid import uuid4


class QueueFullError(RuntimeError):
    """Raised when the waiting request queue has reached its configured limit."""


class TokenBackend(Protocol):
    async def next_token(self, prompt: str, generated_tokens: int) -> str | None:
        """Return one output token, or None when this request is complete."""


class SimulatedTokenBackend:
    """Deterministic backend used for demos/tests; it does not run an LLM."""

    def __init__(self, step_delay: float = 0.01):
        if step_delay < 0:
            raise ValueError("step_delay cannot be negative")
        self.step_delay = step_delay

    async def next_token(self, prompt: str, generated_tokens: int) -> str | None:
        if self.step_delay:
            await asyncio.sleep(self.step_delay)
        # Produce a repeatable response whose length varies with the prompt.
        words = (f"Response to: {prompt.strip()} .".replace("  ", " ")).split()
        if generated_tokens >= len(words):
            return None
        return words[generated_tokens]


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    prompt: str
    generated_text: str
    generated_tokens: int
    queue_wait_seconds: float
    generation_seconds: float
    status: str = "completed"


@dataclass
class _Request:
    request_id: str
    prompt: str
    max_tokens: int
    future: asyncio.Future[GenerationResult]
    enqueued_at: float = field(default_factory=time.monotonic)
    admitted_at: float | None = None
    tokens: list[str] = field(default_factory=list)


class ContinuousBatchScheduler:
    """Bounded async queue with dynamic admission into active batch slots.

    ``max_batch_size`` is the maximum number of requests advanced in one
    scheduling round. ``max_queue_size`` limits requests waiting for a slot.
    Each call to :meth:`generate` waits for that request's own completion.
    """

    def __init__(
        self,
        backend: TokenBackend,
        *,
        max_batch_size: int = 4,
        max_queue_size: int = 100,
    ):
        if max_batch_size < 1 or max_queue_size < 1:
            raise ValueError("batch and queue sizes must be positive")
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.max_queue_size = max_queue_size
        self._waiting: asyncio.Queue[_Request] = asyncio.Queue(maxsize=max_queue_size)
        self._active: list[_Request] = []
        self._runner: asyncio.Task | None = None
        self._closed = False
        self._accepted = 0
        self._completed = 0
        self._failed = 0
        self._lock = asyncio.Lock()

    async def generate(self, prompt: str, max_tokens: int = 128) -> GenerationResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must contain non-whitespace text")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")

        loop = asyncio.get_running_loop()
        request = _Request(str(uuid4()), prompt, max_tokens, loop.create_future())
        async with self._lock:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            try:
                self._waiting.put_nowait(request)
            except asyncio.QueueFull as exc:
                raise QueueFullError("request queue is full; retry later") from exc
            self._accepted += 1
            if self._runner is None or self._runner.done():
                self._runner = asyncio.create_task(self._run(), name="continuous-batch-scheduler")

        try:
            return await request.future
        except asyncio.CancelledError:
            # The scheduler skips cancelled queued/active requests on its next round.
            request.future.cancel()
            raise

    async def _run(self) -> None:
        while not self._closed or self._active or not self._waiting.empty():
            # Fill free slots without waiting for the current active requests.
            while len(self._active) < self.max_batch_size and not self._waiting.empty():
                request = self._waiting.get_nowait()
                if request.future.cancelled():
                    self._waiting.task_done()
                    continue
                request.admitted_at = time.monotonic()
                self._active.append(request)

            if not self._active:
                if self._waiting.empty():
                    break
                await asyncio.sleep(0)
                continue

            current = list(self._active)
            outcomes = await asyncio.gather(
                *(self._advance(request) for request in current),
                return_exceptions=True,
            )
            for request, outcome in zip(current, outcomes):
                if request not in self._active:
                    continue
                if isinstance(outcome, BaseException):
                    self._active.remove(request)
                    if not request.future.done():
                        request.future.set_exception(outcome)
                    self._failed += 1
                elif outcome is None:
                    self._active.remove(request)
                    if not request.future.done():
                        now = time.monotonic()
                        request.future.set_result(GenerationResult(
                            request_id=request.request_id,
                            prompt=request.prompt,
                            generated_text=" ".join(request.tokens),
                            generated_tokens=len(request.tokens),
                            queue_wait_seconds=max(0.0, request.admitted_at - request.enqueued_at),
                            generation_seconds=max(0.0, now - request.admitted_at),
                        ))
                    self._completed += 1
                else:
                    request.tokens.append(outcome)
                    if len(request.tokens) >= request.max_tokens:
                        self._active.remove(request)
                        if not request.future.done():
                            now = time.monotonic()
                            request.future.set_result(GenerationResult(
                                request_id=request.request_id,
                                prompt=request.prompt,
                                generated_text=" ".join(request.tokens),
                                generated_tokens=len(request.tokens),
                                queue_wait_seconds=max(0.0, request.admitted_at - request.enqueued_at),
                                generation_seconds=max(0.0, now - request.admitted_at),
                            ))
                        self._completed += 1
            # Yield so new callers can enqueue before the next admission round.
            await asyncio.sleep(0)

    async def _advance(self, request: _Request) -> str | None:
        if request.future.cancelled():
            return None
        return await self.backend.next_token(request.prompt, len(request.tokens))

    def stats(self) -> dict:
        return {
            "active_requests": len(self._active),
            "queued_requests": self._waiting.qsize(),
            "max_batch_size": self.max_batch_size,
            "max_queue_size": self.max_queue_size,
            "accepted_requests": self._accepted,
            "completed_requests": self._completed,
            "failed_requests": self._failed,
            "closed": self._closed,
        }

    async def close(self) -> None:
        """Stop accepting requests and let already accepted requests finish."""
        self._closed = True
        runner = self._runner
        if runner is not None:
            await runner
