"""Proposed boundary between the API and the team's inference coordinator.

The coordinator owns model loading, scheduling, execution and KV-cache cleanup.
An application owner can inject an implementation after the team agrees on
the interface. Nothing is connected or downloaded by default.
"""
import asyncio
from contextlib import aclosing
from dataclasses import dataclass
from typing import AsyncGenerator, Protocol
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError, field_validator


INFERENCE_TIMEOUT_SECONDS = 30.0
INITIAL_MESSAGE_TIMEOUT_SECONDS = 30.0
router = APIRouter(tags=["Coordinator integration"])


class InferenceInput(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=128, ge=1, le=512)

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt cannot be empty")
        return value


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    prompt: str
    max_tokens: int


class InferenceBackend(Protocol):
    def stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        """Yield newly generated text chunks and release request state on close.

        Honor max_tokens using the model tokenizer. Raise on backend failure.
        This method must be cooperative with asyncio cancellation.
        """
        ...


def _make_request(data: InferenceInput) -> GenerationRequest:
    return GenerationRequest(str(uuid4()), data.prompt, data.max_tokens)


def _backend(app) -> InferenceBackend | None:
    return getattr(app.state, "inference_backend", None)


async def _stream(backend: InferenceBackend, request: GenerationRequest):
    async with aclosing(backend.stream(request)) as chunks:
        async for chunk in chunks:
            if not isinstance(chunk, str):
                raise TypeError("Backend yielded a non-text chunk")
            if chunk:
                yield chunk


@router.get("/inference/status")
async def inference_status(request: Request):
    return {"backend_configured": _backend(request.app) is not None}


@router.post("/inference/generate")
async def generate(data: InferenceInput, request: Request):
    backend = _backend(request.app)
    if backend is None:
        raise HTTPException(503, "Inference coordinator is not configured")
    task = _make_request(data)
    try:
        async with asyncio.timeout(INFERENCE_TIMEOUT_SECONDS):
            async with aclosing(_stream(backend, task)) as chunks:
                text = "".join([chunk async for chunk in chunks])
    except TimeoutError as exc:
        raise HTTPException(504, "Inference timed out") from exc
    except Exception as exc:
        raise HTTPException(502, "Inference coordinator failed") from exc
    return {
        "request_id": task.request_id,
        "generated_text": text,
        "status": "completed",
    }


@router.websocket("/ws/inference/generate")
async def stream_generate(websocket: WebSocket):
    await websocket.accept()
    try:
        try:
            async with asyncio.timeout(INITIAL_MESSAGE_TIMEOUT_SECONDS):
                message = await websocket.receive_text()
            data = InferenceInput.model_validate_json(message)
        except TimeoutError:
            await websocket.send_json({"type": "error", "message": "Initial request timed out"})
            await websocket.close(code=1008)
            return
        except ValidationError:
            await websocket.send_json({"type": "error", "message": "Invalid inference request"})
            await websocket.close(code=1008)
            return
        backend = _backend(websocket.app)
        if backend is None:
            await websocket.send_json({
                "type": "error", "message": "Inference coordinator is not configured",
            })
            await websocket.close(code=1013)
            return
        task = _make_request(data)
        await websocket.send_json({"type": "start", "request_id": task.request_id})
        try:
            async with asyncio.timeout(INFERENCE_TIMEOUT_SECONDS):
                async with aclosing(_stream(backend, task)) as chunks:
                    async for chunk in chunks:
                        await websocket.send_json({
                            "type": "token", "request_id": task.request_id, "text": chunk,
                        })
        except WebSocketDisconnect:
            return
        except TimeoutError:
            await websocket.send_json({
                "type": "error", "request_id": task.request_id, "message": "Inference timed out",
            })
            await websocket.close(code=1011)
            return
        except Exception:
            await websocket.send_json({
                "type": "error", "request_id": task.request_id, "message": "Inference coordinator failed",
            })
            await websocket.close(code=1011)
            return
        await websocket.send_json({
            "type": "done", "request_id": task.request_id, "status": "completed",
        })
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        return
