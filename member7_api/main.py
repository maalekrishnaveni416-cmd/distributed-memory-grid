
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, field_validator

from member7_api.inference_gateway import router as inference_router
from member7_api.worker_bridge import (
    WorkerBusy,
    WorkerFailure,
    WorkerTimeout,
    WorkerUnavailable,
    submit_worker_task,
)


# Initialize FastAPI application
app = FastAPI(
    title="Distributed Memory Grid API",
    description="API Gateway for Distributed LLM Inference",
    version="0.2.0"
)


# Optional coordinator interface. Disabled until a backend is supplied.
app.state.inference_backend = None
app.include_router(inference_router)


# Request model
class PromptRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        description="User input prompt for LLM inference"
    )

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt cannot be empty")
        return value


# Home endpoint
@app.get("/")
async def home():
    return {
        "message": "Distributed Memory Grid API",
        "status": "running"
    }


# Health check endpoint
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "api-gateway"
    }


# Generate endpoint
@app.post("/generate")
async def generate(request: PromptRequest):
    """
    Accepts a prompt and returns a mock response.

    Actual distributed LLM inference will be
    integrated after the Master-Worker module is ready.
    """
    return {
        "prompt": request.prompt,
        "generated_text": "Mock response: LLM integration pending.",
        "status": "mock"
    }


class WorkerTaskRequest(PromptRequest):
    @field_validator("prompt")
    @classmethod
    def limit_task_length(cls, value: str) -> str:
        if len(value) > 4000:
            raise ValueError("Prompt must be at most 4000 characters")
        return value


@app.post("/worker/submit", tags=["Local communication prototype"])
def submit_task(request: WorkerTaskRequest):
    """Send a task to the current local worker and return its acknowledgement."""
    try:
        result = submit_worker_task(request.prompt)
    except (WorkerBusy, WorkerUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WorkerTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except WorkerFailure as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "prompt": request.prompt,
        "worker_result": result,
        "status": "worker_demo",
    }


# WebSocket endpoint for real-time token streaming
@app.websocket("/ws/generate")
async def websocket_generate(websocket: WebSocket):
    """
    Streams a mock response in small text chunks.

    This is a prototype for real-time token streaming.
    Actual LLM tokens will be integrated later.
    """
    await websocket.accept()

    try:
        # Receive prompt from the client
        prompt = await websocket.receive_text()

        # Validate prompt
        if not prompt.strip():
            await websocket.send_json({
                "type": "error",
                "message": "Prompt cannot be empty"
            })
            await websocket.close(code=1008)
            return

        # Temporary mock output
        response = "Mock response: LLM integration pending."

        # Send response word by word
        for word in response.split():
            await websocket.send_json({
                "type": "token",
                "text": word + " "
            })

        # Notify the client that generation is complete
        await websocket.send_json({
            "type": "done",
            "status": "mock"
        })

        # Close the connection
        await websocket.close()

    except WebSocketDisconnect:
        # Handle clients disconnecting early
        pass
