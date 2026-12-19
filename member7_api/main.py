
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, field_validator


# Initialize FastAPI application
app = FastAPI(
    title="Distributed Memory Grid API",
    description="API Gateway for Distributed LLM Inference",
    version="0.2.0"
)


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
