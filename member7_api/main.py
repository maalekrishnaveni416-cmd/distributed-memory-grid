
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Distributed Memory Grid API",
    description="API Gateway for Distributed LLM Inference",
    version="0.1.0"
)


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1)


@app.get("/")
async def home():
    return {
        "message": "Distributed Memory Grid API",
        "status": "running"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "api-gateway"
    }


@app.post("/generate")
async def generate(request: PromptRequest):
    # Temporary mock response.
    # Actual LLM inference will be integrated later.
    return {
        "prompt": request.prompt,
        "generated_text": "Mock response: LLM integration pending.",
        "status": "mock"
    }
