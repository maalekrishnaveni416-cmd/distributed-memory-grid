
# Distributed Memory Grid - Member 7 API

## Overview

This module provides the FastAPI gateway for the
Distributed Memory Grid internship project.

The project aims to support distributed Large Language
Model (LLM) inference using multiple computing nodes.

## Member 7 Responsibilities

- FastAPI development
- API request validation and testing
- WebSocket streaming
- Project documentation
- Master-Worker integration support

## Technologies

- Python
- FastAPI
- Uvicorn
- Pydantic
- Pytest
- HTTPX

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | Welcome message |
| GET | /health | API health check |
| POST | /generate | Generate mock AI response |
| WebSocket | /ws/generate | Stream mock response chunks |
| GET | /docs | Interactive HTTP API documentation |

## Installation

Use Python 3.11 or newer for the coordinator timeout support.
Run from the repository root:

    py -m venv .venv

    .\.venv\Scripts\python.exe -m pip install -r member7_api\requirements.txt

## Start API Server

    .\.venv\Scripts\python.exe -m uvicorn member7_api.main:app --reload

Open API documentation:

http://127.0.0.1:8000/docs

Note: WebSocket endpoints do not appear in the
standard FastAPI Swagger documentation.

## Automated API Testing

Run:

    .\.venv\Scripts\python.exe -m pytest member7_api/tests -v

## Test coverage

The eight API tests cover the home and health endpoints, mock HTTP generation,
empty, missing and whitespace-only HTTP prompts, mock WebSocket streaming,
and the WebSocket error and close code for blank prompts.

## Optional worker and cache checks

Run these checks separately from the API tests. The worker check sends one
task to a local process, reads its acknowledgement and checks that the worker
stops. The cache check starts two requests with different synthetic values
and verifies that deleting one leaves the other intact. Neither check runs
model inference or connects FastAPI to the worker.

The communication module is now in `main`. If the KV cache is present in the
same checkout, run both checks directly:

    python -B -m member7_api.team_checks

If the KV-cache PR is still open, use a separate worktree of the reviewed
cache commit. Run the following from the repository root with the project
virtual environment activated and NumPy installed:

```powershell
git fetch origin
$cacheDir = Join-Path $env:TEMP ("grid-cache-" + [guid]::NewGuid())
$previousPath = $env:PYTHONPATH
try {
    git worktree add --detach $cacheDir 6db1e3447b5c46ced1b2de19655e356ecb1e1620
    if ($LASTEXITCODE -ne 0) { throw "Cache checkout failed" }
    $env:PYTHONPATH = $cacheDir
    python -B -m member7_api.team_checks
    if ($LASTEXITCODE -ne 0) { throw "Team checks failed" }
} finally {
    $env:PYTHONPATH = $previousPath
    if (Test-Path "$cacheDir\.git") { git worktree remove $cacheDir }
}
```

## HTTP Generate API

Endpoint:

POST /generate

Empty or whitespace-only prompts return HTTP 422. Valid prompts keep their original spacing.

Example request:

    {
      "prompt": "Explain machine learning"
    }

Example response:

    {
      "prompt": "Explain machine learning",
      "generated_text": "Mock response: LLM integration pending.",
      "status": "mock"
    }

## WebSocket Streaming

Endpoint:

ws://127.0.0.1:8000/ws/generate

The client connects and sends a prompt
as a plain-text WebSocket message.

The server returns JSON events.

Example token event:

    {
      "type": "token",
      "text": "Mock "
    }

Completion event:

    {
      "type": "done",
      "status": "mock"
    }

If the prompt is empty or contains only whitespace, the API sends an
error event and closes the connection with code 1008.

Currently, the streaming implementation
splits a mock response into words.

Actual model-generated tokens will be
integrated when the inference engine is ready.

## Integration Status

### Completed

- Initial FastAPI application
- HTTP API endpoints
- Pydantic input validation
- Mock response generation
- Mock WebSocket streaming
- Eight automated API tests
- Two separate checks for worker and cache behavior
- Initial API documentation

### Pending

- Shared inference coordinator integration
- Actual LLM inference integration
- Streaming real model-generated tokens
- End-to-end inference integration and concurrency testing with real model execution
- Load and performance testing
- Final documentation

## Development Status

Member 7 initial API implementation
and mock streaming tests are complete.

Integration with the distributed inference
backend is pending.

## Local worker communication prototype

The optional `POST /worker/submit` endpoint sends a task through
multiprocessing queues to Member 2's existing `communication.worker.worker_process`.
It returns the worker's acknowledgement with `status: "worker_demo"`.
The original HTTP generation and WebSocket routes retain their mock behaviour.

For local development only. A fresh spawned worker handles each accepted task,
with one active task per API server process. Each task uses separate queues.
A worker that does not respond within 10 seconds triggers HTTP 504.
Missing communication code or a busy server returns HTTP 503.
A process failure or invalid result returns HTTP 502.
Blank or over-4000-character tasks return HTTP 422.
The merged worker prints the task and returns a fixed acknowledgement.
The adapter also accepts the structured `task/status/result` reply proposed
in PR #5, checking task correlation and explicit success before returning text.
A reported failure becomes HTTP 502 without exposing the worker error text.
Use synthetic prompts. There is no networked master, authentication, model
generation, KV-cache integration or real token streaming in this prototype.

Run the actual worker probe directly from the repository root, now that
the communication module is merged into main:

    python -B -m unittest member7_api.worker_probe -v

Use the project's activated virtual environment. No separate worker worktree
or PYTHONPATH override is needed.

The probe checks API-to-worker round trips, shutdown, timeout cleanup,
structured failure reporting and recovery. The adapter uses the worker function directly because the current
master script runs a fixed demo under its script entry point and does not
expose an importable request-submission function.

The shared master interface still needs request IDs, a result/error contract,
and a generation/streaming interface agreed with Members 1 and 2.

## Proposed coordinator contract (for team review)

The existing demo endpoints remain unchanged. New inference endpoints are
disabled until a coordinator implementation is configured. They do not use the
local worker acknowledgment as generated text.

| Method | Path | Behaviour |
|---|---|---|
| GET | /inference/status | Reports whether a backend is configured (not model readiness) |
| POST | /inference/generate | Collects new text chunks from the configured backend |
| WebSocket | /ws/inference/generate | Streams new text chunks with a request ID |

Both generation routes accept a JSON object, for example
`{"prompt":"Explain AI","max_tokens":128}`. The WebSocket receives one JSON
text message. The API validates length (1-4000 characters, nonblank) and the
generation budget (1-512 tokens). HTTP responses include a UUID request ID.
WebSocket events are ordered as `start`, zero or more `token` events, and
`done`. An `error` event replaces `done` on failure. Token events represent
new text chunks and need not correspond to exactly one model token.

HTTP errors: 422 invalid request, 503 backend missing, 504 cooperative
timeout (30 seconds), 502 backend failure. WebSocket close codes: 1008 invalid
request, 1013 backend missing, 1011 failure/timeout, 1000 completion.
The connection also closes with code 1008 when the first request does not
arrive within 30 seconds.
No automatic fallback emits demo text on these routes.

### Coordinator adapter

This is a proposed boundary, subject to agreement with Members 1 and 2.
The coordinator supplies an implementation of the `InferenceBackend`
protocol in `member7_api/inference_gateway.py`. Its `stream(request)` method
returns an async generator of strings and receives a `GenerationRequest`
with request_id, prompt and max_tokens. It should release request-specific
resources in a finally block.

At application startup, after a real adapter is available, the application
owner sets `app.state.inference_backend = adapter`. The model lifecycle, tokenization, scheduling,
batching, actual token limit, cache ownership and cancellation propagation
remain the coordinator's responsibility. The async generator must support
cooperative cancellation and close promptly. The API monitors ASGI disconnect
events while streaming and closes the generator on disconnect, completion,
timeout or failure. Detection depends on the server reporting the disconnect.
The local model runs in a thread: if it ignores its stopping signal, the model
lock remains held until the thread exits, and process restart may be required.
This local prototype does not establish production readiness, authentication
or distributed execution. The tests use controlled backends; no LLM inference
is performed.

Run the API tests from the repository root:

    python -m pytest member7_api/tests -v

Discuss the request ID, token budget, streaming event and error mapping with
the architecture and communication owners before adopting this contract.

## Local LLM Inference

A functional CPU-based inference backend is available using
Qwen2.5-0.5B-Instruct and Hugging Face Transformers.

### Available capabilities

- Real pretrained language model inference
- HTTP text generation
- Incremental WebSocket streaming
- Background inference execution
- Automated backend testing
- Performance benchmarking

### Recorded performance

| Metric | Result |
|---|---:|
| Estimated throughput | 13.30 tokens/sec |
| Average HTTP latency | 4.828 seconds |
| Average first visible chunk | 111 ms |
| Concurrent requests completed | 3/3 |
| Regression tests passed | 78 |

See [Local Inference Documentation](LOCAL_INFERENCE.md)
for installation, architecture, testing instructions,
benchmark methodology and current limitations.

The distributed inference coordinator remains a future
integration milestone.
