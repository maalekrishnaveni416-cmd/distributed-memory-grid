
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

When the repository contains both `communication/worker.py` and
`kv_cache/kv_cache.py`, run this from the repository root in PowerShell.

    .\.venv\Scripts\python.exe -m member7_api.team_checks

If those files are still on separate branches, the following optional commands
use temporary Git worktrees for the two reviewed commits. The feature branch
stays checked out. Run this from the repository root after fetching the two
branches. If a checkout fails, check the commit with the teammate.

```powershell
git fetch origin
$workerDir = Join-Path $env:TEMP ("grid-worker-" + [guid]::NewGuid())
$cacheDir = Join-Path $env:TEMP ("grid-cache-" + [guid]::NewGuid())
$previousPath = $env:PYTHONPATH
try {
    git worktree add --detach $workerDir 08f3aeb760a11290092b029ea36948d17a9cf36f
    if ($LASTEXITCODE -ne 0) { throw "Worker checkout failed" }
    git worktree add --detach $cacheDir 5ee68befc54e760a0fd9f5aae644ac923ffc38d7
    if ($LASTEXITCODE -ne 0) { throw "Cache checkout failed" }
    $env:PYTHONPATH = "$workerDir;$cacheDir"
    .\.venv\Scripts\python.exe -B -m member7_api.team_checks
    if ($LASTEXITCODE -ne 0) { throw "Team checks failed" }
} finally {
    $env:PYTHONPATH = $previousPath
    if (Test-Path "$cacheDir\.git") { git worktree remove $cacheDir }
    if (Test-Path "$workerDir\.git") { git worktree remove $workerDir }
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

- Master-Worker communication integration
- Actual LLM inference integration
- Streaming real model-generated tokens
- Integration testing
- Concurrent request testing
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
The current worker prints the task and returns a fixed acknowledgement.
Use synthetic prompts. There is no networked master, authentication, model
generation, KV-cache integration or real token streaming in this prototype.

Unit tests for the API contract do not need the communication branch.
To test the actual worker, use a separate Git worktree for the reviewed
communication commit `08f3aeb760a11290092b029ea36948d17a9cf36f` and set
`PYTHONPATH` to its absolute path. Then run from the API repository root:

    .\.venv\Scripts\python.exe -B -m unittest member7_api.worker_probe -v

The probe checks API-to-worker round trips, shutdown, timeout cleanup and
recovery. The adapter uses the worker function directly because the current
master script runs a fixed demo under its script entry point and does not
expose an importable request-submission function.

The shared master interface still needs request IDs, a result/error contract,
and a generation/streaming interface agreed with Members 1 and 2.
