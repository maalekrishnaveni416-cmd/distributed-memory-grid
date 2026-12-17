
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

## Current Test Results

Total: 6 tests passed, 0 failed.

- Home endpoint: PASSED
- Health endpoint: PASSED
- Generate endpoint: PASSED
- Empty prompt validation: PASSED
- Missing prompt validation: PASSED
- WebSocket streaming: PASSED

## HTTP Generate API

Endpoint:

POST /generate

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

If the prompt is empty, the API sends an
error event and closes the connection.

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
- Six automated API tests
- Initial API documentation
- GitHub branch and Pull Request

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
