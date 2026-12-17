
# Distributed Memory Grid - Member 7 API

## Overview
This module provides the FastAPI interface for the
Distributed Memory Grid internship project.

## Responsibilities
- FastAPI development
- API request testing
- Project documentation
- Integration support

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | Welcome message |
| GET | /health | API health check |
| POST | /generate | Prompt submission (mock response) |
| GET | /docs | Interactive API documentation |

## Technologies
- Python
- FastAPI
- Uvicorn
- Pytest
- HTTPX

## Installation

Run these commands from the repository root:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r member7_api\requirements.txt

## Start API Server

    .\.venv\Scripts\python.exe -m uvicorn member7_api.main:app --reload

Open:

http://127.0.0.1:8000/docs

## Run Automated Tests

    .\.venv\Scripts\python.exe -m pytest member7_api/tests -v

## Current Testing Results

5 tests passed:
- Home endpoint
- Health endpoint
- Generate endpoint
- Empty prompt validation
- Missing prompt validation

## Integration Status

The API currently uses a mock response.

Future work:
- Connect API with master-worker communication.
- Integrate actual LLM inference.
- Add real-time streaming.
- Perform integration and load testing.
