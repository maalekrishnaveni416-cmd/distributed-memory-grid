# Local LLM Inference and Real-Time Streaming

## 1. Overview

This module extends the Distributed Memory Grid project with
a functional local Large Language Model inference backend.

It provides real text generation through the existing FastAPI
gateway and supports incremental WebSocket streaming.

The implementation establishes a single-machine performance
baseline for future distributed inference integration.

## 2. Objectives

- Integrate a pretrained language model.
- Support CPU-based inference.
- Provide HTTP text generation.
- Enable real-time WebSocket streaming.
- Support request cancellation and resource cleanup.
- Measure inference latency and throughput.
- Preserve compatibility with the distributed coordinator interface.

## 3. System Architecture

```mermaid
flowchart TD
    A[Client] --> B[FastAPI Gateway]
    B --> C[Inference Gateway]
    C --> D[Local Inference Backend]
    D --> E[Qwen 0.5B Model]
    E --> F[Generated Text]
    F --> G[HTTP Response]
    F --> H[WebSocket Streaming]
    C -.-> I[Future Distributed Coordinator]
    I -.-> J[Distributed Workers]
```

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| FastAPI | REST API gateway |
| PyTorch | Model execution |
| Transformers | Tokenization and text generation |
| Qwen2.5-0.5B-Instruct | Pretrained language model |
| WebSockets | Real-time streaming |
| Asyncio | Asynchronous request management |
| Threading | Background model execution |
| Pytest | Automated testing |
| Psutil | Process memory monitoring |

## 5. Module Structure

| File | Responsibility |
|---|---|
| local_inference.py | Local inference backend |
| local_app.py | Application launcher |
| inference_gateway.py | Backend interface and API routing |
| benchmark.py | Performance evaluation |
| requirements-inference.txt | Inference dependencies |
| tests/test_local_inference.py | Backend unit tests |

## 6. Installation

Run commands from the repository root.

```powershell
python -m pip install -r member7_api/requirements-inference.txt
```

### Download the pretrained model

The backend loads model files from the local Hugging Face cache.

Run the following command once with an internet connection.

```powershell
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; m='Qwen/Qwen2.5-0.5B-Instruct'; AutoTokenizer.from_pretrained(m); AutoModelForCausalLM.from_pretrained(m, use_safetensors=True)"
```

Model weights are stored outside the repository by default.

## 7. Start the Application

```powershell
python -m uvicorn member7_api.local_app:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

## 8. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Server health |
| GET | /inference/status | Backend configuration |
| POST | /inference/generate | Real text generation |
| WebSocket | /ws/inference/generate | Incremental streaming |

### Example request

```json
{
  "prompt": "Explain distributed computing in simple words.",
  "max_tokens": 64
}
```

### Example response structure

```json
{
  "request_id": "<unique-request-id>",
  "generated_text": "<generated response>",
  "status": "completed"
}
```

## 9. WebSocket Streaming

The streaming endpoint supports the following events:

| Event | Description |
|---|---|
| start | Request accepted |
| token | Generated text chunk |
| done | Generation completed |
| error | Request processing failed |

Streaming is implemented using TextIteratorStreamer
and a background inference thread.

## 10. Automated Testing

```powershell
python -m pytest member7_api/tests/test_local_inference.py -v
```

Combined regression testing:

```powershell
python -m pytest member7_api/tests member7_api/worker_probe.py member7_api/team_checks.py kv_cache tests -q -rs
```

### Recorded Results

| Metric | Result |
|---|---:|
| Local backend unit tests passed | 8 |
| Total tests passed | 78 |
| Subtests passed | 14 |
| Failed tests | 0 |
| Skipped tests | 1 |
| Regression execution time | 5.29 seconds |

The skipped compatibility test requires the separate
tensor_parallelism module.

The local backend unit tests use mocked model execution.
Real model inference was verified separately through
HTTP and WebSocket requests.

## 11. Performance Benchmark

Start the local inference server before running:

```powershell
python -m member7_api.benchmark
```

### Test Environment

| Configuration | Value |
|---|---|
| Operating system | Windows |
| Python | 3.15.1 |
| PyTorch | 2.16.0 CPU |
| Transformers | 5.27.1 |
| Model | Qwen2.5-0.5B-Instruct |
| Parameters | 494,032,768 |
| Precision | Float32 |
| Available system RAM | 15.24 GB |
| Maximum generated tokens | 64 |
| Sequential runs per protocol | 3 |

### HTTP Performance

| Run | Latency | Estimated tokens/sec |
|---|---:|---:|
| 1 | 5.210 s | 12.28 |
| 2 | 4.612 s | 13.88 |
| 3 | 4.662 s | 13.73 |
| Average | 4.828 s | 13.30 |

### WebSocket Performance

| Run | First visible chunk | Total duration |
|---|---:|---:|
| 1 | 129 ms | 4.580 s |
| 2 | 105 ms | 4.976 s |
| 3 | 101 ms | 4.561 s |
| Average | 111 ms | 4.706 s |

### Concurrent Request Performance

| Metric | Result |
|---|---:|
| Concurrent requests | 3 |
| Successful requests | 3 |
| Failed requests | 0 |
| Success rate | 100% |
| Total duration | 13.735 s |

### Memory Measurements

| Metric | Result |
|---|---:|
| Server RSS before benchmark | 1911.85 MB |
| Server RSS after benchmark | 1948.34 MB |
| Reported RSS difference | 36.48 MB |

### Benchmark Methodology

- One warm-up request precedes measurements.
- HTTP and WebSocket tests use three sequential runs each.
- Throughput is estimated by re-tokenizing generated text.
- First-chunk latency measures the first visible text.
- Memory readings are process RSS snapshots, not peak usage.
- Concurrent requests are accepted together and model execution
  is serialized using an asynchronous lock.

## 12. Current Limitations

- Single-machine CPU execution.
- A single model instance serves requests sequentially.
- Model files must already exist in the local cache.
- The existing gateway uses a 30-second inference timeout.
- Distributed tensor computation remains pending.
- Continuous batching remains pending.
- Team KV-cache integration remains pending.

## 13. Future Enhancements

- Distributed inference coordinator integration.
- Multi-worker model execution.
- Tensor-parallel computation.
- Shared KV-cache lifecycle management.
- Continuous batching.
- GPU acceleration where available.
- Extended load and memory stability testing.
- Containerized deployment.

## 14. Conclusion

The implementation demonstrates functional local LLM inference
with HTTP and real-time WebSocket interfaces.

The measured baseline achieved approximately 13.30 output
tokens per second and 111 ms average first-visible-chunk latency
on the tested CPU environment.

These measurements establish a reference for evaluating future
distributed inference improvements.