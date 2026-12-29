# Distributed Memory Grid for Real-Time LLM Inference

Zaalima Development Pvt. Ltd. · Python development internship · Weeks 1–2 · 29 December 2026

The team is exploring how to run a language model when the weights and working state exceed one machine’s memory. This review describes [main at 936a26d](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/tree/936a26d).

**Choose the local API to generate text.** Choose the worker prototype to study partitioned computation. Both run on a single host. The HTTP and WebSocket routes currently use the full Transformers model. They do not invoke the partitioned worker forward pass.

## Architecture

```mermaid
flowchart TD
    A["HTTP or WebSocket client"] --> B["FastAPI inference gateway"]
    B --> C["LocalInferenceBackend"]
    C --> D["Full Qwen model on CPU"]
    D --> E["Complete response or text chunks"]
    F["LocalQwenForward"] --> G["Checkpoint loader and assignment plan"]
    G --> H["Local queue workers"]
    H --> I["Parent sums contributions and applies residuals"]
    I --> J["Logits for the input sequence"]
```

The next integration step is an adapter that turns repeated worker logits into a cancellable sequence of generated text chunks. The custom KV cache, continuous batching and networked workers remain separate work.

## Quick start on Windows

Use Python 3.11+ with a compatible CPU build of PyTorch. The gateway uses asyncio.timeout. Run these commands from the repository root in PowerShell. Reuse an existing virtual environment if available.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r member7_api/requirements-inference.txt -r requirements-model-loading.txt -r kv_cache/requirements.txt
& $py -m pip check
```

The local launcher reads the Hugging Face cache. For the first run only, download the public model and tokenizer while online. Allow space for roughly 1 GB of weights and additional memory for FP32 execution.

```powershell
& $py -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; m='Qwen/Qwen2.5-0.5B-Instruct'; AutoTokenizer.from_pretrained(m); M.from_pretrained(m, use_safetensors=True)"
& $py -m uvicorn member7_api.local_app:app --host 127.0.0.1 --port 8000
```

Open [Swagger](http://127.0.0.1:8000/docs). In another terminal at the repository root:

```powershell
$py = ".\.venv\Scripts\python.exe"
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/inference/status"
$body = @{prompt="Explain distributed memory in two sentences."; max_tokens=64} | ConvertTo-Json
Invoke-RestMethod "$base/inference/generate" -Method Post -ContentType "application/json" -Body $body
```

Expect backend_configured to be true and a response with request_id, generated_text and status. For a lightweight server without model weights, launch `member7_api.main:app` instead. Real inference then returns 503 until a backend is configured.

## API reference

| Method | Route | Behaviour |
|---|---|---|
| GET | / and /health | Service information and liveness |
| GET | /inference/status | Whether the backend is configured |
| POST | /inference/generate | Complete generated answer |
| WebSocket | /ws/inference/generate | One JSON request, then start, token chunks and done, or error |
| POST | /worker/submit | Local worker task prototype |
| POST | /generate | Mock response |
| WebSocket | /ws/generate | Mock stream |

Send the same prompt and max_tokens fields to the real HTTP and WebSocket routes. Prompt length is 1–4,000 characters and whitespace-only input is rejected. The token limit is 1–512, default 128. A token event contains decoded text and may represent multiple model tokens. HTTP failures include 422 for invalid input, 502 for backend failure, 503 for missing configuration and 504 for inference timeout. The 30-second timeout can affect long or queued requests.

### Live streaming in PowerShell

```powershell
@'
import asyncio, json, websockets
async def demo():
    async with websockets.connect("ws://127.0.0.1:8000/ws/inference/generate") as ws:
        await ws.send(json.dumps({"prompt": "Describe a worker queue.", "max_tokens": 48}))
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] == "error":
                raise RuntimeError(event["message"])
            elif event["type"] == "done":
                print()
                return
        raise RuntimeError("Stream ended before completion")
asyncio.run(demo())
'@ | & $py -
```

## Group 01 team and implementation map

| Member | Responsibility | Evidence |
|---|---|---|
| 1 · Mayank Jadaun | Architecture and coordination | Interface design, reviews and local worker orchestration |
| 2 · Krishnaveni | Python communication | [Queues, asyncio and scheduling examples](communication/) |
| 3 · Sunkara Gangadhar | Model loading | [Weight plan](model_loading/QWEN_WEIGHT_PLAN.md), [worker integration](model_loading/WORKER_INTEGRATION.md) and [local forward pass](model_loading/QWEN_FORWARD.md) |
| 4 · Vaishnavi Mali | Tensor distribution | [Splitting, reconstruction and validation](tensor_parallelism/README.md) |
| 5 · Mekala Sravan | KV cache | [Per-request and per-layer memory management](kv_cache/README.md) |
| 6 · Samiksha Talyan (team leader) | Continuous batching | Request queues, basic batching and multi-request testing assigned. Implementation unverified. |
| 7 · Soumadip Das | API, tests and documentation | [Merged local API](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/17), [gateway](member7_api/README.md) and [local inference](member7_api/LOCAL_INFERENCE.md) |

## Demonstrations and verification

Run from a separate PowerShell terminal. The basic communication demos use simulated tasks. Tensor reconstruction checks data integrity. Worker forward tests exercise numerical computation separately.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py communication/master.py
& $py communication/multi_worker.py
& $py communication/async_master.py
& $py -m tensor_parallelism.day3.tensor_distribution
& $py -m kv_cache.demo
& $py -m pytest tests/test_member4_compatibility.py tests/test_worker_weight_integration.py tests/test_qwen_forward.py -v
& $py -m pytest member7_api/tests member7_api/worker_probe.py member7_api/team_checks.py kv_cache tests tensor_parallelism/tests -q -rs
```

For benchmarks, keep the local Qwen API running and run `& $py -m member7_api.benchmark`. Record the commit, hardware, skipped tests and exact command with each result.

| Recorded evidence | Interpretation |
|---|---|
| 78 passed, 1 skipped, 14 subtests | Earlier main at 3e718a5 lacked Member 4's package. PR #8 has since merged. |
| 95 passed and 14 subtests | Earlier combined run with Member 4’s temporary package |
| 107 passed and 14 subtests | Later team-reported run during the checkpoint fix. Counts overlap. |
| 4.828 s HTTP, 111 ms first visible chunk, 4.706 s stream | Member 7 local CPU means, three runs each after warm-up, 64-token limit |
| 13.30 estimated output tokens/s | Re-tokenized HTTP output divided by elapsed time, averaged across runs |
| 3 of 3 completed in 13.735 s | Concurrent clients with generation serialized by a lock |

## Safetensors loading reference

This component provides CPU access to individual weights in a local or Hugging Face Safetensors checkpoint. It supports a single `.safetensors` file, a directory containing `model.safetensors`, or a Hugging Face sharded checkpoint with `model.safetensors.index.json`. It does not instantiate a model or perform distributed inference by itself. The worker planner uses selected slices for local computation.

```python
from model_loading import SafeTensorLoader

weights = SafeTensorLoader("/path/to/checkpoint")
print(weights.keys())
weight = weights.get_tensor("model.layers.0.self_attn.q_proj.weight")
part = weights.get_slice("model.layers.0.self_attn.q_proj.weight", (slice(0, 128), slice(None)))
```

For a Hub repository, use `SafeTensorLoader("owner/model", revision="<commit>")`. The Hub cache stores the downloaded files. Private or gated models require access and a token (pass `token=` or use Hugging Face's normal authentication); `local_files_only=True` uses the existing cache. Downloading a Hub checkpoint retrieves all matching Safetensors files before access, so ensure enough disk space. Only use checkpoints you are authorized to access. Passing a `Path` for local paths makes missing paths fail locally.

Safetensors opens files with its memory-mapped backend, and this API accesses one tensor or slice at a time instead of assembling a full state dictionary. The operating system loads pages as needed; memory mapping does not guarantee zero RAM use. Returned tensors are CPU tensors and remain usable after the file handle closes. Moving tensors to a GPU or cloning them allocates memory; callers control their lifetime and worker partitioning. Indexed checkpoints require every referenced shard locally, and an invalid index raises `CheckpointError`. Pickle-based `.bin` weights are deliberately unsupported.

## Integration checklist

1. Verify the batching implementation and attach a test showing that two sequences share a model step. Agree on request IDs, cancellation, cache limits and the maximum active batch.
2. Adapt [LocalQwenForward](model_loading/qwen_forward.py) to the gateway's async stream contract. Validate greedy decoding against an identical pinned model and tokenizer.
3. Verify per-layer KV shapes against the model configuration. Exercise eviction, failed workers and disconnect cleanup.
4. Measure networking and memory across distinct hosts before making scaling claims. Record first chunk, completion latency, per-worker peak RSS and failures.

Keep checkpoint files, credentials, virtual environments and generated caches outside version control. Submit changes through reviewed feature branches.


## Build priorities for Weeks 3 and 4

The owners below are proposed collaborators. The team should confirm the schedule.

| Priority | Collaborators | Deliverable and evidence |
|---|---|---|
| 1 | Model loading, tensors and API | Decode worker logits step by step. Compare full outputs with a pinned reference model across prompts and verify HTTP and WebSocket parity. |
| 2 | Model loading and KV cache | Reuse validated per-layer state. Check identical tokens with and without caching. Cancel one client and verify that other requests retain their state. |
| 3 | Batching and API | Establish a basic shared batch, then admit new requests during decoding. Record batch membership and verify per-client outputs. |
| 4 | Architecture, communication and tensors | Agree on a transport such as gRPC. Compare a two-host operation with local PyTorch, then test worker exit, timeout and recovery. |
| 5 | Full team | Package deployment, measure per-host peak memory, compare latency and throughput, and publish reproducible logs. |

### Evidence and boundaries

The team reported that the full checkpoint loaded on one and two local CPU workers. For two prompts, the next two greedy token choices matched the reference. The largest reported two-worker logit difference was approximately 0.000077. Longer sequences and remote hosts require further validation.

At the reviewed revision, no gRPC worker service, shared continuous model batch, integrated worker-backed streaming path or container deployment was identified. Scheduling examples in communication/ use simulated tasks. They do not establish distributed model throughput.

### GitHub review index

- Communication and scheduling — [#3](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/3), [#18](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/18), [#19](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/19), [#20](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/20), [#26](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/26)
- Loading and numerical execution — [#14](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/14), [#22](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/22), [#23](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/23), [#25](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/25)
- Tensor and cache modules — [#8](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/8), [#6](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/6), [#16](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/16)
- API and recovery — [#4](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/4), [#7](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/7), [#17](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/17), [#21](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/21), [#24](https://github.com/maalekrishnaveni416-cmd/distributed-memory-grid/pull/24)

## Project Documentation

The complete Week 1 and Week 2 team project documentation
is available below.

[View Team Project Documentation (PDF)](docs/Team_Project_Documentation.pdf)

The report covers:

- Project objectives and problem statement
- System architecture
- Team responsibilities
- Module implementation
- Testing and performance results
- Current limitations
- Future development roadmap

