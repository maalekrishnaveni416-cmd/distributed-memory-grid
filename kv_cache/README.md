# KV Cache Manager (Member 5)

Stores the key/value vectors of each request while an LLM generates text,
so earlier tokens don't need to be recomputed.

## Features
- Store and retrieve per request: `append`, `get`, `get_tensors`
- Free finished requests: `delete`
- Memory limit with request-level LRU eviction (`max_tokens`)
- Stats: `stats()`
- Async-safe: an `asyncio.Lock` protects the cache

## Installation

From the repository root, install the runtime dependency:

```bash
python -m pip install -r kv_cache/requirements.txt
```

## Usage
```python
import asyncio
import numpy as np
from kv_cache import KVCache

async def main():
    cache = KVCache(max_tokens=1000)
    await cache.append("user-A", np.ones((12, 64)), np.zeros((12, 64)))
    keys, values = await cache.get_tensors("user-A")   # shape (1, 12, 64)
    print(cache.stats())
    await cache.delete("user-A")                       # when the request finishes

asyncio.run(main())
```

## Notes
- Assumed shape per token: (num_heads, head_dim), e.g. (12, 64). To be confirmed with Members 3 and 4.
- For per-layer caching, pass `(request_id, layer)` as the request id.
- If one request alone exceeds `max_tokens`, `append` raises `MemoryError`.
- `append` returns a list of evicted request IDs. If a request has multiple
  layers, eviction removes all of its layers together. The coordinator must
  stop or restore an evicted request before generation continues.
- Reading or appending an evicted request raises `CacheEvictedError`. When a
  request ends, use `delete` for a single entry or `delete_request` for layered
  entries to clear its eviction marker. Clear the marker before explicitly
  restarting or restoring that request.
- Two-element keys are interpreted as `(request_id, layer)`. The token limit
  counts cached entries across all layers, not distinct sequence positions.
- Worker and scheduler integration are not yet implemented.

## Coordinator eviction handling

`CacheCoordinator` provides request-scoped access to a shared cache. When one
request evicts another, the victim's `wait_evicted()` completes and later
cache operations raise `CacheEvictedError`. The policy is to stop the victim;
it does not automatically restart generation or restore model state. Leaving
the request context releases its cached layers and eviction marker, including
when the task is cancelled. A request ID can then be used for a fresh request.

```python
from kv_cache import KVCache
from kv_cache.coordinator import CacheCoordinator

coordinator = CacheCoordinator(KVCache(max_tokens=1000))

async def run_request(request_id):
    async with coordinator.request(request_id) as cache:
        await cache.append([1.0], [2.0], layer=0)
        return await cache.get(layer=0)
```

The inference scheduler must use the same coordinator for all cache access,
monitor `wait_evicted()` while generation is running, and stop and report the
victim as failed before emitting further tokens. Cache handles alone cannot
interrupt a worker or retract text already streamed to a client. The current
project has no inference scheduler or real model-generation backend, so this
boundary is not yet connected to worker execution or the API.

## Run tests

```bash
python -m pip install pytest
python -m pytest -q kv_cache
```
