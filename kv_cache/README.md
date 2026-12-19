# KV Cache Manager (Member 5)

Stores the key/value vectors of each request while an LLM generates text,
so earlier tokens don't need to be recomputed.

## Features
- Store and retrieve per request: `append`, `get`, `get_tensors`
- Free finished requests: `delete`
- Memory limit with LRU eviction (`max_tokens`)
- Stats: `stats()`
- Async-safe: an `asyncio.Lock` protects the cache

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

## Run tests
