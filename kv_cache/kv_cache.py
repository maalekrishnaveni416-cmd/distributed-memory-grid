"""KV cache manager (Member 5 module)."""
import asyncio
from collections import OrderedDict
import numpy as np


class KVCache:
    def __init__(self, max_tokens=1000):
        self.max_tokens = max_tokens
        self._store = OrderedDict()   # oldest request comes first
        self._lock = asyncio.Lock()

    async def append(self, request_id, key, value):
        """Save one token, evicting old requests if the cache is full."""
        async with self._lock:
            entry = self._store.get(request_id, {"keys": [], "values": []})
            if len(entry["keys"]) >= self.max_tokens:
                raise MemoryError("request is larger than the whole cache")
            self._store[request_id] = entry
            self._store.move_to_end(request_id)
            while self.stats()["used_tokens"] >= self.max_tokens:
                self._store.popitem(last=False)
            entry["keys"].append(key)
            entry["values"].append(value)

    async def get(self, request_id):
        """Return (keys, values), or None if the request isn't cached."""
        async with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                return None
            self._store.move_to_end(request_id)
            return list(entry["keys"]), list(entry["values"])

    async def get_tensors(self, request_id):
        """Return (keys, values) as NumPy arrays of shape (tokens, ...)."""
        async with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                return None
            self._store.move_to_end(request_id)
            return np.stack(entry["keys"]), np.stack(entry["values"])

    async def delete(self, request_id):
        """Remove a finished request. Returns True if it existed."""
        async with self._lock:
            return self._store.pop(request_id, None) is not None

    def stats(self):
        """Report how many requests and tokens are cached."""
        tokens = sum(len(e["keys"]) for e in self._store.values())
        return {"requests": len(self._store), "used_tokens": tokens}

    def test_get_tensors_shape():
        import numpy as np

    async def scenario():
        cache = KVCache()
        for _ in range(3):
            await cache.append("r1", np.ones(4), np.zeros(4))
        keys, values = await cache.get_tensors("r1")
        assert keys.shape == (3, 4)
        assert values.shape == (3, 4)
    asyncio.run(scenario())
