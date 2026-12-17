"""KV cache manager (Member 5 module)."""
import asyncio


class KVCache:
    def __init__(self):
        self._store = {}   # request_id -> {"keys": [], "values": []}
        self._lock = asyncio.Lock()

    async def append(self, request_id, key, value):
        """Save one token's key and value for a request."""
        async with self._lock:
            entry = self._store.setdefault(request_id, {"keys": [], "values": []})
            entry["keys"].append(key)
            entry["values"].append(value)

    async def get(self, request_id):
        """Return (keys, values), or None if the request isn't cached."""
        async with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                return None
            return list(entry["keys"]), list(entry["values"])

    async def delete(self, request_id):
        """Remove a finished request. Returns True if it existed."""
        async with self._lock:
            return self._store.pop(request_id, None) is not None

    def stats(self):
        """Report how many requests and tokens are cached."""
        tokens = sum(len(e["keys"]) for e in self._store.values())
        return {"requests": len(self._store), "used_tokens": tokens}
