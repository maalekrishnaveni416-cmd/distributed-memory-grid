"""KV cache manager (Member 5 module)."""
import asyncio
from collections import OrderedDict

import numpy as np


class CacheEvictedError(RuntimeError):
    """A request lost its cache and must be restarted or restored."""


class KVCache:
    def __init__(self, max_tokens=1000):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.max_tokens = max_tokens
        self._store = OrderedDict()
        self._evicted = set()
        self._lock = asyncio.Lock()

    @staticmethod
    def _request_id(key):
        return key[0] if isinstance(key, tuple) and len(key) == 2 else key

    def _ensure_available(self, request_id):
        if self._request_id(request_id) in self._evicted:
            raise CacheEvictedError("request cache was evicted; restore or restart the request")

    def _touch_request(self, request_id):
        for key in list(self._store):
            if self._request_id(key) == request_id:
                self._store.move_to_end(key)

    async def append(self, request_id, key, value):
        """Save a token and report complete requests evicted to make room."""
        async with self._lock:
            self._ensure_available(request_id)
            owner = self._request_id(request_id)
            owned_tokens = sum(len(entry["keys"]) for cache_key, entry in self._store.items()
                               if self._request_id(cache_key) == owner)
            if owned_tokens >= self.max_tokens:
                raise MemoryError("request is larger than the whole cache")
            evicted = []
            while self.stats()["used_tokens"] >= self.max_tokens:
                victim = next(self._request_id(cache_key) for cache_key in self._store
                              if self._request_id(cache_key) != owner)
                for cache_key in list(self._store):
                    if self._request_id(cache_key) == victim:
                        del self._store[cache_key]
                self._evicted.add(victim)
                evicted.append(victim)
            entry = self._store.setdefault(request_id, {"keys": [], "values": []})
            entry["keys"].append(key)
            entry["values"].append(value)
            self._touch_request(owner)
            return evicted

    async def get(self, request_id):
        """Return (keys, values), or None if the request was never cached."""
        async with self._lock:
            self._ensure_available(request_id)
            entry = self._store.get(request_id)
            if entry is None:
                return None
            self._touch_request(self._request_id(request_id))
            return list(entry["keys"]), list(entry["values"])

    async def get_tensors(self, request_id):
        """Return (keys, values) as NumPy arrays of shape (tokens, ...)."""
        async with self._lock:
            self._ensure_available(request_id)
            entry = self._store.get(request_id)
            if entry is None:
                return None
            self._touch_request(self._request_id(request_id))
            return np.stack(entry["keys"]), np.stack(entry["values"])

    async def delete(self, request_id):
        """Remove one entry and clear an eviction marker for a request ID."""
        async with self._lock:
            removed = self._store.pop(request_id, None) is not None
            if self._request_id(request_id) == request_id and request_id in self._evicted:
                self._evicted.remove(request_id)
                removed = True
            return removed

    async def delete_request(self, request_id, num_layers):
        """Remove a finished request's layers and clear its eviction marker."""
        async with self._lock:
            removed = 0
            for layer in range(num_layers):
                if self._store.pop((request_id, layer), None) is not None:
                    removed += 1
            self._evicted.discard(request_id)
            return removed

    def stats(self):
        """Report how many entries and tokens are cached."""
        tokens = sum(len(entry["keys"]) for entry in self._store.values())
        return {"requests": len(self._store), "used_tokens": tokens}
