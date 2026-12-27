"""Request lifecycle and eviction signalling for a shared KV cache."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from .kv_cache import CacheEvictedError, KVCache


@dataclass
class _Request:
    evicted: asyncio.Event = field(default_factory=asyncio.Event)
    layers: set[int] = field(default_factory=set)


class CacheCoordinator:
    """Coordinate access by request; an eviction fails the affected request.

    All users of the underlying cache must go through this coordinator. A real
    scheduler must stop generation when the request's eviction event is set.
    """

    def __init__(self, cache: KVCache):
        self._cache = cache
        self._requests: dict[str, _Request] = {}
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def request(self, request_id: str):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        async with self._lock:
            if request_id in self._requests:
                raise ValueError("request_id is already active")
            state = _Request()
            self._requests[request_id] = state
        try:
            yield CacheRequest(self, request_id, state)
        finally:
            async with self._lock:
                for layer in state.layers:
                    await self._cache.delete((request_id, layer))
                await self._cache.delete(request_id)
                del self._requests[request_id]

    def _check(self, request_id: str, state: _Request):
        if self._requests.get(request_id) is not state:
            raise RuntimeError("request is no longer active")
        if state.evicted.is_set():
            raise CacheEvictedError("request cache was evicted; generation must stop")


class CacheRequest:
    """A request-scoped cache handle with an eviction notification."""

    def __init__(self, coordinator: CacheCoordinator, request_id: str, state: _Request):
        self._coordinator = coordinator
        self._request_id = request_id
        self._state = state

    async def wait_evicted(self):
        await self._state.evicted.wait()

    @property
    def evicted(self):
        return self._state.evicted.is_set()

    def _key(self, layer):
        if layer is None:
            return self._request_id
        if type(layer) is not int or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        return self._request_id, layer

    async def append(self, key, value, *, layer=None):
        cache_key = self._key(layer)
        coordinator = self._coordinator
        async with coordinator._lock:
            coordinator._check(self._request_id, self._state)
            victims = await coordinator._cache.append(cache_key, key, value)
            if layer is not None:
                self._state.layers.add(layer)
            for victim in victims:
                state = coordinator._requests.get(victim)
                if state is not None:
                    state.evicted.set()

    async def get(self, *, layer=None, tensors=False):
        cache_key = self._key(layer)
        coordinator = self._coordinator
        async with coordinator._lock:
            coordinator._check(self._request_id, self._state)
            if tensors:
                return await coordinator._cache.get_tensors(cache_key)
            return await coordinator._cache.get(cache_key)
