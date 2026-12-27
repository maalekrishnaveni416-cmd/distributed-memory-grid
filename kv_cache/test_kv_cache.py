import asyncio
import pytest
from kv_cache import CacheEvictedError, KVCache


def run(coro):
    return asyncio.run(coro)


def test_store_and_get():
    async def scenario():
        cache = KVCache()
        await cache.append("r1", [0.1], [0.2])
        await cache.append("r1", [0.3], [0.4])
        assert await cache.get("r1") == ([[0.1], [0.3]], [[0.2], [0.4]])
    run(scenario())


def test_missing_request_returns_none():
    async def scenario():
        cache = KVCache()
        assert await cache.get("nope") is None
    run(scenario())


def test_delete_frees_memory():
    async def scenario():
        cache = KVCache()
        await cache.append("r1", [1], [2])
        assert await cache.delete("r1") is True
        assert await cache.delete("r1") is False
        assert cache.stats()["used_tokens"] == 0
    run(scenario())


def test_lru_eviction():
    async def scenario():
        cache = KVCache(max_tokens=2)
        await cache.append("old", [1], [1])
        await cache.append("new", [2], [2])
        await cache.get("old")                 # "old" is now recently used
        evicted = await cache.append("third", [3], [3])
        assert evicted == ["new"]
        with pytest.raises(CacheEvictedError):
            await cache.get("new")
        assert await cache.get("old") is not None
    run(scenario())


def test_request_too_large():
    async def scenario():
        cache = KVCache(max_tokens=1)
        await cache.append("r1", [1], [1])
        with pytest.raises(MemoryError):
            await cache.append("r1", [2], [2])
    run(scenario())

def test_get_tensors_shape():
    import numpy as np

    async def scenario():
        cache = KVCache()
        for _ in range(3):
            await cache.append("r1", np.ones((12, 64)), np.zeros((12, 64)))
        keys, values = await cache.get_tensors("r1")
        assert keys.shape == (3, 12, 64)
        assert values.shape == (3, 12, 64)
    run(scenario())

def test_delete_request_removes_all_layers():
    async def scenario():
        cache = KVCache()
        for layer in range(3):
            await cache.append(("r1", layer), [1], [1])
        assert await cache.delete_request("r1", 3) == 3
        assert cache.stats()["used_tokens"] == 0
    run(scenario())


def test_eviction_prevents_silent_restart_until_cleanup():
    async def scenario():
        cache = KVCache(max_tokens=2)
        await cache.append('active', [1], [1])
        await cache.append('other', [2], [2])
        assert await cache.append('third', [3], [3]) == ['active']
        with pytest.raises(CacheEvictedError):
            await cache.append('active', [4], [4])
        with pytest.raises(CacheEvictedError):
            await cache.get_tensors('active')
        assert await cache.delete('active') is True
        await cache.append('active', [4], [4])
        assert await cache.get('active') == ([[4]], [[4]])
    run(scenario())


def test_layer_eviction_is_atomic_and_explicit():
    async def scenario():
        cache = KVCache(max_tokens=3)
        await cache.append(('r1', 0), [1], [1])
        await cache.append(('r1', 1), [2], [2])
        await cache.append(('r2', 0), [3], [3])
        assert await cache.append(('r2', 1), [4], [4]) == ['r1']
        for layer in (0, 1):
            with pytest.raises(CacheEvictedError):
                await cache.get(('r1', layer))
        assert cache.stats() == {'requests': 2, 'used_tokens': 2}
        assert await cache.delete_request('r1', 2) == 0
        await cache.append(('r1', 0), [5], [5])
        assert await cache.get(('r1', 0)) == ([[5]], [[5]])
    run(scenario())


def test_request_cannot_evict_its_own_other_layers():
    async def scenario():
        cache = KVCache(max_tokens=2)
        await cache.append(('r', 0), [1], [1])
        await cache.append(('r', 1), [2], [2])
        with pytest.raises(MemoryError):
            await cache.append(('r', 1), [3], [3])
        assert await cache.get(('r', 0)) == ([[1]], [[1]])
        assert await cache.get(('r', 1)) == ([[2]], [[2]])
    run(scenario())


@pytest.mark.parametrize('capacity', [0, -1, True, 1.5])
def test_invalid_cache_capacity(capacity):
    with pytest.raises(ValueError):
        KVCache(max_tokens=capacity)


def test_public_package_exports_cache():
    assert KVCache.__module__ == 'kv_cache.kv_cache'
