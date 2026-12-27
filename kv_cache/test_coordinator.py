import asyncio

import pytest

from kv_cache import CacheEvictedError, KVCache
from kv_cache.coordinator import CacheCoordinator


def test_eviction_signals_victim_and_prevents_continuation():
    async def scenario():
        cache = KVCache(max_tokens=2)
        coordinator = CacheCoordinator(cache)
        async with coordinator.request("first") as first:
            await first.append([1], [1], layer=0)
            await first.append([2], [2], layer=1)
            async with coordinator.request("second") as second:
                waiter = asyncio.create_task(first.wait_evicted())
                await second.append([3], [3])
                await asyncio.wait_for(waiter, 1)
                assert first.evicted
                with pytest.raises(CacheEvictedError):
                    await first.get(layer=0)
                with pytest.raises(CacheEvictedError):
                    await first.append([4], [4], layer=1)
                assert await second.get() == ([[3]], [[3]])
        assert cache.stats()["used_tokens"] == 0
        async with coordinator.request("first") as restarted:
            await restarted.append([5], [5])
            assert await restarted.get() == ([[5]], [[5]])
    asyncio.run(scenario())


def test_cleanup_on_cancel_and_duplicate_ids():
    async def scenario():
        cache = KVCache()
        coordinator = CacheCoordinator(cache)
        entered = asyncio.Event()

        async def run():
            async with coordinator.request("request") as handle:
                await handle.append([1], [1], layer=8)
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(run())
        await entered.wait()
        with pytest.raises(ValueError):
            async with coordinator.request("request"):
                pass
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cache.stats()["used_tokens"] == 0
        async with coordinator.request("request") as handle:
            assert await handle.get(layer=8) is None
    asyncio.run(scenario())


def test_closed_handle_and_invalid_layer():
    async def scenario():
        coordinator = CacheCoordinator(KVCache())
        async with coordinator.request("a") as handle:
            with pytest.raises(ValueError):
                await handle.append([1], [1], layer=-1)
        with pytest.raises(RuntimeError):
            await handle.get()
    asyncio.run(scenario())
