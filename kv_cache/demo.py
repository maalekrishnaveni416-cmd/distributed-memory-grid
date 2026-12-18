import asyncio
from kv_cache import KVCache


async def generate(cache, request_id, steps):
    """Pretend to be a model generating one token at a time."""
    for step in range(steps):
        await cache.append(request_id, [step], [step * 10])
        await asyncio.sleep(0)   # let other users run in between


async def main():
    cache = KVCache(max_tokens=100)
    await asyncio.gather(
        generate(cache, "user-A", 5),
        generate(cache, "user-B", 3),
        generate(cache, "user-C", 4),
    )
    print(await cache.get("user-A"))
    print(cache.stats())

    await cache.delete("user-B")   # user B finished
    print(cache.stats())


asyncio.run(main())
