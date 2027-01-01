import asyncio
import unittest

from continuous_batching import (
    ContinuousBatchScheduler,
    QueueFullError,
    SimulatedTokenBackend,
)


class ContinuousBatchingTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_requests_complete(self):
        scheduler = ContinuousBatchScheduler(
            SimulatedTokenBackend(step_delay=0), max_batch_size=2, max_queue_size=10
        )
        prompts = ["first prompt", "second prompt", "third prompt", "fourth prompt"]
        results = await asyncio.gather(*(scheduler.generate(p) for p in prompts))
        self.assertEqual(len(results), 4)
        self.assertTrue(all(result.status == "completed" for result in results))
        self.assertEqual(scheduler.stats()["completed_requests"], 4)
        await scheduler.close()

    async def test_each_request_gets_own_output(self):
        scheduler = ContinuousBatchScheduler(SimulatedTokenBackend(0), max_batch_size=2)
        first, second = await asyncio.gather(
            scheduler.generate("alpha"), scheduler.generate("beta")
        )
        self.assertIn("alpha", first.generated_text)
        self.assertIn("beta", second.generated_text)
        await scheduler.close()

    async def test_invalid_prompt_rejected(self):
        scheduler = ContinuousBatchScheduler(SimulatedTokenBackend(0))
        with self.assertRaises(ValueError):
            await scheduler.generate("   ")
        await scheduler.close()

    async def test_queue_limit(self):
        # A deliberately slow backend keeps the first request active.
        scheduler = ContinuousBatchScheduler(
            SimulatedTokenBackend(step_delay=0.1), max_batch_size=1, max_queue_size=1
        )
        first = asyncio.create_task(scheduler.generate("first"))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(scheduler.generate("second"))
        await asyncio.sleep(0.01)
        with self.assertRaises(QueueFullError):
            await scheduler.generate("third")
        await asyncio.gather(first, second)
        await scheduler.close()

    async def test_max_tokens_is_respected(self):
        scheduler = ContinuousBatchScheduler(SimulatedTokenBackend(0), max_batch_size=2)
        result = await scheduler.generate("one two three four", max_tokens=2)
        self.assertEqual(result.generated_tokens, 2)
        await scheduler.close()


if __name__ == "__main__":
    unittest.main()
