"""Optional checks for the local worker and KV cache. See member7_api/README.md."""

import asyncio
import multiprocessing
import unittest


class WorkerCheck(unittest.TestCase):
    def test_worker_queue_round_trip(self):
        """Verify the demo task acknowledgement and shutdown, without an LLM."""
        from communication.worker import worker_process
        from member7_api.worker_bridge import normalize_worker_result

        ctx = multiprocessing.get_context("spawn")
        tasks = ctx.Queue()
        results = ctx.Queue()
        worker = ctx.Process(target=worker_process, args=(tasks, results))
        worker.start()
        try:
            tasks.put("Member 7 queue check")
            tasks.put(None)  # Member 2 uses None to stop the worker.
            self.assertEqual(
                normalize_worker_result(results.get(timeout=10), "Member 7 queue check"),
                "Task completed successfully",
            )
            worker.join(timeout=5)
            self.assertEqual(worker.exitcode, 0, "Worker did not exit cleanly")
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            tasks.close()
            results.close()


class CacheCheck(unittest.IsolatedAsyncioTestCase):
    async def test_request_isolation_and_cleanup(self):
        """Use synthetic keys and values so this check runs without a model."""
        from kv_cache.kv_cache import KVCache

        cache = KVCache(max_tokens=4)
        await asyncio.gather(
            cache.append("a", [1], [2]),
            cache.append("b", [3], [4]),
        )
        self.assertEqual(await cache.get("a"), ([[1]], [[2]]))
        self.assertEqual(await cache.get("b"), ([[3]], [[4]]))
        self.assertTrue(await cache.delete("a"))
        self.assertIsNone(await cache.get("a"))
        self.assertEqual(await cache.get("b"), ([[3]], [[4]]))
        self.assertTrue(await cache.delete("b"))
        self.assertEqual(cache.stats(), {"requests": 0, "used_tokens": 0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
