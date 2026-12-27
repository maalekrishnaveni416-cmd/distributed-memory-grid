import asyncio
from async_worker import worker


async def main():

    task_queue = asyncio.Queue()

    worker_task = asyncio.create_task(
        worker(task_queue)
    )

    await task_queue.put("Python Assignment")
    await task_queue.put("Asyncio Task")
    await task_queue.put("Communication Task")

    await task_queue.join()

    await task_queue.put(None)

    await worker_task

    print("Master: All tasks completed")


if __name__ == "__main__":
    asyncio.run(main())