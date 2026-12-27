import asyncio

async def worker(queue):

    while True:
        task = await queue.get()

        if task is None:
            queue.task_done()
            break

        print("Worker received:", task)

        await asyncio.sleep(2)

        print("Worker completed:", task)

        queue.task_done()