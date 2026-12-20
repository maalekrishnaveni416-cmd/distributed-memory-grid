
from multiprocessing import Process, Queue
import time


def worker(worker_id, task_queue, result_queue):

    while True:
        task = task_queue.get()

        if task is None:
            break

        print(f"Worker {worker_id} received: {task}")

        time.sleep(2)

        result = f"{task} completed by Worker {worker_id}"

        print(f"Worker {worker_id} completed the task")

        result_queue.put(result)


if __name__ == "__main__":

    task_queue = Queue()
    result_queue = Queue()

    workers = []

    # Create 3 workers
    for i in range(1, 4):
        process = Process(
            target=worker,
            args=(i, task_queue, result_queue)
        )
        workers.append(process)
        process.start()

    # Send 3 tasks
    tasks = [
        "Python Assignment",
        "Asyncio Task",
        "Communication Task"
    ]

    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for _ in workers:
        task_queue.put(None)

    # Collect results
    for _ in tasks:
        print("Master received:", result_queue.get())

    # Wait for workers
    for process in workers:
        process.join()

    print("Master: All workers completed")
