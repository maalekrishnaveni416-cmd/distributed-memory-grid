
import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue):
    while True:
        task = task_queue.get()

        if task is None:
            break

        print(f"Worker {worker_id} processing: {task}")
        time.sleep(1)


if __name__ == "__main__":

    task_queue = Queue()

    tasks = [
        "Data Analysis",
        "Python Coding",
        "Machine Learning",
        "Deep Learning",
        "Data Processing",
        "AI Training"
    ]

    workers = []

    # Start 3 workers
    for i in range(3):
        p = Process(
            target=worker,
            args=(i + 1, task_queue)
        )
        workers.append(p)
        p.start()

    # Schedule tasks
    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    # Wait for completion
    for p in workers:
        p.join()

    print("\nDay 12 Task Scheduling Completed!")
