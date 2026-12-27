
import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue, result_queue):
    count = 0

    while True:
        task = task_queue.get()

        if task is None:
            break

        print(f"Worker {worker_id} processing: {task}")
        time.sleep(1)
        count += 1

    result_queue.put({
        "worker_id": worker_id,
        "tasks_completed": count
    })


if __name__ == "__main__":

    task_queue = Queue()
    result_queue = Queue()

    tasks = [
        "Data Analysis",
        "Python Coding",
        "Machine Learning",
        "Deep Learning",
        "Data Processing",
        "AI Training",
        "Model Testing",
        "Data Cleaning"
    ]

    workers = []

    # Start 3 workers
    for i in range(3):
        p = Process(
            target=worker,
            args=(i + 1, task_queue, result_queue)
        )
        workers.append(p)
        p.start()

    # Distribute tasks
    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    # Wait for completion
    for p in workers:
        p.join()

    print("\n===== DAY 13 LOAD BALANCING REPORT =====")

    total_completed = 0

    for i in range(3):
        result = result_queue.get()
        print("Worker ID:", result["worker_id"])
        print("Tasks Completed:", result["tasks_completed"])

        total_completed += result["tasks_completed"]

    print("-------------------------")
    print("Total Tasks Completed:", total_completed)
