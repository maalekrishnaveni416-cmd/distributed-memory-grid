
import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue):
    completed = 0

    while True:
        item = task_queue.get()

        if item is None:
            break

        priority, index, task = item

        print(
            f"Worker {worker_id} processing: "
            f"{task['task_type']} "
            f"(Priority: {priority})"
        )

        time.sleep(1)
        completed += 1

    print(f"Worker {worker_id} completed {completed} tasks")


if __name__ == "__main__":

    task_queue = Queue()

    tasks = [
        {"task_id": "task_001", "task_type": "Data Analysis", "priority": 3},
        {"task_id": "task_002", "task_type": "AI Training", "priority": 1},
        {"task_id": "task_003", "task_type": "Python Coding", "priority": 2},
        {"task_id": "task_004", "task_type": "Deep Learning", "priority": 1},
        {"task_id": "task_005", "task_type": "Data Processing", "priority": 3},
        {"task_id": "task_006", "task_type": "Machine Learning", "priority": 2}
    ]

    # Sort tasks: smaller number means higher priority
    sorted_tasks = sorted(
        enumerate(tasks),
        key=lambda item: (item[1]["priority"], item[0])
    )

    # Add sorted tasks to queue
    for index, task in sorted_tasks:
        task_queue.put((task["priority"], index, task))

    workers = []

    # Start 3 workers
    for i in range(3):
        process = Process(
            target=worker,
            args=(i + 1, task_queue)
        )
        workers.append(process)
        process.start()

    # Stop signals
    for i in range(3):
        task_queue.put(None)

    for process in workers:
        process.join()

    print("\n===== DAY 15 PRIORITY SCHEDULING REPORT =====")
    print("Total Tasks:", len(tasks))
    print("Total Workers:", len(workers))
    print("Priority Scheduling: Completed")