
import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue, result_queue):
    count = 0
    start_time = time.time()

    while True:
        task = task_queue.get()

        if task is None:
            break

        print(f"Worker {worker_id} processing: {task}")

        time.sleep(1)
        count += 1

    end_time = time.time()

    result_queue.put({
        "worker_id": worker_id,
        "tasks_completed": count,
        "time_taken": round(end_time - start_time, 2)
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
        "AI Training"
    ]

    workers = []
    total_start = time.time()

    # Start workers
    for i in range(3):
        p = Process(
            target=worker,
            args=(i + 1, task_queue, result_queue)
        )
        workers.append(p)
        p.start()

    # Send tasks
    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    # Wait for workers
    for p in workers:
        p.join()

    total_time = time.time() - total_start

    print("\n===== DAY 11 PERFORMANCE REPORT =====")

    for i in range(3):
        result = result_queue.get()

        print("Worker ID:", result["worker_id"])
        print("Tasks Completed:", result["tasks_completed"])
        print("Time Taken:", result["time_taken"], "seconds")
        print("-------------------------")

    print("Total Tasks:", len(tasks))
    print("Total Execution Time:", round(total_time, 2), "seconds")
