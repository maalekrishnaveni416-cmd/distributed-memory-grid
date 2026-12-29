import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue, result_queue):

    while True:
        item = task_queue.get()

        if item is None:
            break

        task, attempt = item

        print(
            f"Worker {worker_id} processing "
            f"{task['task_type']} - Attempt {attempt}"
        )

        time.sleep(0.5)

        # Simulate one temporary failure
        if task["task_id"] == "task_003" and attempt == 1:

            result_queue.put({
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "status": "Failed",
                "attempt": attempt
            })

        else:

            result_queue.put({
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "status": "Success",
                "attempt": attempt
            })


if __name__ == "__main__":

    task_queue = Queue()
    result_queue = Queue()

    tasks = [
        {"task_id": "task_001", "task_type": "Data Analysis"},
        {"task_id": "task_002", "task_type": "Python Coding"},
        {"task_id": "task_003", "task_type": "Machine Learning"},
        {"task_id": "task_004", "task_type": "Deep Learning"},
        {"task_id": "task_005", "task_type": "AI Training"}
    ]

    workers = []

    # Start three workers
    for i in range(3):
        process = Process(
            target=worker,
            args=(i + 1, task_queue, result_queue)
        )

        workers.append(process)
        process.start()

    # Add initial tasks
    for task in tasks:
        task_queue.put((task, 1))

    completed = 0
    failed = 0
    total_tasks = len(tasks)
    max_retries = 3

    print("\n===== DAY 16 TASK PROCESSING =====")

    # Collect results and retry failed tasks
    while completed + failed < total_tasks:

        result = result_queue.get()

        if result["status"] == "Success":

            print(
                result["task_type"],
                "completed successfully"
            )
            completed += 1

        elif result["attempt"] < max_retries:

            print(
                result["task_type"],
                "failed. Retrying..."
            )

            task = next(
                t for t in tasks
                if t["task_id"] == result["task_id"]
            )

            task_queue.put((task, result["attempt"] + 1))

        else:

            print(result["task_type"], "failed after retries")
            failed += 1

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    for process in workers:
        process.join()

    print("\n===== DAY 16 FINAL REPORT =====")
    print("Total Tasks:", total_tasks)
    print("Successful Tasks:", completed)
    print("Failed Tasks:", failed)
    print("Retry Mechanism: Completed")