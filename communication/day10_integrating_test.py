
from multiprocessing import Process, Queue

# Worker function
def worker(worker_id, task_queue, result_queue):
    while True:
        task = task_queue.get()

        if task is None:
            break

        try:
            print(f"Worker {worker_id} processing: {task}")

            if task == "Machine Learning":
                raise ValueError("Invalid task")

            result_queue.put({
                "task": task,
                "status": "Success"
            })

        except ValueError as error:
            result_queue.put({
                "task": task,
                "status": "Failed",
                "error": str(error)
            })


if __name__ == "__main__":

    task_queue = Queue()
    result_queue = Queue()

    tasks = [
        "Data Analysis",
        "Python Coding",
        "Machine Learning",
        "Deep Learning",
        "Data Processing"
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

    # Send tasks
    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    # Collect results
    success = 0
    failed = 0

    for i in range(len(tasks)):
        result = result_queue.get()

        print("\nTask:", result["task"])
        print("Status:", result["status"])

        if result["status"] == "Success":
            success += 1
        else:
            failed += 1
            print("Error:", result["error"])

    # Wait for workers
    for p in workers:
        p.join()

    print("\n===== INTEGRATION TEST REPORT =====")
    print("Total Tasks:", len(tasks))
    print("Successful:", success)
    print("Failed:", failed)

    if success + failed == len(tasks):
        print("Integration Test: PASSED")
    else:
        print("Integration Test: FAILED")
