
from multiprocessing import Process, Queue
from worker import worker_process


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

    # Task counters
    completed = 0
    failed = 0

    total_tasks = len(tasks)

    # Create 3 workers
    for i in range(3):

        worker = Process(
            target=worker_process,
            args=(task_queue, result_queue)
        )

        workers.append(worker)
        worker.start()

    # Send tasks to workers
    for task in tasks:
        task_queue.put(task)

    # Stop workers
    for i in range(3):
        task_queue.put(None)

    print("\n--- TASK MONITORING ---")

    # Collect and monitor results
    for i in range(total_tasks):

        result = result_queue.get()

        print("\nTask:", result["task"])
        print("Status:", result["status"])

        if result["status"] == "Success":
            completed += 1
        else:
            failed += 1

        pending = total_tasks - completed - failed

        print("Completed:", completed)
        print("Failed:", failed)
        print("Pending:", pending)

    # Wait for workers
    for worker in workers:
        worker.join()

    # Final report
    print("\n===== FINAL PROJECT REPORT =====")

    print("Total Tasks:", total_tasks)
    print("Completed Tasks:", completed)
    print("Failed Tasks:", failed)
    print("Pending Tasks:", 0)

    print("\nAll tasks processed!")
