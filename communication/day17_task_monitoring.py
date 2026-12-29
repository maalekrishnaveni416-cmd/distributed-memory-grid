
import time
from multiprocessing import Process, Queue


def worker(worker_id, task_queue, result_queue):

    while True:
        task = task_queue.get()

        if task is None:
            break

        print(f"Worker {worker_id} processing: {task}")

        time.sleep(1)

        # Send task result to Master
        result_queue.put({
            "task": task,
            "worker_id": worker_id,
            "status": "Success"
        })

        print(f"Worker {worker_id} completed: {task}")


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

    # Start 3 workers
    for i in range(3):
        process = Process(
            target=worker,
            args=(i + 1, task_queue, result_queue)
        )

        workers.append(process)
        process.start()

    # Send tasks
    for task in tasks:
        task_queue.put(task)

    # Send stop signals
    for i in range(3):
        task_queue.put(None)

    # Wait for workers
    for process in workers:
        process.join()

    # Collect results
    results = []

    for i in range(len(tasks)):
        results.append(result_queue.get())

    # Display monitoring report
    print("\n===== DAY 17 TASK MONITORING REPORT =====")

    for result in results:
        print("Task:", result["task"])
        print("Worker ID:", result["worker_id"])
        print("Status:", result["status"])
        print("-------------------------")

    successful = sum(
        1 for result in results
        if result["status"] == "Success"
    )

    print("Total Tasks:", len(tasks))
    print("Successful Tasks:", successful)
    print("Failed Tasks:", len(tasks) - successful)
    print("Monitoring: Completed")
