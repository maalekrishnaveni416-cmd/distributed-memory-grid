from multiprocessing import Process, Queue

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

    for i in range(3):
        p = Process(
            target=worker,
            args=(i + 1, task_queue, result_queue)
        )
        workers.append(p)
        p.start()

    for task in tasks:
        task_queue.put(task)

    for i in range(3):
        task_queue.put(None)

    for i in range(len(tasks)):
        result = result_queue.get()
        print("\nTask:", result["task"])
        print("Status:", result["status"])

        if result["status"] == "Failed":
            print("Error:", result["error"])

    for p in workers:
        p.join()

    print("\nAll tasks processed!")