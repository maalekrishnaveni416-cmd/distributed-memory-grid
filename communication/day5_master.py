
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

    # Create 3 workers
    for i in range(3):
        worker = Process(
            target=worker_process,
            args=(task_queue, result_queue)
        )

        workers.append(worker)
        worker.start()

    # Send tasks to the queue
    for task in tasks:
        task_queue.put(task)

    # Stop all workers
    for i in range(3):
        task_queue.put(None)

    # Collect results
    for i in range(len(tasks)):
        result = result_queue.get()
        print("Master received:", result)

    # Wait for workers
    for worker in workers:
        worker.join()

    print("All tasks completed!")
