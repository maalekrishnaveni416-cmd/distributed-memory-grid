
from multiprocessing import Process, Queue
from worker import worker_process


if __name__ == "__main__":

    task_queue = Queue()
    result_queue = Queue()

    worker = Process(
        target=worker_process,
        args=(task_queue, result_queue)
    )

    worker.start()

    task_queue.put("Python Assignment")

    task_queue.put(None)

    result = result_queue.get()

    print("Master received:", result)

    worker.join()
