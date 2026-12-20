

def process_task(task):
    print("Worker received:", task)

    result = "Task completed successfully"

    return result


def worker_process(task_queue, result_queue):

    while True:
        task = task_queue.get()

        if task is None:
            break

        result = process_task(task)

        result_queue.put(result)
