

def worker_process(task_queue, result_queue):

    while True:

        task = task_queue.get()

        if task is None:
            break

        try:
            print("Worker received:", task)

            # Simulate task processing
            if task == "Machine Learning":
                raise ValueError("Task processing failed")

            result = "Task completed successfully"

            result_queue.put({
                "task": task,
                "status": "Success",
                "result": result
            })

        except Exception as error:

            result_queue.put({
                "task": task,
                "status": "Failed",
                "result": str(error)
            })
