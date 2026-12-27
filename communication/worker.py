

def worker_process(task_queue, result_queue):
    weights = None
    while True:

        task = task_queue.get()

        if task is None:
            break

        try:
            if isinstance(task, dict) and task.get("operation") in ("qwen_attention", "qwen_mlp"):
                if weights is None:
                    raise ValueError("weights have not been loaded")
                from model_loading.qwen_forward import worker_forward
                result = worker_forward(weights, task)
                result_queue.put({"task": task, "status": "Success", "result": result})
                continue

            print("Worker received:", task)

            if isinstance(task, dict) and task.get("operation") in ("load_partition", "load_replicated", "get_partition"):
                from model_loading.worker_weights import WorkerWeights
                if weights is None:
                    weights = WorkerWeights()
                if task["operation"] == "load_partition":
                    result = weights.load(
                        task["source"], task["name"], task["rank"], task["workers"],
                        task.get("dim", 0), revision=task.get("revision"),
                        local_files_only=task.get("local_files_only", False),
                    )
                elif task["operation"] == "load_replicated":
                    result = weights.load_replicated(
                        task["source"], task["name"], task["rank"], task["workers"],
                        revision=task.get("revision"),
                        local_files_only=task.get("local_files_only", False),
                    )
                else:
                    result = weights.get(task["name"])
                result_queue.put({"task": task, "status": "Success", "result": result})
                continue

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
