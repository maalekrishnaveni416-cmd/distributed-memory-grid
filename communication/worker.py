

def process_task(task):
    print("Worker received:", task)

    result = "Task completed successfully"

    return result


def worker_process(task_queue, result_queue):
    weights = None
    checkpoint = None
    while True:
        task = task_queue.get()

        if task is None:
            break

        if isinstance(task, dict) and task.get("operation") == "load_partition":
            try:
                from model_loading.worker_weights import WorkerWeights
                source = task["source"]
                options = (source, task.get("revision"), task.get("local_files_only", False))
                if weights is None or checkpoint != options:
                    weights = WorkerWeights(source, revision=task.get("revision"),
                                            local_files_only=task.get("local_files_only", False))
                    checkpoint = options
                result = weights.load_partition(task["name"], task["rank"],
                                                task["world_size"], task.get("axis", 0))
                result = {"status": "loaded", "partition": result}
            except Exception as exc:
                result = {"status": "error", "error": str(exc)}
        else:
            result = process_task(task)

        result_queue.put(result)
