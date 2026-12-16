
def process_task(task):
    print("Worker received:", task)

    result = "Task completed successfully"

    return result


# Master sends a task
task = "Python Assignment"

# Worker processes the task
answer = process_task(task)

# Master receives the result
print("Master received:", answer)
