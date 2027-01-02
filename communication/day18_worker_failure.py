import time
from multiprocessing import Process


def worker(worker_id):
    print(f"Worker {worker_id} started")

    time.sleep(2)

    print(f"Worker {worker_id} completed")


if __name__ == "__main__":

    workers = []

    # Create 3 workers
    for i in range(3):
        p = Process(target=worker, args=(i + 1,))
        workers.append(p)
        p.start()

    # Monitor workers
    for p in workers:
        print(
            f"Worker {p.pid} Running: {p.is_alive()}"
        )

    # Wait for workers
    for p in workers:
        p.join()

    # Final status
    print("\n===== WORKER STATUS REPORT =====")

    for p in workers:
        print("Worker ID:", p.pid)
        print("Exit Code:", p.exitcode)

        if p.exitcode == 0:
            print("Status: Completed")
        else:
            print("Status: Failed")

    print("Monitoring Completed")