"""Local queue-based communication prototype using Member 2's worker.

One worker process handles one task. A real inference coordinator can replace
this adapter once the shared interface is available.
"""
import multiprocessing
from queue import Empty
from threading import BoundedSemaphore


class WorkerUnavailable(RuntimeError):
    pass


class WorkerBusy(RuntimeError):
    pass


class WorkerTimeout(RuntimeError):
    pass


class WorkerFailure(RuntimeError):
    pass


# Limit process creation in a single API server process.
_slot = BoundedSemaphore(1)


def _load_worker():
    try:
        from communication.worker import worker_process
    except ImportError as exc:
        raise WorkerUnavailable("Communication module is unavailable") from exc
    return worker_process


def normalize_worker_result(result: object, prompt: str) -> str:
    """Accept the merged worker's string and the pending structured result.

    The structured protocol must correlate the task, explicitly report success,
    and contain a text result. Failed or invalid replies become API errors.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict) and result.get("task") == prompt:
        status = result.get("status")
        if status == "Failed":
            raise WorkerFailure("Worker reported task failure")
        if status == "Success" and isinstance(result.get("result"), str):
            return result["result"]
    raise WorkerFailure("Worker returned an invalid or mismatched result")


def submit_worker_task(prompt: str, timeout: float = 10.0) -> str:
    """Return the current worker's acknowledgement through a private queue."""
    if not _slot.acquire(blocking=False):
        raise WorkerBusy("The local worker is busy")
    try:
        target = _load_worker()
        ctx = multiprocessing.get_context("spawn")
        tasks = ctx.Queue()
        results = ctx.Queue()
        worker = ctx.Process(target=target, args=(tasks, results))
        started = False
        try:
            worker.start()
            started = True
            tasks.put(prompt)
            tasks.put(None)
            try:
                result = results.get(timeout=timeout)
            except Empty as exc:
                if worker.exitcode not in (None, 0):
                    raise WorkerFailure("Worker exited unexpectedly") from exc
                raise WorkerTimeout("Worker did not respond in time") from exc
            worker.join(timeout=2)
            if worker.exitcode != 0:
                raise WorkerFailure("Worker failed to stop cleanly")
            return normalize_worker_result(result, prompt)
        except (OSError, RuntimeError) as exc:
            if isinstance(exc, (WorkerTimeout, WorkerFailure)):
                raise
            raise WorkerFailure("Worker process failed") from exc
        finally:
            if started:
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=2)
                    if worker.is_alive():
                        worker.kill()
                        worker.join()
                else:
                    worker.join()
                worker.close()
            # Avoid waiting for a feeder thread if the worker stopped early.
            for channel in (tasks, results):
                channel.cancel_join_thread()
                channel.close()
    finally:
        _slot.release()
