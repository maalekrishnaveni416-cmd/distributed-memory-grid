"""Load planned weight assignments into persistent local queue workers."""
import multiprocessing
from pathlib import Path
from queue import Empty

from communication.worker import worker_process
from .loader import SafeTensorLoader
from .qwen_plan import WeightAssignment


class WorkerLoadError(RuntimeError):
    pass


class LocalWeightWorkers:
    """Own one task and result queue per rank for local demonstrations."""

    def __init__(self, workers: int, timeout: float = 60):
        if type(workers) is not int or workers < 1:
            raise ValueError('workers must be a positive integer')
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError('timeout must be positive')
        self.workers = workers
        self.timeout = timeout
        self._ctx = multiprocessing.get_context('spawn')
        self._channels = []
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError('worker group cannot be started twice')
        self._entered = True
        try:
            for _ in range(self.workers):
                tasks = self._ctx.Queue()
                results = self._ctx.Queue()
                process = self._ctx.Process(target=worker_process, args=(tasks, results))
                self._channels.append((tasks, results, process))
                process.start()
        except BaseException:
            self.close()
            raise
        return self

    def _request(self, rank, task):
        if not self._channels:
            raise RuntimeError('worker group is not running')
        tasks, results, process = self._channels[rank]
        if not process.is_alive():
            raise WorkerLoadError(f'worker {rank} is not running')
        tasks.put(task)
        try:
            response = results.get(timeout=self.timeout)
        except Empty as exc:
            self.close()
            raise WorkerLoadError(f'worker {rank} did not respond') from exc
        if not isinstance(response, dict) or response.get('task') != task:
            self.close()
            raise WorkerLoadError(f'worker {rank} returned a mismatched response')
        if response.get('status') != 'Success':
            self.close()
            raise WorkerLoadError(f'worker {rank} failed: {response.get("result")}')
        return response['result']

    def load(self, source, plan):
        """Load the selected plan on all ranks from a pinned local checkpoint."""
        if not isinstance(source, str) or not source:
            raise ValueError('source must be a nonempty checkpoint path')
        source = str(Path(source).resolve(strict=True))
        plan = tuple(plan)
        if not plan or any(not isinstance(item, WeightAssignment) or item.workers != self.workers
                           for item in plan):
            raise ValueError('plan must match the running worker count')
        if len({item.name for item in plan}) != len(plan):
            raise ValueError('plan contains duplicate tensor names')
        checkpoint = SafeTensorLoader(source)
        for item in plan:
            if checkpoint.tensor_shape(item.name) != item.shape:
                raise ValueError(f'checkpoint shape changed for {item.name}')
        results = {}
        for assignment in plan:
            entries = []
            for rank in range(self.workers):
                task = {'operation': 'load_replicated' if assignment.dim is None else 'load_partition',
                        'source': source, 'name': assignment.name, 'rank': rank,
                        'workers': self.workers, 'local_files_only': True}
                if assignment.dim is not None:
                    task['dim'] = assignment.dim
                entries.append(self._request(rank, task))
            results[assignment.name] = entries
        return results

    def get(self, name):
        """Fetch the same named weight from every live worker for verification."""
        return {f'worker_{rank + 1}': self._request(rank, {'operation': 'get_partition', 'name': name})
                for rank in range(self.workers)}

    def close(self):
        channels, self._channels = self._channels, []
        for tasks, _, process in channels:
            if process.pid is not None and process.is_alive():
                tasks.put(None)
        for tasks, results, process in channels:
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
            for channel in (tasks, results):
                channel.cancel_join_thread()
                channel.close()

    def __exit__(self, exc_type, exc, tb):
        self.close()
