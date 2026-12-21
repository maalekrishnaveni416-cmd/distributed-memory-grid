import multiprocessing
import pytest
import torch
from safetensors.torch import save_file

from communication.worker import worker_process
from model_loading.worker_weights import WorkerWeights


@pytest.fixture
def checkpoint(tmp_path):
    original = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    path = tmp_path / 'model.safetensors'
    save_file({'weight': original}, str(path))
    return path, original


@pytest.mark.parametrize('axis,world_size', [(0, 3), (1, 2)])
def test_partitions_reconstruct_weight(checkpoint, axis, world_size):
    path, original = checkpoint
    workers = [WorkerWeights(path) for _ in range(world_size)]
    metadata = [worker.load_partition('weight', rank, world_size, axis)
                for rank, worker in enumerate(workers)]
    assert metadata[0]['start'] == 0
    assert metadata[-1]['stop'] == original.shape[axis]
    assert torch.equal(torch.cat([worker.tensors['weight'] for worker in workers], dim=axis), original)
    assert all(worker.tensors['weight'].device.type == 'cpu' for worker in workers)


def test_invalid_assignments_do_not_replace_loaded_weight(checkpoint):
    path, _ = checkpoint
    worker = WorkerWeights(path)
    worker.load_partition('weight', 0, 2)
    previous = worker.tensors['weight']
    for rank, size, axis in [(2, 2, 0), (0, 6, 0), (0, 2, 2), (True, 2, 0)]:
        with pytest.raises(ValueError):
            worker.load_partition('weight', rank, size, axis)
    with pytest.raises(KeyError):
        worker.load_partition('missing', 0, 1)
    assert worker.tensors['weight'] is previous


def test_worker_accepts_partition_task_and_legacy_task(checkpoint):
    path, _ = checkpoint
    ctx = multiprocessing.get_context('spawn')
    tasks, results = ctx.Queue(), ctx.Queue()
    process = ctx.Process(target=worker_process, args=(tasks, results))
    process.start()
    try:
        tasks.put({'operation': 'load_partition', 'source': str(path), 'name': 'weight',
                   'rank': 1, 'world_size': 2})
        tasks.put({'operation': 'load_partition', 'source': str(path), 'name': 'missing',
                   'rank': 0, 'world_size': 1})
        tasks.put('ordinary task')
        tasks.put(None)
        loaded = results.get(timeout=30)
        assert loaded['status'] == 'loaded'
        assert loaded['partition']['shape'] == [2, 4]
        assert results.get(timeout=30)['status'] == 'error'
        assert results.get(timeout=30) == 'Task completed successfully'
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        tasks.close()
        results.close()
