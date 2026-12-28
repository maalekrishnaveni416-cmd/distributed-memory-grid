import multiprocessing

import pytest
import torch
from safetensors.torch import save_file

from communication.worker import worker_process
from model_loading.worker_weights import WorkerWeights


@pytest.fixture
def checkpoint(tmp_path):
    tensor = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    path = tmp_path / 'model.safetensors'
    save_file({'weight': tensor}, str(path))
    return str(path), tensor


@pytest.mark.parametrize('dim,workers', [(0, 3), (1, 3), (-1, 2), (0, 7)])
def test_partition_matches_torch_tensor_split(checkpoint, dim, workers):
    path, original = checkpoint
    expected = torch.tensor_split(original, workers, dim=dim)
    for rank in range(workers):
        store = WorkerWeights()
        metadata = store.load(path, 'weight', rank, workers, dim)
        assert torch.equal(store.get('weight'), expected[rank])
        assert metadata['shape'] == list(expected[rank].shape)


def test_invalid_assignment_preserves_existing_partition(checkpoint):
    path, original = checkpoint
    store = WorkerWeights()
    store.load(path, 'weight', 0, 1)
    for rank, workers, dim in [(2, 2, 0), (0, 0, 0), (0, 1, 2), (True, 2, 0)]:
        with pytest.raises(ValueError):
            store.load(path, 'weight', rank, workers, dim)
    with pytest.raises(KeyError):
        store.load(path, 'missing', 0, 1)
    assert torch.equal(store.get('weight'), original)


def test_worker_partition_owns_its_storage(monkeypatch):
    source_tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    class ViewLoader:
        def __init__(self, *args, **kwargs):
            pass

        def tensor_shape(self, name):
            return tuple(source_tensor.shape)

        def get_slice(self, name, selection):
            return source_tensor[selection]

    monkeypatch.setattr('model_loading.worker_weights.SafeTensorLoader', ViewLoader)
    store = WorkerWeights()
    store.load('checkpoint', 'partition', 0, 2)
    store.load_replicated('checkpoint', 'replica', 0, 2)
    expected_partition = source_tensor[:2].clone()
    expected_replica = source_tensor.clone()
    source_tensor.zero_()
    assert torch.equal(store.get('partition'), expected_partition)
    assert torch.equal(store.get('replica'), expected_replica)


def test_worker_loads_retains_and_returns_partition(checkpoint):
    path, original = checkpoint
    ctx = multiprocessing.get_context('spawn')
    tasks = ctx.Queue()
    results = ctx.Queue()
    process = ctx.Process(target=worker_process, args=(tasks, results))
    process.start()
    try:
        load = {'operation': 'load_partition', 'source': path, 'name': 'weight',
                'rank': 1, 'workers': 3, 'dim': 0}
        tasks.put(load)
        response = results.get(timeout=30)
        assert response['status'] == 'Success'
        assert response['result']['shape'] == [2, 4]
        tasks.put({'operation': 'get_partition', 'name': 'weight'})
        response = results.get(timeout=30)
        assert response['status'] == 'Success'
        assert torch.equal(response['result'], torch.tensor_split(original, 3)[1])
        tasks.put({'operation': 'get_partition', 'name': 'missing'})
        assert results.get(timeout=30)['status'] == 'Failed'
        tasks.put('ordinary task')
        assert results.get(timeout=30)['result'] == 'Task completed successfully'
        tasks.put(None)
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        tasks.close()
        results.close()
