import pytest
import torch
from safetensors.torch import save_file

from model_loading.worker_weights import WorkerWeights


distribution = pytest.importorskip('tensor_parallelism.day3.tensor_distribution')


def test_loader_partitions_match_member4_distribution(tmp_path):
    tensor = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    path = tmp_path / 'model.safetensors'
    save_file({'weight': tensor}, str(path))
    for dim, count in [(0, 3), (1, 3), (0, 7)]:
        expected = distribution.distribute_tensor(tensor, workers=count, dim=dim)
        actual = {}
        for rank in range(count):
            store = WorkerWeights()
            store.load(str(path), 'weight', rank, count, dim)
            actual[f'worker_{rank + 1}'] = store.get('weight')
        assert all(torch.equal(actual[name], part) for name, part in expected.items())
        assert torch.equal(distribution.reconstruct_tensor(actual, dim=dim), tensor)
