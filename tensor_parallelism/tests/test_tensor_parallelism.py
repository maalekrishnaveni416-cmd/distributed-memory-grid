import torch

from tensor_parallelism.day1.basic_tensors import basic_operations, create_1d_tensor, create_2d_tensor, create_3d_tensor, tensor_details
from tensor_parallelism.day2.tensor_splitting import no_data_lost, split_1d_tensor, split_2d_by_columns, split_2d_by_rows
from tensor_parallelism.day3.tensor_distribution import distribute_tensor, reconstruct_tensor


def test_tensor_creation_and_details():
    assert create_1d_tensor().shape == (4,)
    assert create_2d_tensor().shape == (2, 3)
    assert create_3d_tensor().shape == (2, 2, 2)
    assert tensor_details(create_2d_tensor()) == {"shape": (2, 3), "dimensions": 2, "dtype": torch.float32}


def test_basic_operations():
    tensor = create_1d_tensor()
    results = basic_operations(tensor)
    assert torch.equal(results["plus_one"], torch.tensor([2, 3, 4, 5], dtype=torch.float32))
    assert torch.equal(results["times_two"], tensor * 2)
    assert results["sum"].item() == 10


def test_1d_split_keeps_all_values():
    original = torch.arange(8)
    pieces = split_1d_tensor(original, parts=3)
    assert [piece.numel() for piece in pieces] == [3, 3, 2]
    assert no_data_lost(original, pieces, dim=0)


def test_2d_row_and_column_splits_keep_all_values():
    original = torch.arange(12).reshape(3, 4)
    assert no_data_lost(original, split_2d_by_rows(original, parts=2), dim=0)
    assert no_data_lost(original, split_2d_by_columns(original, parts=2), dim=1)


def test_distribution_and_reconstruction():
    original = torch.arange(18).reshape(6, 3)
    assignments = distribute_tensor(original, workers=3)
    assert list(assignments) == ["worker_1", "worker_2", "worker_3"]
    assert all(chunk.shape == (2, 3) for chunk in assignments.values())
    assert torch.equal(reconstruct_tensor(assignments), original)


def test_distribution_can_handle_more_workers_than_rows():
    original = torch.arange(6).reshape(2, 3)
    assignments = distribute_tensor(original, workers=4)
    assert torch.equal(reconstruct_tensor(assignments), original)
