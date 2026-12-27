import pytest
import torch

from tensor_parallelism.day1.basic_tensors import basic_operations, create_1d_tensor, create_2d_tensor, create_3d_tensor, tensor_details
from tensor_parallelism.day2.tensor_splitting import (
    no_data_lost,
    split_1d_by_chunk_size,
    split_1d_tensor,
    split_2d_by_columns,
    split_2d_by_rows,
)
from tensor_parallelism.day3.tensor_distribution import (
    distribute_tensor,
    distribution_is_valid,
    reconstruct_tensor,
)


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


def test_1d_split_with_torch_split_uses_chunk_size():
    original = torch.arange(1, 9)
    pieces = split_1d_by_chunk_size(original, chunk_size=3)
    assert [piece.tolist() for piece in pieces] == [[1, 2, 3], [4, 5, 6], [7, 8]]
    assert no_data_lost(original, pieces, dim=0)


def test_2d_splits_have_expected_shapes_and_preserve_values():
    original = torch.arange(1, 13).reshape(3, 4)
    row_pieces = split_2d_by_rows(original, parts=2)
    column_pieces = split_2d_by_columns(original, parts=2)

    assert [tuple(piece.shape) for piece in row_pieces] == [(2, 4), (1, 4)]
    assert [tuple(piece.shape) for piece in column_pieces] == [(3, 2), (3, 2)]
    assert no_data_lost(original, row_pieces, dim=0)
    assert no_data_lost(original, column_pieces, dim=1)


def test_split_rejects_invalid_dimensions_and_sizes():
    with pytest.raises(ValueError, match="1D"):
        split_1d_tensor(torch.ones(2, 2))
    with pytest.raises(ValueError, match="at least 1"):
        split_1d_tensor(torch.ones(2), parts=0)
    with pytest.raises(ValueError, match="chunk_size"):
        split_1d_by_chunk_size(torch.ones(2), chunk_size=0)


def test_2d_row_and_column_splits_keep_all_values():
    original = torch.arange(12).reshape(3, 4)
    assert no_data_lost(original, split_2d_by_rows(original, parts=2), dim=0)
    assert no_data_lost(original, split_2d_by_columns(original, parts=2), dim=1)


def test_distribution_and_reconstruction():
    original = torch.arange(18).reshape(6, 3)
    assignments = distribute_tensor(original, workers=3)
    assert list(assignments) == ["worker_1", "worker_2", "worker_3"]
    assert all(chunk.shape == (2, 3) for chunk in assignments.values())
    assert [chunk.tolist() for chunk in assignments.values()] == [
        [[0, 1, 2], [3, 4, 5]],
        [[6, 7, 8], [9, 10, 11]],
        [[12, 13, 14], [15, 16, 17]],
    ]
    assert distribution_is_valid(original, assignments)
    assert torch.equal(reconstruct_tensor(assignments), original)


def test_distribution_can_handle_more_workers_than_rows():
    original = torch.arange(6).reshape(2, 3)
    assignments = distribute_tensor(original, workers=4)
    assert len(assignments) == 4
    assert sum(chunk.numel() for chunk in assignments.values()) == original.numel()
    assert distribution_is_valid(original, assignments)
    assert torch.equal(reconstruct_tensor(assignments), original)


def test_distribution_by_columns_preserves_an_uneven_2d_tensor():
    original = torch.arange(15).reshape(3, 5)
    assignments = distribute_tensor(original, workers=3, dim=1)

    assert [tuple(chunk.shape) for chunk in assignments.values()] == [(3, 2), (3, 2), (3, 1)]
    assert distribution_is_valid(original, assignments, dim=1)
    assert torch.equal(reconstruct_tensor(assignments, dim=1), original)


def test_distribution_supports_negative_dimensions_for_3d_tensors():
    original = torch.arange(24).reshape(2, 3, 4)
    assignments = distribute_tensor(original, workers=3, dim=-1)

    assert [tuple(chunk.shape) for chunk in assignments.values()] == [(2, 3, 2), (2, 3, 1), (2, 3, 1)]
    assert distribution_is_valid(original, assignments, dim=-1)
    assert torch.equal(reconstruct_tensor(assignments, dim=-1), original)


def test_distribution_rejects_invalid_workers_and_empty_input():
    original = torch.arange(6).reshape(2, 3)
    with pytest.raises(ValueError, match="at least 1"):
        distribute_tensor(original, workers=0)
    with pytest.raises(ValueError, match="at least 1"):
        distribute_tensor(original, workers=True)
    with pytest.raises(ValueError, match="must not be empty"):
        distribute_tensor(torch.empty(0, 3), workers=3)
    with pytest.raises(ValueError, match="at least one dimension"):
        distribute_tensor(torch.tensor(1), workers=3)


def test_distribution_and_reconstruction_reject_invalid_dimensions():
    original = torch.arange(6).reshape(2, 3)
    with pytest.raises(ValueError, match="dim must be an integer"):
        distribute_tensor(original, dim=True)
    with pytest.raises(ValueError, match="between -2 and 1"):
        distribute_tensor(original, dim=2)
    assignments = distribute_tensor(original)
    with pytest.raises(ValueError, match="between -2 and 1"):
        reconstruct_tensor(assignments, dim=-3)
    assert not distribution_is_valid(original, assignments, dim=2)


def test_reconstruction_rejects_empty_assignments():
    with pytest.raises(ValueError, match="must not be empty"):
        reconstruct_tensor({})


def test_reconstruction_rejects_invalid_worker_names_and_gaps():
    chunks = {"worker_1": torch.tensor([[1, 2]]), "worker_3": torch.tensor([[3, 4]])}
    with pytest.raises(ValueError, match="consecutive"):
        reconstruct_tensor(chunks)
    with pytest.raises(ValueError, match="format"):
        reconstruct_tensor({"first_worker": torch.tensor([[1, 2]])})
    assert not distribution_is_valid(torch.tensor([[1, 2]]), {"worker_2": torch.tensor([[1, 2]])})


def test_reconstruction_rejects_non_tensor_assignments():
    with pytest.raises(TypeError, match="torch.Tensor"):
        reconstruct_tensor({"worker_1": "not a tensor"})
