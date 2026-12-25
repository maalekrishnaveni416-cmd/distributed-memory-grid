"""Small examples for creating and inspecting PyTorch tensors."""

import torch


def create_1d_tensor() -> torch.Tensor:
    """Create a one-dimensional tensor containing four numbers."""
    return torch.tensor([1, 2, 3, 4], dtype=torch.float32)


def create_2d_tensor() -> torch.Tensor:
    """Create a two-dimensional tensor with two rows and three columns."""
    return torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)


def create_3d_tensor() -> torch.Tensor:
    """Create a small three-dimensional tensor."""
    return torch.tensor(
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=torch.float32
    )


def tensor_details(tensor: torch.Tensor) -> dict[str, object]:
    """Return the common properties beginners should inspect."""
    return {
        "shape": tuple(tensor.shape),
        "dimensions": tensor.dim(),
        "dtype": tensor.dtype,
    }


def basic_operations(tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    """Show addition, multiplication, and the sum of a tensor."""
    return {"plus_one": tensor + 1, "times_two": tensor * 2, "sum": tensor.sum()}


def main() -> None:
    """Print examples when this file is run directly."""
    # Print the shape, number of dimensions, and data type for each example.
    examples = (
        ("1D", create_1d_tensor()),
        ("2D", create_2d_tensor()),
        ("3D", create_3d_tensor()),
    )
    for name, tensor in examples:
        print(f"{name} tensor:\n{tensor}")
        print(tensor_details(tensor))
        print()

    # These operations create new tensors and leave the original unchanged.
    print("Basic operations on the 1D tensor:")
    for name, result in basic_operations(create_1d_tensor()).items():
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()
