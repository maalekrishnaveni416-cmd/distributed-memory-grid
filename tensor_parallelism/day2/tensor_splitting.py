"""Examples of splitting tensors along rows and columns."""

import torch


def split_1d_tensor(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 1D tensor into the requested number of pieces."""
    return list(torch.tensor_split(tensor, parts, dim=0))


def split_2d_by_rows(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 2D tensor horizontally, keeping complete rows together."""
    return list(torch.tensor_split(tensor, parts, dim=0))


def split_2d_by_columns(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 2D tensor vertically, keeping complete columns together."""
    return list(torch.tensor_split(tensor, parts, dim=1))


def reconstruct(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
    """Join pieces back together along the dimension that was split."""
    return torch.cat(parts, dim=dim)


def no_data_lost(original: torch.Tensor, parts: list[torch.Tensor], dim: int) -> bool:
    """Check that joining the pieces produces the original tensor."""
    return torch.equal(original, reconstruct(parts, dim))


def show_parts(title: str, parts: list[torch.Tensor]) -> None:
    """Print each piece with a simple part number."""
    print(title)
    for index, part in enumerate(parts, start=1):
        print(f"Part {index}:\n{part}")


def main() -> None:
    """Print splitting examples when this file is run directly."""
    one_d = torch.arange(1, 9)
    one_d_parts = split_1d_tensor(one_d, parts=2)
    show_parts("1D split:", one_d_parts)
    print("No data lost:", no_data_lost(one_d, one_d_parts, dim=0))

    two_d = torch.arange(1, 13).reshape(3, 4)
    row_parts = split_2d_by_rows(two_d, parts=2)
    column_parts = split_2d_by_columns(two_d, parts=2)
    show_parts("2D split by rows:", row_parts)
    print("No row data lost:", no_data_lost(two_d, row_parts, dim=0))
    show_parts("2D split by columns:", column_parts)
    print("No column data lost:", no_data_lost(two_d, column_parts, dim=1))


if __name__ == "__main__":
    main()
