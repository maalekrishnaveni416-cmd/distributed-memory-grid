"""Beginner-friendly examples of splitting tensors into smaller pieces.

``torch.chunk`` answers the question "how many pieces do I want?" while
``torch.split`` answers the question "how large should each piece be?".
Both functions keep the values in their original order.
"""

import torch


def split_1d_tensor(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 1D tensor into approximately ``parts`` pieces with ``chunk``.

    ``torch.chunk`` tries to create the requested number of chunks. If the
    length is not divisible by ``parts``, the chunks can have different
    lengths. For example, eight values split into three chunks become
    lengths 3, 3, and 2.
    """
    if tensor.dim() != 1:
        raise ValueError("split_1d_tensor expects a 1D tensor")
    if parts < 1:
        raise ValueError("parts must be at least 1")
    return list(torch.chunk(tensor, parts, dim=0))


def split_1d_by_chunk_size(
    tensor: torch.Tensor, chunk_size: int = 2
) -> list[torch.Tensor]:
    """Split a 1D tensor into pieces with at most ``chunk_size`` values.

    ``torch.split`` uses a size, rather than a requested number of pieces. The
    final piece may be smaller when the tensor length is not divisible by the
    chosen size.
    """
    if tensor.dim() != 1:
        raise ValueError("split_1d_by_chunk_size expects a 1D tensor")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    return list(torch.split(tensor, chunk_size, dim=0))


def split_2d_by_rows(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 2D tensor by rows using ``torch.chunk``."""
    if tensor.dim() != 2:
        raise ValueError("split_2d_by_rows expects a 2D tensor")
    if parts < 1:
        raise ValueError("parts must be at least 1")
    return list(torch.chunk(tensor, parts, dim=0))


def split_2d_by_columns(tensor: torch.Tensor, parts: int = 2) -> list[torch.Tensor]:
    """Split a 2D tensor by columns using ``torch.chunk``."""
    if tensor.dim() != 2:
        raise ValueError("split_2d_by_columns expects a 2D tensor")
    if parts < 1:
        raise ValueError("parts must be at least 1")
    return list(torch.chunk(tensor, parts, dim=1))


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

    # With chunk(), we choose the number of pieces.
    one_d_parts = split_1d_tensor(one_d, parts=3)
    show_parts("1D split with torch.chunk(parts=3):", one_d_parts)
    print("No data lost:", no_data_lost(one_d, one_d_parts, dim=0))

    # With split(), we choose the maximum number of values in each piece.
    one_d_size_parts = split_1d_by_chunk_size(one_d, chunk_size=3)
    show_parts("1D split with torch.split(chunk_size=3):", one_d_size_parts)
    print("No data lost:", no_data_lost(one_d, one_d_size_parts, dim=0))

    two_d = torch.arange(1, 13).reshape(3, 4)
    row_parts = split_2d_by_rows(two_d, parts=2)
    column_parts = split_2d_by_columns(two_d, parts=2)
    show_parts("2D split by rows with torch.chunk:", row_parts)
    print("No row data lost:", no_data_lost(two_d, row_parts, dim=0))
    show_parts("2D split by columns with torch.chunk:", column_parts)
    print("No column data lost:", no_data_lost(two_d, column_parts, dim=1))


if __name__ == "__main__":
    main()
