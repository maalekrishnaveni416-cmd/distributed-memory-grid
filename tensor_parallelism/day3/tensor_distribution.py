"""A simple CPU simulation of distributing tensor chunks to workers.

The workers in this example are dictionary entries in one Python process.
They are not real processes or computers, so this demonstrates the data flow
without networking, CUDA, or distributed-inference infrastructure.
"""

import torch


def _validate_dimension(tensor: torch.Tensor, dim: int) -> int:
    """Validate ``dim`` and return its non-negative equivalent.

    PyTorch allows negative dimensions, such as ``-1`` for the last dimension.
    Normalising one here makes distribution and reconstruction use the same
    clear rules.
    """
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ValueError("dim must be an integer")
    if not -tensor.dim() <= dim < tensor.dim():
        raise ValueError(
            f"dim must be between {-tensor.dim()} and {tensor.dim() - 1} "
            f"for a {tensor.dim()}D tensor"
        )
    return dim % tensor.dim()


def distribute_tensor(
    tensor: torch.Tensor, workers: int = 3, dim: int = 0
) -> dict[str, torch.Tensor]:
    """Split a tensor along ``dim`` and assign each chunk to a named worker.

    ``torch.tensor_split`` always returns exactly ``workers`` chunks, so every
    simulated worker receives one assignment even when there are more workers
    than values along the selected dimension. Empty tensors are rejected
    because there is no useful data to distribute. ``dim=0`` keeps the Day 3
    row-based behavior; use ``dim=1`` to distribute a matrix by columns.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be at least 1")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.dim() == 0:
        raise ValueError("tensor must have at least one dimension")
    if tensor.numel() == 0:
        raise ValueError("tensor must not be empty")

    dim = _validate_dimension(tensor, dim)
    chunks = torch.tensor_split(tensor, workers, dim=dim)
    return {f"worker_{index}": chunk for index, chunk in enumerate(chunks, start=1)}


def reconstruct_tensor(assignments: dict[str, torch.Tensor], dim: int = 0) -> torch.Tensor:
    """Reassemble worker chunks in worker-number order along ``dim``.

    Assignment names must be consecutive (``worker_1``, ``worker_2``, and so
    on). This makes a missing worker visible instead of guessing its position.
    """
    if not assignments:
        raise ValueError("assignments must not be empty")

    numbered_chunks: list[tuple[int, torch.Tensor]] = []
    for worker, chunk in assignments.items():
        if not isinstance(worker, str) or not worker.startswith("worker_"):
            raise ValueError("worker names must use the format 'worker_<number>'")
        worker_number_text = worker.removeprefix("worker_")
        if not worker_number_text.isdecimal() or int(worker_number_text) < 1:
            raise ValueError("worker numbers must be positive integers")
        if not isinstance(chunk, torch.Tensor):
            raise TypeError("each worker assignment must be a torch.Tensor")
        numbered_chunks.append((int(worker_number_text), chunk))

    numbered_chunks.sort(key=lambda item: item[0])
    worker_numbers = [number for number, _ in numbered_chunks]
    expected_numbers = list(range(1, len(numbered_chunks) + 1))
    if worker_numbers != expected_numbers:
        raise ValueError("worker numbers must be consecutive starting at 1")

    dim = _validate_dimension(numbered_chunks[0][1], dim)
    return torch.cat([chunk for _, chunk in numbered_chunks], dim=dim)


def distribution_is_valid(
    original: torch.Tensor, assignments: dict[str, torch.Tensor], dim: int = 0
) -> bool:
    """Return whether assignments preserve every original tensor element.

    The element-count check catches missing or extra values. The equality
    check also confirms that worker order and tensor contents reconstruct the
    original tensor exactly.
    """
    if not assignments:
        return False
    if not isinstance(original, torch.Tensor):
        return False
    if not all(isinstance(chunk, torch.Tensor) for chunk in assignments.values()):
        return False
    try:
        _validate_dimension(original, dim)
    except ValueError:
        return False
    assigned_elements = sum(chunk.numel() for chunk in assignments.values())
    if assigned_elements != original.numel():
        return False
    try:
        return torch.equal(reconstruct_tensor(assignments, dim=dim), original)
    except (TypeError, ValueError, RuntimeError):
        return False


def main() -> None:
    """Run the complete master-worker demonstration."""
    original = torch.arange(1, 13).reshape(6, 2)
    assignments = distribute_tensor(original, workers=3)
    print("Master tensor:")
    print(original)
    for worker, chunk in assignments.items():
        worker_number = worker.split("_")[-1]
        print(f"Worker {worker_number} received (shape={tuple(chunk.shape)}):")
        print(chunk)
    reconstructed = reconstruct_tensor(assignments)
    print("Reconstructed tensor:")
    print(reconstructed)
    print("All elements assigned exactly once:", sum(
        chunk.numel() for chunk in assignments.values()
    ) == original.numel())
    print("No data lost or duplicated:", distribution_is_valid(original, assignments))
    print("Matches original:", torch.equal(original, reconstructed))


if __name__ == "__main__":
    main()
