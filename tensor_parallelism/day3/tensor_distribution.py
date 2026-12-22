"""A simple CPU simulation of distributing tensor chunks to workers.

The workers in this example are dictionary entries in one Python process.
They are not real processes or computers, so this demonstrates the data flow
without networking, CUDA, or distributed-inference infrastructure.
"""

import torch


def distribute_tensor(tensor: torch.Tensor, workers: int = 3) -> dict[str, torch.Tensor]:
    """Divide a tensor by rows and assign each chunk to a named worker.

    ``torch.tensor_split`` always returns exactly ``workers`` chunks, so every
    simulated worker receives one assignment even when there are more workers
    than rows. Empty tensors are rejected because there is no useful data to
    distribute.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be at least 1")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.dim() == 0:
        raise ValueError("tensor must have at least one dimension")
    if tensor.numel() == 0:
        raise ValueError("tensor must not be empty")

    chunks = torch.tensor_split(tensor, workers, dim=0)
    return {f"worker_{index}": chunk for index, chunk in enumerate(chunks, start=1)}


def reconstruct_tensor(assignments: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reassemble worker chunks in worker-number order."""
    if not assignments:
        raise ValueError("assignments must not be empty")
    ordered = sorted(assignments.items(), key=lambda item: int(item[0].split("_")[-1]))
    return torch.cat([chunk for _, chunk in ordered], dim=0)


def distribution_is_valid(
    original: torch.Tensor, assignments: dict[str, torch.Tensor]
) -> bool:
    """Return whether assignments preserve every original tensor element.

    The element-count check catches missing or extra values. The equality
    check also confirms that worker order and tensor contents reconstruct the
    original tensor exactly.
    """
    if not assignments:
        return False
    assigned_elements = sum(chunk.numel() for chunk in assignments.values())
    if assigned_elements != original.numel():
        return False
    return torch.equal(reconstruct_tensor(assignments), original)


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
