"""A simple CPU simulation of distributing tensor chunks to workers."""

import torch


def distribute_tensor(tensor: torch.Tensor, workers: int = 3) -> dict[str, torch.Tensor]:
    """Divide a tensor by rows and assign each chunk to a named worker.

    This is only a local simulation: every worker is represented by a key in a
    dictionary, and no networking or multi-machine communication is used.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    chunks = torch.tensor_split(tensor, workers, dim=0)
    return {f"worker_{index}": chunk for index, chunk in enumerate(chunks, start=1)}


def reconstruct_tensor(assignments: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reassemble worker chunks in worker-number order."""
    ordered = sorted(assignments.items(), key=lambda item: int(item[0].split("_")[-1]))
    return torch.cat([chunk for _, chunk in ordered], dim=0)


def main() -> None:
    """Run the complete master-worker demonstration."""
    original = torch.arange(1, 13).reshape(6, 2)
    assignments = distribute_tensor(original, workers=3)
    print("Master tensor:")
    print(original)
    for worker, chunk in assignments.items():
        print(f"{worker} received:\n{chunk}")
    reconstructed = reconstruct_tensor(assignments)
    print("Reconstructed tensor:")
    print(reconstructed)
    print("Matches original:", torch.equal(original, reconstructed))


if __name__ == "__main__":
    main()
