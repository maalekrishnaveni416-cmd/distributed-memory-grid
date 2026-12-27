# Member 4: Tensor Parallelism

## Project objective

This module is a small, beginner-friendly introduction to the tensor work used
in a distributed memory grid for real-time LLM inference. It demonstrates how a
tensor can be created, split into chunks, assigned to simulated workers, and
reconstructed on a CPU.

## What tensor parallelism means

Tensor parallelism divides one large tensor or model operation into smaller
pieces. Different workers can process different pieces, then the pieces can be
combined. The examples here simulate this locally with PyTorch tensors; they do
not use networking, GPUs, or real distributed inference.

## Files

- `day1/basic_tensors.py` creates 1D, 2D, and 3D tensors and shows shapes,
  dimensions, data types, and basic operations.
- `day2/tensor_splitting.py` teaches `torch.chunk()` and `torch.split()`. It
  splits 1D tensors and 2D tensors by rows or columns, then checks that no
  values were lost.
- `day3/tensor_distribution.py` simulates a master assigning row chunks to CPU
  workers, validates assignment names, checks that all values were assigned
  once, and reconstructs the original tensor.
- `tests/test_tensor_parallelism.py` tests tensor creation, operations,
  splitting, and reconstruction.

## Installation

From the project root, use the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 pytest
```

PyTorch 2.16.0 provides a Windows CPython 3.14 wheel for this environment.

## Execute each program

```powershell
.\.venv\Scripts\python.exe tensor_parallelism\day1\basic_tensors.py
.\.venv\Scripts\python.exe tensor_parallelism\day2\tensor_splitting.py
.\.venv\Scripts\python.exe tensor_parallelism\day3\tensor_distribution.py
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest tensor_parallelism/tests/ -v
```

## Expected output examples

Day 1 includes output such as:

```text
1D tensor:
tensor([1., 2., 3., 4.])
{'shape': (4,), 'dimensions': 1, 'dtype': torch.float32}
```

Day 2 ends each example with `No data lost: True` (or the row/column version).
Day 3 ends with:

```text
Matches original: True
```

## Day 2: tensor splitting

Splitting means dividing one tensor into smaller tensors so separate workers
could process the pieces. The original values stay in order:

- `torch.chunk(tensor, parts, dim)` asks for a number of pieces. If the size
  is not divisible, the pieces can have different lengths.
- `torch.split(tensor, chunk_size, dim)` asks for the maximum size of each
  piece. The last piece can be smaller.
- `dim=0` splits a 2D tensor by rows. `dim=1` splits it by columns.

The Day 2 program reconstructs every example with `torch.cat()` and prints
`No data lost: True`. The tests also check exact chunk contents, expected
shapes, invalid input, and reconstruction of both row and column splits.

## Day 3: tensor distribution

Tensor distribution means dividing a tensor into smaller chunks and assigning
each chunk to a worker. In this beginner example, a **simulated worker** is
just a name such as `worker_1` in a Python dictionary. It represents where a
real worker could process its chunk; no networking or multiple computers are
used.

The program creates a 6-by-2 tensor and uses `torch.tensor_split(..., 3,
dim=0)` to divide it by rows. Worker 1 receives the first two rows, Worker 2
receives the next two rows, and Worker 3 receives the final two rows. Each
worker's shape and values are printed. The chunks are then sorted by worker
number and joined with `torch.cat(..., dim=0)`.

Before reporting success, the program checks that the total number of assigned
elements equals the original number and that the reconstructed tensor is equal
to the original. This detects lost, extra, or incorrectly ordered data. Invalid
worker counts, scalar tensors, and empty tensors are rejected with a clear
error.

### Day 4: safer reconstruction and integration readiness

Today, Day 3 reconstruction was made safer. `reconstruct_tensor()` now accepts
only consecutive worker names such as `worker_1`, `worker_2`, and `worker_3`.
It also checks that every assignment is a PyTorch tensor. These checks give a
clear error if a worker is missing or an assignment dictionary has the wrong
contents, rather than reconstructing in an ambiguous order.
`distribution_is_valid()` returns `False` for an invalid assignment instead of
raising an error.

The checked-out project contains an existing Member 3 interface:

```python
from model_loading import SafeTensorLoader

loader = SafeTensorLoader("path/to/checkpoint")
weight = loader.get_tensor("tensor_name")
assignments = distribute_tensor(weight, workers=3)
```

`SafeTensorLoader.get_tensor()` returns a CPU tensor, so it can be passed to
`distribute_tensor()` directly when a caller chooses a tensor name and worker
count. The loader owns checkpoint discovery; this module owns splitting and
reconstruction. No Member 2 callable integration interface is present in this
checkout. The existing `communication` examples use queues and string tasks,
so a future adapter needs an agreed task format (worker ID, tensor name, chunk,
and result) before it can safely send tensors to workers.

Test result on 23 December 2026: all 13 Member 4 tests passed. Day 1, Day 2,
and Day 3 demonstrations also completed successfully. PyTorch printed a NumPy
initialization warning because NumPy is not installed in this virtual
environment. These CPU-only examples do not use NumPy, so no package was added.

Run Day 3 from the project root:

```powershell
.\.venv\Scripts\python.exe tensor_parallelism\day3\tensor_distribution.py
```

Expected final lines:

```text
All elements assigned exactly once: True
No data lost or duplicated: True
Matches original: True
```

### Day 5: distribution along any dimension

Day 3 originally split only by rows (`dim=0`). The same interface can now
split any non-scalar tensor dimension. This matters for a matrix weight: rows
and columns are different directions, and the correct one depends on the
operation that will later consume the chunks.

```python
import torch
from tensor_parallelism.day3.tensor_distribution import (
    distribute_tensor,
    reconstruct_tensor,
    distribution_is_valid,
)

weight = torch.arange(15).reshape(3, 5)
assignments = distribute_tensor(weight, workers=3, dim=1)

# Worker chunk shapes are (3, 2), (3, 2), and (3, 1).
reconstructed = reconstruct_tensor(assignments, dim=1)
assert distribution_is_valid(weight, assignments, dim=1)
assert torch.equal(reconstructed, weight)
```

`dim=0` remains the default, so existing row-distribution code behaves the
same. Negative dimensions are supported using normal PyTorch rules: `dim=-1`
means the last dimension. Invalid dimensions and boolean dimensions are
rejected with clear errors. The Day 5 tests cover uneven column splits, 3D
last-dimension splits, and invalid dimensions.

#### Day 5 verification result

The Day 5 Python files passed `py_compile` and `git diff --check`. The complete
16-test Member 4 pytest suite passed in Google Colab on 24 December 2026 in
1.84 seconds. The local Windows environment cannot load PyTorch because an
Application Control policy blocks its `torch._C` DLL, so Colab is the recorded
test environment for this Day 5 change.

## Current limitations

- Every example runs on the CPU in one Python process.
- `worker_1`, `worker_2`, and `worker_3` are dictionary names only; they are
  simulated workers, not real machines, processes, or network connections.
- This module splits and reconstructs tensors but does not yet perform real
  parallel computation, GPU execution, fault recovery, or communication
  between machines.
- The Member 3 example reads a whole named tensor before splitting it. Very
  large weights may need a slice-based plan before this is suitable for a
  memory-constrained worker.
