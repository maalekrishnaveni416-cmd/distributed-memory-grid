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
  workers and reconstructing the original tensor.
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
.\.venv\Scripts\python.exe -m pytest tensor_parallelism\tests -q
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
