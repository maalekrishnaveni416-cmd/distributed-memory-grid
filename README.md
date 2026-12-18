# distributed-memory-grid
Distributed Memory Grid for Real-Time LLM Inference

## Member 3: Safetensors weight loading

This component provides CPU access to individual weights in a local or Hugging Face Safetensors checkpoint. It supports a single `.safetensors` file, a directory containing `model.safetensors`, or a Hugging Face sharded checkpoint with `model.safetensors.index.json`. It does not instantiate a model or perform distributed inference; workers and tensor parallelism can consume the returned tensors once those interfaces are defined.

Install Python 3.10 or newer and dependencies:

```bash
python -m pip install -r requirements-model-loading.txt
python -m pip install pytest
python -m pytest -q
```

```python
from model_loading import SafeTensorLoader

weights = SafeTensorLoader("/path/to/checkpoint")
print(weights.keys())
weight = weights.get_tensor("model.layers.0.self_attn.q_proj.weight")
part = weights.get_slice("model.layers.0.self_attn.q_proj.weight", (slice(0, 128), slice(None)))
```

For a Hub repository, use `SafeTensorLoader("owner/model", revision="<commit>")`. The Hub cache stores the downloaded files. Private or gated models require access and a token (pass `token=` or use Hugging Face's normal authentication); `local_files_only=True` uses the existing cache. Downloading a Hub checkpoint retrieves all matching Safetensors files before access, so ensure enough disk space. Only use checkpoints you are authorized to access. Passing a `Path` for local paths makes missing paths fail locally.

Safetensors opens files with its memory-mapped backend, and this API accesses one tensor or slice at a time instead of assembling a full state dictionary. The operating system loads pages as needed; memory mapping does not guarantee zero RAM use. Returned tensors are CPU tensors and remain usable after the file handle closes. Moving tensors to a GPU or cloning them allocates memory; callers control their lifetime and worker partitioning. Indexed checkpoints require every referenced shard locally, and an invalid index raises `CheckpointError`. Pickle-based `.bin` weights are deliberately unsupported.
