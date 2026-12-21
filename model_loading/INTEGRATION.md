Worker weight-loading integration
=================================

The existing queue worker accepts a `load_partition` task and retains the loaded
CPU tensor in its process. Ordinary string tasks keep their existing behavior.

```python
task_queue.put({
    "operation": "load_partition",
    "source": "/path/to/model.safetensors",
    "name": "model.layers.0.self_attn.q_proj.weight",
    "rank": 0,
    "world_size": 2,
    "axis": 0,
    "local_files_only": True,
})
reply = result_queue.get()
```

Each worker needs its own task queue if it must receive a specific rank. A
shared queue does not guarantee which worker receives a task. Successful replies
have `status` set to `loaded` and contain partition metadata; failures have
`status` set to `error`. The retained tensor is available to future worker-side
execution through `WorkerWeights.tensors`. `source` can be a local checkpoint or
a Hugging Face repository ID, with an optional `revision`. Authenticate private
models through the Hugging Face environment on each worker.

Ranks start at zero. The chosen dimension is split into consecutive balanced
parts, matching `torch.tensor_split` for nonempty partitions. The implementation
rejects a worker count greater than the selected dimension. Choose axis and
replication policy according to the model architecture; splitting every tensor
on the same axis is not generally correct. `get_slice` accesses the assigned
slice without first assembling the full tensor. A Hub download can still fetch
the full checkpoint to the local cache.

The existing worker is a local multiprocessing demonstration. It has no
network protocol, model execution, tokenizer, batching, cache management, or
API connection. Integrating those requires a shared coordinator contract and
the other teams' components. Loading a weight is not inference. Worker replies
contain metadata, not tensors; the calculation that consumes a retained tensor
must run in that worker. No model-specific tensor partitioning is implied.

Run the tests with `python -m pytest -q tests` after installing
`requirements-model-loading.txt` and pytest.
