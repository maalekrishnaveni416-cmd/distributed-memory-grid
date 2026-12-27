Worker weight-loading prototype
===============================

The existing local queue worker accepts `load_partition` and `get_partition`
tasks in addition to its original string tasks. Each worker needs its own task
queue so a rank reaches the intended process. For example:

```python
task_queue.put({
    "operation": "load_partition",
    "source": "/path/to/model.safetensors",
    "name": "model.layers.0.self_attn.q_proj.weight",
    "rank": 0,
    "workers": 2,
    "dim": 0,
})
response = result_queue.get()
```

The successful response uses the worker's existing `task`, `status`, and
`result` structure. Its result contains the assigned range, shape and dtype.
The worker retains the tensor under its checkpoint name. Send
`{"operation": "get_partition", "name": "..."}` to retrieve it while that
worker is running. A later load with the same name replaces the old partition.
The worker must remain alive until the receiving process has obtained any
returned tensor. PyTorch multiprocessing may use shared memory and make copies;
returning tensors is intended for local demonstration and testing.

Ranks start at zero. The split follows `torch.tensor_split` along `dim`,
including uneven and empty partitions. This matches the local splitting
behavior in Member 4's open pull request 8. Its worker labels start at one, so
rank zero corresponds to `worker_1`. The caller must choose the correct axis
and replication strategy for each weight and model architecture. The loader
reads the selected slice rather than assembling the whole weight first.

The source may be a local checkpoint or Hugging Face repository ID; optional
`revision` and `local_files_only` fields are supported. Authenticate private
checkpoints through the worker's Hugging Face environment. Hub downloads may
still fetch the complete checkpoint into the local cache.

This is local multiprocessing, not multi-machine communication or model
inference. The coordinator must still define model-specific assignments,
worker lifecycle, and execution. The API worker demonstration sends strings,
so it does not yet expose these structured loading operations.

Run `python -m pytest -q tests member7_api/tests` to check the integration. The
Member 4 compatibility test is skipped until `tensor_parallelism` is available
on Python's import path. To run it before pull request 8 is merged, add a
checkout of that branch to `PYTHONPATH` and run
`python -m pytest -q tests/test_member4_compatibility.py` from this checkout.
