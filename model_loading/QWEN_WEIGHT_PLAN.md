Qwen2.5-0.5B-Instruct weight-assignment plan
============================================

This is a local, CPU weight-loading prototype. It describes placement and checks
worker slices; it does not implement attention, all-reduce, generation, network
transport, or a distributed inference engine.

The reference Qwen2.5-0.5B-Instruct configuration has 896 hidden dimensions,
14 query heads, 2 key/value heads, a head dimension of 64, 24 decoder layers,
and an MLP intermediate dimension of 4864. The initial plan supports one or
two workers: both query heads and key/value heads must divide evenly across
ranks, as must the MLP intermediate dimension. With two workers, each owns
seven contiguous query heads, one corresponding key/value head, and 2432 MLP
channels. Three workers are rejected rather than splitting attention heads.

Assignment rules, repeated for every decoder layer:

| Checkpoint tensor | Placement | Purpose |
| --- | --- | --- |
| `self_attn.q_proj.weight` and `.bias` | Split axis 0 | Query output heads |
| `self_attn.k_proj.weight`, `.bias`, `v_proj.weight`, `.bias` | Split axis 0 | Complete key/value output heads |
| `self_attn.o_proj.weight` | Split axis 1 | Input columns match local query-head output |
| `mlp.gate_proj.weight`, `mlp.up_proj.weight` | Split axis 0 | Matching intermediate channels |
| `mlp.down_proj.weight` | Split axis 1 | Input columns match local MLP channels |
| Input and post-attention layer norm weights | Replicate | Every rank needs the full normalization vector |
| `model.embed_tokens.weight`, `model.norm.weight` | Replicate | Baseline without vocabulary parallelism |
| `lm_head.weight`, if present | Replicate | Baseline without vocabulary parallelism |

The reference checkpoint ties the language-model head to the embedding and
does not contain a separate `lm_head.weight`. A future model executor must
explicitly use the embedding weight as the tied head; this planner does not
create a second checkpoint entry. The plan accepts supported selected tensor
names only, validates their exact shapes against the supplied config, and
rejects unknown tensors and unsupported worker counts. It does not prove that a
selected subset is a complete model or validate that an arbitrary config and
checkpoint came from the same revision.

Use a locally pinned checkpoint snapshot and its matching `config.json` so all
workers read the same revision. A Hugging Face cache may use symlinks; supply
the snapshot directory, not an individual backing blob. Both snapshot and
configuration must be accessible to every local process. Loading replicated
embeddings onto every worker can consume significant memory. Start with a
small selection of tensors and avoid loading the complete Qwen model on each
worker unless the machine has sufficient RAM.

Example from the repository root (replace `snapshot_path` with a local path):

```python
import json
from pathlib import Path

from model_loading.loader import SafeTensorLoader
from model_loading.local_workers import LocalWeightWorkers
from model_loading.qwen_plan import build_qwen_plan
from tensor_parallelism.day3.tensor_distribution import reconstruct_tensor

def main():
    snapshot_path = Path("/path/to/pinned-qwen-snapshot")
    config = json.loads((snapshot_path / "config.json").read_text(encoding="utf-8"))
    loader = SafeTensorLoader(snapshot_path)
    names = ["model.layers.0.self_attn.q_proj.weight", "model.norm.weight"]
    shapes = {name: loader.tensor_shape(name) for name in names}
    plan = build_qwen_plan(config, shapes, workers=2)

    with LocalWeightWorkers(2) as workers:
        metadata = workers.load(str(snapshot_path), plan)
        parts = workers.get(names[0])
        reconstructed = reconstruct_tensor(parts, dim=0)
        assert reconstructed.equal(loader.get_tensor(names[0]))

if __name__ == "__main__":
    main()
```

On Windows, put process-starting code behind the main guard shown above.
The `get` method is for local verification and can copy large tensors through
multiprocessing. Workers stay alive until the context exits; their responses
are checked for task identity and failures close the group. The caller must
not concurrently use the same `LocalWeightWorkers` instance from multiple
threads or tasks.

For real inference, the team must implement and verify the forward pass:
route grouped query heads with their matching KV head, sum partial attention
output projections and MLP down projections across ranks, apply replicated
biases and residuals only once, integrate KV-cache lifecycle and cancellation,
and compare distributed logits and generated tokens with a reference model.
The current worker and tensor modules contain no collectives or distributed
forward pass. Do not interpret successful partition reconstruction as proof of
distributed Qwen inference.
