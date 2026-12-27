Local Qwen forward prototype
============================

`LocalQwenForward` uses the Safetensors loader and Qwen assignment planner to
load decoder-layer weight partitions into the existing queue worker processes.
Each worker computes its own attention and MLP contribution; the caller sums
the partial results and applies the residual connections. It returns logits for
an unpadded sequence of token IDs.

```python
import json
from pathlib import Path

from model_loading.qwen_forward import LocalQwenForward


def main():
    snapshot = Path('/path/to/pinned-qwen-snapshot')
    config = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
    with LocalQwenForward(snapshot, config, workers=2) as model:
        logits = model.logits([1, 2, 3])
        print(logits[-1].argmax().item())


if __name__ == '__main__':
    main()
```

This is an experimental CPU-only local-process prototype, not a replacement for
the API inference backend. It uses Python queues and serial list conversion,
performs reductions in the parent process, recomputes the full sequence on
every call, and has no KV cache, batching, cancellation, streaming, GPU support,
or inter-node communication. It supports only default rotary embeddings, SiLU,
full causal attention and Qwen2 checkpoints matching the planner. All
computation is float32 and requires substantial memory for real checkpoints.
No end-to-end multi-node or complete Qwen model validation is claimed.
