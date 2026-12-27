"""Validated Qwen2 weight assignments for a local tensor-parallel prototype."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class WeightAssignment:
    name: str
    shape: tuple[int, ...]
    dim: int | None
    workers: int


def build_qwen_plan(config: dict, shapes: dict[str, tuple[int, ...]], workers: int):
    """Validate selected checkpoint tensors and describe their assignments.

    Each rank receives either a complete replicated tensor or a contiguous
    torch.tensor_split-compatible slice. This does not perform inference.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if config.get('model_type') != 'qwen2':
        raise ValueError('expected a Qwen2 configuration')
    fields = ('hidden_size', 'intermediate_size', 'num_attention_heads',
              'num_key_value_heads', 'num_hidden_layers', 'vocab_size')
    if any(type(config.get(k)) is not int or config[k] < 1 for k in fields):
        raise ValueError('Qwen configuration dimensions must be positive integers')
    hidden, intermediate, heads, kv_heads, layers, vocab = (config[k] for k in fields)
    if hidden % heads or heads % kv_heads:
        raise ValueError('attention dimensions are not head aligned')
    if config.get('head_dim', hidden // heads) != hidden // heads:
        raise ValueError('explicit head_dim does not match hidden size and attention heads')
    if heads % workers or kv_heads % workers or intermediate % workers:
        raise ValueError('worker count must divide query heads, KV heads, and intermediate size')
    if not shapes:
        raise ValueError('at least one checkpoint tensor is required')
    head_dim = hidden // heads
    rules = {
        'self_attn.q_proj.weight': ((hidden, hidden), 0),
        'self_attn.q_proj.bias': ((hidden,), 0),
        'self_attn.k_proj.weight': ((kv_heads * head_dim, hidden), 0),
        'self_attn.k_proj.bias': ((kv_heads * head_dim,), 0),
        'self_attn.v_proj.weight': ((kv_heads * head_dim, hidden), 0),
        'self_attn.v_proj.bias': ((kv_heads * head_dim,), 0),
        'self_attn.o_proj.weight': ((hidden, hidden), 1),
        'mlp.gate_proj.weight': ((intermediate, hidden), 0),
        'mlp.up_proj.weight': ((intermediate, hidden), 0),
        'mlp.down_proj.weight': ((hidden, intermediate), 1),
        'input_layernorm.weight': ((hidden,), None),
        'post_attention_layernorm.weight': ((hidden,), None),
    }
    shared = {'model.embed_tokens.weight': (vocab, hidden),
              'model.norm.weight': (hidden,), 'lm_head.weight': (vocab, hidden)}
    plan = []
    for name in sorted(shapes):
        if name in shared:
            expected, dim = shared[name], None
        else:
            match = re.fullmatch(r'model\.layers\.(\d+)\.(.+)', name)
            if not match or int(match.group(1)) >= layers or match.group(2) not in rules:
                raise ValueError(f'unsupported Qwen tensor: {name}')
            expected, dim = rules[match.group(2)]
        shape = tuple(shapes[name])
        if shape != expected:
            raise ValueError(f'unexpected shape for {name}: {shape}; expected {expected}')
        plan.append(WeightAssignment(name, shape, dim, workers))
    return tuple(plan)
