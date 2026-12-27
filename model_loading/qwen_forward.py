"""CPU Qwen2 forward prototype using the existing local worker processes."""
import math
from pathlib import Path

import torch
import torch.nn.functional as functional

from .loader import SafeTensorLoader
from .local_workers import LocalWeightWorkers
from .qwen_plan import build_qwen_plan


def _norm(value, weight, epsilon):
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * weight.float()


def worker_forward(weights, task):
    """Compute a rank's contribution; reductions are performed by the caller."""
    config = task['config']
    layer = task['layer']
    prefix = f'model.layers.{layer}.'
    value = torch.tensor(task['hidden'], dtype=torch.float32)

    def weight(name):
        return weights.get(prefix + name).float()

    def linear(value, name, bias=False):
        return functional.linear(value, weight(name + '.weight'),
                                 weight(name + '.bias') if bias else None)

    with torch.inference_mode():
        if task['operation'] == 'qwen_mlp':
            value = _norm(value, weight('post_attention_layernorm.weight'), config['rms_norm_eps'])
            result = linear(functional.silu(linear(value, 'mlp.gate_proj')) *
                            linear(value, 'mlp.up_proj'), 'mlp.down_proj')
        else:
            value = _norm(value, weight('input_layernorm.weight'), config['rms_norm_eps'])
            length = value.shape[0]
            heads = config['num_attention_heads'] // task['workers']
            kv_heads = config['num_key_value_heads'] // task['workers']
            dim = config['hidden_size'] // config['num_attention_heads']
            query = linear(value, 'self_attn.q_proj', True).view(length, heads, dim).transpose(0, 1)
            key = linear(value, 'self_attn.k_proj', True).view(length, kv_heads, dim).transpose(0, 1)
            val = linear(value, 'self_attn.v_proj', True).view(length, kv_heads, dim).transpose(0, 1)
            frequencies = 1.0 / (config['rope_theta'] ** (torch.arange(0, dim, 2).float() / dim))
            angles = torch.outer(torch.arange(length).float(), frequencies)
            angles = torch.cat((angles, angles), dim=-1)

            def rotate(tensor):
                half = tensor.shape[-1] // 2
                rotated = torch.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)
                return tensor * angles.cos() + rotated * angles.sin()

            query, key = rotate(query), rotate(key)
            key = key.repeat_interleave(heads // kv_heads, dim=0)
            val = val.repeat_interleave(heads // kv_heads, dim=0)
            scores = query @ key.transpose(-1, -2) / math.sqrt(dim)
            mask = torch.ones(length, length, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float('-inf'))
            attention = (scores.softmax(dim=-1) @ val).transpose(0, 1).contiguous().view(length, -1)
            result = linear(attention, 'self_attn.o_proj')
    return result.tolist()


class LocalQwenForward:
    """Reference-oriented inference across local processes, without KV caching."""

    def __init__(self, source, config, workers=2, timeout=120):
        self.source = str(Path(source).resolve(strict=True))
        self.config = dict(config)
        self.config.setdefault('rms_norm_eps', 1e-6)
        rope = self.config.get('rope_parameters') or {}
        if not isinstance(rope, dict) or rope.get('rope_type', 'default') != 'default':
            raise ValueError('only default rotary embeddings are supported')
        self.config.setdefault('rope_theta', rope.get('rope_theta', 10000.0))
        if 'rope_theta' in rope and rope['rope_theta'] != self.config['rope_theta']:
            raise ValueError('conflicting rotary embedding parameters')
        if self.config.get('rope_scaling') is not None or self.config.get('use_sliding_window', False):
            raise ValueError('scaled rotary embeddings and sliding-window attention are not supported')
        if self.config.get('hidden_act', 'silu') != 'silu':
            raise ValueError('only SiLU activation is supported')
        if (self.config['hidden_size'] // self.config['num_attention_heads']) % 2:
            raise ValueError('rotary head dimension must be even')
        self.loader = SafeTensorLoader(self.source)
        self.workers = LocalWeightWorkers(workers, timeout)
        self.worker_count = workers
        self._started = False

    def __enter__(self):
        names = ['model.embed_tokens.weight', 'model.norm.weight']
        if 'lm_head.weight' in self.loader.keys():
            names.append('lm_head.weight')
        elif not self.config.get('tie_word_embeddings', False):
            raise ValueError('checkpoint has no language-model head and embeddings are not tied')
        suffixes = ('self_attn.q_proj.weight', 'self_attn.q_proj.bias',
                    'self_attn.k_proj.weight', 'self_attn.k_proj.bias',
                    'self_attn.v_proj.weight', 'self_attn.v_proj.bias',
                    'self_attn.o_proj.weight', 'mlp.gate_proj.weight',
                    'mlp.up_proj.weight', 'mlp.down_proj.weight',
                    'input_layernorm.weight', 'post_attention_layernorm.weight')
        names.extend(f'model.layers.{layer}.{suffix}'
                     for layer in range(self.config['num_hidden_layers']) for suffix in suffixes)
        plan = build_qwen_plan(self.config, {name: self.loader.tensor_shape(name) for name in names},
                               self.worker_count)
        self.embedding = self.loader.get_tensor('model.embed_tokens.weight').float()
        self.final_norm = self.loader.get_tensor('model.norm.weight').float()
        self.head = (self.loader.get_tensor('lm_head.weight').float()
                     if 'lm_head.weight' in names else self.embedding)
        self.workers.__enter__()
        try:
            layer_plan = [item for item in plan if item.name.startswith('model.layers.')]
            self.workers.load(self.source, layer_plan)
            self._started = True
        except BaseException:
            self.workers.close()
            raise
        return self

    def logits(self, token_ids):
        if not self._started:
            raise RuntimeError('forward worker group is not running')
        if not token_ids or any(type(token) is not int or token < 0 or
                                token >= self.config['vocab_size'] for token in token_ids):
            raise ValueError('token_ids must contain valid token IDs')
        if len(token_ids) > self.config.get('max_position_embeddings', 32768):
            raise ValueError('sequence exceeds maximum context length')
        with torch.inference_mode():
            hidden = functional.embedding(torch.tensor(token_ids), self.embedding)
            for layer in range(self.config['num_hidden_layers']):
                for operation in ('qwen_attention', 'qwen_mlp'):
                    task = {'operation': operation, 'hidden': hidden.tolist(), 'layer': layer,
                            'config': self.config, 'workers': self.worker_count}
                    partials = [torch.tensor(self.workers._request(rank, task), dtype=torch.float32)
                                for rank in range(self.worker_count)]
                    hidden = hidden + torch.stack(partials).sum(dim=0)
            return functional.linear(_norm(hidden, self.final_norm, self.config['rms_norm_eps']), self.head)

    def __exit__(self, exc_type, exc, tb):
        self._started = False
        self.workers.close()
