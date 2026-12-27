import pytest
import torch
from safetensors.torch import save_file

from model_loading.local_workers import LocalWeightWorkers, WorkerLoadError
from model_loading.qwen_plan import build_qwen_plan
from tensor_parallelism.day3.tensor_distribution import distribute_tensor, reconstruct_tensor


@pytest.fixture
def qwen_checkpoint(tmp_path):
    config = {'model_type': 'qwen2', 'hidden_size': 8, 'intermediate_size': 12,
              'num_attention_heads': 4, 'num_key_value_heads': 2,
              'num_hidden_layers': 1, 'vocab_size': 10}
    weights = {
        'model.layers.0.self_attn.q_proj.weight': torch.arange(64, dtype=torch.float32).reshape(8, 8),
        'model.layers.0.self_attn.k_proj.weight': torch.arange(32, dtype=torch.float32).reshape(4, 8),
        'model.layers.0.self_attn.k_proj.bias': torch.arange(4, dtype=torch.float32),
        'model.layers.0.self_attn.o_proj.weight': torch.arange(64, dtype=torch.float32).reshape(8, 8),
        'model.layers.0.mlp.down_proj.weight': torch.arange(96, dtype=torch.float32).reshape(8, 12),
        'model.layers.0.input_layernorm.weight': torch.arange(8, dtype=torch.float32),
    }
    path = tmp_path / 'model.safetensors'
    save_file(weights, str(path))
    return config, weights, str(path)


def test_qwen_plan_rejects_unsafe_assignments(qwen_checkpoint):
    config, weights, _ = qwen_checkpoint
    shapes = {name: tuple(value.shape) for name, value in weights.items()}
    for count in (0, 3, 4, True):
        with pytest.raises(ValueError):
            build_qwen_plan(config, shapes, count)
    with pytest.raises(ValueError, match='unsupported'):
        build_qwen_plan(config, {'model.layers.0.self_attn.unknown.weight': (8, 8)}, 2)
    with pytest.raises(ValueError, match='unexpected shape'):
        build_qwen_plan(config, {'model.layers.0.self_attn.k_proj.weight': (8, 8)}, 2)
    with pytest.raises(ValueError, match='unsupported'):
        build_qwen_plan(config, {'model.layers.1.input_layernorm.weight': (8,)}, 2)


def test_workers_load_and_reconstruct_qwen_assignments(qwen_checkpoint):
    config, weights, source = qwen_checkpoint
    plan = build_qwen_plan(config, {k: tuple(v.shape) for k, v in weights.items()}, 2)
    with LocalWeightWorkers(2, timeout=45) as workers:
        metadata = workers.load(source, plan)
        for assignment in plan:
            pieces = workers.get(assignment.name)
            if assignment.dim is None:
                assert all(torch.equal(piece, weights[assignment.name]) for piece in pieces.values())
                assert all(info['mode'] == 'replicated' for info in metadata[assignment.name])
            else:
                expected = distribute_tensor(weights[assignment.name], workers=2, dim=assignment.dim)
                assert all(torch.equal(pieces[name], value) for name, value in expected.items())
                assert torch.equal(reconstruct_tensor(pieces, dim=assignment.dim), weights[assignment.name])
                assert [entry['rank'] for entry in metadata[assignment.name]] == [0, 1]


def test_worker_failure_closes_group(qwen_checkpoint):
    config, _, source = qwen_checkpoint
    plan = build_qwen_plan(config, {'model.norm.weight': (8,)}, 2)
    with LocalWeightWorkers(2, timeout=45) as workers:
        task = {'operation': 'get_partition', 'name': 'missing'}
        with pytest.raises(WorkerLoadError, match='failed'):
            workers._request(0, task)
        with pytest.raises(RuntimeError, match='not running'):
            workers.get('model.norm.weight')


def test_checkpoint_is_checked_before_any_worker_load(qwen_checkpoint):
    config, _, source = qwen_checkpoint
    plan = build_qwen_plan(config, {'model.norm.weight': (8,)}, 2)
    with LocalWeightWorkers(2, timeout=45) as workers:
        with pytest.raises(KeyError, match='Tensor not found'):
            workers.load(source, plan)
        assert all(p.is_alive() for _, _, p in workers._channels)


def test_plan_cannot_be_used_with_a_different_worker_count(qwen_checkpoint):
    config, weights, source = qwen_checkpoint
    plan = build_qwen_plan(config, {k: tuple(v.shape) for k, v in weights.items()}, 2)
    with LocalWeightWorkers(1, timeout=45) as workers:
        with pytest.raises(ValueError, match='worker count'):
            workers.load(source, plan)
