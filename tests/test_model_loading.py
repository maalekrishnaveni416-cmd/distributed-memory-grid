import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from model_loading import CheckpointError, SafeTensorLoader


def test_single_file_and_slices(tmp_path):
    weights = {'layer.weight': torch.arange(24).reshape(6, 4), 'bias': torch.ones(4)}
    save_file(weights, tmp_path / 'model.safetensors')
    loader = SafeTensorLoader(tmp_path)
    assert loader.keys() == ('bias', 'layer.weight')
    assert torch.equal(loader.get_tensor('layer.weight'), weights['layer.weight'])
    assert torch.equal(loader.get_slice('layer.weight', (slice(2, 4), slice(None))), weights['layer.weight'][2:4])
    assert set(dict(loader.iter_tensors())) == set(weights)
    with pytest.raises(KeyError, match='not found'):
        loader.get_tensor('absent')


def test_sharded_index(tmp_path):
    save_file({'a': torch.tensor([1])}, tmp_path / 'one.safetensors')
    save_file({'b': torch.tensor([2])}, tmp_path / 'two.safetensors')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'one.safetensors', 'b': 'two.safetensors'}}))
    loader = SafeTensorLoader(tmp_path)
    assert loader.keys() == ('a', 'b')
    assert loader.get_tensor('b').item() == 2


@pytest.mark.parametrize('filename', ['../outside.safetensors', 'missing.safetensors', '/outside.safetensors', 'x\\outside.safetensors'])
def test_invalid_shard_paths(tmp_path, filename):
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': filename}}))
    with pytest.raises(CheckpointError):
        SafeTensorLoader(tmp_path)


def test_invalid_layout_and_missing_path(tmp_path):
    with pytest.raises(CheckpointError):
        SafeTensorLoader(tmp_path)
    with pytest.raises(FileNotFoundError):
        SafeTensorLoader(tmp_path / 'missing')


def test_hub_download_options(monkeypatch, tmp_path):
    import huggingface_hub
    save_file({'a': torch.ones(1)}, tmp_path / 'model.safetensors')
    captured = {}
    def fake_download(**kwargs):
        captured.update(kwargs)
        return str(tmp_path)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_download)
    loader = SafeTensorLoader('example/model', revision='abc', token='secret', local_files_only=True)
    assert loader.keys() == ('a',)
    assert captured['revision'] == 'abc' and captured['token'] == 'secret'
    assert captured['local_files_only'] is True
    assert '*.safetensors' in captured['allow_patterns']


def test_hub_snapshot_allows_cached_shard_symlink(monkeypatch, tmp_path):
    import huggingface_hub
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    shard = snapshot / 'one.safetensors'
    cached_blob = tmp_path / 'cached.safetensors'
    save_file({'a': torch.tensor([7])}, cached_blob)
    (snapshot / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'a': 'one.safetensors'}})
    )
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        if path == shard:
            return cached_blob
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', resolve)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda **kwargs: str(snapshot))
    with pytest.raises(CheckpointError, match='unsafe shard'):
        SafeTensorLoader(snapshot)
    assert SafeTensorLoader('example/model').get_tensor('a').item() == 7
