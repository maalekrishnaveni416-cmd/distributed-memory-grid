"""Memory-mapped access to local and Hugging Face Safetensors checkpoints."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Iterator

from safetensors import safe_open


class CheckpointError(ValueError):
    """The checkpoint layout or index is invalid."""


class SafeTensorLoader:
    """Discover weights once; access individual tensors without loading the model.

    ``source`` is a local directory, a .safetensors file, or a Hub repository ID.
    All tensors are returned on CPU, ready for worker-side partitioning.
    """

    def __init__(self, source: str | Path, *, revision: str | None = None,
                 token: str | bool | None = None, local_files_only: bool = False):
        path = Path(source).expanduser()
        hub_snapshot = False
        if not path.exists():
            if isinstance(source, Path) or path.is_absolute() or str(source).startswith(('.', '~')):
                raise FileNotFoundError(f'Checkpoint not found: {source}')
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(
                repo_id=str(source), revision=revision, token=token,
                local_files_only=local_files_only,
                allow_patterns=['*.safetensors', '*.safetensors.index.json'],
            ))
            hub_snapshot = True
        self._weight_map = self._discover(path, hub_snapshot=hub_snapshot)

    @staticmethod
    def _discover(path: Path, *, hub_snapshot: bool = False) -> dict[str, Path]:
        if path.is_file():
            if path.suffix != '.safetensors':
                raise CheckpointError(f'Expected a .safetensors file: {path}')
            return SafeTensorLoader._single_file(path)
        if not path.is_dir():
            raise CheckpointError(f'Not a checkpoint directory: {path}')
        index = path / 'model.safetensors.index.json'
        single = path / 'model.safetensors'
        if index.exists():
            try:
                data = json.loads(index.read_text(encoding='utf-8'))
                weights = data['weight_map']
                if not isinstance(weights, dict) or not weights:
                    raise ValueError('weight_map must be a nonempty object')
                result = {}
                for name, filename in weights.items():
                    if not isinstance(name, str) or not name or not isinstance(filename, str):
                        raise ValueError('invalid weight_map entry')
                    part = PurePosixPath(filename)
                    if (part.is_absolute() or '..' in part.parts or '\\' in filename
                            or part.suffix != '.safetensors'):
                        raise ValueError(f'invalid shard path: {filename}')
                    shard = (path / filename).resolve()
                    if (not hub_snapshot and not shard.is_relative_to(path.resolve())) or not shard.is_file():
                        raise ValueError(f'missing or unsafe shard: {filename}')
                    result[name] = shard
                return result
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise CheckpointError(f'Invalid checkpoint index {index}: {exc}') from exc
        if single.is_file():
            return SafeTensorLoader._single_file(single)
        files = sorted(path.glob('*.safetensors'))
        if len(files) == 1:
            return SafeTensorLoader._single_file(files[0])
        raise CheckpointError(f'Expected one Safetensors file or model.safetensors.index.json in {path}')

    @staticmethod
    def _single_file(path: Path) -> dict[str, Path]:
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            return dict.fromkeys(handle.keys(), path.resolve())

    def keys(self) -> tuple[str, ...]:
        """Return the checkpoint's tensor names in deterministic order."""
        return tuple(sorted(self._weight_map))

    def get_tensor(self, name: str):
        """Read one tensor using Safetensors' memory-mapped CPU backend."""
        try:
            path = self._weight_map[name]
        except KeyError:
            raise KeyError(f'Tensor not found in checkpoint: {name}') from None
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            try:
                return handle.get_tensor(name)
            except Exception as exc:
                raise CheckpointError(f'Cannot read tensor {name!r} from {path}: {exc}') from exc

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        """Read tensor shape metadata without materializing its values."""
        try:
            path = self._weight_map[name]
        except KeyError:
            raise KeyError(f'Tensor not found in checkpoint: {name}') from None
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            return tuple(handle.get_slice(name).get_shape())

    def get_slice(self, name: str, selection):
        """Read only a tensor slice, e.g. ``loader.get_slice(name, (slice(0, 4),))``."""
        try:
            path = self._weight_map[name]
        except KeyError:
            raise KeyError(f'Tensor not found in checkpoint: {name}') from None
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            return handle.get_slice(name)[selection]

    def iter_tensors(self) -> Iterator[tuple[str, object]]:
        """Iterate one weight at a time; callers control tensor lifetime."""
        for name in self.keys():
            yield name, self.get_tensor(name)
