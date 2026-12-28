"""Worker-side weight partitions compatible with torch.tensor_split.

Partitions own their storage so retaining many weights does not retain a
separate checkpoint mapping for every slice.
"""

from .loader import SafeTensorLoader


class WorkerWeights:
    def __init__(self):
        self._loaders = {}
        self._partitions = {}

    def load(self, source, name, rank, workers, dim=0, *, revision=None,
             local_files_only=False):
        if not isinstance(source, str) or not source:
            raise ValueError('source must be a nonempty string')
        if not isinstance(name, str) or not name:
            raise ValueError('name must be a nonempty string')
        if any(type(value) is not int for value in (rank, workers, dim)):
            raise ValueError('rank, workers, and dim must be integers')
        if workers < 1 or not 0 <= rank < workers:
            raise ValueError('rank must be between zero and workers - 1')
        if type(local_files_only) is not bool:
            raise ValueError('local_files_only must be a boolean')
        key = (source, revision, local_files_only)
        if key not in self._loaders:
            self._loaders[key] = SafeTensorLoader(
                source, revision=revision, local_files_only=local_files_only
            )
        loader = self._loaders[key]
        shape = loader.tensor_shape(name)
        if not shape or not -len(shape) <= dim < len(shape):
            raise ValueError('dim must select a tensor dimension')
        dim %= len(shape)
        size, remainder = divmod(shape[dim], workers)
        start = rank * size + min(rank, remainder)
        stop = start + size + int(rank < remainder)
        selection = [slice(None)] * len(shape)
        selection[dim] = slice(start, stop)
        part = loader.get_slice(name, tuple(selection)).clone()
        self._partitions[name] = part
        return {'name': name, 'rank': rank, 'workers': workers, 'dim': dim,
                'start': start, 'stop': stop, 'shape': list(part.shape),
                'dtype': str(part.dtype)}

    def get(self, name):
        return self._partitions[name]

    def load_replicated(self, source, name, rank, workers, *, revision=None,
                        local_files_only=False):
        if any(type(value) is not int for value in (rank, workers)):
            raise ValueError('rank and workers must be integers')
        if workers < 1 or not 0 <= rank < workers:
            raise ValueError('rank must be between zero and workers - 1')
        metadata = self.load(source, name, 0, 1, revision=revision,
                             local_files_only=local_files_only)
        metadata.update(rank=rank, workers=workers, dim=None, mode='replicated')
        return metadata
