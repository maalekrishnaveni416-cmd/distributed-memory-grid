"""Load and retain the tensor partitions assigned to one worker."""
from .loader import SafeTensorLoader


class WorkerWeights:
    def __init__(self, source, **loader_options):
        self.loader = SafeTensorLoader(source, **loader_options)
        self.tensors = {}

    def load_partition(self, name, rank, world_size, axis=0):
        """Load a balanced, nonempty partition and retain it under its name."""
        shape = self.loader.tensor_shape(name)
        if any(type(value) is not int for value in (rank, world_size, axis)):
            raise ValueError('rank, world_size and axis must be integers')
        if not shape or not 0 <= axis < len(shape):
            raise ValueError('axis must select a tensor dimension')
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError('rank must be between zero and world_size - 1')
        if world_size > shape[axis]:
            raise ValueError('world_size exceeds the selected dimension')
        size, remainder = divmod(shape[axis], world_size)
        start = rank * size + min(rank, remainder)
        stop = start + size + (rank < remainder)
        selection = [slice(None)] * len(shape)
        selection[axis] = slice(start, stop)
        tensor = self.loader.get_slice(name, tuple(selection))
        self.tensors[name] = tensor
        return {'name': name, 'rank': rank, 'world_size': world_size,
                'axis': axis, 'start': start, 'stop': stop,
                'shape': list(tensor.shape), 'dtype': str(tensor.dtype)}
