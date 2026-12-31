import numpy as np


class BackendInterface:
    """
    Abstract interface for tensor backends used by OKAPI.

    This interface defines the tensor operations required by OKAPI, allowing
    for different backend implementations (e.g., NumPy, PyTorch) to be used
    interchangeably. Each backend must implement all these methods to provide
    a consistent interface for tensor operations.
    """

    @staticmethod
    def tensor(x):
        raise NotImplementedError()

    @staticmethod
    def concat(tensors, axis=0):
        raise NotImplementedError()

    @staticmethod
    def mean(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def max(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def min(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def sum(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def argmax(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def argmin(x, axis=None):
        raise NotImplementedError()

    @staticmethod
    def to_numpy(x) -> np.ndarray:
        raise NotImplementedError()

    @staticmethod
    def clip(x, min, max):
        raise NotImplementedError()

    @staticmethod
    def log(x):
        raise NotImplementedError()

    @staticmethod
    def exp(x):
        raise NotImplementedError()

    @staticmethod
    def to_float(x):
        raise NotImplementedError()

    @staticmethod
    def shape(x):
        raise NotImplementedError()

    @staticmethod
    def reshape(x, *args, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def squeeze(x):
        raise NotImplementedError()

    @staticmethod
    def unsqueeze(x, axis):
        raise NotImplementedError()

    @staticmethod
    def load(path, device=None):
        raise NotImplementedError()

    @staticmethod
    def clone(x):
        """Create a deep copy of tensor, detached from compute graph."""
        raise NotImplementedError()

    @staticmethod
    def to_device(x, reference):
        """Move tensor x to the same device as reference tensor."""
        raise NotImplementedError()

    @staticmethod
    def arange(n, device_ref=None):
        """Create a range tensor [0, 1, ..., n-1] on same device as reference."""
        raise NotImplementedError()

    @staticmethod
    def minimum(a, b):
        """Elementwise minimum of two tensors with identical shape."""
        raise NotImplementedError()

    @staticmethod
    def maximum(a, b):
        """Elementwise maximum of two tensors with identical shape."""
        raise NotImplementedError()

    @staticmethod
    def where(condition, x, y):
        """Select elements from x where condition is True, otherwise from y."""
        raise NotImplementedError()

    @staticmethod
    def isfinite(x):
        """Elementwise test for finiteness (not NaN or Inf)."""
        raise NotImplementedError()

    @staticmethod
    def all(x, axis=None):
        """Test whether all elements evaluate to True along the given axis."""
        raise NotImplementedError()

    @staticmethod
    def full_like(x, fill_value):
        """Create a tensor with the same shape and dtype/device as x filled with fill_value."""
        raise NotImplementedError()

    @staticmethod
    def no_grad():
        """Context manager disabling autograd for the enclosed block. On backends
        without autograd (numpy), returns a null context."""
        raise NotImplementedError()
