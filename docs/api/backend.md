# Backend API

Tensor backend abstraction, concrete NumPy and PyTorch implementations, and global backend and postprocessor configuration.

## Backend Interface

Abstract static interface defining the tensor primitives required by OKAPI.

```python
from okapi.backend.backend_interface import BackendInterface
```

::: okapi.backend.backend_interface.BackendInterface
    options:
      show_source: true

## Backend Factory

Factory class managing the active backend implementation.

```python
from okapi.backend.backend import Backend
```

::: okapi.backend.backend.Backend
    options:
      show_source: true

## Built-in Implementations

```python
from okapi.backend.numpy_backend import NumpyBackend
from okapi.backend.pytorch import PyTorchBackend
```

::: okapi.backend.numpy_backend.NumpyBackend
    options:
      show_source: true

::: okapi.backend.pytorch.PyTorchBackend
    options:
      show_source: true

## Global Configuration

```python
from okapi.globals import (
    BACKEND,
    DEVICE,
    get_backend,
    postprocessing_function,
    set_backend,
    set_postprocessing_function,
)
```

::: okapi.globals
    options:
      members:
        - BACKEND
        - DEVICE
        - set_backend
        - get_backend
        - postprocessing_function
        - set_postprocessing_function
      show_source: true
