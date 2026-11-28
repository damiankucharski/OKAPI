import os
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar

from loguru import logger

from okapi.backend.backend import Backend
from okapi.lib_types import Tensor

# Device to use for tensor operations, can be set via environment variable
DEVICE = os.environ.get("DEVICE", None)
logger.debug(f"Using device: {DEVICE if DEVICE else 'default'}")


# ---- Postprocessing functions ----
def _passthrough(x):
    """
    Default postprocessing function that simply returns the input unchanged.

    Args:
        x: Input to pass through

    Returns:
        The unchanged input
    """
    return x


_active_postprocessor: ContextVar[tuple[Callable[[Tensor], Tensor], object] | None] = ContextVar("okapi_postprocessor", default=None)
_eager_prediction: ContextVar[bool] = ContextVar("okapi_eager_prediction", default=False)


# Global postprocessing function that will be applied to tree evaluations
class Postprocessor:
    def __init__(self):
        self._postprocessing_function = _passthrough
        self._default_cache_key = object()

    def __call__(self, x):
        active = _active_postprocessor.get()
        return (self._postprocessing_function if active is None else active[0])(x)

    @property
    def cache_key(self):
        """An opaque identity distinguishes predictions cached under different functions."""
        active = _active_postprocessor.get()
        return self._default_cache_key if active is None else active[1]

    def set_postprocessing_function(self, func):
        self._postprocessing_function = func
        self._default_cache_key = object()


postprocessing_function = Postprocessor()


@contextmanager
def use_postprocessing_function(func):
    """Use func for tree evaluations in this context; restore the prior scope on exit.

    Scopes may be nested. Concurrent threads and asynchronous tasks can use
    different postprocessors. Outside a scope evaluations use the global default.
    """
    if not callable(func):
        raise TypeError("postprocessing function must be callable")
    token = _active_postprocessor.set((func, object()))
    try:
        yield
    finally:
        _active_postprocessor.reset(token)


def set_postprocessing_function(func):
    """
    Set the global postprocessing function.

    Args:
        func: The function to use for postprocessing tree evaluations
    """
    logger.info(f"Setting global postprocessing function to: {func.__name__}")
    global postprocessing_function
    postprocessing_function.set_postprocessing_function(func)


# ---- Backend configuration ----
# Initialize the backend based on environment variable or default to numpy
backend_name = os.environ.get("BACKEND", "numpy")
logger.info(f"Initializing backend from environment: {backend_name}")
Backend.set_backend(backend_name)
BACKEND: Backend = Backend()


def set_backend(backend_name):
    """
    Set the tensor backend to use.

    Args:
        backend_name: Name of the backend to use ('numpy' or 'pytorch')
    """
    global Backend
    logger.info(f"Setting tensor backend to: {backend_name}")
    Backend.set_backend(backend_name)


def get_backend():
    """
    Get the current tensor backend.

    Returns:
        The current backend interface class
    """
    global Backend
    backend = Backend.get_backend()
    logger.debug(f"Retrieved current backend: {backend.__name__}")
    return backend


# ----
