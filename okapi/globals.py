from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np
from loguru import logger

from okapi.backend.backend import Backend

# Device to use for tensor operations, can be set via environment variable
DEVICE = os.environ.get("DEVICE", None)
logger.debug(f"Using device: {DEVICE if DEVICE else 'default'}")


# Sentinel distinguishing omitted postprocessing_function from explicit None (passthrough)
_INHERIT_GLOBAL = object()


# ---- Postprocessing functions ----
def _passthrough(x):
    """Default postprocessing function that simply returns the input unchanged.

    Args:
        x: Input tensor to pass through.

    Returns:
        The unchanged input tensor.
    """
    return x


passthrough = _passthrough


def _builtin_postprocessor_name(func: Callable | None) -> str | None:
    """Return a stable registry name for built-in postprocessors, else None."""
    if func is None:
        return None
    if func is _passthrough:
        return "passthrough"
    if getattr(func, "__module__", "") == "okapi.functions" and getattr(func, "__name__", "") == "scale_vector_to_sum_1":
        return "scale_vector_to_sum_1"
    return None


def resolve_postprocessor(name_or_fn: str | Callable | None) -> Callable | None:
    """Resolve a built-in postprocessor name or pass through a callable."""
    if name_or_fn is None or callable(name_or_fn):
        return name_or_fn
    if name_or_fn == "passthrough":
        return _passthrough
    if name_or_fn == "scale_vector_to_sum_1":
        from okapi.functions import scale_vector_to_sum_1

        return scale_vector_to_sum_1
    raise ValueError(f"Unknown built-in postprocessor name: {name_or_fn!r}")


def current_backend_name() -> str:
    """Return the canonical name ('numpy' or 'torch') of the active backend."""
    cls_name = Backend.get_backend().__name__
    if "PyTorch" in cls_name or "Torch" in cls_name:
        return "torch"
    return "numpy"


def normalize_backend_name(backend_name: str) -> str:
    """Normalize backend aliases ('pytorch' -> 'torch')."""
    if backend_name in ("torch", "pytorch"):
        return "torch"
    if backend_name == "numpy":
        return "numpy"
    raise ValueError(f"Invalid backend: {backend_name!r} (expected 'numpy', 'torch', or 'pytorch')")


# Global postprocessing function that will be applied to tree evaluations
class Postprocessor:
    def __init__(self):
        self._postprocessing_function = _passthrough

    def __call__(self, x):
        return self._postprocessing_function(x)

    def set_postprocessing_function(self, func):
        self._postprocessing_function = func


postprocessing_function = Postprocessor()


def set_postprocessing_function(func: Callable) -> None:
    """Set the global postprocessing function.

    Args:
        func: Callable used for postprocessing tree evaluations.
    """
    logger.info(f"Setting global postprocessing function to: {func.__name__}")
    global postprocessing_function
    postprocessing_function.set_postprocessing_function(func)


@contextmanager
def evaluation_context(
    backend_name: str | None = None,
    postprocessing_fn: Callable | None = None,
) -> Iterator[None]:
    """Temporarily scope the active backend and postprocessor, restoring both on exit."""
    prev_backend = Backend.get_backend()
    prev_pf = postprocessing_function._postprocessing_function
    try:
        if backend_name is not None:
            Backend.set_backend(backend_name)
        if postprocessing_fn is not None:
            postprocessing_function.set_postprocessing_function(postprocessing_fn)
        yield
    finally:
        Backend._current_backend = prev_backend
        postprocessing_function.set_postprocessing_function(prev_pf)


# ---- Backend configuration ----
# Initialize the backend based on environment variable or default to numpy
backend_name = os.environ.get("BACKEND", "numpy")
logger.info(f"Initializing backend from environment: {backend_name}")
Backend.set_backend(backend_name)
BACKEND: Backend = Backend()


def set_backend(backend_name: str) -> None:
    """Set the tensor backend to use.

    Args:
        backend_name: Name of the backend to use ('numpy', 'torch', or 'pytorch').
    """
    logger.info(f"Setting tensor backend to: {backend_name}")
    Backend.set_backend(backend_name)


def get_backend() -> type:
    """Get the current tensor backend.

    Returns:
        The current backend implementation class.
    """
    backend = Backend.get_backend()
    logger.debug(f"Retrieved current backend: {backend.__name__}")
    return backend


def to_numpy(x) -> np.ndarray:
    """Convert any supported tensor-like object to a NumPy array without relying on ambient backend."""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy") and callable(x.numpy):
        return np.asarray(x.numpy())
    return np.asarray(BACKEND.to_numpy(x))
